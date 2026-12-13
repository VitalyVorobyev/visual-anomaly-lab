"""Stage two of import: turning an accepted manifest into rows (ADR-0006, handbook import.md).

Commit is **synchronous**, not a job. It is a few hundred INSERTs in one transaction —
milliseconds — because all the expensive work happened during the scan. Making it a job
would add a progress bar to something that finishes before the first frame renders.

It is also **idempotent**. Re-scanning and re-committing the same tree updates the rows
it produced last time rather than creating a parallel set:

  * the dataset is resolved by `root_path`, not by name;
  * a sample is identified by `(dataset_id, group_key, external_id)`;
  * an image is identified by `(sample_id, path)`;
  * a label the operator set by hand is never overwritten by an imported guess;
  * a recorded file that the manifest no longer mentions is **reported, never deleted** —
    a vanished file may be an unmounted disk, and quietly dropping catalog rows would
    turn a mount problem into data loss.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass, field

from anomaly_lab.annotation_render import instances_destination, render_truth
from anomaly_lab.config import Settings
from anomaly_lab.datasets.manifest import Manifest, ManifestBox
from anomaly_lab.datasets.storage import committed_manifest_id, save_manifest
from anomaly_lab.db.connection import Transaction, transaction
from anomaly_lab.db.repositories import annotations as annotations_repo
from anomaly_lab.db.repositories import datasets as datasets_repo
from anomaly_lab.db.repositories import images as images_repo
from anomaly_lab.db.repositories import masks as masks_repo
from anomaly_lab.db.repositories import samples as samples_repo
from anomaly_lab.domain.annotations import AnnotationDocument, AnnotationShape, BoxShape
from anomaly_lab.domain.entities import Dataset

_LABEL_KEY_BAD = re.compile(r"[^a-z0-9_-]+")
_PALETTE = (
    "#c026d3",
    "#0284c7",
    "#059669",
    "#d97706",
    "#dc2626",
    "#7c3aed",
    "#0d9488",
    "#db2777",
)


def normalize_import_label_key(raw: str) -> str:
    """Turn an external category name into a valid `^[a-z][a-z0-9_-]*$` key."""
    cleaned = _LABEL_KEY_BAD.sub("_", raw.strip().lower()).strip("_-")
    if not cleaned:
        cleaned = "object"
    if not cleaned[0].isalpha():
        cleaned = f"c_{cleaned}"
    return cleaned[:64]


class CommitError(Exception):
    """The manifest cannot be committed as asked."""


@dataclass(frozen=True)
class CommitResult:
    dataset_id: int
    dataset_created: bool
    manifest_id: str
    samples_created: int = 0
    samples_updated: int = 0
    images_created: int = 0
    images_updated: int = 0
    channels: int = 0
    masks: int = 0
    """Images that now carry pixel-level ground truth."""
    boxes: int = 0
    """Bounding boxes materialised into initial annotation revisions."""
    missing_paths: list[str] = field(default_factory=list)
    """Recorded images the manifest no longer mentions. Reported, not removed."""


# A commit that reports nine hundred missing files is reporting a moved directory, not
# nine hundred separate problems.
MAX_MISSING_REPORTED = 50


def commit_manifest(
    conn: sqlite3.Connection,
    settings: Settings,
    manifest: Manifest,
    *,
    dataset_id: int | None = None,
) -> CommitResult:
    """Write an accepted manifest into the catalog, and store it verbatim."""
    with transaction(conn, immediate=True) as tx:
        return _commit_within(tx, settings, manifest, dataset_id=dataset_id)


def commit_manifests_atomically(
    conn: sqlite3.Connection, settings: Settings, manifests: list[Manifest]
) -> list[CommitResult]:
    """Commit a reference pack as one database decision.

    All expensive scans happen before this call.  Manifest files are written while the
    database transaction is open and removed if a later member fails, so the batch is
    either fully registered or absent from both catalog and accepted-manifest storage.
    """
    with transaction(conn, immediate=True) as tx:
        return [_commit_within(tx, settings, manifest) for manifest in manifests]


def _commit_within(
    tx: Transaction,
    settings: Settings,
    manifest: Manifest,
    *,
    dataset_id: int | None = None,
) -> CommitResult:
    """One manifest's rows and stored copy, inside a transaction the caller owns.

    The stored manifest is registered for removal on rollback, so a failure anywhere in
    the caller's transaction — this manifest's rows, or a later member of a batch — takes
    the file back with the rows.
    """
    conn = tx.conn
    dataset, created = _resolve_dataset(conn, manifest, dataset_id)
    channel_ids = {
        name: datasets_repo.upsert_channel(conn, dataset.id, name=name, position=index).id
        for index, name in enumerate(manifest.channels)
    }

    samples_created = samples_updated = images_created = images_updated = masks = boxes = 0
    seen_paths: set[str] = set()
    images_with_boxes: list[tuple[int, int, int, list[ManifestBox]]] = []

    for proposed in manifest.samples:
        sample, sample_is_new = samples_repo.upsert_sample(
            conn,
            dataset.id,
            group_key=proposed.group_key,
            external_id=proposed.external_id,
            label=proposed.label,
            notes=proposed.notes,
        )
        samples_created += int(sample_is_new)
        samples_updated += int(not sample_is_new)

        for image in proposed.images:
            row, image_is_new = images_repo.upsert_image(
                conn,
                sample.id,
                # An unmapped channel name means no channel, not a new one: the
                # dictionary is the manifest's `channels` list, which the operator
                # has just reviewed.
                channel_id=channel_ids.get(image.channel or ""),
                path=image.path,
                width=image.width,
                height=image.height,
                bit_depth=image.bit_depth,
                file_size=image.file_size,
                sha256=image.sha256,
            )
            images_created += int(image_is_new)
            images_updated += int(not image_is_new)
            seen_paths.add(image.path)

            # A mask the manifest no longer mentions is left alone, for the same
            # reason a missing image is reported rather than deleted: a re-scan run
            # with the mask options forgotten must not silently discard annotations.
            if image.mask_path is not None:
                masks_repo.upsert_mask(conn, row.id, path=image.mask_path)
                masks += 1

            if image.boxes:
                images_with_boxes.append((row.id, image.width, image.height, image.boxes))

    if images_with_boxes:
        boxes = _commit_imported_boxes(conn, tx, settings, dataset.id, images_with_boxes)

    missing = [
        image.path
        for image in images_repo.list_images_for_dataset(conn, dataset.id)
        if image.path not in seen_paths
    ]
    manifest_id = committed_manifest_id(dataset.id)
    path = save_manifest(settings, manifest, manifest_id=manifest_id)
    tx.remove_on_rollback(path)
    datasets_repo.record_manifest(
        conn, dataset.id, adapter=manifest.adapter, manifest_path=str(path)
    )

    return CommitResult(
        dataset_id=dataset.id,
        dataset_created=created,
        manifest_id=manifest_id,
        samples_created=samples_created,
        samples_updated=samples_updated,
        images_created=images_created,
        images_updated=images_updated,
        channels=len(channel_ids),
        masks=masks,
        boxes=boxes,
        missing_paths=sorted(missing)[:MAX_MISSING_REPORTED],
    )


def _commit_imported_boxes(
    conn: sqlite3.Connection,
    tx: Transaction,
    settings: Settings,
    dataset_id: int,
    entries: list[tuple[int, int, int, list[ManifestBox]]],
) -> int:
    """Materialise imported detection boxes as initial completed revisions, idempotently."""
    existing_labels = annotations_repo.list_labels(conn, dataset_id)
    known_keys = {label.key for label in existing_labels}
    next_position = max((label.position for label in existing_labels), default=-1) + 1

    # Seed any newly introduced label keys once so all images share one ordered taxonomy.
    for _, _, _, img_boxes in entries:
        for box in img_boxes:
            key = normalize_import_label_key(box.label_key)
            if key in known_keys:
                continue
            annotations_repo.create_label(
                conn,
                dataset_id,
                key=key,
                name=box.label_key.strip()[:80] or key,
                color=_PALETTE[next_position % len(_PALETTE)],
                position=next_position,
            )
            known_keys.add(key)
            next_position += 1

    ordered_classes = [label.key for label in annotations_repo.list_labels(conn, dataset_id)]
    written_boxes = 0
    for image_id, width, height, img_boxes in entries:
        # Never clobber human revisions or active drafts on re-commit.
        if (
            annotations_repo.latest_revision(conn, image_id) is not None
            or annotations_repo.get_draft(conn, image_id) is not None
        ):
            continue

        shapes: list[AnnotationShape] = []
        for idx, box in enumerate(img_boxes):
            x0 = max(0.0, min(float(box.x), float(width) - 1e-3))
            y0 = max(0.0, min(float(box.y), float(height) - 1e-3))
            bw = min(float(box.width), float(width) - x0)
            bh = min(float(box.height), float(height) - y0)
            if bw <= 0.0 or bh <= 0.0:
                continue
            key = normalize_import_label_key(box.label_key)
            shapes.append(
                BoxShape(
                    id=f"import-box-{idx}",
                    label_key=key,
                    x=x0,
                    y=y0,
                    width=bw,
                    height=bh,
                )
            )
        if not shapes:
            continue

        document = AnnotationDocument(
            image_width=width,
            image_height=height,
            base="empty",
            shapes=shapes,
        )
        draft = annotations_repo.create_draft(
            conn,
            image_id,
            document,
            base_revision_id=None,
            source_mask_id=None,
            source_mask_path=None,
            source_mask_sha256=None,
        )
        destination = settings.annotation_image_dir(image_id) / "revision-1.png"
        class_dest = destination.with_name("revision-1.classes.png")
        inst_dest = instances_destination(destination)
        tx.remove_on_rollback(destination)
        tx.remove_on_rollback(class_dest)
        tx.remove_on_rollback(inst_dest)
        rendered = render_truth(
            document,
            destination,
            class_dest,
            classes=ordered_classes,
            source_mask_path=None,
            source_mask_sha256=None,
            instances_path=inst_dest,
        )
        doc_sha = hashlib.sha256(document.canonical_json().encode()).hexdigest()
        annotations_repo.insert_revision(
            conn,
            draft,
            document_sha256=doc_sha,
            mask_path=str(destination),
            mask_sha256=rendered.mask_sha256,
            class_mask=annotations_repo.ClassMask(
                path=str(class_dest),
                sha256=rendered.class_mask_sha256,
                table=rendered.class_table,
            ),
            instances=annotations_repo.InstancesFile(
                path=str(inst_dest),
                sha256=rendered.instances_sha256 or "",
            ),
        )
        written_boxes += len(shapes)
    return written_boxes


def _resolve_dataset(
    conn: sqlite3.Connection,
    manifest: Manifest,
    dataset_id: int | None,
) -> tuple[Dataset, bool]:
    """Explicit id, else the dataset already rooted here, else a new one."""
    if dataset_id is not None:
        existing = datasets_repo.get_dataset(conn, dataset_id)
        if existing is None:
            msg = f"no dataset with id {dataset_id}"
            raise CommitError(msg)
        return existing, False

    by_root = datasets_repo.find_dataset_by_root(conn, manifest.root_path)
    if by_root is not None:
        return by_root, False

    try:
        created = datasets_repo.create_dataset(
            conn,
            name=manifest.dataset_name,
            root_path=manifest.root_path,
            adapter=manifest.adapter,
        )
    except sqlite3.IntegrityError as exc:
        msg = (
            f"a different dataset is already named {manifest.dataset_name!r}; "
            "choose another name or commit into the existing dataset by id"
        )
        raise CommitError(msg) from exc
    return created, True
