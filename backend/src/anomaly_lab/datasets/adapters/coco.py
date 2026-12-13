"""The `coco_detection` adapter — COCO bounding-box JSON into datasets and initial annotations."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from anomaly_lab.datasets.adapters.base import ProgressCallback, default_progress, register
from anomaly_lab.datasets.adapters.support import FileCollector, natural_key
from anomaly_lab.datasets.manifest import (
    Manifest,
    ManifestBox,
    ManifestSample,
    ManifestStats,
)
from anomaly_lab.domain.entities import Label, Subset


class CocoDetectionOptions(BaseModel):
    """Options for importing a COCO object-detection JSON tree."""

    model_config = ConfigDict(frozen=True)

    annotations_file: str | None = Field(
        default=None,
        description=(
            "Path to the COCO JSON file (relative to root or absolute). Leave empty to "
            "auto-discover JSON files in the root or an `annotations/` directory."
        ),
    )
    images_dir: str | None = Field(
        default=None,
        description=(
            "Directory holding the dataset's images, relative to root. Leave empty to "
            "resolve filenames against root, `images/`, or the annotation file's directory."
        ),
    )
    default_subset: Literal["none", "train", "val", "test"] = Field(
        default="none",
        description=(
            "Subset assigned when filenames or annotation paths do not carry train/val/test."
        ),
    )
    mark_empty_as_normal: bool = Field(
        default=False,
        description=(
            "Label images with zero annotations as normal; images with boxes are labelled defect."
        ),
    )


def _discover_coco_files(root: Path, explicit: str | None) -> list[Path]:
    if explicit is not None and explicit.strip():
        candidate = Path(explicit.strip()).expanduser()
        resolved = candidate if candidate.is_absolute() else (root / candidate)
        if not resolved.is_file():
            raise FileNotFoundError(f"COCO annotations file not found: {resolved}")
        return [resolved.resolve()]

    found: list[Path] = []
    for folder in (root / "annotations", root):
        if folder.is_dir():
            for p in sorted(folder.glob("*.json")):
                if p.is_file() and not p.name.startswith("."):
                    found.append(p.resolve())
    if not found:
        # Walk subdirectories one level deep (e.g., train/_annotations.coco.json)
        for p in sorted(root.rglob("*.json")):
            if p.is_file() and not p.name.startswith("."):
                found.append(p.resolve())
    # Verify looks like COCO (has images + categories keys)
    valid: list[Path] = []
    seen: set[Path] = set()
    for path in found:
        if path in seen:
            continue
        seen.add(path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and "images" in payload and "annotations" in payload:
            valid.append(path)
    if not valid:
        raise FileNotFoundError(
            f"no COCO detection JSON (with `images` and `annotations`) found under {root}"
        )
    return valid


def _infer_subset(
    name: str, default_subset: Literal["none", "train", "val", "test"]
) -> Subset | None:
    lower = name.lower()
    parts = [p for p in PurePosixPath(lower).parts if p]
    tokens = {p.replace("-", "_").split("_")[0] for p in parts}
    if "train" in tokens or "instances_train" in lower:
        return Subset.TRAIN
    if "val" in tokens or "valid" in tokens or "validation" in tokens or "instances_val" in lower:
        return Subset.VAL
    if "test" in tokens or "eval" in tokens or "instances_test" in lower:
        return Subset.TEST
    if default_subset != "none":
        return Subset(default_subset)
    return None


def _resolve_image_path(
    root: Path,
    ann_path: Path,
    images_dir: str | None,
    file_name: str,
) -> Path | None:
    rel = Path(file_name)
    if rel.is_absolute() and rel.is_file():
        return rel.resolve()
    candidates: list[Path] = []
    if images_dir:
        base = Path(images_dir).expanduser()
        base = base if base.is_absolute() else root / base
        candidates.extend([base / rel, base / rel.name])
    candidates.extend(
        [
            ann_path.parent / rel,
            ann_path.parent.parent / rel,
            root / rel,
            root / "images" / rel,
            root / "train" / rel.name,
            root / "val" / rel.name,
            root / "test" / rel.name,
        ]
    )
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


@register
class CocoDetectionAdapter:
    """Import COCO object-detection JSON files into samples, images, and completed boxes."""

    @classmethod
    def name(cls) -> str:
        return "coco_detection"

    @classmethod
    def summary(cls) -> str:
        return (
            "Import a COCO object-detection JSON tree (`images`, `annotations`, `categories`) "
            "with bounding boxes materialised into completed annotations."
        )

    @classmethod
    def options_model(cls) -> type[BaseModel]:
        return CocoDetectionOptions

    @classmethod
    def scan(
        cls,
        root: Path,
        options: BaseModel,
        *,
        dataset_name: str,
        progress: ProgressCallback | None = None,
    ) -> Manifest:
        if not isinstance(options, CocoDetectionOptions):
            options = CocoDetectionOptions.model_validate(options.model_dump())
        report = progress or default_progress()
        ann_files = _discover_coco_files(root, options.annotations_file)

        collector = FileCollector(root)
        samples: list[ManifestSample] = []
        seen_paths: set[Path] = set()
        total_images = 0

        parsed_docs: list[tuple[Path, dict[str, Any]]] = []
        for ann_path in ann_files:
            doc = json.loads(ann_path.read_text(encoding="utf-8"))
            parsed_docs.append((ann_path, doc))
            total_images += len(doc.get("images", []))

        processed = 0
        for ann_path, doc in parsed_docs:
            categories = {
                int(c["id"]): str(c.get("name", f"class_{c['id']}"))
                for c in doc.get("categories", [])
                if "id" in c
            }
            anns_by_img: dict[int, list[dict[str, Any]]] = {}
            for ann in doc.get("annotations", []):
                if isinstance(ann, dict) and "image_id" in ann and "bbox" in ann:
                    anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

            ann_subset = _infer_subset(collector.relative(ann_path), options.default_subset)
            for img_entry in doc.get("images", []):
                processed += 1
                report(
                    processed / max(1, total_images), f"reading {img_entry.get('file_name', '')}"
                )
                file_name = str(img_entry.get("file_name", ""))
                img_path = _resolve_image_path(root, ann_path, options.images_dir, file_name)
                if img_path is None:
                    collector.probe_file(root / file_name)
                    continue
                if img_path in seen_paths:
                    continue
                manifest_img = collector.probe_file(img_path)
                if manifest_img is None:
                    continue
                seen_paths.add(img_path)

                raw_anns = anns_by_img.get(int(img_entry["id"]), [])
                boxes: list[ManifestBox] = []
                for ann in raw_anns:
                    bbox = ann.get("bbox", [])
                    if len(bbox) != 4:
                        continue
                    bx, by, bw, bh = (
                        float(bbox[0]),
                        float(bbox[1]),
                        float(bbox[2]),
                        float(bbox[3]),
                    )
                    if bw <= 0.0 or bh <= 0.0:
                        continue
                    cat_name = categories.get(int(ann.get("category_id", 0)), "defect")
                    boxes.append(ManifestBox(label_key=cat_name, x=bx, y=by, width=bw, height=bh))

                manifest_img = manifest_img.model_copy(update={"boxes": boxes})
                rel_posix = PurePosixPath(collector.relative(img_path))
                group_key = rel_posix.parent.as_posix()
                if group_key == ".":
                    group_key = ""
                subset = _infer_subset(rel_posix.as_posix(), options.default_subset) or ann_subset
                label = (
                    Label.DEFECT
                    if boxes
                    else (Label.NORMAL if options.mark_empty_as_normal else Label.UNLABELED)
                )
                samples.append(
                    ManifestSample(
                        group_key=group_key,
                        external_id=rel_posix.stem,
                        label=label,
                        subset=subset,
                        notes=f"coco:{len(boxes)} boxes" if boxes else None,
                        images=[manifest_img],
                    )
                )

        samples.sort(key=lambda s: natural_key(s.group_key, s.external_id))
        return Manifest(
            adapter=cls.name(),
            options=options.model_dump(),
            dataset_name=dataset_name,
            root_path=str(root.resolve()),
            channels=[],
            samples=samples,
            warnings=collector.warnings(),
            stats=ManifestStats(
                files_seen=collector.seen,
                files_excluded=collector.excluded,
                files_skipped=collector.skipped,
                samples=len(samples),
                images=len(samples),
                masks=0,
            ),
        )
