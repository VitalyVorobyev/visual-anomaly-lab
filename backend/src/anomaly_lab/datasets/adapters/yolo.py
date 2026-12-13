"""The `yolo_detection` adapter — YOLO TXT labels (`data.yaml` or `classes.txt`) into boxes."""

from __future__ import annotations

import contextlib
import re
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field

from anomaly_lab.datasets.adapters.base import ProgressCallback, default_progress, register
from anomaly_lab.datasets.adapters.support import (
    DEFAULT_EXTENSIONS,
    FileCollector,
    candidate_files,
    natural_key,
)
from anomaly_lab.datasets.manifest import (
    Manifest,
    ManifestBox,
    ManifestSample,
    ManifestStats,
)
from anomaly_lab.domain.entities import Label, Subset


class YoloDetectionOptions(BaseModel):
    """Options for importing a YOLO-formatted object-detection dataset."""

    model_config = ConfigDict(frozen=True)

    data_yaml: str | None = Field(
        default=None,
        description=(
            "Optional path to `data.yaml` or `classes.txt` (relative to root or absolute). "
            "Leave empty to auto-detect `data.yaml` / `classes.txt` under root."
        ),
    )
    images_subdir: str = Field(
        default="images",
        description="Relative subdirectory holding images when no split dirs exist in `data.yaml`.",
    )
    labels_subdir: str = Field(
        default="labels",
        description="Relative subdirectory holding YOLO `.txt` box files.",
    )
    extensions: list[str] = Field(
        default=DEFAULT_EXTENSIONS,
        description="Image extensions to include in the scan.",
    )


def _strip_yaml_quotes(value: str) -> str:
    s = value.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    return s


def _parse_data_yaml(path: Path) -> tuple[dict[int, str], dict[Subset, str]]:
    """Minimal stdlib parser for standard Ultralytics `data.yaml` files without needing PyYAML."""
    lines = path.read_text(encoding="utf-8").splitlines()
    names: dict[int, str] = {}
    splits: dict[Subset, str] = {}
    in_names_block = False
    list_idx = 0

    for raw in lines:
        stripped = raw.split("#", 1)[0].rstrip()
        if not stripped:
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        content = stripped.strip()

        if in_names_block:
            if indent == 0 and ":" in content:
                in_names_block = False
            elif content.startswith("- "):
                names[list_idx] = _strip_yaml_quotes(content[2:])
                list_idx += 1
                continue
            elif ":" in content:
                k, v = content.split(":", 1)
                with contextlib.suppress(ValueError):
                    names[int(k.strip())] = _strip_yaml_quotes(v)
                continue

        if ":" not in content:
            continue
        key, rest = content.split(":", 1)
        key = key.strip().lower()
        rest = rest.strip()

        if key == "names":
            if not rest:
                in_names_block = True
                list_idx = 0
            elif rest.startswith("[") and rest.endswith("]"):
                inner = rest[1:-1].strip()
                if inner:
                    for idx, item in enumerate(re.split(r"\s*,\s*", inner)):
                        names[idx] = _strip_yaml_quotes(item)
            elif rest.startswith("{") and rest.endswith("}"):
                inner = rest[1:-1].strip()
                for item in re.split(r"\s*,\s*", inner):
                    if ":" in item:
                        k, v = item.split(":", 1)
                        with contextlib.suppress(ValueError):
                            names[int(k.strip())] = _strip_yaml_quotes(v)
        elif key == "train" and rest:
            splits[Subset.TRAIN] = _strip_yaml_quotes(rest)
        elif key in ("val", "valid", "validation") and rest:
            splits[Subset.VAL] = _strip_yaml_quotes(rest)
        elif key == "test" and rest:
            splits[Subset.TEST] = _strip_yaml_quotes(rest)

    return names, splits


def _load_classes(root: Path, data_yaml: str | None) -> tuple[dict[int, str], dict[Subset, Path]]:
    names: dict[int, str] = {}
    split_dirs: dict[Subset, Path] = {}

    if data_yaml is not None and data_yaml.strip():
        cand = Path(data_yaml.strip()).expanduser()
        cfg_path = cand if cand.is_absolute() else root / cand
        if not cfg_path.is_file():
            raise FileNotFoundError(f"YOLO config file not found: {cfg_path}")
        if cfg_path.suffix.lower() == ".txt":
            for idx, line in enumerate(cfg_path.read_text(encoding="utf-8").splitlines()):
                if line.strip():
                    names[idx] = line.strip()
        else:
            names, raw_splits = _parse_data_yaml(cfg_path)
            base = cfg_path.parent
            for subset, rel in raw_splits.items():
                p = Path(rel)
                resolved = p if p.is_absolute() else (base / p if (base / p).exists() else root / p)
                if resolved.exists():
                    split_dirs[subset] = resolved.resolve()
        return names, split_dirs

    for yaml_name in ("data.yaml", "dataset.yaml"):
        if (root / yaml_name).is_file():
            names, raw_splits = _parse_data_yaml(root / yaml_name)
            for subset, rel in raw_splits.items():
                p = Path(rel)
                resolved = p if p.is_absolute() else (root / p)
                if resolved.exists():
                    split_dirs[subset] = resolved.resolve()
            break
    if not names and (root / "classes.txt").is_file():
        for idx, line in enumerate((root / "classes.txt").read_text(encoding="utf-8").splitlines()):
            if line.strip():
                names[idx] = line.strip()
    return names, split_dirs


def _label_file_for(
    img_path: Path, root: Path, images_subdir: str, labels_subdir: str
) -> Path | None:
    # 1. Replace '/images/' path segment with '/labels/' (standard YOLO layout)
    parts = list(img_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == images_subdir:
            candidate = Path(*parts[:idx], labels_subdir, *parts[idx + 1 :]).with_suffix(".txt")
            if candidate.is_file():
                return candidate
    # 2. Directly under root / labels_subdir matching stem
    rel = img_path.relative_to(root)
    flat = (root / labels_subdir / rel).with_suffix(".txt")
    if flat.is_file():
        return flat
    flat_stem = (root / labels_subdir / img_path.name).with_suffix(".txt")
    if flat_stem.is_file():
        return flat_stem
    # 3. Sibling .txt next to the image
    sibling = img_path.with_suffix(".txt")
    if sibling.is_file():
        return sibling
    return None


def _subset_from_parts(rel_posix: str) -> Subset | None:
    tokens = {p.lower() for p in PurePosixPath(rel_posix).parts}
    if "train" in tokens:
        return Subset.TRAIN
    if tokens & {"val", "valid", "validation"}:
        return Subset.VAL
    if "test" in tokens:
        return Subset.TEST
    return None


@register
class YoloDetectionAdapter:
    """Import YOLO `.txt` detection labels (`class_id cx cy w h`) into completed boxes."""

    @classmethod
    def name(cls) -> str:
        return "yolo_detection"

    @classmethod
    def summary(cls) -> str:
        return (
            "Import a YOLO object-detection directory (`data.yaml` or `classes.txt` with "
            "`images/` and normalized `.txt` label files)."
        )

    @classmethod
    def options_model(cls) -> type[BaseModel]:
        return YoloDetectionOptions

    @classmethod
    def scan(
        cls,
        root: Path,
        options: BaseModel,
        *,
        dataset_name: str,
        progress: ProgressCallback | None = None,
    ) -> Manifest:
        if not isinstance(options, YoloDetectionOptions):
            options = YoloDetectionOptions.model_validate(options.model_dump())
        report = progress or default_progress()

        class_names, split_dirs = _load_classes(root, options.data_yaml)
        collector = FileCollector(root)

        search_roots: list[tuple[Path, Subset | None]] = []
        if split_dirs:
            for subset, sdir in split_dirs.items():
                if sdir.is_dir():
                    search_roots.append((sdir, subset))
        if not search_roots:
            img_root = root / options.images_subdir
            search_roots = [(img_root if img_root.is_dir() else root, None)]

        files_with_subset: list[tuple[Path, Subset | None]] = []
        seen_paths: set[Path] = set()
        for scan_dir, explicit_subset in search_roots:
            for p in candidate_files(scan_dir, options.extensions):
                rp = p.resolve()
                if rp not in seen_paths:
                    seen_paths.add(rp)
                    files_with_subset.append((rp, explicit_subset))

        samples: list[ManifestSample] = []
        total = max(1, len(files_with_subset))
        for idx, (img_path, explicit_subset) in enumerate(files_with_subset):
            report((idx + 1) / total, f"scanning {img_path.name}")
            manifest_img = collector.probe_file(img_path)
            if manifest_img is None:
                continue

            boxes: list[ManifestBox] = []
            label_path = _label_file_for(
                img_path, root, options.images_subdir, options.labels_subdir
            )
            if label_path is not None:
                w_px = float(manifest_img.width)
                h_px = float(manifest_img.height)
                for raw_line in label_path.read_text(encoding="utf-8").splitlines():
                    parts = raw_line.strip().split()
                    if len(parts) < 5:
                        continue
                    try:
                        cid = int(parts[0])
                        cx, cy, bw_n, bh_n = (
                            float(parts[1]),
                            float(parts[2]),
                            float(parts[3]),
                            float(parts[4]),
                        )
                    except ValueError:
                        continue
                    bw = bw_n * w_px
                    bh = bh_n * h_px
                    if bw <= 0.0 or bh <= 0.0:
                        continue
                    bx = (cx - 0.5 * bw_n) * w_px
                    by = (cy - 0.5 * bh_n) * h_px
                    cls_name = class_names.get(cid, f"class_{cid}")
                    boxes.append(ManifestBox(label_key=cls_name, x=bx, y=by, width=bw, height=bh))

            manifest_img = manifest_img.model_copy(update={"boxes": boxes})
            rel_posix = PurePosixPath(collector.relative(img_path))
            group_key = rel_posix.parent.as_posix()
            if group_key == ".":
                group_key = ""
            sample_subset = explicit_subset or _subset_from_parts(rel_posix.as_posix())
            samples.append(
                ManifestSample(
                    group_key=group_key,
                    external_id=rel_posix.stem,
                    label=Label.DEFECT if boxes else Label.UNLABELED,
                    subset=sample_subset,
                    notes=f"yolo:{len(boxes)} boxes" if boxes else None,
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
