"""`vm_shape_matcher`: classical subpixel edge-template detector via `vision-metrology`."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from anomaly_lab.domain.entities import Task
from anomaly_lab.models.base import (
    MAX_INSTANCES_PER_IMAGE,
    AnomalyModel,
    Availability,
    Capabilities,
    Device,
    ImageRecord,
    InferContext,
    LicenseTier,
    PredictedInstance,
    Prediction,
    TrainContext,
    evenly_spaced,
    module_available,
)
from anomaly_lab.models.det_common import boxes_confidence_map, nms_per_class
from anomaly_lab.models.preprocessing import load_array
from anomaly_lab.schemas import API_MODEL_CONFIG

META_FILENAME = "vm_shape_matcher.json"


class VmShapeMatcherConfig(BaseModel):
    """Configuration for `vision-metrology` shape-based template detection."""

    model_config = API_MODEL_CONFIG

    templates_per_class: int = Field(
        json_schema_extra={"x-primary": True},
        default=2,
        ge=1,
        le=16,
        description="Number of exemplar templates taught per class from annotated boxes.",
    )
    min_score: float = Field(
        json_schema_extra={"x-primary": True},
        default=0.55,
        ge=0.1,
        le=0.99,
        description="Minimum normalized gradient-correlation score for ShapeMatcher.",
    )
    angle_start_deg: float = Field(
        json_schema_extra={"x-primary": True},
        default=-180.0,
        ge=-180.0,
        le=180.0,
        description="Minimum search rotation angle in degrees.",
    )
    angle_end_deg: float = Field(
        json_schema_extra={"x-primary": True},
        default=180.0,
        ge=-180.0,
        le=180.0,
        description="Maximum search rotation angle in degrees.",
    )
    scale_min: float = Field(
        default=0.9,
        ge=0.3,
        le=2.0,
        description="Minimum search scale factor relative to the taught template.",
    )
    scale_max: float = Field(
        default=1.1,
        ge=0.3,
        le=2.0,
        description="Maximum search scale factor relative to the taught template.",
    )
    polarity: Literal["match", "ignore_global", "ignore_local"] = Field(
        default="match",
        description="Gradient polarity handling in ShapeModel.",
    )
    contrast_fraction: float = Field(
        default=0.08,
        gt=0.0,
        le=0.5,
        description="Edge contrast threshold as a fraction of pixel range.",
    )
    greediness: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Early-termination greediness in coarse-to-fine matching (higher is faster).",
    )
    max_matches_per_template: int = Field(
        default=20,
        ge=1,
        le=MAX_INSTANCES_PER_IMAGE,
        description="Maximum candidate matches kept per taught template.",
    )
    nms_iou_threshold: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description="Per-class NMS IoU cutoff applied across templates.",
    )
    max_detections: int = Field(
        default=MAX_INSTANCES_PER_IMAGE,
        ge=1,
        le=MAX_INSTANCES_PER_IMAGE,
        description="Maximum total predicted instances kept per image.",
    )
    seed: int = Field(
        default=42,
        ge=0,
        le=2**31 - 1,
        description="Random seed recorded for experiment reproducibility.",
    )


@dataclass
class _ClassTemplate:
    label_key: str
    filename: str
    width: float
    height: float
    model: Any


def _to_gray_u8(array: np.ndarray) -> np.ndarray:
    if array.ndim == 3 and array.shape[2] == 1:
        gray = array[:, :, 0]
    elif array.ndim == 3:
        gray = 0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2]
    else:
        gray = array
    return np.ascontiguousarray(np.clip(gray * 255.0, 0.0, 255.0).round().astype(np.uint8))


def _match_bbox(
    match: Any,
    origin: tuple[float, float],
    roi_w: float,
    roi_h: float,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float] | None:
    """Project template footprint corners via `match.matrix(origin)` to an axis-aligned box."""
    m = np.asarray(
        match.matrix(origin), dtype=np.float64
    )  # 2x3: ref-roi-local? No: ref-image -> scene
    # In vision-metrology, `ShapeModel.origin` is the ROI center in reference-image pixels,
    # and `match.matrix(model.origin)` maps reference-image pixel [px, py, 1] -> scene [sx, sy].
    ox, oy = origin
    corners_ref = np.array(
        [
            [ox - 0.5 * roi_w, oy - 0.5 * roi_h, 1.0],
            [ox + 0.5 * roi_w, oy - 0.5 * roi_h, 1.0],
            [ox + 0.5 * roi_w, oy + 0.5 * roi_h, 1.0],
            [ox - 0.5 * roi_w, oy + 0.5 * roi_h, 1.0],
        ],
        dtype=np.float64,
    )
    pts = (m @ corners_ref.T).T
    x0 = max(0.0, min(float(img_w), float(pts[:, 0].min())))
    y0 = max(0.0, min(float(img_h), float(pts[:, 1].min())))
    x1 = max(0.0, min(float(img_w), float(pts[:, 0].max())))
    y1 = max(0.0, min(float(img_h), float(pts[:, 1].max())))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


class VmShapeMatcherModel(AnomalyModel):
    """Classical subpixel edge-template object detector powered by `vision-metrology`."""

    title = "Shape Matcher (vision-metrology)"
    summary = (
        "Classical subpixel edge-template detector from vision-metrology (`ShapeModel` + "
        "`ShapeMatcher`); rotation- and scale-invariant CPU baseline."
    )
    license = "MIT OR Apache-2.0"
    license_tier = LicenseTier.PERMISSIVE

    def __init__(self, config: VmShapeMatcherConfig) -> None:
        super().__init__(config)
        self.config = config
        self._classes: tuple[str, ...] = ()
        self._templates: list[_ClassTemplate] = []

    @classmethod
    def config_model(cls) -> type[BaseModel]:
        return VmShapeMatcherConfig

    @classmethod
    def capabilities(cls) -> Capabilities:
        return Capabilities(
            tasks=[Task.OBJECT_DETECTION],
            requires_training=True,
            produces_anomaly_map=True,
            preferred_device=Device.CPU,
        )

    @classmethod
    def availability(cls) -> Availability:
        return module_available("vision_metrology", "metrology", "vision-metrology ShapeMatcher")

    @classmethod
    def native_size(cls, config: BaseModel) -> tuple[int, int]:
        return (448, 448)

    def fit(self, train: Sequence[ImageRecord], ctx: TrainContext) -> None:
        import vision_metrology as vm

        if ctx.box_targets is None:
            raise RuntimeError("vm_shape_matcher requires TrainContext.box_targets")
        self._classes = tuple(ctx.box_targets.classes)
        self._templates = []

        # Collect candidate boxes per class across the training images.
        candidates: dict[str, list[tuple[ImageRecord, tuple[float, float, float, float]]]] = {
            c: [] for c in self._classes
        }
        for rec in train:
            for tb in ctx.box_targets.boxes(rec.image_id):
                if tb.label_key in candidates:
                    candidates[tb.label_key].append((rec, tb.box))

        model_cfg = vm.ShapeModelConfig(
            min_contrast=vm.Contrast.fraction_of_range(self.config.contrast_fraction),
            angle_min=math.radians(min(self.config.angle_start_deg, self.config.angle_end_deg)),
            angle_max=math.radians(max(self.config.angle_start_deg, self.config.angle_end_deg)),
            scale_min=min(self.config.scale_min, self.config.scale_max),
            scale_max=max(self.config.scale_min, self.config.scale_max),
            polarity=self.config.polarity,
        )

        tpl_index = 0
        total_classes = max(1, len(self._classes))
        for cls_pos, label_key in enumerate(self._classes):
            ctx.raise_if_cancelled()
            items = candidates[label_key]
            if not items:
                ctx.log(f"no training boxes for class {label_key!r}; skipped", level="warning")
                continue
            chosen_indices = evenly_spaced(len(items), self.config.templates_per_class)
            for idx in chosen_indices:
                rec, (x0, y0, x1, y1) = items[idx]
                gray = _to_gray_u8(load_array(rec.path, ctx.preprocessing))
                roi = (float(x0), float(y0), max(4.0, float(x1 - x0)), max(4.0, float(y1 - y0)))
                try:
                    shape_model = vm.ShapeModel(gray, roi, model_cfg)
                except Exception as exc:
                    ctx.log(
                        f"failed building ShapeModel for {label_key!r}"
                        f" on image {rec.image_id}: {exc}",
                        level="warning",
                    )
                    continue
                self._templates.append(
                    _ClassTemplate(
                        label_key=label_key,
                        filename=f"tpl_{tpl_index:03d}.vsm",
                        width=roi[2],
                        height=roi[3],
                        model=shape_model,
                    )
                )
                tpl_index += 1
            ctx.progress((cls_pos + 1) / total_classes, f"taught {label_key}")

        if not self._templates:
            raise RuntimeError("vm_shape_matcher could not build any valid ShapeModel templates")
        ctx.log(
            f"taught {len(self._templates)} ShapeModel template(s)"
            f" across {len(self._classes)} class(es)"
        )

    def predict(self, images: Sequence[ImageRecord], ctx: InferContext) -> list[Prediction]:
        import vision_metrology as vm

        if not self._templates:
            raise RuntimeError("vm_shape_matcher was asked to predict before fitting or loading")

        search_cfg = vm.ShapeSearchConfig(
            min_score=self.config.min_score,
            max_matches=self.config.max_matches_per_template,
            angle_range=(
                math.radians(min(self.config.angle_start_deg, self.config.angle_end_deg)),
                math.radians(max(self.config.angle_start_deg, self.config.angle_end_deg)),
            ),
            scale_range=(
                min(self.config.scale_min, self.config.scale_max),
                max(self.config.scale_min, self.config.scale_max),
            ),
            min_contrast=vm.Contrast.fraction_of_range(self.config.contrast_fraction),
            tuning=vm.ShapeSearchTuning(greediness=self.config.greediness),
        )
        matcher = vm.ShapeMatcher(search_cfg)

        predictions: list[Prediction] = []
        for position, rec in enumerate(images):
            ctx.raise_if_cancelled()
            started = time.perf_counter()
            gray = _to_gray_u8(load_array(rec.path, ctx.preprocessing))
            raw: list[PredictedInstance] = []
            for tpl in self._templates:
                matches = matcher.find(gray, tpl.model)
                origin = tpl.model.origin
                for m in matches:
                    bbox = _match_bbox(
                        m,
                        origin,
                        tpl.width,
                        tpl.height,
                        ctx.preprocessing.width,
                        ctx.preprocessing.height,
                    )
                    if bbox is not None:
                        raw.append(
                            PredictedInstance(
                                label_key=tpl.label_key,
                                box=bbox,
                                confidence=float(max(0.0, min(1.0, m.score))),
                            )
                        )
            found = nms_per_class(
                raw,
                self.config.nms_iou_threshold,
                max_detections=self.config.max_detections,
            )
            heatmap = boxes_confidence_map(found, ctx.preprocessing.height, ctx.preprocessing.width)
            map_path = ctx.write_map(rec.image_id, heatmap)
            boxes_path = ctx.write_instances(rec.image_id, found, classes=self._classes)
            predictions.append(
                Prediction(
                    image_id=rec.image_id,
                    score=found[0].confidence if found else 0.0,
                    anomaly_map=map_path,
                    instances=boxes_path,
                    inference_ms=(time.perf_counter() - started) * 1000.0,
                )
            )
            ctx.progress(
                (position + 1) / max(1, len(images)),
                f"matched {position + 1}/{len(images)}",
            )
        return predictions

    def save(self, artifact_dir: Path) -> None:
        if not self._templates or not self._classes:
            raise RuntimeError("vm_shape_matcher has nothing to save")
        artifact_dir.mkdir(parents=True, exist_ok=True)
        entries = []
        for tpl in self._templates:
            tpl_path = artifact_dir / tpl.filename
            tpl.model.save(str(tpl_path))
            entries.append(
                {
                    "label_key": tpl.label_key,
                    "filename": tpl.filename,
                    "width": tpl.width,
                    "height": tpl.height,
                }
            )
        (artifact_dir / META_FILENAME).write_text(
            json.dumps({"classes": list(self._classes), "templates": entries}, indent=2),
            encoding="utf-8",
        )

    def load(self, artifact_dir: Path) -> None:
        import vision_metrology as vm

        meta = json.loads((artifact_dir / META_FILENAME).read_text(encoding="utf-8"))
        self._classes = tuple(str(c) for c in meta["classes"])
        self._templates = [
            _ClassTemplate(
                label_key=str(item["label_key"]),
                filename=str(item["filename"]),
                width=float(item["width"]),
                height=float(item["height"]),
                model=vm.ShapeModel.load(str(artifact_dir / item["filename"])),
            )
            for item in meta["templates"]
        ]
