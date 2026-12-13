"""`vm_blob_detector`: fast classical threshold + CCL + blob-prototype baseline."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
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
    module_available,
)
from anomaly_lab.models.det_common import box_iou, boxes_confidence_map, nms_per_class
from anomaly_lab.models.preprocessing import load_array
from anomaly_lab.models.vm_shape_matcher import _to_gray_u8
from anomaly_lab.schemas import API_MODEL_CONFIG

STATE_FILENAME = "vm_blob_detector.json"


class VmBlobDetectorConfig(BaseModel):
    """Configuration for classical blob/CCL detection via `vision-metrology`."""

    model_config = API_MODEL_CONFIG

    threshold_mode: Literal["otsu", "adaptive"] = Field(
        json_schema_extra={"x-primary": True},
        default="otsu",
        description="Foreground segmentation rule before connected-component labelling.",
    )
    polarity: Literal["bright", "dark"] = Field(
        json_schema_extra={"x-primary": True},
        default="bright",
        description="Whether target blobs are brighter or darker than background.",
    )
    min_area: int = Field(
        json_schema_extra={"x-primary": True},
        default=16,
        ge=1,
        le=1_000_000,
        description="Minimum connected-component pixel count.",
    )
    min_confidence: float = Field(
        json_schema_extra={"x-primary": True},
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Minimum Mahalanobis-similarity score to emit a blob.",
    )
    adaptive_radius: int = Field(
        default=15,
        ge=3,
        le=101,
        description="Neighborhood radius in pixels when adaptive thresholding is selected.",
    )
    adaptive_offset: float = Field(
        default=8.0,
        ge=-50.0,
        le=50.0,
        description="Intensity offset subtracted from local mean in adaptive thresholding.",
    )
    nms_iou_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Per-class NMS IoU cutoff applied to overlapping blob boxes.",
    )
    max_detections: int = Field(
        default=MAX_INSTANCES_PER_IMAGE,
        ge=1,
        le=MAX_INSTANCES_PER_IMAGE,
        description="Maximum predicted blob instances kept per image.",
    )


def _extract_blobs(
    gray: np.ndarray, cfg: VmBlobDetectorConfig
) -> list[tuple[tuple[float, float, float, float], np.ndarray]]:
    import vision_metrology as vm

    if cfg.threshold_mode == "otsu":
        thresh = vm.otsu_threshold(gray)
        mask = vm.threshold_binary(gray, thresh)
    else:
        mask = vm.adaptive_threshold(gray, radius=cfg.adaptive_radius, offset=cfg.adaptive_offset)
    if cfg.polarity == "dark":
        mask = np.where(mask > 0, np.uint8(0), np.uint8(255))

    labels, n_labels = vm.label_components(mask, connectivity=8)
    blobs = vm.blob_features(labels, n_labels, min_area=cfg.min_area)
    out: list[tuple[tuple[float, float, float, float], np.ndarray]] = []
    for b in blobs:
        box = (
            float(b.bbox_x),
            float(b.bbox_y),
            float(b.bbox_x + b.bbox_w),
            float(b.bbox_y + b.bbox_h),
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        aspect = float(b.bbox_w) / max(1.0, float(b.bbox_h))
        feat = np.array(
            [
                np.log1p(float(b.pixel_count)),
                float(aspect),
                float(b.circularity),
                float(b.solidity),
                float(b.rectangularity),
            ],
            dtype=np.float64,
        )
        out.append((box, feat))
    return out


class VmBlobDetectorModel(AnomalyModel):
    """Fast classical thresholding + connected-component blob classifier (`vision-metrology`)."""

    title = "Blob & CCL Detector (vision-metrology)"
    summary = (
        "Classical Otsu/adaptive thresholding + connected-component blob descriptors "
        "(area, circularity, solidity, rectangularity) via vision-metrology."
    )
    license = "MIT OR Apache-2.0"
    license_tier = LicenseTier.PERMISSIVE

    def __init__(self, config: VmBlobDetectorConfig) -> None:
        super().__init__(config)
        self.config = config
        self._classes: tuple[str, ...] = ()
        self._prototypes: dict[str, tuple[list[float], list[float]]] = {}

    @classmethod
    def config_model(cls) -> type[BaseModel]:
        return VmBlobDetectorConfig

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
        return module_available("vision_metrology", "metrology", "vision-metrology blob detector")

    @classmethod
    def native_size(cls, config: BaseModel) -> tuple[int, int]:
        return (448, 448)

    def fit(self, train: Sequence[ImageRecord], ctx: TrainContext) -> None:
        if ctx.box_targets is None:
            raise RuntimeError("vm_blob_detector requires TrainContext.box_targets")
        self._classes = tuple(ctx.box_targets.classes)
        feats_by_class: dict[str, list[np.ndarray]] = {c: [] for c in self._classes}

        for pos, rec in enumerate(train):
            ctx.raise_if_cancelled()
            gray = _to_gray_u8(load_array(rec.path, ctx.preprocessing))
            blobs = _extract_blobs(gray, self.config)
            targets = ctx.box_targets.boxes(rec.image_id)
            for tb in targets:
                if tb.label_key not in feats_by_class:
                    continue
                # Match best overlapping blob or fallback to box geometry descriptor.
                best_feat: np.ndarray | None = None
                best_iou = 0.1
                for b_box, b_feat in blobs:
                    iou = box_iou(tb.box, b_box)
                    if iou >= best_iou:
                        best_iou = iou
                        best_feat = b_feat
                if best_feat is None:
                    bw = max(1.0, float(tb.box[2] - tb.box[0]))
                    bh = max(1.0, float(tb.box[3] - tb.box[1]))
                    best_feat = np.array(
                        [np.log1p(bw * bh), bw / bh, 0.785, 1.0, 1.0],
                        dtype=np.float64,
                    )
                feats_by_class[tb.label_key].append(best_feat)
            ctx.progress((pos + 1) / max(1, len(train)), f"fitted {pos + 1}/{len(train)}")

        self._prototypes = {}
        for cls, vectors in feats_by_class.items():
            if not vectors:
                continue
            mat = np.stack(vectors, axis=0)
            mean = mat.mean(axis=0)
            std = np.maximum(mat.std(axis=0), 0.25)
            self._prototypes[cls] = (mean.tolist(), std.tolist())
        if not self._prototypes:
            raise RuntimeError("vm_blob_detector found no annotated boxes to model")

    def predict(self, images: Sequence[ImageRecord], ctx: InferContext) -> list[Prediction]:
        if not self._prototypes:
            raise RuntimeError("vm_blob_detector was asked to predict before fitting or loading")

        predictions: list[Prediction] = []
        for position, rec in enumerate(images):
            ctx.raise_if_cancelled()
            started = time.perf_counter()
            gray = _to_gray_u8(load_array(rec.path, ctx.preprocessing))
            blobs = _extract_blobs(gray, self.config)
            raw: list[PredictedInstance] = []
            for box, feat in blobs:
                best_cls = None
                best_conf = 0.0
                for cls, (mean_l, std_l) in self._prototypes.items():
                    z2 = float(np.mean(((feat - np.asarray(mean_l)) / np.asarray(std_l)) ** 2))
                    conf = float(np.exp(-0.5 * z2))
                    if conf > best_conf:
                        best_conf = conf
                        best_cls = cls
                if best_cls is not None and best_conf >= self.config.min_confidence:
                    raw.append(PredictedInstance(label_key=best_cls, box=box, confidence=best_conf))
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
                f"blobs {position + 1}/{len(images)}",
            )
        return predictions

    def save(self, artifact_dir: Path) -> None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "classes": list(self._classes),
            "prototypes": self._prototypes,
        }
        (artifact_dir / STATE_FILENAME).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, artifact_dir: Path) -> None:
        payload = json.loads((artifact_dir / STATE_FILENAME).read_text(encoding="utf-8"))
        self._classes = tuple(str(c) for c in payload["classes"])
        self._prototypes = {
            str(k): ([float(x) for x in v[0]], [float(x) for x in v[1]])
            for k, v in payload["prototypes"].items()
        }
