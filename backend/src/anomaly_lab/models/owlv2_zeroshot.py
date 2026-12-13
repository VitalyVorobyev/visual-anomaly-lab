"""`owlv2_zeroshot`: Apache-2.0 zero-shot open-vocabulary object detector (and auto-labeler)."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
from anomaly_lab.models.det_common import boxes_confidence_map, nms_per_class
from anomaly_lab.models.preprocessing import (
    expand_planes,
    load_array,
    to_chw,
)
from anomaly_lab.schemas import API_MODEL_CONFIG

DEFAULT_MODEL_ID = "google/owlv2-base-patch16-ensemble"
CLASSES_FILENAME = "owlv2_zeroshot.json"


class Owlv2ZeroshotConfig(BaseModel):
    """Configuration for OWLv2 zero-shot object detection."""

    model_config = API_MODEL_CONFIG

    score_threshold: float = Field(
        json_schema_extra={"x-primary": True},
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Minimum confidence score kept for a text-prompted box.",
    )
    nms_iou_threshold: float = Field(
        json_schema_extra={"x-primary": True},
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Per-class non-maximum suppression IoU threshold.",
    )
    prompt_overrides: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Optional mapping from class key to a descriptive text prompt (e.g. "
            "'pcb_defect': 'a scratch on a circuit board')."
        ),
    )
    allow_downloads: bool = Field(
        default=True,
        description="Permit fetching google/owlv2-base-patch16-ensemble into app cache.",
    )
    max_detections: int = Field(
        default=MAX_INSTANCES_PER_IMAGE,
        ge=1,
        le=MAX_INSTANCES_PER_IMAGE,
        description="Maximum predicted instances kept per image.",
    )


def detect_owlv2_on_rgb(
    rgb_01: np.ndarray,
    classes: Sequence[str],
    *,
    score_threshold: float,
    nms_iou_threshold: float,
    max_detections: int,
    prompt_overrides: dict[str, str] | None,
    cache_dir: Path,
    allow_downloads: bool,
    device_str: str = "cpu",
    cached_bundle: tuple[Any, Any] | None = None,
) -> tuple[list[PredictedInstance], tuple[Any, Any]]:
    """Run OWLv2 on one `(H, W, 3)` `[0, 1]` float32 array and return instances + loaded model."""
    import torch
    from PIL import Image as PILImage
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    if not classes:
        raise ValueError("owlv2_zeroshot requires at least one class name or prompt")

    if cached_bundle is None:
        processor = Owlv2Processor.from_pretrained(
            DEFAULT_MODEL_ID,
            cache_dir=str(cache_dir),
            local_files_only=not allow_downloads,
        )
        model = Owlv2ForObjectDetection.from_pretrained(
            DEFAULT_MODEL_ID,
            cache_dir=str(cache_dir),
            local_files_only=not allow_downloads,
        )
        model_any: Any = model
        device = torch.device(device_str)
        model_any.to(device)
        model_any.eval()
    else:
        processor, model = cached_bundle
        device = next(model.parameters()).device

    overrides = prompt_overrides or {}
    queries = [overrides.get(cls, cls.replace("_", " ")) for cls in classes]
    height, width = rgb_01.shape[:2]
    pil = PILImage.fromarray(np.clip(rgb_01 * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    inputs = processor(text=[queries], images=pil, return_tensors="pt")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)

    processed = processor.post_process_grounded_object_detection(
        outputs=outputs,
        target_sizes=[(height, width)],
        threshold=score_threshold,
    )[0]

    boxes_np = processed["boxes"].detach().cpu().numpy()
    scores_np = processed["scores"].detach().cpu().numpy()
    labels_np = processed["labels"].detach().cpu().numpy()

    raw: list[PredictedInstance] = []
    for idx in range(len(scores_np)):
        cid = int(labels_np[idx])
        if cid < 0 or cid >= len(classes):
            continue
        x0, y0, x1, y1 = (float(v) for v in boxes_np[idx])
        x0 = max(0.0, min(float(width), x0))
        y0 = max(0.0, min(float(height), y0))
        x1 = max(0.0, min(float(width), x1))
        y1 = max(0.0, min(float(height), y1))
        if x1 > x0 and y1 > y0:
            raw.append(
                PredictedInstance(
                    label_key=classes[cid],
                    box=(x0, y0, x1, y1),
                    confidence=float(scores_np[idx]),
                )
            )
    kept = nms_per_class(raw, nms_iou_threshold, max_detections=max_detections)
    return kept, (processor, model)


class Owlv2ZeroshotModel(AnomalyModel):
    """Zero-shot text-prompted object detector over OWLv2 (Apache-2.0)."""

    title = "OWLv2 (zero-shot)"
    summary = (
        "Open-vocabulary zero-shot detector (google/owlv2-base-patch16-ensemble, Apache-2.0); "
        "scores pinned class names without training."
    )
    license = "Apache-2.0"
    license_tier = LicenseTier.PERMISSIVE

    def __init__(self, config: Owlv2ZeroshotConfig) -> None:
        super().__init__(config)
        self.config = config
        self._classes: tuple[str, ...] = ()
        self._bundle: tuple[Any, Any] | None = None

    @classmethod
    def config_model(cls) -> type[BaseModel]:
        return Owlv2ZeroshotConfig

    @classmethod
    def capabilities(cls) -> Capabilities:
        return Capabilities(
            tasks=[Task.OBJECT_DETECTION],
            requires_training=False,
            produces_anomaly_map=True,
            preferred_device=Device.MPS,
        )

    @classmethod
    def availability(cls) -> Availability:
        return module_available("transformers", "dl", "OWLv2 zero-shot object detector")

    @classmethod
    def native_size(cls, config: BaseModel) -> tuple[int, int]:
        return (448, 448)

    def fit(self, train: Sequence[ImageRecord], ctx: TrainContext) -> None:
        if ctx.box_targets is not None:
            self._classes = tuple(ctx.box_targets.classes)
        ctx.log("owlv2_zeroshot is zero-shot; pinned classes recorded with no weight training")
        ctx.progress(1.0, "ready")

    def predict(self, images: Sequence[ImageRecord], ctx: InferContext) -> list[Prediction]:
        classes = self._classes or ctx.classes
        if not classes:
            raise RuntimeError("owlv2_zeroshot requires pinned classes on the experiment")

        predictions: list[Prediction] = []
        for position, rec in enumerate(images):
            ctx.raise_if_cancelled()
            started = time.perf_counter()
            rgb = np.transpose(
                expand_planes(to_chw(load_array(rec.path, ctx.preprocessing)), 3),
                (1, 2, 0),
            )
            found, self._bundle = detect_owlv2_on_rgb(
                rgb,
                classes,
                score_threshold=self.config.score_threshold,
                nms_iou_threshold=self.config.nms_iou_threshold,
                max_detections=self.config.max_detections,
                prompt_overrides=self.config.prompt_overrides,
                cache_dir=ctx.cache_dir,
                allow_downloads=self.config.allow_downloads,
                device_str=ctx.device.value,
                cached_bundle=self._bundle,
            )
            heatmap = boxes_confidence_map(found, ctx.preprocessing.height, ctx.preprocessing.width)
            map_path = ctx.write_map(rec.image_id, heatmap)
            boxes_path = ctx.write_instances(rec.image_id, found, classes=classes)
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
                f"detected {position + 1}/{len(images)}",
            )
        return predictions

    def save(self, artifact_dir: Path) -> None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        (artifact_dir / CLASSES_FILENAME).write_text(
            json.dumps({"classes": list(self._classes)}), encoding="utf-8"
        )

    def load(self, artifact_dir: Path) -> None:
        path = artifact_dir / CLASSES_FILENAME
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            self._classes = tuple(str(c) for c in payload.get("classes", []))
