"""`ultralytics_yolo`: isolated opt-in AGPL-3.0 adapter for Ultralytics YOLO models."""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as PILImage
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
from anomaly_lab.models.det_common import boxes_confidence_map
from anomaly_lab.models.preprocessing import expand_planes, load_array, to_chw
from anomaly_lab.schemas import API_MODEL_CONFIG

WEIGHTS_FILENAME = "yolo_best.pt"
META_FILENAME = "yolo_meta.json"


class UltralyticsYoloConfig(BaseModel):
    """Configuration for the optional Ultralytics YOLO detector (AGPL-3.0)."""

    model_config = API_MODEL_CONFIG

    weights_name: str = Field(
        json_schema_extra={"x-primary": True},
        default="yolo11n.pt",
        description="Ultralytics YOLO model/weights checkpoint (e.g. yolo11n.pt, yolo11s.pt).",
    )
    max_epochs: int = Field(
        json_schema_extra={"x-primary": True},
        default=30,
        ge=1,
        le=500,
        description="Training epochs.",
    )
    batch_size: int = Field(
        json_schema_extra={"x-primary": True},
        default=8,
        ge=1,
        le=64,
        description="Images per training batch.",
    )
    confidence_threshold: float = Field(
        json_schema_extra={"x-primary": True},
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Minimum confidence score kept at inference.",
    )
    iou_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="NMS IoU cutoff applied to predicted boxes.",
    )
    max_detections: int = Field(
        default=MAX_INSTANCES_PER_IMAGE,
        ge=1,
        le=MAX_INSTANCES_PER_IMAGE,
        description="Maximum predicted instances emitted per image.",
    )
    seed: int = Field(
        default=42,
        ge=0,
        le=2**31 - 1,
        description="Random seed passed to Ultralytics trainer.",
    )


class UltralyticsYoloModel(AnomalyModel):
    """Opt-in AGPL-3.0 Ultralytics YOLO adapter under the shared evaluation protocol."""

    title = "Ultralytics YOLO (opt-in AGPL-3.0)"
    summary = (
        "Optional external adapter for Ultralytics YOLO (AGPL-3.0, requires `--extra yolo`); "
        "reads the same prepared frames and COCO evaluator."
    )
    license = "AGPL-3.0"
    license_tier = LicenseTier.COPYLEFT

    def __init__(self, config: UltralyticsYoloConfig) -> None:
        super().__init__(config)
        self.config = config
        self._classes: tuple[str, ...] = ()
        self._model: Any = None
        self._best_weights_path: Path | None = None

    @classmethod
    def config_model(cls) -> type[BaseModel]:
        return UltralyticsYoloConfig

    @classmethod
    def capabilities(cls) -> Capabilities:
        return Capabilities(
            tasks=[Task.OBJECT_DETECTION],
            requires_training=True,
            produces_anomaly_map=True,
            preferred_device=Device.MPS,
        )

    @classmethod
    def availability(cls) -> Availability:
        return module_available(
            "ultralytics", "yolo", "Ultralytics YOLO object detector (AGPL-3.0)"
        )

    @classmethod
    def native_size(cls, config: BaseModel) -> tuple[int, int]:
        return (640, 640)

    def fit(self, train: Sequence[ImageRecord], ctx: TrainContext) -> None:
        from ultralytics import YOLO

        if ctx.box_targets is None:
            raise RuntimeError("ultralytics_yolo requires TrainContext.box_targets")
        self._classes = tuple(ctx.box_targets.classes)
        class_to_idx = {k: i for i, k in enumerate(self._classes)}

        work_dir = ctx.artifact_dir / "_yolo_work"
        img_dir = work_dir / "images" / "train"
        lbl_dir = work_dir / "labels" / "train"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        w_f = float(ctx.preprocessing.width)
        h_f = float(ctx.preprocessing.height)
        for idx, rec in enumerate(train):
            ctx.raise_if_cancelled()
            rgb = np.transpose(
                expand_planes(to_chw(load_array(rec.path, ctx.preprocessing)), 3),
                (1, 2, 0),
            )
            stem = f"img_{idx:05d}"
            PILImage.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(
                img_dir / f"{stem}.png"
            )
            lines = []
            for tb in ctx.box_targets.boxes(rec.image_id):
                cid = class_to_idx.get(tb.label_key)
                if cid is None:
                    continue
                x0, y0, x1, y1 = tb.box
                cx = ((x0 + x1) * 0.5) / w_f
                cy = ((y0 + y1) * 0.5) / h_f
                bw = (x1 - x0) / w_f
                bh = (y1 - y0) / h_f
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        yaml_path = work_dir / "data.yaml"
        names_yaml = "\n".join(f"  {i}: {name}" for i, name in enumerate(self._classes))
        yaml_path.write_text(
            f"path: {work_dir}\ntrain: images/train\nval: images/train\nnames:\n{names_yaml}\n",
            encoding="utf-8",
        )

        model = YOLO(self.config.weights_name)
        results = model.train(
            data=str(yaml_path),
            epochs=self.config.max_epochs,
            imgsz=max(ctx.preprocessing.width, ctx.preprocessing.height),
            batch=self.config.batch_size,
            device=ctx.device.value,
            seed=self.config.seed,
            project=str(work_dir / "runs"),
            name="fit",
            exist_ok=True,
            verbose=False,
        )
        best = Path(results.save_dir) / "weights" / "best.pt"
        if not best.is_file():
            best = Path(results.save_dir) / "weights" / "last.pt"
        self._best_weights_path = best
        self._model = YOLO(str(best))
        ctx.progress(1.0, "trained YOLO")

    def predict(self, images: Sequence[ImageRecord], ctx: InferContext) -> list[Prediction]:
        if self._model is None:
            raise RuntimeError("ultralytics_yolo must be fitted or loaded before predict")

        predictions: list[Prediction] = []
        for position, rec in enumerate(images):
            ctx.raise_if_cancelled()
            started = time.perf_counter()
            rgb = np.transpose(
                expand_planes(to_chw(load_array(rec.path, ctx.preprocessing)), 3),
                (1, 2, 0),
            )
            img_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
            res = self._model.predict(
                img_u8,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                max_det=self.config.max_detections,
                device=ctx.device.value,
                verbose=False,
            )[0]
            found: list[PredictedInstance] = []
            if res.boxes is not None:
                xyxy = res.boxes.xyxy.detach().cpu().numpy()
                conf = res.boxes.conf.detach().cpu().numpy()
                cls = res.boxes.cls.detach().cpu().numpy()
                for i in range(len(conf)):
                    cid = int(cls[i])
                    if 0 <= cid < len(self._classes):
                        x0, y0, x1, y1 = (float(v) for v in xyxy[i])
                        if x1 > x0 and y1 > y0:
                            found.append(
                                PredictedInstance(
                                    label_key=self._classes[cid],
                                    box=(x0, y0, x1, y1),
                                    confidence=float(conf[i]),
                                )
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
                f"detected {position + 1}/{len(images)}",
            )
        return predictions

    def save(self, artifact_dir: Path) -> None:
        if self._best_weights_path is None or not self._best_weights_path.is_file():
            raise RuntimeError("ultralytics_yolo has no weights to save")
        artifact_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self._best_weights_path, artifact_dir / WEIGHTS_FILENAME)
        (artifact_dir / META_FILENAME).write_text(
            json.dumps({"classes": list(self._classes)}, indent=2), encoding="utf-8"
        )

    def load(self, artifact_dir: Path) -> None:
        from ultralytics import YOLO

        meta = json.loads((artifact_dir / META_FILENAME).read_text(encoding="utf-8"))
        self._classes = tuple(str(c) for c in meta["classes"])
        self._best_weights_path = artifact_dir / WEIGHTS_FILENAME
        self._model = YOLO(str(self._best_weights_path))
