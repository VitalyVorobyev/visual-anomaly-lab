"""`torchvision_det`: BSD-3-Clause CNN/FPN object detectors (FCOS, FasterRCNN, SSDLite)."""

from __future__ import annotations

import json
import random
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
    SupportsResume,
    TrainContext,
    module_available,
)
from anomaly_lab.models.det_common import boxes_confidence_map, nms_per_class
from anomaly_lab.models.preprocessing import (
    PreprocessingConfig,
    expand_planes,
    load_array,
    to_chw,
)
from anomaly_lab.schemas import API_MODEL_CONFIG

WEIGHTS_FILENAME = "torchvision_det.pt"
META_FILENAME = "torchvision_det.json"

TorchVisionArch = Literal[
    "ssdlite320_mobilenet_v3_large",
    "fasterrcnn_mobilenet_v3_large_fpn",
    "fcos_resnet50_fpn",
]


class TorchVisionDetConfig(BaseModel):
    """Configuration for TorchVision object detectors (BSD-3-Clause)."""

    model_config = API_MODEL_CONFIG

    architecture: TorchVisionArch = Field(
        json_schema_extra={"x-primary": True},
        default="fasterrcnn_mobilenet_v3_large_fpn",
        description="TorchVision detection architecture.",
    )
    max_epochs: int = Field(
        json_schema_extra={"x-primary": True},
        default=15,
        ge=1,
        le=500,
        description="Training epochs over the annotated training set.",
    )
    learning_rate: float = Field(
        json_schema_extra={"x-primary": True},
        default=5e-4,
        gt=0.0,
        le=1e-1,
        description="AdamW learning rate.",
    )
    batch_size: int = Field(
        json_schema_extra={"x-primary": True},
        default=4,
        ge=1,
        le=32,
        description="Images per training step.",
    )
    confidence_threshold: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Minimum predicted confidence score kept per box.",
    )
    nms_iou_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Non-maximum suppression IoU cutoff.",
    )
    weight_decay: float = Field(
        default=1e-4,
        ge=0.0,
        le=0.1,
        description="AdamW weight decay regularization.",
    )
    augment_hflip: bool = Field(
        default=True,
        description="Random horizontal flip augmentation during training.",
    )
    pretrained: bool = Field(
        default=True,
        description="Initialize from COCO-pretrained TorchVision weights.",
    )
    allow_downloads: bool = Field(
        default=True,
        description="Permit downloading TorchVision pretrained weights into cache.",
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
        description="Random seed for training initialization and data shuffling.",
    )


def _build_tv_detector(
    architecture: TorchVisionArch,
    num_classes_with_bg: int,
    *,
    pretrained: bool,
    allow_downloads: bool,
    min_size: int,
    max_size: int,
) -> Any:
    import os

    from torchvision.models.detection import (
        fasterrcnn_mobilenet_v3_large_fpn,
        fcos_resnet50_fpn,
        ssdlite320_mobilenet_v3_large,
    )

    if pretrained and not allow_downloads:
        os.environ.setdefault("TORCH_HOME", "")

    kwargs: dict[str, Any] = {
        "weights": "DEFAULT" if pretrained else None,
        "weights_backbone": None,
    }
    if architecture == "ssdlite320_mobilenet_v3_large":
        from functools import partial

        import torch.nn as nn
        from torchvision.models.detection.ssdlite import SSDLiteClassificationHead

        model = ssdlite320_mobilenet_v3_large(
            weights="DEFAULT" if pretrained else None,
            weights_backbone=None,
        )
        in_channels = [672, 480, 512, 256, 256, 128]
        if hasattr(model.head.classification_head, "module_list"):
            in_channels = [m[0][0].in_channels for m in model.head.classification_head.module_list]
        num_anchors = model.anchor_generator.num_anchors_per_location()
        model.head.classification_head = SSDLiteClassificationHead(
            in_channels,
            num_anchors,
            num_classes_with_bg,
            norm_layer=partial(nn.BatchNorm2d, eps=0.001, momentum=0.03),
        )
        return model

    if architecture == "fasterrcnn_mobilenet_v3_large_fpn":
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        model = fasterrcnn_mobilenet_v3_large_fpn(
            min_size=min_size,
            max_size=max_size,
            **kwargs,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        predictor_cls: Any = FastRCNNPredictor
        model.roi_heads.box_predictor = predictor_cls(in_features, num_classes_with_bg)
        return model

    # fcos_resnet50_fpn
    from functools import partial

    from torchvision.models.detection.fcos import FCOSHead

    model = fcos_resnet50_fpn(
        min_size=min_size,
        max_size=max_size,
        **kwargs,
    )
    in_channels = model.backbone.out_channels
    num_anchors = model.head.classification_head.num_anchors
    model.head = FCOSHead(in_channels, num_anchors, num_classes_with_bg)
    _ = partial
    return model


class TorchVisionDetModel(AnomalyModel, SupportsResume):
    """Lightweight CNN/FPN object detectors from TorchVision (BSD-3-Clause)."""

    title = "TorchVision Detector"
    summary = (
        "Lightweight CNN/FPN object detectors (SSDLite-MobileNetV3, FasterRCNN-MobileNetV3, "
        "FCOS-ResNet50) under BSD-3-Clause."
    )
    license = "BSD-3-Clause"
    license_tier = LicenseTier.PERMISSIVE

    def __init__(self, config: TorchVisionDetConfig) -> None:
        super().__init__(config)
        self.config = config
        self._model: Any = None
        self._classes: tuple[str, ...] = ()
        self._preprocessing: PreprocessingConfig | None = None
        self._optimizer_state: dict[str, Any] | None = None
        self._completed_steps: int = 0

    @classmethod
    def config_model(cls) -> type[BaseModel]:
        return TorchVisionDetConfig

    @classmethod
    def capabilities(cls) -> Capabilities:
        return Capabilities(
            tasks=[Task.OBJECT_DETECTION],
            requires_training=True,
            produces_anomaly_map=True,
            supports_resume=True,
            preferred_device=Device.MPS,
        )

    @classmethod
    def availability(cls) -> Availability:
        return module_available("torchvision", "dl", "TorchVision object detectors")

    @classmethod
    def native_size(cls, config: BaseModel) -> tuple[int, int]:
        if (
            isinstance(config, TorchVisionDetConfig)
            and config.architecture == "ssdlite320_mobilenet_v3_large"
        ):
            return (320, 320)
        return (640, 640)

    @classmethod
    def check_input(cls, config: BaseModel, preprocessing: PreprocessingConfig) -> None:
        if preprocessing.width < 64 or preprocessing.height < 64:
            raise ValueError("TorchVision detectors require dimensions of at least 64 px.")

    def completed_steps(self) -> int:
        return self._completed_steps

    def fit(self, train: Sequence[ImageRecord], ctx: TrainContext) -> None:
        import torch

        if ctx.box_targets is None:
            raise RuntimeError("torchvision_det requires TrainContext.box_targets")
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        self._classes = tuple(ctx.box_targets.classes)
        self._preprocessing = ctx.preprocessing
        self._completed_steps = 0
        self._optimizer_state = None
        side = max(ctx.preprocessing.width, ctx.preprocessing.height)
        self._model = _build_tv_detector(
            self.config.architecture,
            len(self._classes) + 1,
            pretrained=self.config.pretrained,
            allow_downloads=self.config.allow_downloads,
            min_size=min(ctx.preprocessing.width, ctx.preprocessing.height),
            max_size=side,
        )
        total_steps = max(
            1,
            self.config.max_epochs
            * max(1, (len(train) + self.config.batch_size - 1) // self.config.batch_size),
        )
        self._train_loop(train, ctx, total_steps=total_steps, resuming=False)

    def fit_more(
        self,
        train: Sequence[ImageRecord],
        ctx: TrainContext,
        *,
        additional_steps: int,
    ) -> None:
        if self._model is None or not self._classes:
            raise RuntimeError("torchvision_det must be loaded before calling fit_more")
        self._preprocessing = ctx.preprocessing
        self._train_loop(train, ctx, total_steps=additional_steps, resuming=True)

    def _train_loop(
        self,
        train: Sequence[ImageRecord],
        ctx: TrainContext,
        *,
        total_steps: int,
        resuming: bool,
    ) -> None:
        import torch

        assert ctx.box_targets is not None
        class_to_idx = {key: idx + 1 for idx, key in enumerate(self._classes)}
        seed = self.config.seed + (self._completed_steps if resuming else 0)
        py_rng = random.Random(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        # TorchVision ROI ops and torchvision.ops.nms fall back safely to CPU if MPS lacks an op.
        device = torch.device(ctx.device.value)
        try:
            model = self._model.to(device)
        except RuntimeError:
            device = torch.device("cpu")
            model = self._model.to(device)
            ctx.log("torchvision_det moved to CPU", level="warning")

        samples: list[tuple[np.ndarray, list[tuple[int, float, float, float, float]]]] = []
        for rec in train:
            chw = expand_planes(to_chw(load_array(rec.path, ctx.preprocessing)), 3)
            boxes = []
            for tb in ctx.box_targets.boxes(rec.image_id):
                cid = class_to_idx.get(tb.label_key)
                if cid is not None:
                    x0, y0, x1, y1 = tb.box
                    if x1 > x0 and y1 > y0:
                        boxes.append((cid, float(x0), float(y0), float(x1), float(y1)))
            samples.append((chw, boxes))
        if not samples:
            raise RuntimeError("torchvision_det received zero training images")

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        if resuming and self._optimizer_state is not None:
            optimizer.load_state_dict(self._optimizer_state)

        model.train()
        steps_done = 0
        width_f = float(ctx.preprocessing.width)
        while steps_done < total_steps:
            order = list(range(len(samples)))
            py_rng.shuffle(order)
            for start in range(0, len(order), self.config.batch_size):
                if steps_done >= total_steps:
                    break
                ctx.raise_if_cancelled()
                batch_idx = order[start : start + self.config.batch_size]
                imgs = []
                targets = []
                for idx in batch_idx:
                    chw, raw_boxes = samples[idx]
                    arr = chw
                    boxes = list(raw_boxes)
                    if self.config.augment_hflip and py_rng.random() < 0.5:
                        arr = np.ascontiguousarray(arr[:, :, ::-1])
                        boxes = [
                            (c, width_f - x1, y0, width_f - x0, y1) for c, x0, y0, x1, y1 in boxes
                        ]
                    imgs.append(torch.from_numpy(arr).to(device))
                    if boxes:
                        targets.append(
                            {
                                "boxes": torch.tensor(
                                    [[b[1], b[2], b[3], b[4]] for b in boxes],
                                    dtype=torch.float32,
                                    device=device,
                                ),
                                "labels": torch.tensor(
                                    [b[0] for b in boxes], dtype=torch.long, device=device
                                ),
                            }
                        )
                    else:
                        targets.append(
                            {
                                "boxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
                                "labels": torch.zeros((0,), dtype=torch.long, device=device),
                            }
                        )

                try:
                    loss_dict = model(imgs, targets)
                except RuntimeError as exc:
                    if device.type != "cpu":
                        ctx.log(
                            f"MPS op unsupported in torchvision_det ({exc}); falling back to CPU",
                            level="warning",
                        )
                        device = torch.device("cpu")
                        model = model.to(device)
                        imgs = [img.to(device) for img in imgs]
                        targets = [
                            {"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)}
                            for t in targets
                        ]
                        loss_dict = model(imgs, targets)
                    else:
                        raise

                total_loss = sum(loss_dict.values())
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()

                steps_done += 1
                self._completed_steps += 1
                loss_val = float(total_loss.detach().cpu())
                ctx.metric("train_loss", loss_val, step=self._completed_steps)
                ctx.progress(
                    min(1.0, steps_done / total_steps),
                    f"step {steps_done}/{total_steps} · loss {loss_val:.4f}",
                )

        model.eval()
        model.cpu()
        self._optimizer_state = optimizer.state_dict()

    def predict(self, images: Sequence[ImageRecord], ctx: InferContext) -> list[Prediction]:
        import torch

        if self._model is None:
            raise RuntimeError("torchvision_det was asked to predict before fitting or loading")
        self._preprocessing = ctx.preprocessing
        device = torch.device(ctx.device.value)
        model = self._model.to(device)
        model.eval()

        predictions: list[Prediction] = []
        for position, rec in enumerate(images):
            ctx.raise_if_cancelled()
            started = time.perf_counter()
            chw = expand_planes(to_chw(load_array(rec.path, ctx.preprocessing)), 3)
            tensor = torch.from_numpy(chw).to(device)
            with torch.no_grad():
                try:
                    outputs = model([tensor])[0]
                except RuntimeError:
                    device = torch.device("cpu")
                    model = model.to(device)
                    outputs = model([tensor.to(device)])[0]

            boxes_np = outputs["boxes"].detach().cpu().numpy()
            scores_np = outputs["scores"].detach().cpu().numpy()
            labels_np = outputs["labels"].detach().cpu().numpy()
            raw: list[PredictedInstance] = []
            w_f = float(ctx.preprocessing.width)
            h_f = float(ctx.preprocessing.height)
            for idx in range(len(scores_np)):
                score = float(scores_np[idx])
                cls_id = int(labels_np[idx]) - 1
                if (
                    score < self.config.confidence_threshold
                    or cls_id < 0
                    or cls_id >= len(self._classes)
                ):
                    continue
                x0, y0, x1, y1 = (float(v) for v in boxes_np[idx])
                x0 = max(0.0, min(w_f, x0))
                y0 = max(0.0, min(h_f, y0))
                x1 = max(0.0, min(w_f, x1))
                y1 = max(0.0, min(h_f, y1))
                if x1 > x0 and y1 > y0:
                    raw.append(
                        PredictedInstance(
                            label_key=self._classes[cls_id],
                            box=(x0, y0, x1, y1),
                            confidence=score,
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
                (position + 1) / max(1, len(images)), f"detected {position + 1}/{len(images)}"
            )
        return predictions

    def save(self, artifact_dir: Path) -> None:
        import torch

        if self._model is None or self._preprocessing is None or not self._classes:
            raise RuntimeError("torchvision_det has nothing to save")
        artifact_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "architecture": self.config.architecture,
            "classes": list(self._classes),
            "completed_steps": self._completed_steps,
            "preprocessing": self._preprocessing.model_dump(mode="json"),
        }
        (artifact_dir / META_FILENAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        torch.save(
            {
                "model_state": self._model.cpu().state_dict(),
                "optimizer_state": self._optimizer_state,
            },
            artifact_dir / WEIGHTS_FILENAME,
        )

    def load(self, artifact_dir: Path) -> None:
        import torch

        meta = json.loads((artifact_dir / META_FILENAME).read_text(encoding="utf-8"))
        self._classes = tuple(str(c) for c in meta["classes"])
        self._completed_steps = int(meta["completed_steps"])
        self._preprocessing = PreprocessingConfig.model_validate(meta["preprocessing"])
        arch: TorchVisionArch = meta["architecture"]
        self._model = _build_tv_detector(
            arch,
            len(self._classes) + 1,
            pretrained=False,
            allow_downloads=False,
            min_size=min(self._preprocessing.width, self._preprocessing.height),
            max_size=max(self._preprocessing.width, self._preprocessing.height),
        )
        checkpoint = torch.load(
            artifact_dir / WEIGHTS_FILENAME, map_location="cpu", weights_only=False
        )
        self._model.load_state_dict(checkpoint["model_state"])
        self._optimizer_state = checkpoint.get("optimizer_state")
        self._model.eval()
