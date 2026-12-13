"""`rtdetr_v2`: Apache-2.0 real-time transformer object detector with verified ONNX export."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from anomaly_lab.deployment.protocol import (
    DetectionOnnxGraphContract,
    SupportsDetectionOnnxExport,
)
from anomaly_lab.deployment.schema import (
    CoordinateFrame,
    DetectionOutputContract,
    TensorDtype,
    TensorLayout,
    TensorSpec,
)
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
    PortableFormat,
    PredictedInstance,
    Prediction,
    SupportsResume,
    TrainContext,
    module_available,
)
from anomaly_lab.models.det_common import boxes_confidence_map
from anomaly_lab.models.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PreprocessingConfig,
    expand_planes,
    load_array,
    to_chw,
)
from anomaly_lab.schemas import API_MODEL_CONFIG

WEIGHTS_FILENAME = "rtdetr_v2.pt"
META_FILENAME = "rtdetr_v2.json"

RtDetrVariant = Literal["r18vd", "r34vd", "r50vd", "tiny_synthetic"]

_HF_REPOS: dict[str, str] = {
    "r18vd": "PekingU/rtdetr_v2_r18vd",
    "r34vd": "PekingU/rtdetr_v2_r34vd",
    "r50vd": "PekingU/rtdetr_v2_r50vd",
}


class RtDetrV2PluginConfig(BaseModel):
    """Configuration for RT-DETR v2 object detection."""

    model_config = API_MODEL_CONFIG

    variant: RtDetrVariant = Field(
        json_schema_extra={"x-primary": True},
        default="r18vd",
        description="Backbone/capacity variant (Apache-2.0 checkpoints from PekingU).",
    )
    max_epochs: int = Field(
        json_schema_extra={"x-primary": True},
        default=20,
        ge=1,
        le=500,
        description="Training epochs over the annotated training images.",
    )
    learning_rate: float = Field(
        json_schema_extra={"x-primary": True},
        default=1e-4,
        gt=0.0,
        le=1e-1,
        description="Base AdamW learning rate.",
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
        description="Minimum sigmoid class score emitted by predict() and ONNX bundles.",
    )
    weight_decay: float = Field(
        default=1e-4,
        ge=0.0,
        le=0.1,
        description="AdamW weight decay coefficient.",
    )
    warmup_steps: int = Field(
        default=50,
        ge=0,
        le=5000,
        description="Linear learning-rate warmup optimizer steps.",
    )
    freeze_backbone_epochs: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Freeze the ResNet backbone for the first N epochs.",
    )
    augment_hflip: bool = Field(
        default=True,
        description="Random horizontal flip during training.",
    )
    pretrained: bool = Field(
        default=True,
        description="Initialize from COCO-pretrained weights (ignored for tiny_synthetic).",
    )
    allow_downloads: bool = Field(
        default=True,
        description="Permit downloading HuggingFace weights into cache when missing.",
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


def _make_export_wrapper(model: Any, input_channels: int) -> Any:
    import torch
    import torch.nn as nn

    class _ExportWrapper(nn.Module):
        def __init__(self, inner: Any, channels: int) -> None:
            super().__init__()
            self.inner = inner
            self.channels = channels
            mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
            self.register_buffer("mean", mean)
            self.register_buffer("std", std)

        def forward(self, pixel_values_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x = pixel_values_01.repeat(1, 3, 1, 1) if self.channels == 1 else pixel_values_01
            normed = (x - self.get_buffer("mean")) / self.get_buffer("std")
            out = self.inner(pixel_values=normed)
            return out.pred_boxes, out.logits

    return _ExportWrapper(model, input_channels).eval()


def _build_model(
    variant: RtDetrVariant,
    num_labels: int,
    *,
    width: int,
    height: int,
    pretrained: bool,
    allow_downloads: bool,
    cache_dir: Path,
) -> Any:
    from transformers import ResNetConfig, RTDetrV2Config, RTDetrV2ForObjectDetection

    if variant == "tiny_synthetic":
        rtdetr_cfg: Any = RTDetrV2Config
        resnet_cfg: Any = ResNetConfig
        cfg = rtdetr_cfg(
            num_labels=num_labels,
            d_model=64,
            encoder_hidden_dim=64,
            encoder_in_channels=[32, 64, 128],
            decoder_in_channels=[64, 64, 64],
            decoder_layers=2,
            encoder_layers=1,
            decoder_attention_heads=4,
            encoder_attention_heads=4,
            decoder_ffn_dim=128,
            encoder_ffn_dim=128,
            num_queries=25,
            anchor_image_size=[height, width],
            use_timm_backbone=False,
            backbone_config=resnet_cfg(
                num_channels=3,
                embedding_size=16,
                hidden_sizes=[16, 32, 64, 128],
                depths=[1, 1, 1, 1],
                layer_type="basic",
                out_features=["stage2", "stage3", "stage4"],
            ),
        )
        return RTDetrV2ForObjectDetection(cfg)

    repo = _HF_REPOS[variant]
    if pretrained:
        return RTDetrV2ForObjectDetection.from_pretrained(
            repo,
            num_labels=num_labels,
            anchor_image_size=[height, width],
            ignore_mismatched_sizes=True,
            cache_dir=str(cache_dir),
            local_files_only=not allow_downloads,
        )
    cfg = RTDetrV2Config.from_pretrained(
        repo,
        num_labels=num_labels,
        anchor_image_size=[height, width],
        cache_dir=str(cache_dir),
        local_files_only=not allow_downloads,
    )
    return RTDetrV2ForObjectDetection(cfg)


class RtDetrV2Model(AnomalyModel, SupportsResume, SupportsDetectionOnnxExport):
    """Real-time end-to-end transformer object detector (RT-DETR v2, Apache-2.0)."""

    title = "RT-DETR v2"
    summary = (
        "End-to-end NMS-free transformer object detector (PekingU RT-DETR v2) with MPS "
        "training, resume support, and verified static-shape ONNX export."
    )
    license = "Apache-2.0"
    license_tier = LicenseTier.PERMISSIVE

    def __init__(self, config: RtDetrV2PluginConfig) -> None:
        super().__init__(config)
        self.config = config
        self._model: Any = None
        self._classes: tuple[str, ...] = ()
        self._preprocessing: PreprocessingConfig | None = None
        self._optimizer_state: dict[str, Any] | None = None
        self._completed_steps: int = 0

    @classmethod
    def config_model(cls) -> type[BaseModel]:
        return RtDetrV2PluginConfig

    @classmethod
    def capabilities(cls) -> Capabilities:
        return Capabilities(
            tasks=[Task.OBJECT_DETECTION],
            requires_training=True,
            produces_anomaly_map=True,
            supports_resume=True,
            portable_formats=[PortableFormat.ONNX],
            preferred_device=Device.MPS,
        )

    @classmethod
    def availability(cls) -> Availability:
        return module_available("torch", "dl", "RT-DETR v2 object detector")

    @classmethod
    def native_size(cls, config: BaseModel) -> tuple[int, int]:
        if isinstance(config, RtDetrV2PluginConfig) and config.variant == "tiny_synthetic":
            return (320, 320)
        return (640, 640)

    @classmethod
    def size_multiple(cls, config: BaseModel) -> int:
        return 32

    @classmethod
    def check_input(cls, config: BaseModel, preprocessing: PreprocessingConfig) -> None:
        if preprocessing.width < 64 or preprocessing.height < 64:
            raise ValueError("RT-DETR v2 requires input dimensions of at least 64 px.")
        if preprocessing.width % 32 != 0 or preprocessing.height % 32 != 0:
            raise ValueError(
                f"RT-DETR v2 requires width and height divisible by 32; "
                f"got {preprocessing.width}x{preprocessing.height}."
            )

    def completed_steps(self) -> int:
        return self._completed_steps

    def fit(self, train: Sequence[ImageRecord], ctx: TrainContext) -> None:
        import torch

        if ctx.box_targets is None:
            raise RuntimeError("rtdetr_v2 requires TrainContext.box_targets")
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        self._classes = tuple(ctx.box_targets.classes)
        self._preprocessing = ctx.preprocessing
        self._completed_steps = 0
        self._optimizer_state = None
        self._model = _build_model(
            self.config.variant,
            len(self._classes),
            width=ctx.preprocessing.width,
            height=ctx.preprocessing.height,
            pretrained=self.config.pretrained,
            allow_downloads=self.config.allow_downloads,
            cache_dir=ctx.cache_dir,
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
            raise RuntimeError("rtdetr_v2 must be loaded before calling fit_more")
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
        self.check_input(self.config, ctx.preprocessing)
        class_to_idx = {key: idx for idx, key in enumerate(self._classes)}
        seed = self.config.seed + (self._completed_steps if resuming else 0)
        py_rng = random.Random(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        device = torch.device(ctx.device.value)
        model = self._model.to(device)
        model.train()

        # Preload prepared arrays and targets into memory (or decode per batch for large sets).
        samples: list[tuple[np.ndarray, list[tuple[int, float, float, float, float]]]] = []
        w_f = float(ctx.preprocessing.width)
        h_f = float(ctx.preprocessing.height)
        for rec in train:
            chw = expand_planes(to_chw(load_array(rec.path, ctx.preprocessing)), 3)
            boxes = []
            for tb in ctx.box_targets.boxes(rec.image_id):
                cid = class_to_idx.get(tb.label_key)
                if cid is None:
                    continue
                x0, y0, x1, y1 = tb.box
                cx = max(0.0, min(1.0, ((x0 + x1) * 0.5) / w_f))
                cy = max(0.0, min(1.0, ((y0 + y1) * 0.5) / h_f))
                bw = max(1e-4, min(1.0, (x1 - x0) / w_f))
                bh = max(1e-4, min(1.0, (y1 - y0) / h_f))
                boxes.append((cid, cx, cy, bw, bh))
            samples.append((chw, boxes))

        if not samples:
            raise RuntimeError("rtdetr_v2 received zero training images")

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        if resuming and self._optimizer_state is not None:
            optimizer.load_state_dict(self._optimizer_state)

        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

        steps_done = 0
        epoch = 0
        while steps_done < total_steps:
            order = list(range(len(samples)))
            py_rng.shuffle(order)
            freeze = (
                not resuming
                and self.config.freeze_backbone_epochs > 0
                and epoch < self.config.freeze_backbone_epochs
            )
            if hasattr(model, "model") and hasattr(model.model, "backbone"):
                for p in model.model.backbone.parameters():
                    p.requires_grad = not freeze

            for start in range(0, len(order), self.config.batch_size):
                if steps_done >= total_steps:
                    break
                ctx.raise_if_cancelled()
                batch_idx = order[start : start + self.config.batch_size]
                imgs = []
                labels = []
                for idx in batch_idx:
                    chw, raw_boxes = samples[idx]
                    arr = chw
                    boxes = list(raw_boxes)
                    if self.config.augment_hflip and py_rng.random() < 0.5:
                        arr = np.ascontiguousarray(arr[:, :, ::-1])
                        boxes = [(c, 1.0 - cx, cy, bw, bh) for c, cx, cy, bw, bh in boxes]
                    imgs.append(torch.from_numpy(arr))
                    if boxes:
                        cls_t = torch.tensor([b[0] for b in boxes], dtype=torch.long, device=device)
                        box_t = torch.tensor(
                            [[b[1], b[2], b[3], b[4]] for b in boxes],
                            dtype=torch.float32,
                            device=device,
                        )
                    else:
                        cls_t = torch.zeros((0,), dtype=torch.long, device=device)
                        box_t = torch.zeros((0, 4), dtype=torch.float32, device=device)
                    labels.append({"class_labels": cls_t, "boxes": box_t})

                pixel_values = (torch.stack(imgs, dim=0).to(device) - mean) / std
                if not resuming and self.config.warmup_steps > 0:
                    scale = min(1.0, (self._completed_steps + 1) / self.config.warmup_steps)
                    for group in optimizer.param_groups:
                        group["lr"] = self.config.learning_rate * scale

                optimizer.zero_grad()
                out = model(pixel_values=pixel_values, labels=labels)
                loss = out.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                optimizer.step()

                steps_done += 1
                self._completed_steps += 1
                loss_val = float(loss.detach().cpu())
                ctx.metric("train_loss", loss_val, step=self._completed_steps)
                ctx.progress(
                    min(1.0, steps_done / total_steps),
                    f"step {steps_done}/{total_steps} · loss {loss_val:.4f}",
                )
            epoch += 1

        model.eval()
        model.cpu()
        self._optimizer_state = optimizer.state_dict()

    def _infer_tensor(
        self,
        input_nchw_01: np.ndarray,
        *,
        confidence_threshold: float,
        device_str: str = "cpu",
    ) -> list[PredictedInstance]:
        import torch

        if self._model is None or self._preprocessing is None:
            raise RuntimeError("rtdetr_v2 was asked to infer before fitting or loading")

        device = torch.device(device_str)
        model = self._model.to(device)
        model.eval()

        tensor = torch.from_numpy(np.asarray(input_nchw_01, dtype=np.float32)).to(device)
        if tensor.shape[1] == 1:
            tensor = tensor.repeat(1, 3, 1, 1)
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        normed = (tensor - mean) / std

        with torch.no_grad():
            out = model(pixel_values=normed)
            pred_boxes = out.pred_boxes[0].detach().cpu().numpy()
            logits = out.logits[0].detach().cpu().numpy()

        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
        cls_indices = np.argmax(probs, axis=-1)
        confs = probs[np.arange(probs.shape[0]), cls_indices]

        width = float(self._preprocessing.width)
        height = float(self._preprocessing.height)
        instances: list[PredictedInstance] = []
        for idx in range(pred_boxes.shape[0]):
            conf = float(confs[idx])
            cid = int(cls_indices[idx])
            if conf < confidence_threshold or cid < 0 or cid >= len(self._classes):
                continue
            cx, cy, bw, bh = (float(v) for v in pred_boxes[idx])
            x0 = max(0.0, min(width, (cx - 0.5 * bw) * width))
            y0 = max(0.0, min(height, (cy - 0.5 * bh) * height))
            x1 = max(0.0, min(width, (cx + 0.5 * bw) * width))
            y1 = max(0.0, min(height, (cy + 0.5 * bh) * height))
            if x1 > x0 and y1 > y0:
                instances.append(
                    PredictedInstance(
                        label_key=self._classes[cid],
                        box=(x0, y0, x1, y1),
                        confidence=conf,
                    )
                )
        instances.sort(key=lambda inst: -inst.confidence)
        return instances[: self.config.max_detections]

    def predict(self, images: Sequence[ImageRecord], ctx: InferContext) -> list[Prediction]:
        if self._model is None:
            raise RuntimeError("rtdetr_v2 was asked to predict before fitting or loading")
        self._preprocessing = ctx.preprocessing
        predictions: list[Prediction] = []
        for position, rec in enumerate(images):
            ctx.raise_if_cancelled()
            started = time.perf_counter()
            chw = to_chw(load_array(rec.path, ctx.preprocessing))
            batch = np.ascontiguousarray(chw[np.newaxis], dtype=np.float32)
            found = self._infer_tensor(
                batch,
                confidence_threshold=self.config.confidence_threshold,
                device_str=ctx.device.value,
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
            raise RuntimeError("rtdetr_v2 has nothing to save")
        artifact_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "variant": self.config.variant,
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
        variant: RtDetrVariant = meta["variant"]
        self._model = _build_model(
            variant,
            len(self._classes),
            width=self._preprocessing.width,
            height=self._preprocessing.height,
            pretrained=False,
            allow_downloads=False,
            cache_dir=artifact_dir,
        )
        checkpoint = torch.load(
            artifact_dir / WEIGHTS_FILENAME, map_location="cpu", weights_only=False
        )
        self._model.load_state_dict(checkpoint["model_state"])
        self._optimizer_state = checkpoint.get("optimizer_state")
        self._model.eval()

    def export_detection_onnx(
        self,
        destination: Path,
        preprocessing: PreprocessingConfig,
    ) -> DetectionOnnxGraphContract:
        import torch

        if self._model is None or not self._classes:
            raise RuntimeError("rtdetr_v2 must be fitted or loaded before ONNX export")
        self.check_input(self.config, preprocessing)
        self._preprocessing = preprocessing

        model = self._model.cpu().eval()
        wrapper = _make_export_wrapper(model, preprocessing.channels)
        dummy = torch.zeros(
            (1, preprocessing.channels, preprocessing.height, preprocessing.width),
            dtype=torch.float32,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(destination),
            opset_version=18,
            input_names=["input"],
            output_names=["pred_boxes", "logits"],
            dynamo=False,
        )
        num_queries = int(model.config.num_queries)
        return DetectionOnnxGraphContract(
            opset=18,
            input_name="input",
            classes=list(self._classes),
            detection=DetectionOutputContract(
                coordinate_frame=CoordinateFrame.PREPARED,
                format="rtdetr_logits_cxcywh",
                boxes_tensor=TensorSpec(
                    name="pred_boxes",
                    dtype=TensorDtype.FLOAT32,
                    layout=TensorLayout.RAW,
                    shape=[1, num_queries, 4],
                ),
                scores_tensor=TensorSpec(
                    name="logits",
                    dtype=TensorDtype.FLOAT32,
                    layout=TensorLayout.RAW,
                    shape=[1, num_queries, len(self._classes)],
                ),
                box_format="cxcywh",
                box_coords="normalized",
                apply_sigmoid=True,
                default_confidence_threshold=self.config.confidence_threshold,
                nms_iou_threshold=None,
                max_detections=self.config.max_detections,
            ),
            box_atol=1e-2,
            score_atol=1e-3,
            min_iou=0.98,
        )

    def portable_detect_reference(
        self,
        input_nchw: np.ndarray,
        *,
        confidence_threshold: float,
    ) -> list[PredictedInstance]:
        return self._infer_tensor(
            input_nchw,
            confidence_threshold=confidence_threshold,
            device_str="cpu",
        )
