"""Deep-learning object-detector plugin tests (`rtdetr_v2`, `torchvision_det`, `dino_memory`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest
from PIL import Image, ImageDraw

torch = pytest.importorskip("torch")

from anomaly_lab.deployment.parity import compare_detections, decode_detection_outputs  # noqa: E402
from anomaly_lab.models.base import (  # noqa: E402
    Box,
    Device,
    ImageRecord,
    InferContext,
    NullReporter,
    SupportsResume,
    TargetBox,
    TrainContext,
)
from anomaly_lab.models.diagnostics import DiagnosticWriter  # noqa: E402
from anomaly_lab.models.dino_memory import (  # noqa: E402
    ChannelFusion,
    DinoMemoryConfig,
    DinoMemoryModel,
)
from anomaly_lab.models.preprocessing import PreprocessingConfig  # noqa: E402
from anomaly_lab.models.rtdetr_v2 import RtDetrV2Model, RtDetrV2PluginConfig  # noqa: E402
from anomaly_lab.models.torchvision_det import (  # noqa: E402
    TorchVisionDetConfig,
    TorchVisionDetModel,
)


class _BoxTargets:
    def __init__(
        self, classes: tuple[str, ...], boxes_by_image: dict[int, list[TargetBox]]
    ) -> None:
        self._classes = classes
        self._boxes = boxes_by_image

    @property
    def classes(self) -> tuple[str, ...]:
        return self._classes

    def boxes(self, image_id: int) -> list[TargetBox]:
        return list(self._boxes.get(image_id, ()))


def _write_box_scene(path: Path, size: int, boxes: list[tuple[int, int, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (size, size), (32, 32, 40))
    draw = ImageDraw.Draw(img)
    for x0, y0, x1, y1 in boxes:
        draw.rectangle([x0, y0, x1, y1], fill=(230, 210, 60), outline=(255, 255, 255))
    img.save(path)


def _make_dataset(
    tmp_path: Path, size: int
) -> tuple[list[ImageRecord], _BoxTargets, PreprocessingConfig]:
    prep = PreprocessingConfig(width=size, height=size)
    records: list[ImageRecord] = []
    boxes_map: dict[int, list[TargetBox]] = {}
    for idx in range(2):
        img_path = tmp_path / f"img_{idx}.png"
        x0, y0, x1, y1 = 40 + idx * 10, 40, 120 + idx * 10, 120
        box_xyxy: Box = (float(x0), float(y0), float(x1), float(y1))
        _write_box_scene(img_path, size, [(x0, y0, x1, y1)])
        records.append(ImageRecord(image_id=idx + 1, sample_id=idx + 1, path=img_path))
        boxes_map[idx + 1] = [TargetBox(label_key="part", box=box_xyxy)]
    return records, _BoxTargets(("part", "defect"), boxes_map), prep


def _ctx_train(tmp_path: Path, prep: PreprocessingConfig, targets: _BoxTargets) -> TrainContext:
    return TrainContext(
        artifact_dir=tmp_path / "art",
        cache_dir=tmp_path / "cache",
        preprocessing=prep,
        device=Device.CPU,
        reporter=NullReporter(),
        diagnostics=DiagnosticWriter(tmp_path / "art", enabled=False),
        box_targets=targets,
    )


def _ctx_infer(tmp_path: Path, prep: PreprocessingConfig, classes: tuple[str, ...]) -> InferContext:
    return InferContext(
        artifact_dir=tmp_path / "art",
        cache_dir=tmp_path / "cache",
        preprocessing=prep,
        device=Device.CPU,
        reporter=NullReporter(),
        diagnostics=DiagnosticWriter(tmp_path / "art", enabled=False),
        classes=classes,
    )


def test_rtdetr_v2_fit_save_load_resume_and_onnx_parity(tmp_path: Path) -> None:
    records, targets, prep = _make_dataset(tmp_path / "data", 320)
    cfg = RtDetrV2PluginConfig(
        variant="tiny_synthetic",
        max_epochs=1,
        batch_size=2,
        confidence_threshold=0.0,
        pretrained=False,
        allow_downloads=False,
        seed=11,
    )
    model = RtDetrV2Model(cfg)
    assert isinstance(model, SupportsResume)
    model.fit(records, _ctx_train(tmp_path / "run1", prep, targets))
    assert model.completed_steps() == 1

    model_dir = tmp_path / "saved"
    model.save(model_dir)

    reloaded = RtDetrV2Model(cfg)
    reloaded.load(model_dir)
    assert reloaded.completed_steps() == 1
    preds = reloaded.predict(records, _ctx_infer(tmp_path / "run1", prep, targets.classes))
    assert len(preds) == 2
    assert preds[0].instances is not None and preds[0].instances.is_file()

    # Resume adds steps cleanly.
    reloaded.fit_more(records, _ctx_train(tmp_path / "run1", prep, targets), additional_steps=1)
    assert reloaded.completed_steps() == 2

    # Seed reproducibility: same seed identical, different seed different.
    m_same = RtDetrV2Model(cfg)
    m_same.fit(records, _ctx_train(tmp_path / "run_same", prep, targets))
    m_diff = RtDetrV2Model(cfg.model_copy(update={"seed": 99}))
    m_diff.fit(records, _ctx_train(tmp_path / "run_diff", prep, targets))

    yy, xx = np.meshgrid(
        np.linspace(0, 1, 320, dtype=np.float32),
        np.linspace(0, 1, 320, dtype=np.float32),
        indexing="ij",
    )
    fixture = np.ascontiguousarray(np.stack([xx, yy, 0.5 * (xx + yy)], axis=0)[None])
    # Force deterministic non-zero encoder weights for synthetic tiny ONNX verification.
    torch.manual_seed(123)
    with torch.no_grad():
        for param in reloaded._model.parameters():
            if param.ndim >= 2:
                torch.nn.init.normal_(param, std=0.1)

    onnx_path = tmp_path / "rtdetr.onnx"
    contract = reloaded.export_detection_onnx(onnx_path, prep)
    all_expected = reloaded.portable_detect_reference(fixture, confidence_threshold=0.0)
    assert len(all_expected) >= 2
    # Select a confidence cut at the largest score gap among top queries so fp32 noise does
    # not flip queries right at the encoder's top-k tie boundary.
    top_n = min(10, len(all_expected) - 1)
    best_gap = -1.0
    parity_cut = 0.0
    for idx in range(top_n):
        gap = float(all_expected[idx].confidence - all_expected[idx + 1].confidence)
        if gap > best_gap:
            best_gap = gap
            parity_cut = float(
                0.5 * (all_expected[idx].confidence + all_expected[idx + 1].confidence)
            )
    if best_gap <= 2.0 * contract.score_atol:
        parity_cut = 0.0
    expected = reloaded.portable_detect_reference(fixture, confidence_threshold=parity_cut)
    assert len(expected) >= 1

    ort_any: Any = ort
    sess = ort_any.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    raw_outs = sess.run(None, {contract.input_name: fixture})
    outputs = {o.name: np.asarray(v) for o, v in zip(sess.get_outputs(), raw_outs, strict=True)}
    actual = decode_detection_outputs(
        outputs,
        contract.detection,
        contract.classes,
        width=320,
        height=320,
        confidence_threshold=parity_cut,
    )
    reading = compare_detections(
        expected,
        actual,
        box_atol=contract.box_atol,
        score_atol=contract.score_atol,
        min_iou=contract.min_iou,
    )
    assert reading.passed, reading

    # Verify seed control against freshly fitted copies.
    ref_a = model.portable_detect_reference(fixture, confidence_threshold=0.0)
    ref_b = m_same.portable_detect_reference(fixture, confidence_threshold=0.0)
    ref_c = m_diff.portable_detect_reference(fixture, confidence_threshold=0.0)
    assert [(i.label_key, round(i.confidence, 5)) for i in ref_a[:3]] == [
        (i.label_key, round(i.confidence, 5)) for i in ref_b[:3]
    ]
    assert [(i.label_key, round(i.confidence, 5)) for i in ref_a[:3]] != [
        (i.label_key, round(i.confidence, 5)) for i in ref_c[:3]
    ]


def test_torchvision_det_fit_save_load_and_predict(tmp_path: Path) -> None:
    records, targets, prep = _make_dataset(tmp_path / "tv", 320)
    cfg = TorchVisionDetConfig(
        architecture="ssdlite320_mobilenet_v3_large",
        max_epochs=1,
        batch_size=2,
        confidence_threshold=0.05,
        pretrained=False,
        allow_downloads=False,
        seed=7,
    )
    model = TorchVisionDetModel(cfg)
    model.fit(records, _ctx_train(tmp_path / "tv_run", prep, targets))
    assert model.completed_steps() == 1

    save_dir = tmp_path / "tv_saved"
    model.save(save_dir)
    loaded = TorchVisionDetModel(cfg)
    loaded.load(save_dir)
    preds = loaded.predict(records, _ctx_infer(tmp_path / "tv_run", prep, targets.classes))
    assert len(preds) == 2
    assert preds[0].instances is not None and preds[0].instances.is_file()


def test_dino_memory_per_image_exports_onnx_and_refuses_feature_concat(tmp_path: Path) -> None:
    from anomaly_lab.deployment.parity import compare_outputs, portable_score
    from anomaly_lab.deployment.protocol import SupportsOnnxExport
    from anomaly_lab.models.dino_backbone import DinoBackbone

    prep = PreprocessingConfig(width=224, height=224)
    train_imgs: list[ImageRecord] = []
    for idx in range(2):
        p = tmp_path / f"n_{idx}.png"
        _write_box_scene(p, 224, [(60 + idx * 10, 60, 100 + idx * 10, 100)])
        train_imgs.append(ImageRecord(image_id=idx + 1, sample_id=idx + 1, path=p))

    cfg = DinoMemoryConfig(
        backbone=DinoBackbone.DINOV2_VIT_S14_REG4,
        pretrained_backbone=False,
        allow_downloads=False,
        seed=12,
    )
    model = DinoMemoryModel(cfg)
    assert isinstance(model, SupportsOnnxExport)
    model.fit(
        train_imgs,
        TrainContext(
            artifact_dir=tmp_path / "dm",
            cache_dir=tmp_path / "cache",
            preprocessing=prep,
            device=Device.CPU,
            reporter=NullReporter(),
            diagnostics=DiagnosticWriter(tmp_path / "dm", enabled=False),
        ),
    )

    onnx_path = tmp_path / "dino_memory.onnx"
    contract = model.export_onnx(onnx_path, prep)
    fixture = np.linspace(0.0, 1.0, 3 * 224 * 224, dtype=np.float32).reshape(1, 3, 224, 224)
    exp_map, exp_score = model.portable_reference(fixture)
    ort_any: Any = ort
    sess = ort_any.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outs = {
        o.name: np.asarray(v)
        for o, v in zip(
            sess.get_outputs(), sess.run(None, {contract.input_name: fixture}), strict=True
        )
    }
    act_map = np.asarray(outs[contract.output_name], dtype=np.float32).squeeze()
    act_score = portable_score(outs, act_map, contract.score)
    reading = compare_outputs(
        exp_map,
        exp_score,
        act_map,
        act_score,
        absolute_tolerance=contract.absolute_tolerance,
        relative_tolerance=contract.relative_tolerance,
    )
    assert reading.passed, reading

    # feature_concat must refuse cleanly.
    concat_model = DinoMemoryModel(
        cfg.model_copy(update={"channel_fusion": ChannelFusion.FEATURE_CONCAT})
    )
    concat_model._encoder = model._encoder
    concat_model._bank = model._bank
    concat_model._grid = model._grid
    with pytest.raises(ValueError, match="feature_concat"):
        concat_model.export_onnx(tmp_path / "nope.onnx", prep)
