"""Classical `vision-metrology` detector plugin tests (`vm_shape_matcher`, `vm_blob_detector`)."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

vm = pytest.importorskip("vision_metrology")

from anomaly_lab.models.base import (  # noqa: E402
    Box,
    Device,
    ImageRecord,
    InferContext,
    NullReporter,
    TargetBox,
    TrainContext,
)
from anomaly_lab.models.diagnostics import DiagnosticWriter  # noqa: E402
from anomaly_lab.models.preprocessing import PreprocessingConfig  # noqa: E402
from anomaly_lab.models.vm_blob_detector import (  # noqa: E402
    VmBlobDetectorConfig,
    VmBlobDetectorModel,
)
from anomaly_lab.models.vm_shape_matcher import (  # noqa: E402
    VmShapeMatcherConfig,
    VmShapeMatcherModel,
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


def _make_part_scene(path: Path, cx: int, cy: int, size: int = 192) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (size, size), (25, 25, 25))
    draw = ImageDraw.Draw(img)
    draw.rectangle([cx - 24, cy - 16, cx + 24, cy + 16], fill=(220, 220, 220))
    draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(35, 35, 35))
    img.save(path)


def test_vm_shape_matcher_and_blob_detector_fit_save_load_predict(tmp_path: Path) -> None:
    prep = PreprocessingConfig(width=192, height=192)
    train_path = tmp_path / "train.png"
    test_path = tmp_path / "test.png"
    _make_part_scene(train_path, 64, 64)
    _make_part_scene(test_path, 120, 110)

    train_rec = ImageRecord(image_id=1, sample_id=1, path=train_path)
    test_rec = ImageRecord(image_id=2, sample_id=2, path=test_path)
    box: Box = (36.0, 44.0, 92.0, 84.0)
    targets = _BoxTargets(("part",), {1: [TargetBox(label_key="part", box=box)]})

    train_ctx = TrainContext(
        artifact_dir=tmp_path / "art",
        cache_dir=tmp_path / "cache",
        preprocessing=prep,
        device=Device.CPU,
        reporter=NullReporter(),
        diagnostics=DiagnosticWriter(tmp_path / "art", enabled=False),
        box_targets=targets,
    )
    infer_ctx = InferContext(
        artifact_dir=tmp_path / "art",
        cache_dir=tmp_path / "cache",
        preprocessing=prep,
        device=Device.CPU,
        reporter=NullReporter(),
        diagnostics=DiagnosticWriter(tmp_path / "art", enabled=False),
        classes=("part",),
    )

    sm = VmShapeMatcherModel(
        VmShapeMatcherConfig(min_score=0.5, angle_start_deg=-15.0, angle_end_deg=15.0)
    )
    sm.fit([train_rec], train_ctx)
    sm.save(tmp_path / "sm_saved")
    sm_loaded = VmShapeMatcherModel(VmShapeMatcherConfig(min_score=0.5))
    sm_loaded.load(tmp_path / "sm_saved")
    sm_preds = sm_loaded.predict([test_rec], infer_ctx)
    assert len(sm_preds) == 1
    assert sm_preds[0].score >= 0.5

    bd = VmBlobDetectorModel(VmBlobDetectorConfig(min_area=20, min_confidence=0.1))
    bd.fit([train_rec], train_ctx)
    bd.save(tmp_path / "bd_saved")
    bd_loaded = VmBlobDetectorModel(VmBlobDetectorConfig(min_area=20, min_confidence=0.1))
    bd_loaded.load(tmp_path / "bd_saved")
    bd_preds = bd_loaded.predict([test_rec], infer_ctx)
    assert len(bd_preds) == 1
    assert bd_preds[0].score > 0.1
