"""Cross-language proof that Python exports (Anomaly + Detection) work in the Rust consumer."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from anomaly_lab.config import Settings
from anomaly_lab.deployment.export import run_export_job
from anomaly_lab.deployment.schema import (
    BUNDLE_FORMAT_VERSION,
    DeploymentManifest,
    DetectionOutputContract,
    DetectionParityFixture,
    FileDigest,
    PixelInputContract,
    ProvenanceContract,
    RegionContract,
    SourceExperiment,
    TensorDtype,
    TensorLayout,
    TensorSpec,
)
from anomaly_lab.domain.entities import JobKind
from anomaly_lab.jobs.context import JobContext
from anomaly_lab.models.preprocessing import ColorMode


def _rust_runner() -> Path:
    runner_value = os.environ.get("ANOMALY_LAB_RUST_RUNNER")
    if not runner_value:
        pytest.skip("ANOMALY_LAB_RUST_RUNNER is not set")
    runner = Path(runner_value)
    if not runner.is_file():
        pytest.fail(f"Rust deployment runner does not exist: {runner}")
    return runner


def test_python_bundle_passes_rust_runtime_parity(
    settings: Settings,
    scored: dict[str, Any],
) -> None:
    runner = _rust_runner()
    exported = run_export_job(
        JobContext(
            job_id=81,
            kind=JobKind.EXPORT,
            params={"experiment_id": scored["id"], "format": "onnx"},
            settings=settings,
        )
    )
    completed = subprocess.run(
        [str(runner), "verify", exported["bundle_path"]],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["status"] == "ok"
    assert report["format_version"] == BUNDLE_FORMAT_VERSION
    assert report["checked_files"] == 3
    assert report["map_max_absolute_error"] <= 2e-5
    assert report["score_absolute_error"] <= 2e-5


def test_python_detection_bundle_passes_rust_runtime_parity(tmp_path: Path) -> None:
    """Verify a v3 object_detection ONNX bundle through the Rust runner (torch-free)."""
    runner = _rust_runner()
    bundle = tmp_path / "det-bundle"
    (bundle / "fixture").mkdir(parents=True)

    # Constant-output ONNX detection graph: [1, 3, 32, 32] -> pred_boxes [1, 2, 4], logits [1, 2, 2]
    x_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 32, 32])
    boxes_info = helper.make_tensor_value_info("pred_boxes", TensorProto.FLOAT, [1, 2, 4])
    logits_info = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2, 2])
    boxes_const = helper.make_tensor(
        "boxes_val",
        TensorProto.FLOAT,
        [1, 2, 4],
        [0.5, 0.5, 0.25, 0.25, 0.2, 0.2, 0.1, 0.1],
    )
    logits_const = helper.make_tensor(
        "logits_val",
        TensorProto.FLOAT,
        [1, 2, 2],
        [3.0, -3.0, -4.0, -4.0],
    )
    # Consume input via 0 * ReduceMean(input) so ORT keeps the input tensor wired.
    zero_mul = helper.make_node("Mul", ["input", "zero_scalar"], ["zeroed"])
    reduce_n = helper.make_node("ReduceMean", ["zeroed"], ["zero_mean"], keepdims=0)
    add_boxes = helper.make_node("Add", ["boxes_val", "zero_mean"], ["pred_boxes"])
    add_logits = helper.make_node("Add", ["logits_val", "zero_mean"], ["logits"])
    zero_scalar = helper.make_tensor("zero_scalar", TensorProto.FLOAT, [1], [0.0])

    graph = helper.make_graph(
        [zero_mul, reduce_n, add_boxes, add_logits],
        "det_const",
        [x_info],
        [boxes_info, logits_info],
        initializer=[zero_scalar, boxes_const, logits_const],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.save(model, str(bundle / "model.onnx"))

    fixture_in = np.zeros((1, 3, 32, 32), dtype=np.float32)
    (bundle / "fixture/input.f32").write_bytes(fixture_in.astype("<f4").tobytes())
    expected_conf = float(1.0 / (1.0 + np.exp(-3.0)))
    expected_dets = {
        "instances": [
            {
                "label_key": "defect_a",
                "box": [12.0, 12.0, 20.0, 20.0],
                "confidence": expected_conf,
            }
        ]
    }
    (bundle / "fixture/expected-detections.json").write_text(
        json.dumps(expected_dets, indent=2), encoding="utf-8"
    )

    files = []
    for rel in ("model.onnx", "fixture/input.f32", "fixture/expected-detections.json"):
        data = (bundle / rel).read_bytes()
        files.append(FileDigest(path=rel, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))

    manifest = DeploymentManifest(
        format_version=BUNDLE_FORMAT_VERSION,
        task="object_detection",
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        source=SourceExperiment(
            id=1,
            model_type="rtdetr_v2",
            method_config={},
            preprocessing={"width": 32, "height": 32, "color": "rgb"},
        ),
        graph_path="model.onnx",
        opset=18,
        input=PixelInputContract(
            color=ColorMode.RGB,
            width=32,
            height=32,
            tensor=TensorSpec(
                name="input",
                dtype=TensorDtype.FLOAT32,
                layout=TensorLayout.NCHW,
                shape=[1, 3, 32, 32],
            ),
        ),
        classes=["defect_a", "defect_b"],
        detection=DetectionOutputContract(
            format="rtdetr_logits_cxcywh",
            boxes_tensor=TensorSpec(
                name="pred_boxes",
                dtype=TensorDtype.FLOAT32,
                layout=TensorLayout.RAW,
                shape=[1, 2, 4],
            ),
            scores_tensor=TensorSpec(
                name="logits", dtype=TensorDtype.FLOAT32, layout=TensorLayout.RAW, shape=[1, 2, 2]
            ),
            box_format="cxcywh",
            box_coords="normalized",
            apply_sigmoid=True,
            default_confidence_threshold=0.5,
        ),
        region=RegionContract(profile_revision_id=1, manifest_sha256="0" * 64),
        provenance=ProvenanceContract(
            license="Apache-2.0",
            license_tier="permissive",
            onnx_bytes=(bundle / "model.onnx").stat().st_size,
        ),
        files=files,
        detection_parity=DetectionParityFixture(
            input_path="fixture/input.f32",
            expected_detections_path="fixture/expected-detections.json",
            confidence_threshold=0.5,
            box_atol=1e-3,
            score_atol=1e-4,
            min_iou=0.99,
            max_box_error=0.0,
            max_score_error=0.0,
        ),
    )
    (bundle / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    completed = subprocess.run(
        [str(runner), "verify", str(bundle)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["status"] == "ok"
    assert report["task"] == "object_detection"
    assert report["format_version"] == BUNDLE_FORMAT_VERSION
    assert report["detections_matched"] == 1
