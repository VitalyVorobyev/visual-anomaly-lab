"""Generic, atomic, parity-checked portable export job (ADR-0034, Bundle v3)."""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import sqlite3
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from anomaly_lab.db.connection import connection
from anomaly_lab.db.repositories import results as results_repo
from anomaly_lab.db.repositories.results import ScoredSample
from anomaly_lab.deployment.parity import (
    compare_detections,
    compare_outputs,
    decode_detection_outputs,
    portable_score,
)
from anomaly_lab.deployment.protocol import SupportsDetectionOnnxExport, SupportsOnnxExport
from anomaly_lab.deployment.schema import (
    BUNDLE_FORMAT_VERSION,
    CoordinateFrame,
    DeploymentManifest,
    DetectionParityFixture,
    FileDigest,
    MapOutputContract,
    OperatingPointContract,
    ParityFixture,
    PixelInputContract,
    ProvenanceContract,
    RegionContract,
    SourceExperiment,
    TensorDtype,
    TensorLayout,
    TensorSpec,
)
from anomaly_lab.domain.entities import ExperimentStatus, Subset, Task
from anomaly_lab.eval.threshold import suggest_threshold
from anomaly_lab.experiments.context import ExperimentJobError, LoadedExperiment, load_experiment
from anomaly_lab.experiments.train import MODEL_SUBDIR
from anomaly_lab.jobs.context import JobContext
from anomaly_lab.models.base import PortableFormat
from anomaly_lab.schemas import API_MODEL_CONFIG

GRAPH_FILENAME = "model.onnx"
MANIFEST_FILENAME = "manifest.json"
EXPORTS_SUBDIR = "exports"
FIXTURE_INPUT = "fixture/input.f32"
FIXTURE_MAP = "fixture/expected-map.f32"
FIXTURE_DETECTIONS = "fixture/expected-detections.json"


class ExportParams(BaseModel):
    model_config = API_MODEL_CONFIG

    experiment_id: int
    format: PortableFormat = PortableFormat.ONNX


def run_export_job(ctx: JobContext) -> dict[str, Any]:
    """Export one fitted experiment, publishing nothing until parity succeeds."""
    params = ExportParams.model_validate(dict(ctx.params))
    with connection(ctx.settings.db_path) as conn:
        loaded = load_experiment(conn, ctx.settings, params.experiment_id)
        operating_subset, scored = _operating_point_samples(conn, params.experiment_id)

    capabilities = loaded.model_class.capabilities()
    if params.format not in capabilities.portable_formats:
        raise ExperimentJobError(
            f"method {loaded.experiment.model_type} does not support {params.format.value} export"
        )
    if loaded.experiment.status is not ExperimentStatus.TRAINED:
        raise ExperimentJobError(
            f"experiment {params.experiment_id} is {loaded.experiment.status.value}; train it first"
        )

    is_detection = loaded.experiment.task is Task.OBJECT_DETECTION
    if is_detection:
        if not isinstance(loaded.model, SupportsDetectionOnnxExport):
            raise ExperimentJobError(
                f"method {loaded.experiment.model_type} declares ONNX export for detection "
                "but does not implement SupportsDetectionOnnxExport"
            )
    elif not isinstance(loaded.model, SupportsOnnxExport):
        raise ExperimentJobError(
            f"method {loaded.experiment.model_type} declares ONNX export but does not implement it"
        )

    model_dir = loaded.artifact_dir / MODEL_SUBDIR
    if not model_dir.is_dir():
        raise ExperimentJobError("the experiment has no stored fitted model")
    loaded.model.load(model_dir)

    exports_dir = loaded.artifact_dir / EXPORTS_SUBDIR
    exports_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".export-", dir=exports_dir))
    published = exports_dir / (
        f"onnx-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-job-{ctx.job_id}"
    )

    try:
        fixture = _fixture(
            loaded.preprocessing.channels,
            loaded.preprocessing.height,
            loaded.preprocessing.width,
        )
        (staging / FIXTURE_INPUT).parent.mkdir(parents=True, exist_ok=True)
        (staging / FIXTURE_INPUT).write_bytes(np.asarray(fixture, dtype="<f4").tobytes(order="C"))

        if is_detection:
            assert isinstance(loaded.model, SupportsDetectionOnnxExport)
            manifest, summary_extra = _export_detection_bundle(
                ctx, loaded, loaded.model, staging, fixture
            )
        else:
            assert isinstance(loaded.model, SupportsOnnxExport)
            manifest, summary_extra = _export_anomaly_bundle(
                ctx, loaded, loaded.model, staging, fixture, operating_subset, scored
            )

        (staging / MANIFEST_FILENAME).write_text(
            manifest.model_dump_json(indent=2), encoding="utf-8"
        )
        ctx.raise_if_cancelled()
        staging.replace(published)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    ctx.progress(1.0, "portable bundle verified")
    files = manifest.files
    return {
        "experiment_id": loaded.experiment.id,
        "task": manifest.task,
        "format": params.format.value,
        "bundle_path": str(published),
        "manifest_path": str(published / MANIFEST_FILENAME),
        "files": len(files) + 1,
        "bytes": sum(item.bytes for item in files) + (published / MANIFEST_FILENAME).stat().st_size,
        **summary_extra,
    }


def _export_anomaly_bundle(
    ctx: JobContext,
    loaded: LoadedExperiment,
    model: SupportsOnnxExport,
    staging: Path,
    fixture: np.ndarray,
    operating_subset: Subset | None,
    scored: list[ScoredSample],
) -> tuple[DeploymentManifest, dict[str, Any]]:
    ctx.progress(0.1, "writing ONNX graph")
    graph = model.export_onnx(staging / GRAPH_FILENAME, loaded.preprocessing)
    ctx.raise_if_cancelled()

    expected_map, expected_score = model.portable_reference(fixture)
    (staging / FIXTURE_MAP).write_bytes(np.asarray(expected_map, dtype="<f4").tobytes(order="C"))

    ctx.progress(0.45, "checking portable-runtime parity")
    outputs, cpu_ms = _run_onnx(staging / GRAPH_FILENAME, graph.input_name, fixture)
    try:
        actual_map = np.asarray(outputs[graph.output_name], dtype=np.float32).squeeze()
    except KeyError as exc:
        raise ExperimentJobError(
            f"exported graph has no declared map output {graph.output_name!r}"
        ) from exc
    if actual_map.ndim != 2:
        raise ExperimentJobError(
            f"exported anomaly map has invalid shape {np.shape(outputs[graph.output_name])}"
        )
    try:
        actual_score = portable_score(outputs, actual_map, graph.score)
        reading = compare_outputs(
            expected_map,
            expected_score,
            actual_map,
            actual_score,
            absolute_tolerance=graph.absolute_tolerance,
            relative_tolerance=graph.relative_tolerance,
        )
    except ValueError as exc:
        raise ExperimentJobError(str(exc)) from exc
    if not reading.passed:
        raise ExperimentJobError(
            "ONNX parity failed: "
            f"map max abs error {reading.map_max_absolute_error:.8g}, "
            f"score abs error {reading.score_absolute_error:.8g}"
        )

    operating_point = None
    if scored:
        value, rationale = suggest_threshold(scored)
        operating_point = OperatingPointContract(
            rule=rationale,
            value=value,
            subset=operating_subset.value if operating_subset is not None else None,
        )

    files = [_digest(staging, path) for path in (GRAPH_FILENAME, FIXTURE_INPUT, FIXTURE_MAP)]
    onnx_bytes = (staging / GRAPH_FILENAME).stat().st_size
    manifest = DeploymentManifest(
        format_version=BUNDLE_FORMAT_VERSION,
        task="anomaly",
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        source=SourceExperiment(
            id=loaded.experiment.id,
            model_type=loaded.experiment.model_type,
            method_config=loaded.experiment.model_config_,
            preprocessing=loaded.experiment.preprocessing_config,
        ),
        graph_path=GRAPH_FILENAME,
        opset=graph.opset,
        input=PixelInputContract(
            color=loaded.preprocessing.color,
            width=loaded.preprocessing.width,
            height=loaded.preprocessing.height,
            tensor=TensorSpec(
                name=graph.input_name,
                dtype=TensorDtype.FLOAT32,
                layout=TensorLayout.NCHW,
                shape=list(fixture.shape),
            ),
        ),
        anomaly_map=MapOutputContract(
            coordinate_frame=CoordinateFrame.PREPARED,
            tensor=TensorSpec(
                name=graph.output_name,
                dtype=TensorDtype.FLOAT32,
                layout=TensorLayout.NCHW,
                shape=[1, 1, loaded.preprocessing.height, loaded.preprocessing.width],
            ),
        ),
        score=graph.score,
        operating_point=operating_point,
        region=RegionContract(
            profile_revision_id=loaded.experiment.region_profile_id,
            manifest_sha256=loaded.region_build.summary.manifest_sha256,
        ),
        provenance=ProvenanceContract(
            license=loaded.model_class.license,
            license_tier=loaded.model_class.license_tier.value,
            onnx_bytes=onnx_bytes,
            measured_cpu_ms=round(cpu_ms, 3),
        ),
        files=files,
        parity=ParityFixture(
            input_path=FIXTURE_INPUT,
            expected_map_path=FIXTURE_MAP,
            expected_score=expected_score,
            absolute_tolerance=graph.absolute_tolerance,
            relative_tolerance=graph.relative_tolerance,
            max_absolute_error=reading.map_max_absolute_error,
            score_absolute_error=reading.score_absolute_error,
        ),
    )
    return manifest, {
        "map_max_absolute_error": reading.map_max_absolute_error,
        "score_absolute_error": reading.score_absolute_error,
    }


def _export_detection_bundle(
    ctx: JobContext,
    loaded: LoadedExperiment,
    model: SupportsDetectionOnnxExport,
    staging: Path,
    fixture: np.ndarray,
) -> tuple[DeploymentManifest, dict[str, Any]]:
    ctx.progress(0.1, "writing detection ONNX graph")
    graph = model.export_detection_onnx(staging / GRAPH_FILENAME, loaded.preprocessing)
    ctx.raise_if_cancelled()

    # Catch detections on the synthetic fixture even when the default threshold yields none.
    parity_thresh = graph.detection.default_confidence_threshold
    expected = model.portable_detect_reference(fixture, confidence_threshold=parity_thresh)
    if not expected:
        parity_thresh = 0.0
        expected = model.portable_detect_reference(fixture, confidence_threshold=0.0)

    expected_payload = {
        "instances": [
            {
                "label_key": inst.label_key,
                "box": [float(v) for v in inst.box],
                "confidence": float(inst.confidence),
            }
            for inst in expected
        ]
    }
    (staging / FIXTURE_DETECTIONS).write_text(
        json.dumps(expected_payload, indent=2), encoding="utf-8"
    )

    ctx.progress(0.45, "checking portable detection parity")
    outputs, cpu_ms = _run_onnx(staging / GRAPH_FILENAME, graph.input_name, fixture)
    actual = decode_detection_outputs(
        outputs,
        graph.detection,
        graph.classes,
        width=loaded.preprocessing.width,
        height=loaded.preprocessing.height,
        confidence_threshold=parity_thresh,
    )
    reading = compare_detections(
        expected,
        actual,
        box_atol=graph.box_atol,
        score_atol=graph.score_atol,
        min_iou=graph.min_iou,
    )
    if not reading.passed:
        raise ExperimentJobError(
            "Detection ONNX parity failed: "
            f"expected {reading.expected_count}, actual {reading.actual_count}, "
            f"max box error {reading.max_box_error:.6g}, "
            f"max score error {reading.max_score_error:.6g}"
        )

    files = [_digest(staging, path) for path in (GRAPH_FILENAME, FIXTURE_INPUT, FIXTURE_DETECTIONS)]
    onnx_bytes = (staging / GRAPH_FILENAME).stat().st_size
    manifest = DeploymentManifest(
        format_version=BUNDLE_FORMAT_VERSION,
        task="object_detection",
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        source=SourceExperiment(
            id=loaded.experiment.id,
            model_type=loaded.experiment.model_type,
            method_config=loaded.experiment.model_config_,
            preprocessing=loaded.experiment.preprocessing_config,
        ),
        graph_path=GRAPH_FILENAME,
        opset=graph.opset,
        input=PixelInputContract(
            color=loaded.preprocessing.color,
            width=loaded.preprocessing.width,
            height=loaded.preprocessing.height,
            tensor=TensorSpec(
                name=graph.input_name,
                dtype=TensorDtype.FLOAT32,
                layout=TensorLayout.NCHW,
                shape=list(fixture.shape),
            ),
        ),
        classes=graph.classes,
        detection=graph.detection,
        region=RegionContract(
            profile_revision_id=loaded.experiment.region_profile_id,
            manifest_sha256=loaded.region_build.summary.manifest_sha256,
        ),
        provenance=ProvenanceContract(
            license=loaded.model_class.license,
            license_tier=loaded.model_class.license_tier.value,
            onnx_bytes=onnx_bytes,
            measured_cpu_ms=round(cpu_ms, 3),
        ),
        files=files,
        detection_parity=DetectionParityFixture(
            input_path=FIXTURE_INPUT,
            expected_detections_path=FIXTURE_DETECTIONS,
            confidence_threshold=parity_thresh,
            box_atol=graph.box_atol,
            score_atol=graph.score_atol,
            min_iou=graph.min_iou,
            max_box_error=reading.max_box_error,
            max_score_error=reading.max_score_error,
        ),
    )
    return manifest, {
        "detections_matched": reading.matched,
        "max_box_error": reading.max_box_error,
        "max_score_error": reading.max_score_error,
    }


def _operating_point_samples(
    conn: sqlite3.Connection,
    experiment_id: int,
) -> tuple[Subset | None, list[ScoredSample]]:
    """Choose one named evaluation subset; never calibrate on a silent mixture."""
    for subset in (Subset.TEST, Subset.VAL, Subset.TRAIN):
        scored = results_repo.list_scored_samples(conn, experiment_id, subset=subset)
        if scored:
            return subset, scored
    return None, results_repo.list_scored_samples(conn, experiment_id)


def _fixture(channels: int, height: int, width: int) -> np.ndarray:
    """Deterministic, non-dataset parity input spanning the legal pixel range."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    planes = [np.mod(x * (index + 1) + y * (index + 2), 1.0) for index in range(channels)]
    return np.ascontiguousarray(np.stack(planes, axis=0)[np.newaxis], dtype=np.float32)


def _run_onnx(
    graph: Path, input_name: str, fixture: np.ndarray
) -> tuple[dict[str, np.ndarray], float]:
    ort: Any = importlib.import_module("onnxruntime")

    session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    started = time.perf_counter()
    values: list[Any] = session.run(None, {input_name: fixture})
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    outputs = {
        output.name: np.asarray(value)
        for output, value in zip(session.get_outputs(), values, strict=True)
    }
    return outputs, elapsed_ms


def _digest(root: Path, relative: str) -> FileDigest:
    path = root / relative
    content = path.read_bytes()
    return FileDigest(
        path=relative,
        bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
    )
