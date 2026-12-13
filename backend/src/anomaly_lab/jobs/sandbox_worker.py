"""Resident arbitrary-image inference worker: `python -m anomaly_lab.jobs.sandbox_worker <exp_id>`.

Loads one trained (or zero-shot) experiment once and answers inference requests on
arbitrary image file paths via stdin/stdout JSON lines (ADR-0026). Used by the interactive
Sandbox, Auto-Label, and live `vision-guidance` bridge so every request goes through
the single resident accelerator lock.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import signal
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np
from PIL import Image

from anomaly_lab.config import Settings, get_settings
from anomaly_lab.db.connection import connection
from anomaly_lab.db.repositories import experiments as experiments_repo
from anomaly_lab.domain.entities import Experiment
from anomaly_lab.experiments.train import MODEL_SUBDIR
from anomaly_lab.jobs.protocol import REQUEST_ID, DoneEvent, ErrorEvent, LogEvent, emit
from anomaly_lab.map_files import read_map
from anomaly_lab.models.base import (
    AnomalyModel,
    ImageRecord,
    InferContext,
    NullReporter,
)
from anomaly_lab.models.device import resolve_device
from anomaly_lab.models.diagnostics import DiagnosticWriter
from anomaly_lab.models.preprocessing import PreprocessingConfig
from anomaly_lab.models.registry import UnknownModelError, get_model_class
from anomaly_lab.regions.transform import SpatialTransform

EXIT_OK = 0
EXIT_FAILED = 1
MAX_HEATMAP_SIDE = 256


class SandboxWorkerError(Exception):
    """Raised when an experiment cannot be prepared or asked to predict."""


@dataclass(frozen=True)
class LoadedSandboxModel:
    experiment: Experiment
    model: AnomalyModel
    model_class: type[AnomalyModel]
    preprocessing: PreprocessingConfig
    device_name: str
    cache_dir: Path


def _configure_logging() -> None:
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _install_stop_handler(flag: threading.Event) -> None:
    def _handle(_signum: int, _frame: FrameType | None) -> None:
        flag.set()

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)


def _parse_request(line: str) -> dict[str, Any] | None:
    stripped = line.strip()
    if not stripped:
        return None
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def prepare_sandbox_model(settings: Settings, experiment_id: int) -> LoadedSandboxModel:
    """Load an experiment's plugin and saved weights without needing a split build."""
    with connection(settings.db_path) as conn:
        experiment = experiments_repo.get_experiment(conn, experiment_id)
    if experiment is None:
        raise SandboxWorkerError(f"no experiment with id {experiment_id}")

    try:
        model_class = get_model_class(experiment.model_type)
    except UnknownModelError as exc:
        raise SandboxWorkerError(str(exc)) from exc

    availability = model_class.availability()
    if not availability.available:
        raise SandboxWorkerError(availability.reason or f"{experiment.model_type} is unavailable")

    artifact_dir = settings.experiment_dir(experiment.id)
    cache_dir = settings.model_cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    preprocessing = PreprocessingConfig.model_validate(experiment.preprocessing_config)
    resolved_device = resolve_device(model_class.capabilities().preferred_device)
    model = model_class.build(experiment.model_config_)

    model_dir = artifact_dir / MODEL_SUBDIR
    if model_dir.is_dir():
        model.load(model_dir)
    elif model_class.capabilities().requires_training:
        raise SandboxWorkerError(
            f"experiment {experiment_id} has no saved model; train it before running inference"
        )

    return LoadedSandboxModel(
        experiment=experiment,
        model=model,
        model_class=model_class,
        preprocessing=preprocessing,
        device_name=resolved_device.device.value,
        cache_dir=cache_dir,
    )


def _encode_heatmap_b64(map_path: Path) -> tuple[str | None, float | None, float | None]:
    try:
        arr = read_map(map_path)
    except (OSError, ValueError):
        return None, None, None
    finite = np.isfinite(arr)
    if not finite.any():
        return None, None, None
    low = float(arr[finite].min())
    high = float(arr[finite].max())
    span = max(high - low, 1e-8)
    norm = np.where(finite, (arr - low) / span, 0.0)
    u8 = np.clip(norm * 255.0, 0.0, 255.0).round().astype(np.uint8)
    img = Image.fromarray(u8, mode="L")
    w, h = img.size
    if max(w, h) > MAX_HEATMAP_SIDE:
        scale = MAX_HEATMAP_SIDE / float(max(w, h))
        img = img.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))),
            Image.Resampling.BILINEAR,
        )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii"), low, high


def run_sandbox_inference(
    loaded: LoadedSandboxModel,
    image_path: Path,
    *,
    include_heatmap: bool = True,
) -> dict[str, Any]:
    """Run one inference pass on `image_path`, returning source-frame boxes and optional heatmap."""
    if not image_path.is_file():
        raise SandboxWorkerError(f"image file not found: {image_path}")

    prep = loaded.preprocessing
    classes = tuple(loaded.experiment.classes or ())
    started = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="alab_sbx_") as tmp:
        scratch = Path(tmp)
        with Image.open(image_path) as opened:
            orig_w, orig_h = opened.size
            transform = SpatialTransform.resolve(
                source_size=(orig_w, orig_h),
                prepared_size=prep.size,
            )
            prepared_path = scratch / "prepared.png"
            transform.prepare_image(opened, resample=Image.Resampling.BILINEAR).save(prepared_path)

        diagnostics = DiagnosticWriter(scratch / "diagnostics", enabled=False)
        ctx = InferContext(
            artifact_dir=scratch,
            cache_dir=loaded.cache_dir,
            preprocessing=prep,
            device=resolve_device(loaded.model_class.capabilities().preferred_device).device,
            reporter=NullReporter(),
            diagnostics=diagnostics,
            map_transform=lambda _image_id: transform,
            box_projector=lambda _image_id, box: transform.project_box(box),
            classes=classes,
        )
        preds = loaded.model.predict(
            [ImageRecord(image_id=0, sample_id=0, path=prepared_path)], ctx
        )
        if not preds:
            raise SandboxWorkerError("model returned no predictions")
        pred = preds[0]

        instances: list[dict[str, Any]] = []
        if pred.instances is not None and pred.instances.is_file():
            raw = json.loads(pred.instances.read_text(encoding="utf-8"))
            for item in raw.get("instances", []):
                box = item.get("box", [])
                if len(box) != 4:
                    continue
                x0 = max(0.0, min(float(orig_w), float(box[0])))
                y0 = max(0.0, min(float(orig_h), float(box[1])))
                x1 = max(0.0, min(float(orig_w), float(box[2])))
                y1 = max(0.0, min(float(orig_h), float(box[3])))
                if x1 <= x0 or y1 <= y0:
                    continue
                instances.append(
                    {
                        "label_key": str(item.get("label_key", "object")),
                        "box": [x0, y0, x1, y1],
                        "confidence": float(item.get("confidence", 0.0)),
                    }
                )

        heatmap_b64: str | None = None
        map_min: float | None = None
        map_max: float | None = None
        if include_heatmap and pred.anomaly_map is not None and pred.anomaly_map.is_file():
            heatmap_b64, map_min, map_max = _encode_heatmap_b64(pred.anomaly_map)

    wall_ms = (time.perf_counter() - started) * 1000.0
    return {
        "experiment_id": loaded.experiment.id,
        "task": loaded.experiment.task.value,
        "model_type": loaded.experiment.model_type,
        "license": loaded.model_class.license,
        "license_tier": loaded.model_class.license_tier.value,
        "classes": list(classes),
        "width": orig_w,
        "height": orig_h,
        "score": float(pred.score),
        "inference_ms": float(pred.inference_ms) if pred.inference_ms is not None else wall_ms,
        "wall_ms": wall_ms,
        "instances": instances,
        "heatmap_png_b64": heatmap_b64,
        "map_min": map_min,
        "map_max": map_max,
    }


def serve(experiment_id: int, settings: Settings) -> int:
    stop = threading.Event()
    _install_stop_handler(stop)
    try:
        loaded = prepare_sandbox_model(settings, experiment_id)
    except Exception as exc:
        emit(
            ErrorEvent(
                error_type=type(exc).__name__,
                message=str(exc) or repr(exc),
                traceback=traceback.format_exc(),
            )
        )
        return EXIT_FAILED

    emit(
        LogEvent(
            message=f"sandbox resident ready: exp={experiment_id} ({loaded.experiment.model_type})"
        )
    )
    while not stop.is_set():
        line = sys.stdin.readline()
        if not line:
            break
        request = _parse_request(line)
        if request is not None:
            _answer(loaded, request)
    return EXIT_OK


def _answer(loaded: LoadedSandboxModel, request: dict[str, Any]) -> None:
    rid = request.get(REQUEST_ID)
    raw_path = request.get("image_path")
    if not isinstance(raw_path, str) or not raw_path:
        emit(ErrorEvent(error_type="ValueError", message=f"malformed request: {request!r}"))
        return
    include_heatmap = bool(request.get("include_heatmap", True))
    try:
        result = run_sandbox_inference(loaded, Path(raw_path), include_heatmap=include_heatmap)
    except SandboxWorkerError as exc:
        emit(ErrorEvent(error_type=type(exc).__name__, message=str(exc)))
        return
    except Exception as exc:
        emit(
            ErrorEvent(
                error_type=type(exc).__name__,
                message=str(exc) or repr(exc),
                traceback=traceback.format_exc(),
            )
        )
        return
    emit(DoneEvent(result={REQUEST_ID: rid, **result}))


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        sys.stderr.write("usage: python -m anomaly_lab.jobs.sandbox_worker <experiment_id>\n")
        return EXIT_FAILED
    try:
        experiment_id = int(args[0])
    except ValueError:
        sys.stderr.write(f"not an experiment id: {args[0]!r}\n")
        return EXIT_FAILED
    _configure_logging()
    return serve(experiment_id, get_settings())


if __name__ == "__main__":  # pragma: no cover - exercised as a subprocess
    raise SystemExit(main())
