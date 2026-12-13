"""Ecosystem API routes for `vision-guidance` frozen proposals & live prior bridge."""

from __future__ import annotations

import asyncio
import base64
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from PIL import Image as PILImage
from pydantic import BaseModel, Field

from anomaly_lab.config import Settings
from anomaly_lab.db.connection import connection
from anomaly_lab.db.repositories import experiments as experiments_repo
from anomaly_lab.domain.entities import ExperimentStatus, Task
from anomaly_lab.ecosystem.vision_guidance import (
    VG_PROPOSALS_SCHEMA,
    build_vg_scene_proposals,
    write_vg_proposals_file,
)
from anomaly_lab.jobs.resident import ResidentError, ResidentWorker
from anomaly_lab.models.registry import UnknownModelError, get_model_class
from anomaly_lab.schemas import API_MODEL_CONFIG

router = APIRouter(tags=["ecosystem"])


@dataclass
class VgBridgeState:
    mode: Literal["experiment", "owlv2"] = "experiment"
    experiment_id: int | None = None
    confidence_threshold: float = 0.25


def _vg_state(request: Request) -> VgBridgeState:
    state = getattr(request.app.state, "vg_bridge", None)
    if not isinstance(state, VgBridgeState):
        state = VgBridgeState()
        request.app.state.vg_bridge = state
    return state


class VgExportRequest(BaseModel):
    model_config = API_MODEL_CONFIG

    output_path: str | None = Field(
        default=None,
        description="Optional destination path; omit to write inside app-owned exports.",
    )
    confidence_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum confidence cutoff applied to exported boxes.",
    )
    fidelity: str = Field(
        default="synthetic_image",
        description="Fidelity tag written into `vg-scene-proposals/1` metadata.",
    )


class VgExportResponse(BaseModel):
    model_config = API_MODEL_CONFIG

    format_schema: str
    path: str
    scene_count: int
    proposal_count: int
    payload: dict[str, Any]


class VgConfigRequest(BaseModel):
    model_config = API_MODEL_CONFIG

    mode: Literal["experiment", "owlv2"] = "experiment"
    experiment_id: int | None = None
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)


class VgHealthResponse(BaseModel):
    model_config = API_MODEL_CONFIG

    ok: bool
    provider: str
    mode: Literal["experiment", "owlv2"]
    active_experiment_id: int | None
    model_type: str | None
    license: str | None


class VgTaskPrompt(BaseModel):
    label: str = "primary_workpiece"
    reference_hint_px: list[float] | None = None
    target_closed: bool = True


class VgProposeRequest(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    image_u8_b64: str
    prompt: VgTaskPrompt = Field(default_factory=VgTaskPrompt)
    backend: str | None = None
    device: str | None = None


class VgPriorProposal(BaseModel):
    provider: str
    model_version: str
    license: str
    wall_ms: float
    confidence: float
    boundary_px: list[list[float]]
    closed: bool = True


@router.post(
    "/api/experiments/{experiment_id}/export-vg-proposals",
    summary="Export scored detections as a frozen `vg-scene-proposals/1` JSON file",
)
def export_vg_proposals(
    request: Request,
    experiment_id: int,
    body: VgExportRequest | None = None,
) -> VgExportResponse:
    settings: Settings = request.app.state.settings
    req = body or VgExportRequest()
    with connection(settings.db_path) as conn:
        payload = build_vg_scene_proposals(
            conn,
            settings,
            experiment_id,
            confidence_threshold=req.confidence_threshold,
            fidelity=req.fidelity,
        )

    default_out = settings.artifacts_dir / "exports" / f"vg-proposals-exp-{experiment_id}.json"
    target = Path(req.output_path).expanduser().resolve() if req.output_path else default_out
    written = write_vg_proposals_file(target, payload)
    proposal_count = sum(len(s["proposals"]) for s in payload["scenes"])
    return VgExportResponse(
        format_schema=VG_PROPOSALS_SCHEMA,
        path=str(written),
        scene_count=len(payload["scenes"]),
        proposal_count=proposal_count,
        payload=payload,
    )


def _resolve_active_experiment(
    settings: Settings, state: VgBridgeState
) -> tuple[int | None, str | None, str | None]:
    with connection(settings.db_path) as conn:
        if state.experiment_id is not None:
            exp = experiments_repo.get_experiment(conn, state.experiment_id)
        else:
            candidates = [
                e
                for e in experiments_repo.list_experiments(conn).items
                if e.task is Task.OBJECT_DETECTION and e.status is ExperimentStatus.TRAINED
            ]
            exp = candidates[-1] if candidates else None
    if exp is None:
        return None, None, None
    try:
        cls = get_model_class(exp.model_type)
        lic = cls.license
    except UnknownModelError:
        lic = None
    return exp.id, exp.model_type, lic


@router.get(
    "/api/ecosystem/vg/health",
    summary="Inspect live `vision-guidance` bridge readiness",
)
def vg_health(request: Request) -> VgHealthResponse:
    settings: Settings = request.app.state.settings
    state = _vg_state(request)
    if state.mode == "owlv2":
        cls = get_model_class("owlv2_zeroshot")
        return VgHealthResponse(
            ok=cls.availability().available,
            provider="visual-anomaly-lab",
            mode="owlv2",
            active_experiment_id=None,
            model_type="owlv2_zeroshot",
            license=cls.license,
        )
    exp_id, model_type, lic = _resolve_active_experiment(settings, state)
    return VgHealthResponse(
        ok=exp_id is not None,
        provider="visual-anomaly-lab",
        mode="experiment",
        active_experiment_id=exp_id,
        model_type=model_type,
        license=lic,
    )


@router.post(
    "/api/ecosystem/vg/config",
    summary="Bind which experiment (or zero-shot OWLv2) serves live `vision-guidance` calls",
)
def vg_configure(request: Request, body: VgConfigRequest) -> VgHealthResponse:
    settings: Settings = request.app.state.settings
    if body.mode == "experiment" and body.experiment_id is not None:
        with connection(settings.db_path) as conn:
            exp = experiments_repo.get_experiment(conn, body.experiment_id)
        if exp is None:
            raise HTTPException(status_code=404, detail=f"no experiment {body.experiment_id}")
        if exp.task is not Task.OBJECT_DETECTION:
            raise HTTPException(
                status_code=422,
                detail=f"experiment {exp.id} is {exp.task.value}, expected object_detection",
            )
    request.app.state.vg_bridge = VgBridgeState(
        mode=body.mode,
        experiment_id=body.experiment_id,
        confidence_threshold=body.confidence_threshold,
    )
    return vg_health(request)


@router.post(
    "/api/ecosystem/vg/propose",
    summary="Live `vision-guidance` PriorProposal endpoint backed by Lab models",
)
async def vg_propose(request: Request, body: VgProposeRequest) -> VgPriorProposal:
    settings: Settings = request.app.state.settings
    state = _vg_state(request)
    started = time.perf_counter()

    try:
        raw = base64.b64decode(body.image_u8_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"invalid image_u8_b64: {exc}") from exc
    expected_len = body.width * body.height
    if len(raw) != expected_len:
        raise HTTPException(
            status_code=422,
            detail=(
                f"expected {expected_len} uint8 pixels ({body.width}x{body.height}), got {len(raw)}"
            ),
        )
    gray = np.frombuffer(raw, dtype=np.uint8).reshape((body.height, body.width))
    instances: list[dict[str, Any]] = []

    if state.mode == "owlv2":
        rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32) / 255.0
        from anomaly_lab.models.owlv2_zeroshot import detect_owlv2_on_rgb

        label = body.prompt.label or "workpiece"
        instances_obj, _ = await asyncio.to_thread(
            detect_owlv2_on_rgb,
            rgb,
            [label],
            score_threshold=state.confidence_threshold,
            nms_iou_threshold=0.5,
            max_detections=20,
            prompt_overrides=None,
            cache_dir=settings.model_cache_dir,
            allow_downloads=True,
        )
        instances = [
            {"label_key": inst.label_key, "box": list(inst.box), "confidence": inst.confidence}
            for inst in instances_obj
        ]
        model_version = "owlv2_zeroshot"
        lic = "Apache-2.0"
    else:
        exp_id, model_type, lic_val = _resolve_active_experiment(settings, state)
        if exp_id is None or model_type is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "no trained object_detection experiment configured"
                    " for live vision-guidance bridge"
                ),
            )
        resident: ResidentWorker = request.app.state.resident
        with tempfile.TemporaryDirectory(prefix="alab_vg_") as tmp:
            png_path = Path(tmp) / "frame.png"
            PILImage.fromarray(gray, mode="L").save(png_path)
            try:
                res, _ = await resident.predict_file(exp_id, png_path, include_heatmap=False)
            except ResidentError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        raw_insts = res.get("instances")
        instances = [dict(i) for i in raw_insts] if isinstance(raw_insts, list) else []
        model_version = f"{model_type}:exp-{exp_id}"
        lic = lic_val or "Apache-2.0"

    target_lower = body.prompt.label.strip().lower()
    matching = [
        i
        for i in instances
        if str(i.get("label_key", "")).lower() == target_lower
        and float(i.get("confidence", 0.0)) >= state.confidence_threshold
    ]
    pool = matching or [
        i for i in instances if float(i.get("confidence", 0.0)) >= state.confidence_threshold
    ]
    wall_ms = round((time.perf_counter() - started) * 1000.0, 2)
    if not pool:
        return VgPriorProposal(
            provider="visual-anomaly-lab",
            model_version=model_version,
            license=lic,
            wall_ms=wall_ms,
            confidence=0.0,
            boundary_px=[],
            closed=True,
        )

    best = max(pool, key=lambda i: float(i.get("confidence", 0.0)))
    x0, y0, x1, y1 = (float(v) for v in best["box"])
    return VgPriorProposal(
        provider="visual-anomaly-lab",
        model_version=model_version,
        license=lic,
        wall_ms=wall_ms,
        confidence=float(best["confidence"]),
        boundary_px=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        closed=True,
    )
