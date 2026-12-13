"""Live inference Sandbox route supporting single-model & 2-stage Detector->Anomaly pipelines."""

from __future__ import annotations

import base64
import binascii
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from PIL import Image as PILImage
from pydantic import BaseModel, Field

from anomaly_lab.config import Settings
from anomaly_lab.db.connection import connection
from anomaly_lab.db.repositories import experiments as experiments_repo
from anomaly_lab.db.repositories import images as images_repo
from anomaly_lab.jobs.resident import ResidentError, ResidentWorker
from anomaly_lab.schemas import API_MODEL_CONFIG

router = APIRouter(prefix="/api/sandbox", tags=["sandbox"])


class SandboxInferRequest(BaseModel):
    model_config = API_MODEL_CONFIG

    experiment_id: int
    stage2_experiment_id: int | None = None
    image_id: int | None = None
    image_base64: str | None = Field(
        default=None,
        description="Base64-encoded PNG/JPEG/BMP bytes (`data:...;base64,` prefix stripped).",
    )
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    anomaly_threshold: float | None = None
    crop_padding: float = Field(default=0.05, ge=0.0, le=0.5)
    max_stage2_crops: int = Field(default=16, ge=1, le=64)


class SandboxInstance(BaseModel):
    model_config = API_MODEL_CONFIG

    label_key: str
    box: list[float]
    confidence: float


class SandboxStage1Result(BaseModel):
    model_config = API_MODEL_CONFIG

    experiment_id: int
    task: str
    model_type: str
    license: str
    license_tier: str
    score: float
    inference_ms: float
    instances: list[SandboxInstance] = Field(default_factory=list)
    heatmap_png_b64: str | None = None
    map_min: float | None = None
    map_max: float | None = None
    warm: bool = False


class SandboxStage2CropResult(BaseModel):
    model_config = API_MODEL_CONFIG

    index: int
    label_key: str
    detector_confidence: float
    box: list[float]
    crop_box: list[int]
    anomaly_score: float
    verdict: str | None = None
    heatmap_png_b64: str | None = None
    map_min: float | None = None
    map_max: float | None = None
    inference_ms: float


class SandboxInferResponse(BaseModel):
    model_config = API_MODEL_CONFIG

    width: int
    height: int
    wall_ms: float
    stage1: SandboxStage1Result
    stage2: list[SandboxStage2CropResult] = Field(default_factory=list)


def _decode_image_payload(raw_b64: str) -> bytes:
    cleaned = raw_b64.strip()
    if "," in cleaned and cleaned.lower().startswith("data:"):
        cleaned = cleaned.split(",", 1)[1]
    try:
        decoded = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"invalid image_base64: {exc}") from exc
    if not decoded:
        raise HTTPException(status_code=422, detail="decoded image payload is empty")
    return decoded


@router.post(
    "/infer",
    summary="Run live inference on a base64 or catalog image (1-stage or Detector->Anomaly)",
)
async def sandbox_infer(request: Request, body: SandboxInferRequest) -> SandboxInferResponse:
    if body.image_base64 is None and body.image_id is None:
        raise HTTPException(
            status_code=422,
            detail="provide either `image_base64` or an existing `image_id`",
        )

    settings: Settings = request.app.state.settings
    resident: ResidentWorker = request.app.state.resident
    started = time.perf_counter()

    with connection(settings.db_path) as conn:
        exp1 = experiments_repo.get_experiment(conn, body.experiment_id)
        if exp1 is None:
            raise HTTPException(status_code=404, detail=f"no experiment {body.experiment_id}")
        if body.stage2_experiment_id is not None:
            exp2 = experiments_repo.get_experiment(conn, body.stage2_experiment_id)
            if exp2 is None:
                raise HTTPException(
                    status_code=404, detail=f"no experiment {body.stage2_experiment_id}"
                )
        cat_image = (
            images_repo.get_image(conn, body.image_id) if body.image_id is not None else None
        )
        if body.image_id is not None and cat_image is None:
            raise HTTPException(status_code=404, detail=f"no image {body.image_id}")

    with tempfile.TemporaryDirectory(prefix="alab_api_sbx_") as tmp:
        tmp_dir = Path(tmp)
        if body.image_base64 is not None:
            input_path = tmp_dir / "input.img"
            input_path.write_bytes(_decode_image_payload(body.image_base64))
        else:
            assert cat_image is not None
            src = Path(cat_image.path)
            if not src.is_file():
                raise HTTPException(status_code=409, detail=f"image file missing: {src}")
            input_path = tmp_dir / f"input{src.suffix or '.png'}"
            shutil.copy2(src, input_path)

        try:
            s1_raw, warm1 = await resident.predict_file(
                body.experiment_id, input_path, include_heatmap=True
            )
        except ResidentError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        raw_instances = s1_raw.get("instances")
        inst_list: list[SandboxInstance] = []
        if isinstance(raw_instances, list):
            for item in raw_instances:
                if not isinstance(item, dict):
                    continue
                conf = float(item.get("confidence", 0.0))
                if body.confidence_threshold is not None and conf < body.confidence_threshold:
                    continue
                box = item.get("box", [])
                if not isinstance(box, list) or len(box) != 4:
                    continue
                inst_list.append(
                    SandboxInstance(
                        label_key=str(item.get("label_key", "object")),
                        box=[float(v) for v in box],
                        confidence=conf,
                    )
                )

        orig_w = int(s1_raw.get("width", 1))
        orig_h = int(s1_raw.get("height", 1))
        stage1 = SandboxStage1Result(
            experiment_id=int(s1_raw.get("experiment_id", body.experiment_id)),
            task=str(s1_raw.get("task", "")),
            model_type=str(s1_raw.get("model_type", "")),
            license=str(s1_raw.get("license", "")),
            license_tier=str(s1_raw.get("license_tier", "")),
            score=float(s1_raw.get("score", 0.0)),
            inference_ms=float(s1_raw.get("inference_ms", 0.0)),
            instances=inst_list,
            heatmap_png_b64=(
                str(s1_raw["heatmap_png_b64"]) if s1_raw.get("heatmap_png_b64") else None
            ),
            map_min=float(s1_raw["map_min"]) if s1_raw.get("map_min") is not None else None,
            map_max=float(s1_raw["map_max"]) if s1_raw.get("map_max") is not None else None,
            warm=warm1,
        )

        stage2_results: list[SandboxStage2CropResult] = []
        if body.stage2_experiment_id is not None and inst_list:
            with PILImage.open(input_path) as opened:
                rgb_src = opened.convert("RGB")
                top_boxes = sorted(inst_list, key=lambda b: b.confidence, reverse=True)[
                    : max(1, body.max_stage2_crops)
                ]
                for idx, inst in enumerate(top_boxes):
                    x0, y0, x1, y1 = inst.box
                    pad_x = max(0.0, body.crop_padding) * (x1 - x0)
                    pad_y = max(0.0, body.crop_padding) * (y1 - y0)
                    cx0 = max(0, int(x0 - pad_x))
                    cy0 = max(0, int(y0 - pad_y))
                    cx1 = min(orig_w, max(cx0 + 1, round(x1 + pad_x)))
                    cy1 = min(orig_h, max(cy0 + 1, round(y1 + pad_y)))
                    crop_path = tmp_dir / f"crop_{idx}.png"
                    rgb_src.crop((cx0, cy0, cx1, cy1)).save(crop_path)
                    try:
                        s2_raw: dict[str, Any]
                        s2_raw, _ = await resident.predict_file(
                            body.stage2_experiment_id, crop_path, include_heatmap=True
                        )
                    except ResidentError as exc:
                        raise HTTPException(status_code=422, detail=str(exc)) from exc
                    a_score = float(s2_raw.get("score", 0.0))
                    verdict: str | None = None
                    if body.anomaly_threshold is not None:
                        verdict = "defect" if a_score >= body.anomaly_threshold else "normal"
                    stage2_results.append(
                        SandboxStage2CropResult(
                            index=idx,
                            label_key=inst.label_key,
                            detector_confidence=inst.confidence,
                            box=list(inst.box),
                            crop_box=[cx0, cy0, cx1, cy1],
                            anomaly_score=a_score,
                            verdict=verdict,
                            heatmap_png_b64=(
                                str(s2_raw["heatmap_png_b64"])
                                if s2_raw.get("heatmap_png_b64")
                                else None
                            ),
                            map_min=(
                                float(s2_raw["map_min"])
                                if s2_raw.get("map_min") is not None
                                else None
                            ),
                            map_max=(
                                float(s2_raw["map_max"])
                                if s2_raw.get("map_max") is not None
                                else None
                            ),
                            inference_ms=float(s2_raw.get("inference_ms", 0.0)),
                        )
                    )

    wall_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return SandboxInferResponse(
        width=orig_w,
        height=orig_h,
        wall_ms=wall_ms,
        stage1=stage1,
        stage2=stage2_results,
    )
