"""Auto-label proposal endpoint for the Annotation Workspace (never mutates drafts directly)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from PIL import Image as PILImage
from pydantic import BaseModel, Field

from anomaly_lab.config import Settings
from anomaly_lab.db.connection import connection
from anomaly_lab.db.repositories import annotations as annotations_repo
from anomaly_lab.db.repositories import experiments as experiments_repo
from anomaly_lab.db.repositories import images as images_repo
from anomaly_lab.db.repositories import samples as samples_repo
from anomaly_lab.domain.entities import ExperimentStatus, Task
from anomaly_lab.jobs.resident import ResidentError, ResidentWorker
from anomaly_lab.schemas import API_MODEL_CONFIG

router = APIRouter(tags=["annotations"])


class AutoLabelRequest(BaseModel):
    model_config = API_MODEL_CONFIG

    mode: Literal["experiment", "owlv2"] = "experiment"
    experiment_id: int | None = Field(
        default=None,
        description="Trained detection experiment used when `mode == 'experiment'`.",
    )
    prompts: list[str] | None = Field(
        default=None,
        description="Optional class names or text prompts for zero-shot OWLv2.",
    )
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)


class AutoLabelProposal(BaseModel):
    model_config = API_MODEL_CONFIG

    label_key: str
    x: float
    y: float
    width: float
    height: float
    confidence: float


class AutoLabelResponse(BaseModel):
    model_config = API_MODEL_CONFIG

    image_id: int
    mode: Literal["experiment", "owlv2"]
    proposals: list[AutoLabelProposal]
    wall_ms: float


def _box_to_proposal(
    label_key: str,
    box: list[float] | tuple[float, float, float, float],
    confidence: float,
    img_w: int,
    img_h: int,
) -> AutoLabelProposal | None:
    x0 = max(0.0, min(float(img_w), float(box[0])))
    y0 = max(0.0, min(float(img_h), float(box[1])))
    x1 = max(0.0, min(float(img_w), float(box[2])))
    y1 = max(0.0, min(float(img_h), float(box[3])))
    bw = x1 - x0
    bh = y1 - y0
    if bw <= 0.5 or bh <= 0.5:
        return None
    return AutoLabelProposal(
        label_key=label_key,
        x=x0,
        y=y0,
        width=bw,
        height=bh,
        confidence=confidence,
    )


@router.post(
    "/api/images/{image_id}/auto-label",
    summary="Propose bounding boxes from a trained detector or OWLv2 without saving the draft",
)
async def auto_label_image(
    request: Request, image_id: int, body: AutoLabelRequest
) -> AutoLabelResponse:
    settings: Settings = request.app.state.settings
    started = time.perf_counter()

    with connection(settings.db_path) as conn:
        image = images_repo.get_image(conn, image_id)
        if image is None:
            raise HTTPException(status_code=404, detail=f"no image with id {image_id}")
        sample = samples_repo.get_sample(conn, image.sample_id)
        if sample is None:
            raise HTTPException(status_code=404, detail=f"no sample for image {image_id}")
        labels = annotations_repo.list_labels(conn, sample.dataset_id)
        taxonomy_keys = [lbl.key for lbl in labels]

        chosen_exp_id = body.experiment_id
        if body.mode == "experiment":
            if chosen_exp_id is not None:
                exp = experiments_repo.get_experiment(conn, chosen_exp_id)
                if exp is None:
                    raise HTTPException(
                        status_code=404, detail=f"no experiment with id {chosen_exp_id}"
                    )
                if exp.task is not Task.OBJECT_DETECTION:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            f"experiment {exp.id} is {exp.task.value}, expected object_detection"
                        ),
                    )
            else:
                exps = [
                    e
                    for e in experiments_repo.list_experiments(
                        conn, dataset_id=sample.dataset_id
                    ).items
                    if e.task is Task.OBJECT_DETECTION and e.status is ExperimentStatus.TRAINED
                ]
                if not exps:
                    raise HTTPException(
                        status_code=409,
                        detail="no trained object_detection experiment available for auto-label",
                    )
                chosen_exp_id = exps[-1].id

    image_path = Path(image.path)
    if not image_path.is_file():
        raise HTTPException(status_code=409, detail=f"image file missing: {image_path}")

    proposals: list[AutoLabelProposal] = []
    if body.mode == "experiment":
        assert chosen_exp_id is not None
        resident: ResidentWorker = request.app.state.resident
        try:
            res, _ = await resident.predict_file(chosen_exp_id, image_path, include_heatmap=False)
        except ResidentError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        raw_insts = res.get("instances")
        if isinstance(raw_insts, list):
            for inst in raw_insts:
                if not isinstance(inst, dict):
                    continue
                conf = float(inst.get("confidence", 0.0))
                if conf < body.confidence_threshold:
                    continue
                box = inst.get("box", [])
                if not isinstance(box, list) or len(box) != 4:
                    continue
                prop = _box_to_proposal(
                    str(inst.get("label_key", "object")),
                    [float(v) for v in box],
                    conf,
                    image.width,
                    image.height,
                )
                if prop is not None:
                    proposals.append(prop)
    else:
        classes = [p.strip() for p in (body.prompts or taxonomy_keys) if p.strip()]
        if not classes:
            raise HTTPException(
                status_code=422,
                detail="OWLv2 auto-label requires at least one prompt or dataset label",
            )
        from anomaly_lab.models.owlv2_zeroshot import detect_owlv2_on_rgb

        def _run_owlv2() -> list[AutoLabelProposal]:
            with PILImage.open(image_path) as opened:
                rgb = np.asarray(opened.convert("RGB"), dtype=np.float32) / 255.0
            found, _ = detect_owlv2_on_rgb(
                rgb,
                classes,
                score_threshold=body.confidence_threshold,
                nms_iou_threshold=0.5,
                max_detections=50,
                prompt_overrides=None,
                cache_dir=settings.model_cache_dir,
                allow_downloads=True,
            )
            out: list[AutoLabelProposal] = []
            for inst in found:
                prop = _box_to_proposal(
                    inst.label_key, inst.box, inst.confidence, image.width, image.height
                )
                if prop is not None:
                    out.append(prop)
            return out

        proposals = await asyncio.to_thread(_run_owlv2)

    wall_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return AutoLabelResponse(
        image_id=image_id,
        mode=body.mode,
        proposals=proposals,
        wall_ms=wall_ms,
    )
