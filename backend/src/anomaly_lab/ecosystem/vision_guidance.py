"""Bridges to `vision-guidance`: frozen `vg-scene-proposals/1` export and live propose helpers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as PILImage

from anomaly_lab.config import Settings
from anomaly_lab.db.repositories import experiments as experiments_repo
from anomaly_lab.db.repositories import results as results_repo
from anomaly_lab.db.repositories import samples as samples_repo
from anomaly_lab.domain.entities import Task
from anomaly_lab.errors import ConflictError, InvalidInputError, NotFoundError
from anomaly_lab.eval.detection import INSTANCES_SUFFIX
from anomaly_lab.models.registry import get_model_class

VG_PROPOSALS_SCHEMA = "vg-scene-proposals/1"
FINGERPRINT_GRID = (8, 6)


def image_block_means(gray_u8: np.ndarray) -> list[float]:
    """Compute the 48-element 8x6 block-mean fingerprint matching `vg_ml.study`."""
    if gray_u8.ndim != 2:
        raise ValueError(f"expected 2-D grayscale image, got shape {gray_u8.shape}")
    nx, ny = FINGERPRINT_GRID
    h, w = gray_u8.shape
    out: list[float] = []
    for by in range(ny):
        for bx in range(nx):
            x0, x1 = bx * w // nx, (bx + 1) * w // nx
            y0, y1 = by * h // ny, (by + 1) * h // ny
            block = gray_u8[y0:y1, x0:x1]
            mean = float(block.astype(np.float64).mean()) if block.size else 0.0
            out.append(float(np.floor(mean * 100.0 + 0.5) / 100.0))
    return out


def _notes_meta(notes: str | None) -> dict[str, Any]:
    if not notes:
        return {}
    try:
        parsed = json.loads(notes)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _block_means_for_image(path: Path, cached: list[Any] | None) -> list[float]:
    if cached and len(cached) == FINGERPRINT_GRID[0] * FINGERPRINT_GRID[1]:
        return [float(x) for x in cached]
    with PILImage.open(path) as opened:
        gray = np.asarray(opened.convert("L"), dtype=np.uint8)
    return image_block_means(gray)


def build_vg_scene_proposals(
    conn: sqlite3.Connection,
    settings: Settings,
    experiment_id: int,
    *,
    confidence_threshold: float | None = None,
    fidelity: str = "synthetic_image",
) -> dict[str, Any]:
    """Assemble a validated `vg-scene-proposals/1` payload from a scored detection experiment."""
    exp = experiments_repo.get_experiment(conn, experiment_id)
    if exp is None:
        raise NotFoundError(f"no experiment with id {experiment_id}")
    if exp.task is not Task.OBJECT_DETECTION:
        raise InvalidInputError(
            f"experiment {experiment_id} is {exp.task.value};"
            " vg-scene-proposals requires object_detection"
        )

    scored = results_repo.list_scored_images(conn, experiment_id)
    if not scored:
        raise ConflictError(
            f"experiment {experiment_id} has no scored image results; run score first"
        )

    model_class = get_model_class(exp.model_type)
    provider = "visual-anomaly-lab"
    model_version = f"{exp.model_type}:exp-{exp.id}"
    license_id = model_class.license
    provenance = {
        "provider": provider,
        "model_version": model_version,
        "license": license_id,
    }
    maps_dir = settings.experiment_dir(experiment_id) / "maps"

    scenes: list[dict[str, Any]] = []
    for row in scored:
        sample = samples_repo.get_sample(conn, row.sample_id)
        meta = _notes_meta(sample.notes if sample is not None else None)
        scene_id = str(
            meta.get("vg_scene_id")
            or (sample.external_id if sample is not None else f"img_{row.image_id}")
        )
        block_means = _block_means_for_image(
            Path(row.path),
            meta.get("vg_block_means") if isinstance(meta.get("vg_block_means"), list) else None,
        )

        inst_path = maps_dir / f"{row.image_id}{INSTANCES_SUFFIX}"
        raw_instances: list[dict[str, Any]] = []
        if inst_path.is_file():
            data = json.loads(inst_path.read_text(encoding="utf-8"))
            raw_instances = list(data.get("instances", []))

        wall_ms = round(float(row.inference_ms or 0.0), 1)
        proposals: list[dict[str, Any]] = []
        for inst in raw_instances:
            conf = float(inst.get("confidence", 0.0))
            if confidence_threshold is not None and conf < confidence_threshold:
                continue
            box = inst.get("box", [])
            if len(box) != 4:
                continue
            x0, y0, x1, y1 = (float(v) for v in box)
            if x1 <= x0 or y1 <= y0:
                continue
            proposals.append(
                {
                    "box_px": [x0, y0, x1, y1],
                    "label": str(inst.get("label_key", "object")),
                    "confidence": round(min(max(conf, 0.0), 1.0), 4),
                    **provenance,
                    "wall_ms": wall_ms,
                }
            )

        scenes.append(
            {
                "scene_id": scene_id,
                "width": row.width,
                "height": row.height,
                "block_means": block_means,
                "status": "ok" if proposals else "no_detection",
                "wall_ms": wall_ms,
                "proposals": proposals,
            }
        )

    return {
        "schema": VG_PROPOSALS_SCHEMA,
        "provider": provider,
        "model_version": model_version,
        "license": license_id,
        "fidelity": fidelity,
        "scenes": scenes,
    }


def write_vg_proposals_file(path: Path, payload: dict[str, Any]) -> Path:
    """Write `vg-scene-proposals/1` compactly (one scene entry per line matching `vg_ml`)."""
    head = {k: v for k, v in payload.items() if k != "scenes"}
    lines = [json.dumps(entry, separators=(",", ":")) for entry in payload["scenes"]]
    text = (
        json.dumps(head, separators=(",", ":"))[:-1]
        + ',"scenes":[\n'
        + ",\n".join(lines)
        + "\n]}\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
