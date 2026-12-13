"""Torch-free integration tests for `vision-guidance` bridges, Sandbox, and Auto-Label."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from anomaly_lab.config import Settings
from anomaly_lab.domain.entities import JobKind

from .conftest import Fixture, create_experiment, run_handler
from .test_color_detector import _supervised_split


def _make_scored_pair(
    client: TestClient, settings: Settings, seeded: Fixture
) -> tuple[dict[str, object], dict[str, object]]:
    det = create_experiment(
        client,
        seeded,
        name="det_bridge",
        split_id=_supervised_split(client, settings, seeded),
        model_type="color_detector",
        task="object_detection",
        config={},
    )
    run_handler(settings, JobKind.TRAIN, {"experiment_id": det["id"]})
    run_handler(settings, JobKind.INFER, {"experiment_id": det["id"]})

    anom = create_experiment(client, seeded, name="anom_stage2")
    run_handler(settings, JobKind.TRAIN, {"experiment_id": anom["id"]})
    run_handler(settings, JobKind.INFER, {"experiment_id": anom["id"]})
    return det, anom


def test_export_vg_proposals_and_live_bridge(
    tmp_path: Path, client: TestClient, settings: Settings, seeded: Fixture
) -> None:
    det, _ = _make_scored_pair(client, settings, seeded)
    det_id = int(det["id"])  # type: ignore[call-overload]

    # 1. Frozen vg-scene-proposals/1 export
    out_file = tmp_path / "out" / "proposals.json"
    exp_res = client.post(
        f"/api/experiments/{det_id}/export-vg-proposals",
        json={"output_path": str(out_file), "confidence_threshold": 0.0},
    )
    assert exp_res.status_code == 200, exp_res.text
    body = exp_res.json()
    assert body["format_schema"] == "vg-scene-proposals/1"
    assert out_file.is_file()
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["schema"] == "vg-scene-proposals/1"
    assert body["scene_count"] == len(written["scenes"]) > 0
    for scene in written["scenes"]:
        assert len(scene["block_means"]) == 48
        assert scene["status"] in ("ok", "no_detection")
        for prop in scene["proposals"]:
            assert prop["provider"] == written["provider"]
            assert prop["model_version"] == written["model_version"]
            assert prop["license"] == written["license"]
            bx = prop["box_px"]
            assert len(bx) == 4 and bx[0] < bx[2] and bx[1] < bx[3]

    # 2. Live bridge health / config / propose
    cfg_res = client.post(
        "/api/ecosystem/vg/config",
        json={"mode": "experiment", "experiment_id": det_id, "confidence_threshold": 0.05},
    )
    assert cfg_res.status_code == 200, cfg_res.text
    assert cfg_res.json()["ok"] is True
    assert cfg_res.json()["active_experiment_id"] == det_id

    health_res = client.get("/api/ecosystem/vg/health")
    assert health_res.status_code == 200
    assert health_res.json()["active_experiment_id"] == det_id

    # Feed one defect image as raw grayscale u8 base64 matching vg_ml ProposeRequest.
    defect_detail = client.get(f"/api/datasets/{seeded.dataset_id}/samples").json()
    img_path = None
    for s in defect_detail["items"]:
        if s["label"] == "defect":
            img_path = Path(s["images"][0]["path"])
            break
    assert img_path is not None
    with Image.open(img_path) as opened:
        gray = np.asarray(opened.convert("L"), dtype=np.uint8)
    h, w = gray.shape
    propose_res = client.post(
        "/api/ecosystem/vg/propose",
        json={
            "width": w,
            "height": h,
            "image_u8_b64": base64.b64encode(gray.tobytes()).decode("ascii"),
            "prompt": {"label": "defect", "target_closed": True},
        },
    )
    assert propose_res.status_code == 200, propose_res.text
    prop_body = propose_res.json()
    assert prop_body["provider"] == "visual-anomaly-lab"
    assert prop_body["closed"] is True
    assert isinstance(prop_body["wall_ms"], float)
    assert prop_body["confidence"] > 0.0
    assert len(prop_body["boundary_px"]) == 4


def test_sandbox_two_stage_pipeline_and_auto_label(
    client: TestClient, settings: Settings, seeded: Fixture
) -> None:
    det, anom = _make_scored_pair(client, settings, seeded)
    det_id = int(det["id"])  # type: ignore[call-overload]
    anom_id = int(anom["id"])  # type: ignore[call-overload]
    target_image_id = seeded.defect_image_ids[-1]

    # Single-stage + 2-stage Detector -> Anomaly on an upscaled (32x32) copy of a real test defect
    defect_detail = client.get(f"/api/datasets/{seeded.dataset_id}/samples").json()
    img_path = None
    for s in defect_detail["items"]:
        if s["images"][0]["id"] == target_image_id:
            img_path = Path(s["images"][0]["path"])
            break
    assert img_path is not None
    img_bytes = io.BytesIO()
    with Image.open(img_path) as opened:
        opened.resize((32, 32), Image.Resampling.NEAREST).save(img_bytes, format="PNG")
    img_bytes.seek(0)

    sbx_res = client.post(
        "/api/sandbox/infer",
        json={
            "experiment_id": det_id,
            "stage2_experiment_id": anom_id,
            "image_base64": base64.b64encode(img_bytes.getvalue()).decode("ascii"),
            "confidence_threshold": 0.05,
            "anomaly_threshold": 0.5,
        },
    )
    assert sbx_res.status_code == 200, sbx_res.text
    sbx = sbx_res.json()
    assert sbx["width"] == 32 and sbx["height"] == 32
    assert sbx["stage1"]["experiment_id"] == det_id
    assert len(sbx["stage1"]["instances"]) >= 1
    assert len(sbx["stage2"]) >= 1
    c0 = sbx["stage2"][0]
    assert c0["verdict"] in ("defect", "normal")
    assert c0["heatmap_png_b64"] is not None

    # Auto-label endpoint must propose boxes without saving any draft
    auto_res = client.post(
        f"/api/images/{target_image_id}/auto-label",
        json={"mode": "experiment", "experiment_id": det_id, "confidence_threshold": 0.05},
    )
    assert auto_res.status_code == 200, auto_res.text
    auto_body = auto_res.json()
    assert auto_body["image_id"] == target_image_id
    assert len(auto_body["proposals"]) >= 1
    p0 = auto_body["proposals"][0]
    assert p0["width"] > 0 and p0["height"] > 0
    draft = client.get(f"/api/images/{target_image_id}/annotations/draft").json()
    assert draft["persisted"] is False
