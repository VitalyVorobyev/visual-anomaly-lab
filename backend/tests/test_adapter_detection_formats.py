"""Torch-free tests for COCO, YOLO, `vg-survey-scenes/1` adapters and box export."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from anomaly_lab.config import Settings
from anomaly_lab.datasets.adapters.base import get_adapter
from anomaly_lab.datasets.commit import commit_manifest
from anomaly_lab.db.connection import connection
from anomaly_lab.db.migrate import apply_schema
from anomaly_lab.db.repositories import annotations as annotations_repo
from anomaly_lab.db.repositories import samples as samples_repo
from anomaly_lab.domain.entities import Subset


def _write_png(path: Path, size: tuple[int, int] = (64, 48)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(120, 140, 160)).save(path)


def test_coco_adapter_commit_materializes_boxes_and_exports_coco_yolo(
    tmp_path: Path, client: TestClient, settings: Settings
) -> None:
    root = tmp_path / "coco_ds"
    _write_png(root / "train" / "img_a.png", (64, 48))
    _write_png(root / "val" / "img_b.png", (64, 48))
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    coco = {
        "images": [
            {"id": 1, "file_name": "train/img_a.png", "width": 64, "height": 48},
            {"id": 2, "file_name": "val/img_b.png", "width": 64, "height": 48},
        ],
        "categories": [
            {"id": 10, "name": "Scratch Defect"},
            {"id": 20, "name": "dent"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 10, "bbox": [4, 6, 20, 14], "area": 280},
            {"id": 2, "image_id": 2, "category_id": 20, "bbox": [10, 12, 16, 10], "area": 160},
        ],
    }
    (root / "annotations" / "instances_all.json").write_text(json.dumps(coco), encoding="utf-8")

    adapter = get_adapter("coco_detection")
    opts = adapter.options_model().model_validate({})
    manifest = adapter.scan(root, opts, dataset_name="coco_test")
    assert manifest.stats.samples == 2
    assert len(manifest.samples[0].images[0].boxes) == 1

    apply_schema(settings.db_path)
    with connection(settings.db_path) as conn:
        result = commit_manifest(conn, settings, manifest)
        assert result.boxes == 2
        labels = [item.key for item in annotations_repo.list_labels(conn, result.dataset_id)]
        assert "scratch_defect" in labels
        assert "dent" in labels
        samples = samples_repo.list_samples(conn, result.dataset_id)
        assert len(samples) == 2

    # Export COCO JSON via API
    coco_res = client.get(f"/api/datasets/{result.dataset_id}/export-annotations?format=coco")
    assert coco_res.status_code == 200
    exported_coco = coco_res.json()
    assert len(exported_coco["images"]) == 2
    assert len(exported_coco["annotations"]) == 2

    # Export YOLO ZIP via API
    yolo_res = client.get(f"/api/datasets/{result.dataset_id}/export-annotations?format=yolo")
    assert yolo_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(yolo_res.content)) as zf:
        names = set(zf.namelist())
        assert "classes.txt" in names
        assert "data.yaml" in names
        assert "labels/img_a.txt" in names
        assert "labels/img_b.txt" in names
        line_a = zf.read("labels/img_a.txt").decode().strip()
        assert len(line_a.split()) == 5


def test_yolo_adapter_parses_data_yaml_and_boxes(tmp_path: Path, settings: Settings) -> None:
    root = tmp_path / "yolo_ds"
    _write_png(root / "images" / "train" / "part_01.png", (100, 80))
    _write_png(root / "images" / "val" / "part_02.png", (100, 80))
    (root / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (root / "labels" / "val").mkdir(parents=True, exist_ok=True)
    (root / "labels" / "train" / "part_01.txt").write_text("0 0.5 0.5 0.2 0.25\n", encoding="utf-8")
    (root / "labels" / "val" / "part_02.txt").write_text("1 0.3 0.4 0.1 0.2\n", encoding="utf-8")
    (root / "data.yaml").write_text(
        "train: images/train\nval: images/val\nnames:\n  - chip\n  - burr\n",
        encoding="utf-8",
    )

    adapter = get_adapter("yolo_detection")
    opts = adapter.options_model().model_validate({})
    manifest = adapter.scan(root, opts, dataset_name="yolo_test")
    assert len(manifest.samples) == 2
    by_id = {s.external_id: s for s in manifest.samples}
    assert by_id["part_01"].subset is Subset.TRAIN
    assert by_id["part_02"].subset is Subset.VAL
    box = by_id["part_01"].images[0].boxes[0]
    assert box.label_key == "chip"
    assert box.x == pytest.approx(40.0)
    assert box.y == pytest.approx(30.0)
    assert box.width == pytest.approx(20.0)
    assert box.height == pytest.approx(20.0)

    apply_schema(settings.db_path)
    with connection(settings.db_path) as conn:
        result = commit_manifest(conn, settings, manifest)
        assert result.boxes == 2


def test_vg_survey_scenes_adapter_imports_and_refuses_truth_leak(tmp_path: Path) -> None:
    root = tmp_path / "vg_scenes"
    _write_png(root / "frames" / "s1.png", (64, 64))
    _write_png(root / "refs" / "part_a.png", (64, 64))
    index = {
        "schema": "vg-survey-scenes/1",
        "study": "demo",
        "scenes": [
            {
                "id": "scene_0001",
                "split": "heldout",
                "target": "bracket",
                "image": "frames/s1.png",
                "width": 64,
                "height": 64,
                "block_means": [128.0] * 48,
            }
        ],
        "references": [{"target": "bracket", "image": "refs/part_a.png"}],
    }
    (root / "scenes.json").write_text(json.dumps(index), encoding="utf-8")

    adapter = get_adapter("vg_survey_scenes")
    opts = adapter.options_model().model_validate({})
    manifest = adapter.scan(root, opts, dataset_name="vg_test")
    by_id = {s.external_id: s for s in manifest.samples}
    assert by_id["scene_0001"].subset is Subset.TEST
    assert by_id["ref_bracket"].subset is Subset.TRAIN
    assert by_id["scene_0001"].notes is not None
    assert "scene_0001" in by_id["scene_0001"].notes

    # Forbidden truth keys must be refused.
    bad = json.loads((root / "scenes.json").read_text(encoding="utf-8"))
    bad["scenes"][0]["truth"] = [1, 2, 3]
    (root / "scenes.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="ground-truth keys"):
        adapter.scan(root, opts, dataset_name="vg_bad")
