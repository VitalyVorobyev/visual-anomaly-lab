"""Loopback directory browser and static SPA serving tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from anomaly_lab.api.app import create_app
from anomaly_lab.config import Settings


def test_fs_list_returns_subdirectories_and_image_counts(
    client: TestClient, tmp_path: Path
) -> None:
    root = tmp_path / "browse"
    (root / "sub_a" / "nested").mkdir(parents=True)
    (root / "sub_a" / "01.png").write_bytes(b"fake")
    (root / "sub_a" / "02.jpg").write_bytes(b"fake")
    (root / ".hidden").mkdir()
    (root / "top.png").write_bytes(b"fake")

    res = client.get("/api/fs/list", params={"path": str(root)})
    assert res.status_code == 200
    body = res.json()
    assert body["current"] == str(root.resolve())
    assert body["parent"] == str(tmp_path.resolve())
    assert body["direct_image_count"] == 1
    assert len(body["entries"]) == 1
    entry = body["entries"][0]
    assert entry["name"] == "sub_a"
    assert entry["has_subdirs"] is True
    assert entry["image_count"] == 2


def test_fs_list_rejects_missing_or_file_path(client: TestClient, tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    assert client.get("/api/fs/list", params={"path": str(missing)}).status_code == 404

    file_path = tmp_path / "file.txt"
    file_path.write_text("hi", encoding="utf-8")
    assert client.get("/api/fs/list", params={"path": str(file_path)}).status_code == 422


def test_static_spa_mount_serves_index_and_preserves_api_404(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html><body>studio</body></html>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    settings = Settings(data_dir=tmp_path / "data", static_dir=dist)
    with TestClient(create_app(settings)) as test_client:
        assert test_client.get("/").status_code == 200
        assert "studio" in test_client.get("/").text
        assert test_client.get("/assets/app.js").status_code == 200
        assert test_client.get("/unknown-client-route").status_code == 200
        assert test_client.get("/api/nonexistent").status_code == 404
