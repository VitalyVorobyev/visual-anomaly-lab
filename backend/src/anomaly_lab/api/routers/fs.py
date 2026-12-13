"""Loopback-only read-only local directory browser for zero-copy dataset imports.

Replaces the desktop shell's native folder picker so a plain browser can browse local
directory trees and pass an absolute path to `/api/import/scan`. Never reads or serves
image bytes or file contents (ADR-0022).
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field

from anomaly_lab.config import Settings
from anomaly_lab.errors import InvalidInputError, NotFoundError
from anomaly_lab.schemas import API_MODEL_CONFIG

router = APIRouter(prefix="/api/fs", tags=["filesystem"])

_IMAGE_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".pgm", ".ppm"}
)
_MAX_SCAN_ENTRIES = 500


class FsRoot(BaseModel):
    model_config = API_MODEL_CONFIG

    label: str
    path: str


class FsEntry(BaseModel):
    model_config = API_MODEL_CONFIG

    name: str
    path: str
    has_subdirs: bool
    image_count: int = Field(
        description="Direct image file count in this directory (capped at scan limit)."
    )


class FsListResponse(BaseModel):
    model_config = API_MODEL_CONFIG

    current: str
    parent: str | None
    roots: list[FsRoot]
    entries: list[FsEntry]
    direct_image_count: int


def _quick_dir_stats(directory: Path) -> tuple[bool, int]:
    """Return `(has_subdirs, direct_image_count)` with a strict cap so large folders stay snappy."""
    has_subdirs = False
    image_count = 0
    try:
        with os.scandir(directory) as it:
            for count, entry in enumerate(it):
                if count >= _MAX_SCAN_ENTRIES:
                    break
                name = entry.name
                if name.startswith("."):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    has_subdirs = True
                elif (
                    entry.is_file(follow_symlinks=False)
                    and Path(name).suffix.lower() in _IMAGE_SUFFIXES
                ):
                    image_count += 1
    except OSError:
        return False, 0
    return has_subdirs, image_count


@router.get("/list", summary="Browse local directories for zero-copy dataset import")
def list_directory(
    request: Request,
    path: str | None = Query(default=None, description="Directory path to list; defaults to home."),
) -> FsListResponse:
    """List subdirectories of `path` without reading file contents."""
    settings: Settings = request.app.state.settings
    target = Path.home() if path is None or not path.strip() else Path(path).expanduser()
    try:
        resolved = target.resolve()
    except OSError as exc:
        raise InvalidInputError(f"Invalid path: {path!r}") from exc

    if not resolved.exists():
        raise NotFoundError(f"Directory does not exist: {resolved}")
    if not resolved.is_dir():
        raise InvalidInputError(f"Path is not a directory: {resolved}")

    roots: list[FsRoot] = [FsRoot(label="Home", path=str(Path.home().resolve()))]
    if settings.reference_datasets_dir.is_dir():
        roots.append(FsRoot(label="datasets", path=str(settings.reference_datasets_dir.resolve())))
    users_dir = Path("/Users")
    if users_dir.is_dir():
        roots.append(FsRoot(label="/Users", path=str(users_dir)))

    entries: list[FsEntry] = []
    direct_image_count = 0
    try:
        children = sorted(resolved.iterdir(), key=lambda p: p.name.casefold())
    except OSError as exc:
        raise InvalidInputError(f"Cannot read directory {resolved}: {exc}") from exc

    for child in children:
        if child.name.startswith("."):
            continue
        try:
            if child.is_dir():
                has_subdirs, img_count = _quick_dir_stats(child)
                entries.append(
                    FsEntry(
                        name=child.name,
                        path=str(child),
                        has_subdirs=has_subdirs,
                        image_count=img_count,
                    )
                )
            elif child.is_file() and child.suffix.lower() in _IMAGE_SUFFIXES:
                direct_image_count += 1
        except OSError:
            continue

    parent = str(resolved.parent) if resolved.parent != resolved else None
    return FsListResponse(
        current=str(resolved),
        parent=parent,
        roots=roots,
        entries=entries,
        direct_image_count=direct_image_count,
    )
