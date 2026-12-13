"""Health endpoint.

The web studio polls this to show server liveness, enabled task capabilities,
optional backend extras, and any live resident compute worker.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
from dataclasses import asdict
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from anomaly_lab.config import Settings
from anomaly_lab.db.connection import connection
from anomaly_lab.db.migrate import current_schema_version
from anomaly_lab.jobs.resident import ResidentWorker

router = APIRouter(prefix="/api", tags=["health"])


def _probe_extras() -> dict[str, bool]:
    """Check optional backend dependency groups without importing heavy modules."""
    return {
        "dl": importlib.util.find_spec("torch") is not None,
        "metrology": importlib.util.find_spec("vision_metrology") is not None,
        "yolo": importlib.util.find_spec("ultralytics") is not None,
    }


def _preferred_device(extras: dict[str, bool]) -> Literal["mps", "cpu"]:
    if extras.get("dl") and sys.platform == "darwin" and platform.machine() == "arm64":
        return "mps"
    return "cpu"


class ResidentHealth(BaseModel):
    """The one long-lived compute process nothing else would show (ADR-0026).

    The resident holds either an experiment checkpoint or a promptable segmentation model
    — and on this machine, the MPS device — between interactive requests. Without this
    block the only evidence it exists is a second Python process in Activity Monitor,
    which is the wrong place to discover that something is holding your accelerator.
    """

    kind: str = Field(description="The resident target family.")
    key: str = Field(description="The experiment id or model-asset key.")
    experiment_id: int | None = None
    generation: str = Field(description="Checkpoint fingerprint; a retrain changes it.")
    evicted_in_seconds: float = Field(description="Until the idle timeout takes it down.")
    requests_served: int


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    schema_version: int
    db_path: str
    data_dir: str
    started_at: datetime
    enabled_tasks: list[str] = Field(
        default_factory=lambda: ["object_detection", "anomaly"],
        description="Tasks surfaced by default in the Studio UI.",
    )
    extras: dict[str, bool] = Field(
        default_factory=dict,
        description="Optional dependency groups available in this environment.",
    )
    preferred_device: Literal["mps", "cpu"] = "cpu"
    resident: ResidentHealth | None = Field(
        default=None, description="The resident compute worker, when one is live."
    )


# Declared `def`, not `async def`: it opens SQLite, and a blocking driver call inside a
# coroutine would stall the event loop. FastAPI runs synchronous handlers in a threadpool
# instead. Every DB-touching handler in this application follows the same rule.
#
# Docstrings on route functions become the endpoint description in the OpenAPI schema, and
# from there the generated TypeScript — so they describe the contract, not the implementation.
@router.get("/health", summary="Backend liveness, version and database state")
def read_health(request: Request) -> HealthResponse:
    """Report the backend's version, its schema version, and where its data lives."""
    settings: Settings = request.app.state.settings
    with connection(settings.db_path) as conn:
        schema_version = current_schema_version(conn)

    # A plain field read, never the resident's lock: a health check that can block behind
    # a model load is not a health check.
    resident: ResidentWorker | None = getattr(request.app.state, "resident", None)
    snapshot = resident.snapshot() if resident is not None else None
    extras = _probe_extras()
    enabled_tasks = ["object_detection", "anomaly"]
    if settings.enable_segmentation:
        enabled_tasks.extend(["few_shot_segmentation", "semantic_segmentation"])

    return HealthResponse(
        status="ok",
        version=request.app.state.version,
        schema_version=schema_version,
        db_path=str(settings.db_path),
        data_dir=str(settings.data_dir),
        started_at=request.app.state.started_at,
        enabled_tasks=enabled_tasks,
        extras=extras,
        preferred_device=_preferred_device(extras),
        resident=ResidentHealth(**asdict(snapshot)) if snapshot is not None else None,
    )
