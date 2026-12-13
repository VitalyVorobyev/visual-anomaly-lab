"""FastAPI application factory.

`create_app` is referenced by the documented development command:

    uv run --directory backend uvicorn anomaly_lab.api.app:create_app --factory --reload --port 8000
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from anomaly_lab import __version__
from anomaly_lab.api.errors import install_error_handlers
from anomaly_lab.api.routers import annotations as annotation_routes
from anomaly_lab.api.routers import (
    auto_label,
    compare,
    datasets,
    ecosystem,
    experiments,
    explore,
    fs,
    health,
    image_truth,
    images,
    import_,
    jobs,
    model_assets,
    reference_packs,
    region_preview,
    region_profiles,
    sandbox,
    segment_assist,
    splits,
    studio,
    ws,
)
from anomaly_lab.config import Settings, get_settings
from anomaly_lab.db.connection import connection
from anomaly_lab.db.migrate import apply_schema_to
from anomaly_lab.db.repositories.experiments import fail_stale_training_experiments
from anomaly_lab.db.repositories.jobs import fail_stale_running_jobs
from anomaly_lab.jobs.queue import JobQueue
from anomaly_lab.jobs.resident import ResidentWorker
from anomaly_lab.owned_storage import remove_orphan_experiment_artifacts

logger = logging.getLogger(__name__)

# Development affordance only; disabled by ANOMALY_LAB_DEV_CORS=false.
DEV_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    settings.ensure_directories()

    with connection(settings.db_path) as conn:
        # Idempotent, and also run by `serve.py` before the port is announced — this call
        # is what gives the plain `uv run uvicorn` path the schema as well. A catalogue from
        # another schema version raises `SchemaVersionError` here, and uvicorn's startup
        # failure prints its message.
        schema_version = apply_schema_to(conn)
        stale_jobs = fail_stale_running_jobs(conn)
        stale_experiments = fail_stale_training_experiments(conn)
        live_experiment_ids = {
            int(row["id"]) for row in conn.execute("SELECT id FROM experiment").fetchall()
        }
    removed_artifacts = remove_orphan_experiment_artifacts(settings, live_experiment_ids)

    logger.info("Database %s ready at schema version %d", settings.db_path, schema_version)
    if stale_jobs:
        logger.warning(
            "Marked %d job(s) left running by a previous process as failed: %s",
            len(stale_jobs),
            ", ".join(str(job.id) for job in stale_jobs),
        )
    if stale_experiments:
        logger.warning(
            "Marked %d experiment(s) left mid-training as failed: %s",
            len(stale_experiments),
            ", ".join(str(experiment_id) for experiment_id in stale_experiments),
        )
    if removed_artifacts:
        logger.warning(
            "Removed %d orphaned app-owned experiment artifact directorie(s): %s",
            len(removed_artifacts),
            ", ".join(path.name for path in removed_artifacts),
        )

    # Started after reconciliation, so the runner never sees a row the previous process
    # left behind, and stopped before the process exits, so no worker outlives us.
    queue: JobQueue = app.state.job_queue
    resident: ResidentWorker = app.state.resident
    await queue.start()
    try:
        yield
    finally:
        # The resident first: it is the process the queue's own teardown knows nothing
        # about, and leaving one behind is the orphan ADR-0026 is careful about.
        await resident.stop()
        await queue.stop()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    app = FastAPI(
        title="visual-anomaly-lab",
        version=__version__,
        summary="Local workbench for training and comparing visual anomaly detectors.",
        lifespan=_lifespan,
    )
    app.state.settings = settings
    app.state.version = __version__
    app.state.started_at = datetime.now(UTC)
    # Wired here and nowhere else. The queue must not import the resident and the resident
    # must not import the queue's manager; the composition root points at both, which is
    # the same discipline handbook frontend.md applies to shell capabilities. The hook is
    # what makes a
    # resident and a job worker unable to coexist (ADR-0026).
    app.state.resident = ResidentWorker(settings)
    app.state.job_queue = JobQueue(settings, before_spawn=app.state.resident.evict)
    install_error_handlers(app)

    if settings.dev_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origin_regex=DEV_ORIGIN_REGEX,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
            # Draft concurrency is an HTTP contract, not a JSON field. Browser clients
            # may only read a cross-origin response header when CORS exposes it.
            expose_headers=["ETag"],
        )

    app.include_router(annotation_routes.router)
    app.include_router(auto_label.router)
    app.include_router(compare.router)
    app.include_router(datasets.router)
    app.include_router(ecosystem.router)
    app.include_router(experiments.router)
    app.include_router(explore.router)
    app.include_router(fs.router)
    app.include_router(health.router)
    app.include_router(image_truth.router)
    app.include_router(images.router)
    app.include_router(import_.router)
    app.include_router(jobs.router)
    app.include_router(jobs.ws_router)
    app.include_router(model_assets.router)
    app.include_router(reference_packs.router)
    app.include_router(region_preview.router)
    app.include_router(region_profiles.router)
    app.include_router(sandbox.router)
    app.include_router(segment_assist.router)
    app.include_router(splits.router)
    app.include_router(studio.router)
    app.include_router(ws.router)

    if settings.static_dir is not None:
        _mount_spa(app, settings.static_dir)

    return app


def _mount_spa(app: FastAPI, static_dir: Path) -> None:
    """Serve the built React studio SPA without shadowing `/api` or `/ws` routes."""
    root = static_dir.resolve()
    assets_dir = root / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="spa-assets")

    index_html = root / "index.html"

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> FileResponse:
        if (
            full_path == "api"
            or full_path.startswith("api/")
            or full_path == "ws"
            or full_path.startswith("ws/")
        ):
            raise HTTPException(status_code=404, detail="Not Found")
        if full_path:
            candidate = (root / full_path).resolve()
            if candidate.is_relative_to(root) and candidate.is_file():
                return FileResponse(candidate)
        if not index_html.is_file():
            raise HTTPException(status_code=404, detail="Web studio bundle not found")
        return FileResponse(index_html)
