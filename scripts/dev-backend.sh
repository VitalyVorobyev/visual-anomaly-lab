#!/usr/bin/env bash
# Run the FastAPI backend on its own, with reload, on the documented development port.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

exec uv run --directory backend uvicorn anomaly_lab.api.app:create_app \
    --factory --reload --port "${ANOMALY_LAB_PORT:-8000}"
