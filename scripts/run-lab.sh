#!/usr/bin/env bash
# Build (if needed) and launch the Smart Vision Lab local web server.
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

BUILD=0
OPEN_BROWSER=0
PORT="${ANOMALY_LAB_PORT:-8000}"

for arg in "$@"; do
    case "$arg" in
        --build) BUILD=1 ;;
        --open) OPEN_BROWSER=1 ;;
        --port=*) PORT="${arg#--port=}" ;;
    esac
done

if [ "$BUILD" -eq 1 ] || [ ! -f "$REPO_ROOT/frontend/dist/index.html" ]; then
    echo "Building frontend studio bundle..."
    bun install --cwd "$REPO_ROOT/frontend"
    bun run --cwd "$REPO_ROOT/frontend" build
fi

ARGS=(--port "$PORT" --static-dir "$REPO_ROOT/frontend/dist")
if [ "$OPEN_BROWSER" -eq 1 ]; then
    ARGS+=(--open)
fi

echo "Starting Smart Vision Lab at http://127.0.0.1:$PORT"
exec uv run --directory backend python -m anomaly_lab.serve "${ARGS[@]}"
