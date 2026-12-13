# ADR-0012: Frontend stack, browser serving, and a generated API client

**Status:** Accepted (2026-12-10)

## Context

The backend is a Python FastAPI service (`python -m anomaly_lab.serve`) and the frontend is a `bun`-managed
React + TypeScript + Vite SPA. We need predictable workspace state, server cache coherence, and compile-time
agreement between Python routes/models and TypeScript API calls without maintaining hand-written DTOs or a
separate desktop wrapper.

## Decision

**Browser-first FastAPI SPA + Vite dev proxy, `@vitavision/workbench` workspaces with a URL-synced Zustand
store, TanStack Query for server state, and an `openapi-fetch` client generated from OpenAPI.**

- **Single browser serving boundary.** FastAPI serves the built SPA via `--static-dir` and handles
  same-origin `/api` and `/ws` traffic; Vite proxies `/api` and `/ws` in dev mode. Directory browsing uses
  `GET /api/fs/list`.
- **Workspace switching via URL-synced Zustand (`src/store/useLabStore.ts`).** The six workspaces (`data`,
  `annotate`, `train`, `evaluate`, `compare`, `deploy`) and active dataset/experiment/sample/image IDs sync to
  query parameters (`?ws=...&dataset=...&exp=...&sample=...&img=...&compare=...`).
- **Server state is TanStack Query.** Datasets, samples, jobs, metrics, and results share one query-key cache
  with domain-aware retry rules (`src/api/retry.ts`) and WebSocket invalidation.
- **The client is generated, not written.** `scripts/gen-api-types.sh` starts an ephemeral FastAPI instance,
  reads `/openapi.json`, and emits `frontend/src/api/generated.ts`. CI regenerates and diffs it.

## Alternatives considered

- **Native desktop shell (`Tauri`) + hash routing.** Adds Rust WebView packaging overhead and dual-process
  coordination while all domain capabilities work identically over local HTTP/WebSocket.
- **Hand-written API client checked by runtime tests.** Catches only tested endpoints; OpenAPI generation
  catches every schema mismatch at `tsc` time.

## Consequences

- Frontend and backend decouple cleanly behind `/openapi.json` and `/api/health`.
- Any API route or Pydantic schema change requires running `scripts/gen-api-types.sh`.
- Every workspace remains bookmarkable and reload-safe via query parameters regardless of HTTP mount origin.
