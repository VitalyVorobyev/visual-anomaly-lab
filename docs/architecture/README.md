# The handbook

**How `visual-anomaly-lab` works, now.** These pages carry no status and no date; they describe the system
as it currently is and are edited whenever it changes. *Why* it is shaped this way is in
[`docs/adr/`](../adr/) — when a page and a record disagree, **the page is right about what the code does and
the record is right about what was chosen** ([the index](../adr/README.md)).

| Page | What it covers |
|---|---|
| [Overview](#overview) *(below)* | The loop, the non-goals, the four constraints, the component map |
| [Repository](repository.md) | Where everything lives on disk |
| [Domain model](domain-model.md) | `Dataset`, `Sample`, `Image`, `Split`, `Experiment` and the rest |
| [Annotations](annotations.md) | Source-mask provenance, editable drafts, immutable revisions |
| [Import](import.md) | Adapters, the reviewable manifest, scan and commit, re-import, `verify` |
| [Methods](methods.md) | The plugin interface, capability flags, contexts, preprocessing, device policy |
| [Diagnostics](diagnostics.md) | What a method shows about itself, and the two ways to read it |
| [Jobs](jobs.md) | The queue, the subprocess protocol, resume, and the one process that is not a job |
| [Evaluation](evaluation.md) | Aggregation, image- and pixel-level metrics, thresholds, rankings |
| [Portable deployment](deployment.md) | Verified ONNX bundles, parity, and the Rust-consumer boundary |
| [Media](media.md) | Thumbnail and preview cache, ETags, the full-resolution tier |
| [Frontend](frontend.md) | Stack, the token layer, shell capabilities, every screen |
| [Security](security.md) | The local attack surface, and what is deliberately not defended |

What works today and what is open is in [`roadmap.md`](../roadmap.md) and [`backlog.md`](../backlog.md);
the gates and their numbers are in [`measurements.md`](../measurements.md); procedures for users and
extenders live under `docs/architecture/` and `.agents/skills/`, and user workflows live in the [user guide](../../book/src/introduction.md).

---

## Overview

`visual-anomaly-lab` is a **browser-first Smart Vision Lab** for **object detection** and **anomaly
detection** on arbitrary image datasets (paired with optional few-shot and semantic segmentation tasks behind
`ANOMALY_LAB_ENABLE_SEGMENTATION`). It integrates directly with the surrounding vision ecosystem —
`@vitavision/*` packages in `lab-ui`, `vision-guidance`, and `vision-metrology`. The showcase dataset (images
of a manufactured circular part) is one reference dataset, not the scope; only an optional classical baseline
may exploit its geometry. Several methods are trained, evaluated and compared on the *same* dataset under
the *same* evaluation protocol, with results persisted, reopenable and exportable.

| Stage | What the user does |
| --- | --- |
| **Data** | Import folders, COCO, YOLO or `vg-survey-scenes/1` trees; inspect frames, channels, truth boxes/masks, and triage anomaly labels. |
| **Annotate** | Draw source-frame boxes and regions in `@vitavision/stage2d`, run auto-labeling (`owlv2` or a scored detector), and export COCO / YOLO. |
| **Train** | Compose detection or anomaly runs on a split with SchemaForm options and live training curves. |
| **Evaluate** | Read AP / AUROC / PRO KPIs, PR & ROC curves, per-sample outcomes, and filter to mistakes. |
| **Compare** | Benchmark N runs on the same split side by side with synchronized views and disagreement triage. |
| **Deploy** | Run live 1-stage or 2-stage (Detector → crop → Anomaly) sandbox inference, export verified ONNX Bundle v3 packages, and export/bind `vision-guidance` proposal bridges. |

## Non-goals

- production-line integration or automatic accept/reject decisions,
- authentication, user accounts or multi-user access (ADR-0022, [security](security.md)),
- cloud deployment or remote compute,
- distributed training,
- real-time camera acquisition,
- collaborative annotation; annotation editing is local and single-user.

One user, one machine, one job at a time: **a small, understandable architecture over premature
scalability**.

## Design constraints

1. **Dataset-agnostic core.** The domain model, import layer, DL methods and evaluation layer assume
   nothing about a dataset's geometry, and the number of acquisition channels is per-dataset data, never
   hard-coded (ADR-0041).
2. **Grouped samples are first-class.** A logical sample (one physical part) may carry several images.
   Labels and split membership live on the *sample*, never on the image, so all views of a part share a
   subset.
3. **Private data never leaves the machine** (ADR-0022). Source images live **outside the repository
   working tree** and are referenced in place, read-only; git cannot stage what is not under the working
   directory.
4. **Apple Silicon / MPS** is the target compute device; there is no CUDA assumption.

---

## Component architecture

```mermaid
flowchart TB
    subgraph browser["Browser UI (@vitavision/workbench)"]
        UI["React + TypeScript SPA<br/>Data · Annotate · Train · Evaluate · Compare · Deploy"]
    end

    subgraph backend["FastAPI server — 127.0.0.1, no auth"]
        API["App factory + routers<br/>datasets · fs · annotations · regions · import · splits ·<br/>experiments · compare · ecosystem · sandbox · auto-label · jobs · images · assets"]
        SPA["Static SPA fallback (--static-dir)"]
        WS["WebSocket /ws/jobs/{id}"]
        REG["Model plugin registry (detection + anomaly + metrology)"]
        QUEUE["Job queue (single-slot FIFO)"]
        RES["Resident sandbox / diagnostic worker"]
        EVAL["Evaluation layer (COCO AP + anomaly ROC/PRO)"]
        MEDIA["Media / thumbnail cache"]
    end

    WORKER["Job worker subprocess<br/>one per train / infer / import / export job"]

    subgraph storage["Local storage"]
        DB[("SQLite<br/>data/app.sqlite3")]
        ART["Artifact store<br/>data/artifacts/exp-&lt;id&gt;/"]
        THUMB["Thumbnail cache<br/>data/thumbnails/"]
        PRIV["Source images<br/>outside the tree, referenced in place"]
    end

    UI -->|"HTTP + WebSocket"| API
    UI -.->|"WebSocket"| WS
    API --> SPA

    API --> QUEUE
    API --> RES
    API --> EVAL
    API --> MEDIA
    QUEUE -->|"spawn, JSON-lines on stdout"| WORKER
    WORKER --> REG
    WORKER --> ART
    WORKER -->|"reads pixels"| PRIV

    API --> DB
    QUEUE --> DB
    EVAL --> DB
    MEDIA --> THUMB
    MEDIA -->|"decode"| PRIV
    API --> ART
```

## Components

**React + TypeScript SPA (`frontend/`).** Six focused workspaces inside `@vitavision/workbench`'s
`AppShell` and `NavRail` ([frontend](frontend.md)). It communicates purely over HTTP/WebSocket, using
same-origin `/api` + `/ws` routes when served by FastAPI or proxied by Vite (or `VITE_API_URL` /
`?api=` overrides).

**FastAPI server.** The entire backend and SPA host. Bound to `127.0.0.1` by default, no authentication
([security and privacy](security.md)). Key routers:

| Router | Prefix | Responsibility |
| --- | --- | --- |
| `datasets` | `/api/datasets` | dataset CRUD and deletion preview, channel dictionary, sample listing/filtering, label edits |
| `fs` | `/api/fs` | safe server-side directory listing under `ANOMALY_LAB_BROWSE_ROOTS` (or `$HOME` / `/`) |
| `annotations` | `/api/datasets/…/annotation-labels`, `/api/images/…/annotations`, `/api/datasets/…/export-annotations` | label taxonomy, optimistic draft editing, immutable revisions, PNG/LabelMe/COCO/YOLO import & export |
| `auto_label` | `/api/images/{id}/auto-label` | bounding-box proposals from OWLv2 prompts or a scored detector |
| `import` | `/api/import` | `scan` (produce manifest) and `commit` (create rows); `verify` re-check |
| `reference_packs` | `/api/reference-packs` | discover complete local VisA/GKN/FSS-1000/PKU-Market-PCB packs and register missing datasets atomically |
| `splits` | `/api/splits` | create/list seeded or imported splits, per-subset counts, assignments |
| `region_profiles` | `/api/region-extractors`, `/api/region-profiles` | extractor catalogue, immutable profiles, bounded preview/build, prepared images and guarded revision deletion |
| `segment_assist` | `/api/segment-assist`, `/api/images/…/segment-assist` | MobileSAM readiness and temporary prompt-guided mask suggestions |
| `explore` | `/api/explore`, `/api/images/…/explore`, `/api/images/…/explore/text` | DINO/SAM exploration maps |
| `experiments` | `/api/experiments` | `crud` (model catalogue/schema with licenses, search, create/detail/delete), `runs` (train/infer/export, re-evaluate), `results` (rankings, thresholds, detection outcomes & boxes, curves, previews, artifacts), `diagnostics`, and `views` |
| `compare` | `/api/compare` | compatible multi-run metrics (anomaly + detection), operating points and per-sample agreement |
| `sandbox` | `/api/sandbox/infer` | live 1-stage and 2-stage (Detector → crop → Anomaly) inference on catalog or uploaded frames |
| `ecosystem` | `/api/ecosystem/vg/*`, `/api/experiments/{id}/export-vg-proposals` | offline `vg-scene-proposals/1` export and live `vision-guidance` HTTP proposal bridge |
| `jobs` | `/api/jobs`, `/ws/jobs/{id}` | status, cancel, metrics, log tail and live progress for generic background work |
| `images` | `/api/images` | thumb / preview / full pixel delivery, prepared previews, label maps, box maps and anomaly-map PNG rendering |
| `image_truth` | `/api/images/…/truth` | an image's truth as shown in viewers: its classes, drawn boxes and region overlays |
| `model_assets` | `/api/model-assets` | licensed asset catalogue, verified install/external source and app-owned removal |
| `health` / `ws` | `/api/health`, `/ws/echo` | liveness, version/database state, `enabled_tasks`, `extras` availability, and transport diagnostics |

**Routers present; services decide.** The two routers with the most orchestration hand it to a service:
`annotations/service.py` (drafts, revisions, scope, interchange) and `experiments/service.py` (creation,
preconditions for resume/export/diagnosis, deletion ordering, the resident and queue guards, raw values
and stored diagnostics). A route reads its parameters and headers, calls one service function and shapes
the answer — status, `ETag`, bytes; transactions, file writes and every refusal live in the service.

**Refusals are domain errors, mapped once.** Code below the routers says *no* by raising a subclass of
`anomaly_lab.errors.DomainError` with a `detail` a person can act on. `api/errors.py` maps each class to its
status in one table — `UnsupportedRequestError` 400, `NotFoundError` 404, `ConflictError` 409, `GoneError`
410, `StaleVersionError` 412, `InvalidInputError` 422, `UnavailableError` 503 — and renders it as FastAPI
renders an `HTTPException` (`{"detail": …}`), so a refusal can move between router and service without a
client noticing. An exception joins a category by inheriting from it: `GroundTruthDriftError` is a
`ConflictError`, so every route that reads truth answers 409. `HTTPException` remains for what is only
HTTP — a missing `If-Match` header is 428.

**Model plugin registry.** A name → class dictionary of methods (ADR-0007) whose keys are persisted in
`Experiment.model_type`, covering object detection (`rtdetr_v2`, `torchvision_det`, `owlv2_zeroshot`,
`vm_shape_matcher`, `vm_blob_detector`, `dino_linear_det`, `color_detector`, optional `ultralytics_yolo`),
anomaly detection (`pixel_reference`, `efficientad_custom`, `patchcore_anomalib`, `dinomaly_custom`,
`glass_anomalib`, `dino_memory`, `subspace_ad`, `anomalyvfm_anomalib`), and optional segmentation methods.
Each plugin declares `license` and `license_tier` (`permissive` vs `copyleft`). Adding a method means adding
a module and a registry entry — nothing else in the application changes ([methods](methods.md)).

**Storage.** SQLite at `data/app.sqlite3` holds metadata, configuration, scores and paths
([domain model](domain-model.md)); the artifact store at `data/artifacts/exp-<id>/` holds method state,
anomaly maps, logs and exports; the thumbnail cache is `data/thumbnails/` ([media](media.md)). Source images
live outside the repository and are read-only: the backend decodes them and never writes to that tree
(ADR-0022).

## Serving modes

The built frontend (`frontend/dist`) can be served directly by FastAPI on a single port via
`python -m anomaly_lab.serve` (`--static-dir`, defaulting to `./frontend/dist` when present):

```
uv run --directory backend python -m anomaly_lab.serve --port 8000
```

During frontend development, `scripts/dev-backend.sh` runs uvicorn on port `8000` and
`scripts/dev-frontend.sh` runs Vite with same-origin `/api` and `/ws` proxies to it; `scripts/run-lab.sh`
builds and launches the browser-served app. CORS is permitted in dev mode for `http://localhost:*` and
`http://127.0.0.1:*`.
