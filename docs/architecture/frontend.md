# Frontend

The frontend is a browser-first Smart Vision Lab studio built around **Object Detection** and
**Anomaly Detection**: dense, keyboard-friendly, full-height, with no configuration beyond what an experiment
or annotation task requires. Images, detections, heatmaps, charts and metric tables are the focal surface;
navigation and configuration stay subordinate.

## Stack

- **Shell & primitives**: `@vitavision/workbench` (`AppShell`, `NavRail`, `SplitPane`, `SequenceNavigator`,
  `FileDrop`, `StatusBar`, `Toaster`), `@vitavision/ui` (tokens, IBM Plex via `@vitavision/ui/fonts.css`,
  primitives on Radix UI), `@vitavision/forms` (`SchemaForm`, `describeFields`, `initialValues`, `toOptions`),
  `@vitavision/charts` (`LineChart`, `ScatterChart`, `ScoreHistogram`, `colormapRgb`), and
  `@vitavision/stage2d` (`ImageStage`, `ImageLayer`, `HeatmapLayer`, `AreaSet`, `ShapeEditor`, `DraftShape`,
  `StageSurface`, `StageToolbar`, `StageReadout`).
- **State & networking**: Zustand (`src/store/useLabStore.ts`, synced bidirectionally with URL query
  parameters `?ws=...&dataset=...&exp=...&sample=...&img=...&compare=...`), TanStack Query with
  domain-aware retry rules (`src/api/retry.ts`), and `openapi-fetch` against `src/api/generated.ts`.
- **Toolchain**: `@vitavision/config-ts` (`strict`, `noUncheckedIndexedAccess`, `exactOptionalPropertyTypes`),
  `oxlint` (`@vitavision/config-oxlint`, including React Hooks / React Compiler rules and `tokens-only`),
  Vitest + Testing Library, Playwright screenshot checks (`frontend/e2e/screens.spec.ts`), and Vite 8.
- **Serving**: In development, Vite proxies `/api` and `/ws` to FastAPI on port `8000` (`apiBaseUrl` in
  `src/api/baseUrl.ts` defaults to `""` so same-origin requests work automatically, while `?api=` or
  `VITE_API_URL` overrides it). In production / single-process browser mode, FastAPI serves `frontend/dist`
  directly via `--static-dir`.
- **Generated API client**: `scripts/gen-api-types.sh` starts a throwaway backend, reads `/openapi.json`, and
  writes `frontend/src/api/generated.ts`. CI checks that it matches the current API schema.

## Design system & UI invariants

Colour, type, radius and controls live in **`@vitavision/*`** (ADR-0021). `frontend/src/styles.css` imports
the shared stylesheets and sets `#root` to full viewport height (`height: 100%; overflow: hidden`).

- **Semantic tokens only**: components name `ground`, `surface`, `raised`, `overlay`, `line`, `canvas`, `fg`,
  `fg-muted`, `fg-subtle`, `signal`, `normal`, `defect`, and `warn` — never raw hex literals or Tailwind colour
  ramp steps. `oxlint`'s `vitavision/tokens-only` rule and `frontend/src/uiRules.test.ts` enforce the ratchet
  across `src/` (only `src/api/classPalette.ts` and `src/components/CrashScreen.tsx` carry literal colours by
  contract).
- **Theme persistence**: `light`, `dark`, and `system` are applied before first paint via `index.html` and
  `main.tsx` under storage key `anomaly-lab-theme` (`src/themeStorageKey.ts`).
- **Keyboard shortcuts**: window shortcuts pass through `useHotkeys` (`src/hooks/useHotkeys.ts`), keeping one
  shared guard against inputs, open dialogs, slider/tab navigation, and held modifiers.
- **Notifications**: `src/api/notify.ts` (`notifySuccess`, `notifyError`, `notifyInfo`) wraps
  `@vitavision/ui`'s `toast({ tone, title })`.
- **Crash boundary**: `CrashScreen.tsx` wraps `<App />` in `main.tsx` and imports no `@vitavision/*` or
  Tailwind dependencies so render failures stay legible even if stylesheets fail.

## Workspaces

`App.tsx` renders an `AppShell` with a left `NavRail` switching between six workspaces (URL-backed via
`useLabStore`), a header bar with dataset switcher + Import Drawer trigger + `ThemeToggle`, and a bottom
`StatusBar` reporting backend health, extras (`dl`, `metrology`, `yolo`), device, and active dataset counts.

| Workspace | File | Responsibility |
| --- | --- | --- |
| **Data** | `workspaces/data/DataWorkspace.tsx` | Browse samples & grouped multi-view channels via `SequenceNavigator` / grid toggle; inspect source-frame truth boxes & regions in `StageCanvas`; triage anomaly labels (`n` / `d` / `u` hotkeys); import datasets or register public reference packs (`VisA`, `GKN`, `PKU-Market-PCB`, `FSS-1000`). |
| **Annotate** | `workspaces/annotate/AnnotateWorkspace.tsx` | Edit bounding boxes & annotation revisions in `@vitavision/stage2d` (`StageSurface` + `DraftShape` + `ShapeEditor`); manage per-dataset class taxonomy; run 1-click Auto-Label proposals (`POST /api/images/{id}/auto-label` via OWLv2 or a scored detector) and accept proposals into the draft; export COCO JSON / YOLO ZIP (`GET /api/datasets/{id}/export-annotations`). |
| **Train** | `workspaces/train/TrainWorkspace.tsx` | Filter & inspect experiment history; compose `object_detection` or `anomaly` runs on inline splits (`SplitSummaryBar` with 1-click presets); pick methods on `MethodCard` (showing `license` and `license_tier` badges); configure options via `@vitavision/forms` `SchemaForm`; monitor live job progress (`JobProgress`) and live metric `LineChart` streams over WebSocket. |
| **Evaluate** | `workspaces/evaluate/EvaluateWorkspace.tsx` | Inspect task-aware KPIs in `ReadoutStrip` (`mAP@50:95` / `mAP@50` / `F1` / `Recall` for detection; `Sample AUROC` / `Pixel AUROC` / `F1` / `PRO` for anomaly), interactive run-local anomaly threshold slider (ADR-0028), ROC / PR / `ScoreHistogram` disclosures, and mistake filtering with `StageCanvas` overlays. |
| **Compare** | `workspaces/compare/CompareWorkspace.tsx` | Select 2+ scored runs on one split & task; compare threshold-free KPIs (`Table`), accuracy-vs-latency `ScatterChart`, and synchronized multi-pane `StageCanvas` views sorted by cross-run disagreements. |
| **Deploy** | `workspaces/deploy/DeployWorkspace.tsx` | Test live 1-stage & 2-stage (Detector → crop → Anomaly) inference via `FileDrop` + `POST /api/sandbox/infer` with per-crop verdict & heatmap breakdown; export verified Unified ONNX Bundle v3 packages (`POST /api/experiments/{id}/export`); export `vg-scene-proposals/1` or bind a trained/OWLv2 model to the live `/api/ecosystem/vg/propose` HTTP bridge for `vision-guidance`. |

## Canvas & overlays (`components/StageCanvas.tsx`)

`StageCanvas` composes `@vitavision/stage2d`'s `ImageStage`, `ImageLayer`, `HeatmapLayer` (both float
`ValuePlane` anomaly fields and base64 PNG heatmaps decoded to RGBA via `colormapRgb("inferno", t)`), and
`AreaSet` bounding-box overlays (mapping `detection` / `feature` / `reference` / `roi` roles onto `stage2d`'s
`OverlayRole`), with optional pan/zoom synchronization across panes (`CompareWorkspace`) and interactive
drawing/editing children (`AnnotateWorkspace`).

---

[← the handbook](README.md) · [why it is shaped this way](../adr/README.md)
