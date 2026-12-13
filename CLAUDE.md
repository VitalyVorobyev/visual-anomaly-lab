# CLAUDE.md

Guidance for Claude Code working in this repository.

`visual-anomaly-lab` is a browser-first Smart Vision Lab (React + TypeScript SPA served by FastAPI
or Vite proxy, Python FastAPI backend, SQLite + filesystem artifacts) for importing image datasets,
annotating and training **object detection** and **anomaly detection** methods, comparing them under one
evaluation protocol, and deploying verified bundles and `vision-guidance` bridges.

## Steering: the goal is universal

- The target is a **universal anomaly-detection explorer for arbitrary image datasets**. The private
  showcase dataset is one reference dataset, not the scope.
- **Only** a `classical_circular` plugin — not built, and optional — may assume anything about the
  showcase dataset's geometry. Domain model, import layer, DL methods (`efficientad_custom`,
  `patchcore_anomalib`, `dinomaly_custom`, `glass_anomalib`, `dino_memory`, `subspace_ad`,
  `anomalyvfm_anomalib`), evaluation layer, and UI must stay dataset-agnostic.
- **Public reference datasets live under `/datasets/` and are never committed** — gitignored for size, not
  secrecy, and credited in the README. VisA (with masks and official splits), GKN,
  FSS-1000 (a few-shot panel) and PKU-Market-PCB (boxes of six classes) are the current packs. `check-repo-safety.sh` fails if anything under
  `datasets/` is staged. Note the leading slash: an unanchored pattern would also match
  `backend/src/anomaly_lab/datasets/`, the adapter package.
- **Channel count is data, never schema.** No constant, enum, column, or UI layout may encode how many
  acquisition channels a dataset has. A 2-channel sample must render and score with no special case.

## Private data — highest priority

- **The private showcase images live outside this repository entirely (ADR-0022).** Never read, open,
  copy, or move them; never create a `privatedata/` directory or a symlink to one, which would put
  them back inside the tree where `git add -A` can reach them. They are referenced in place by
  absolute path. Do not sample them "just to check the format".
- **Never `git add -A` or `git add .`** — stage explicit paths, always.
- **Run `scripts/check-repo-safety.sh` after staging and before any commit or push.** It must exit 0.
- Test fixtures are **small synthetic images (PNG)** generated in code or checked in at trivial size.
  Never a real dataset file, never a `.bmp`.
- **Do not name or describe the showcase dataset's product identity in committed files** (README, code,
  comments, tests, commit messages). Use "showcase dataset" / "circular part".

## Toolchain

- **Python: `uv` only.** `uv run …`, `uv add …`, `uv sync`. Never `pip`, `poetry`, `conda`, or a manually
  activated venv. Backend lives in `backend/`; `uv.lock` is committed.
- **Frontend: `bun` only.** `bun install`, `bun run …`, `bunx …`. Never `npm`, `npx`, `yarn`, or `pnpm`.
  Frontend lives in `frontend/`; `bun.lock` is committed.
- **Tauri-free SPA + FastAPI host.** `frontend/dist` is served directly by FastAPI via `--static-dir`
  (`python -m anomaly_lab.serve`) and proxied in dev via Vite (`/api`, `/ws`). Rust (`cargo`) builds
  `deployment/runner/` (the ONNX Runtime Bundle v3 consumer).
- Compute target is **Apple Silicon / MPS** — no CUDA assumptions.
- All documentation, code comments, and identifiers in **English**.

## Where truth lives

- `docs/architecture/` — **the handbook: how the system works now.** One page per area — `README.md`
  (overview + components), `repository.md`, `domain-model.md`, `import.md`, `methods.md`,
  `annotations.md`, `diagnostics.md`, `jobs.md`, `evaluation.md`, `media.md`, `deployment.md`,
  `frontend.md`, `security.md`. **Read this first.** Use its **canonical entity names
  exactly**: `Dataset`, `Channel`, `Sample`, `Image`, `Split`, `SplitAssignment`, `Experiment`, `Job`,
  `ImageResult`, `SampleResult`, `MetricSet`. Pages carry no status and are **edited freely** when the
  code changes — updating one is part of the change, not a follow-up.
- `docs/roadmap.md` — **what the workbench does today, and what is still open.** Status only; no
  milestone history. Read it before starting work.
- `docs/backlog.md` — the open task list, and nothing that has shipped.
- `docs/measurements.md` — **the numbers that still decide something**: each predeclared gate, its
  protocol and its verdict. Cite it rather than restating a figure.
- `docs/adr/` — **every record is live** (`docs/adr/README.md` is the index). A record
  captures a choice **that had a live alternative**; the bar is *would a competent engineer plausibly
  have chosen otherwise, and would changing it now cost more than a refactor?* A contract detail, a
  helper, or a read path for something already decided is **handbook material, not a new ADR**.
  **Records are edited in place** and carry no changelog, narrative or measured numbers — git holds
  the history, `measurements.md` the figures; only a **reversal** gets a new number that supersedes
  explicitly. A record whose truth has moved into the handbook is **removed**, with
  its citations repointed in the same change (the rules are in `docs/adr/README.md`). Numbers are never reused, so a surviving
  record keeps the number it has always had.
- **Every document says what is true or what was decided, never what happened.** No "used to", no
  milestone tags, no bug stories, no PR narrative — that is what `git log` is for.
- `book/` — the mdBook **user guide** (`book/src/`, built to `site/`).
  Generated pages in `book/src/generated/` are written by `scripts/build-book.py` and never edited by hand.
- When the handbook and a record disagree, the **handbook is right about what the code does** and the
  **record is right about why it was chosen**.
- **The design tokens live in `@vitavision/ui` (ADR-0021)**, not in this repo: colour, type (IBM
  Plex, from `@vitavision/ui/fonts.css`) and radius are defined once for every lab app and
  `frontend/src/styles.css` only imports them (plus `#root` full-viewport sizing). Components name
  `ground`, `surface`, `raised`, `overlay`, `line`, `canvas`, `fg`, `fg-muted`, `fg-subtle`, `signal`,
  `normal`, `defect`, `warn` — **never a raw Tailwind ramp step** like `slate-500` and never a hex literal.
  `oxlint --max-warnings 0` holds it for all of `src/` (`vitavision/tokens-only`, configured in
  `frontend/.oxlintrc.json`), and `frontend/src/uiRules.test.ts` keeps the grep ratchet clean (`api/classPalette.ts`
  and `components/CrashScreen.tsx` carry literal colours by design).

## Current status and working discipline

- **The frontend is a browser-first `@vitavision/workbench` `AppShell` with six focused workspaces**
  (`Data`, `Annotate`, `Train`, `Evaluate`, `Compare`, `Deploy`) backed by a URL-synced Zustand store
  (`src/store/useLabStore.ts`). Primary UI tasks focus on **`object_detection`** and **`anomaly`**;
  segmentation tasks remain registered in the backend behind `ANOMALY_LAB_ENABLE_SEGMENTATION=false`.
- **Ecosystem integration is first-class**:
  - **`object_detection` plugins**: pretrained/fine-tuned DL detectors (`rtdetr_v2`, `torchvision_det`),
    zero-shot text-prompted (`owlv2_zeroshot`), `vision-metrology` classical baselines (`vm_shape_matcher`,
    `vm_blob_detector`), frozen-DINO / colour baselines (`dino_linear_det`, `color_detector`), and optional
    AGPL-3.0 opt-in `ultralytics_yolo` (`--extra yolo`). Every method declares `license` and `license_tier`.
  - **Adapters & export**: `coco_detection`, `yolo_detection` (stdlib YAML), and `vg_survey_scenes` join
    `channel_folders`, `folder_classes`, `csv_table`; COCO JSON / YOLO ZIP export lives at
    `/api/datasets/{id}/export-annotations`. Server-side directory browsing uses `GET /api/fs/list`.
  - **1-/2-stage Sandbox & `vision-guidance` bridge**: `POST /api/sandbox/infer` runs 1-stage or 2-stage
    (Detector → crop → Anomaly) inference via `ResidentWorker`; `POST /api/images/{id}/auto-label` proposes
    boxes; `POST /api/experiments/{id}/export-vg-proposals` exports `vg-scene-proposals/1`;
    `/api/ecosystem/vg/{configure,health,propose}` exposes a live HTTP proposal bridge.
  - **Unified ONNX Bundle v3 (`deployment/runner/`)**: covers both `anomaly` and `object_detection`
    (`boxes` output contract), including `dino_memory` `per_image` portable export, verified cross-language
    with the Rust `ort` runner (`verify` & `infer`).
- **Anomaly & segmentation plugins**: eight anomaly methods ship (`pixel_reference`, `efficientad_custom`,
  `patchcore_anomalib`, `dinomaly_custom`, `glass_anomalib`, `dino_memory`, `subspace_ad`,
  `anomalyvfm_anomalib` — verdicts in `docs/measurements.md`), alongside dormant `few_shot_segmentation`
  (`color_prototype`, `fss_dino`, `proto_seg`, ADR-0040) and `semantic_segmentation` (`color_classifier`,
  `dino_linear_seg`, ADR-0039). Grouped multi-view datasets normalize scores per channel before aggregation
  and support per-sample annotations across channels.
- **Nothing is compared in score units (ADR-0028).** A score has no meaning outside its own run —
  `pixel_reference` operates around 14 and `efficientad_custom` reports its own
  quantile-normalized scale, unrelated to it, on the same data.
  Threshold-independent metrics compare directly; anything threshold-dependent is resolved **per run
  by one shared rule** whose name and resolved value are printed on screen, and a cut carried between
  runs is a *fraction of each range*, never a value. A single slider over a comparison would be
  wrong in a way that looks exactly like being right.
- **A `dl`-gated test file must be named `test_dl_*.py`.** CI's `Backend (dl extra)` job globs exactly
  that, and a file outside the pattern is collected-and-skipped in the torch-free job and run in no
  job at all. A test that is merely *about* a deep method but needs no torch does not take the prefix.
- **Bound a memory-bank method before it runs, not after.** PatchCore's candidate pool is 5.66 GB on a
  full VisA class and its coreset selection is quadratic in that pool, so `plan_bank` resolves both
  caps and prints the footprint before the pass begins. Anything with that shape gets the same
  treatment.
- **A seed has to reach every random stream, and libraries hide some.** Coreset selection in external
  libraries can draw through numpy's global RNG, which `torch.manual_seed` does not touch. When adding a
  method, assert reproducibility in *both* directions — same seed identical, different seed different.
- **Controls come from the `@vitavision/*` packages** of the lab-ui repository — the shared design
  system for every lab app, not a helper extracted from this one; see each package's README for the
  consumer wiring. `@vitavision/workbench` provides `AppShell`, `NavRail`, `SplitPane`,
  `SequenceNavigator`, `FileDrop`, `StatusBar`, `Toaster`, `@vitavision/ui` holds primitives, tokens and
  theme; `@vitavision/forms` `SchemaForm`; `@vitavision/charts` the chart set and series palette;
  `@vitavision/stage2d` `ImageStage`, `ImageLayer`, `HeatmapLayer`, `AreaSet`, `ShapeEditor`, `DraftShape`,
  `StageSurface`, and value planes. Use ui primitives (`Input`, `NumberInput`, `Textarea`, `Select`,
  `SegmentedControl`, `Switch`, `Checkbox`, `Slider`, `Table`, `Dialog`, `ConfirmDialog`, `Tooltip`,
  `InfoHint`, `Disclosure`, `Field`, `Badge`, `CountRun`, `Empty`, `ErrorBox`, `Callout`, `Skeleton`,
  `ToggleChip`, `ReadoutStrip`, `Tabs`) before writing raw HTML elements. A raw `<details>` renders with no
  caret; use `Disclosure`. **A primitive that needs improving is improved upstream in lab-ui**, never
  patched locally.
- **A window shortcut goes through `useHotkeys`, never a bare `keydown` listener.** `frontend/src/hooks/useHotkeys.test.ts`
  pins the guard against text entry, lists, slider/tab navigation, open dialogs, and held modifiers.
- **Use `src/api/notify.ts` (`notifySuccess`, `notifyError`, `notifyInfo`)** around `@vitavision/ui`'s
  `toast({ tone, title })`.
- **Keep effects free of synchronous `setState`**. `oxlint` (`@vitavision/config-oxlint`) enforces React
  Compiler rules (`react/set-state-in-effect`, `react/refs`, `react/no-unstable-nested-components`) and
  TypeScript strictness with `--max-warnings 0`; derive UI defaults during render and hoist table columns
  to module scope.
- **A method or adapter option needs no frontend work, and that now holds for every pydantic shape.**
  `enum` is read before `type` and `$ref` is resolved through `$defs`, so `Literal` and `StrEnum`
  both become pickers and numeric bounds reach the control. If a new option still needs a change in
  `SchemaForm.tsx`, that is a finding about the schema-to-control mapping, not a place to
  special-case.
- **An empty control means unset, and that contract is load-bearing.** `toOptions` sends nothing for
  a field nobody touched, so a default is defined in Python alone. A segmented control highlights
  the *effective* value and stores `""` when that is the schema default; a select carries an
  explicit `Default · <value>` entry. Do not "fix" this by pre-filling.
- **The schema is one initial script until a catalogue is worth keeping (ADR-0004).** A schema change
  rewrites that script in place; a catalogue written under another version is refused at startup with
  a message telling the user to delete it, never migrated. Numbered migrations begin only when the
  owner declares a catalogue worth keeping.
- **Regenerate `frontend/src/api/generated.ts`** with `scripts/gen-api-types.sh` after any API change; CI
  fails on a stale file.
- **Take work from `docs/backlog.md`, and finish what is open before starting what is new.** The
  roadmap says what stands today and what is still missing; the backlog says what to do about it.
- **A new job kind costs one entry** in `jobs/handlers.py` and one handler function. The queue, the
  JSON-lines protocol, cancellation, log tee-ing and WebSocket fan-out are kind-agnostic; if a new kind
  needs a change in any of them, that is a finding about the boundary.
- **A worker's result travels as one JSON line, and a handler tested in-process never proves it.**
  `split_output` flushes an unterminated fragment so no library can wedge the queue, and candidate events
  use `MAX_EVENT_BYTES` to avoid mid-line truncation. Keep job results compact (never scaling with dataset
  size) and verify real subprocess IPC round-trips.
- **A new method costs one entry** in `models/registry.py` and one module implementing `AnomalyModel`
  (ADR-0007). It must not need a route, a schema, or a line of TypeScript — the method picker and every
  configuration form are generated from the plugin's own JSON Schema. Keep heavy imports *inside* the
  plugin's functions: the registry is lazy so that opening the method picker does not cost three seconds
  of torch, and that only holds if every module cooperates.
- **Every method loads its pixels through `models/preprocessing.load_array`.** Preprocessing is
  configuration of the *experiment*, not of the model. A method that decodes an image any other way makes
  every comparison against it partly a measurement of its resize.
- **A metric that could not be computed is `None`, and renders as a dash.** Never 0.0. A subset with no
  defects has no ROC-AUC; a fabricated number on a results screen is worse than a visible gap.
- **Bound anything whose cost is linear in the dataset and whose value is not — and say what was
  dropped.** Reference-image counts, quantile-fit samples, per-image diagnostics. Use
  `models.base.evenly_spaced`, never the first N, and log the cap. A silent truncation reads as "this is
  all there was".
- **The deep-learning dependencies live behind the optional `dl` extra.** `pixel_reference`, the whole
  evaluation layer and every test but the `dl`-gated ones must work without torch installed. CI has
  **two** backend jobs for exactly this: `Backend` installs without the extra and is what *measures*
  the torch-free boundary, and `Backend (dl extra)` runs the `test_dl_*.py` files. Run the MPS smoke
  test (`scripts/mps-smoke-test.py`) before trusting the accelerator, and before writing wrapper code
  against a new library (ADR-0029) — it has already paid for itself once.
- **Type-check with bare `uv run mypy`, never `mypy --strict src`.** `pyproject` sets
  `files = ["src", "tests"]`; checking only `src` is how five type errors in a test file reached CI.
- **Exactly one resident inference worker may exist, and a lock is what keeps it off the device
  (ADR-0026).** `ResidentWorker.evict` and a request take the same lock, and `JobQueue` awaits
  `before_spawn` before it starts a worker. A job may therefore be delayed by one in-flight request —
  that delay *is* the guarantee, so the hook must not be made non-blocking. Wiring stays in
  `api/app.py`: the queue must never import the resident.
- **`tests/test_showcase_import.py` runs against the private tree only when
  `ANOMALY_LAB_SHOWCASE_ROOT` is set**, and is skipped everywhere else. It contains no path and no
  directory name; keep it that way.
- **An adapter's JSON Schema drives its import form** — no adapter needs frontend work. Adding an option
  means adding a pydantic field with a `description`; the form renders it, and a field whose default is
  empty is shown while one with a working default is folded away. If a new option needs a change in
  `SchemaForm.tsx`, that is a finding about the schema-to-control mapping, not a place to special-case.
- **Keep the vertical slice honest (ADR-0007).** Adding or changing a method means adding a module and a
  registry entry. If a change for a new method leaks into the jobs, evaluation, results, or UI layers, the
  plugin boundary is wrong — fix the boundary, not the caller.
- **`AGENTS.md` is this file's twin for Codex.** They differ only in the first three lines. A change
  to one of them belongs in both, in the same commit; guidance that holds for one agent and not the
  other does not exist here.
- **Repeatable procedures are project skills in `.claude/skills/`** (Codex reads the same files
  through the `.agents/skills` symlink): `safe-commit` before every commit or push,
  `add-method-plugin` for any new or reworked method, `add-task-type` for segmentation, detection or
  any other task beside anomaly (ADR-0039), `lab-visual-pass` after any change a person would see. A procedure that has to be remembered twice belongs there, not in a message.
- **The UI rules a grep can hold are a ratchet**, `frontend/src/uiRules.test.ts`: raw tables, hex
  colours, ramp steps, bare controls, bare `keydown` listeners, a `<Button>` inside a `<Link>`. Its
  `KNOWN` list is today's debt; lowering a count is part of the fix, and raising one is never it.
- Prefer the smallest change that satisfies the task criteria. Small, understandable
  architecture beats premature generality.
