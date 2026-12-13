# Visual Anomaly Lab — Smart Vision Lab

**A browser-first workbench for Object Detection and Anomaly Detection.** Import image datasets, annotate
bounding boxes with zero-shot or trained auto-labeling, train deep-learning and classical baselines side by
side, test 1- and 2-stage pipelines live, export verified ONNX Bundle v3 packages, and connect directly to
`vision-guidance` and `vision-metrology`.

Everything runs locally on your machine. There are no accounts, cloud services, or telemetry. Source images
remain in place and are never copied into the application database.

![Scored samples filtered to mistakes](book/src/images/gallery.jpg)

## Quick start

Install [uv](https://docs.astral.sh/uv/), [Bun](https://bun.sh/), and [Rust](https://rustup.rs/) (for the
ONNX runtime runner), then launch the web app:

```bash
git clone https://github.com/VitalyVorobyev/visual-anomaly-lab.git
cd visual-anomaly-lab
uv sync --directory backend --extra dl
bun install --cwd frontend
./scripts/run-lab.sh
```

Open <http://127.0.0.1:8000>. Interactive API documentation is available at <http://127.0.0.1:8000/docs>.

Optional extras:

- Omit `--extra dl` for a lightweight torch-free installation (`pixel_reference`, `vm_*`, annotation,
  evaluation, comparison, and the web UI all work).
- Install `--extra metrology` (or `vision-metrology`) for classical geometric and blob detectors
  (`vm_shape_matcher`, `vm_blob_detector`).
- Add `--extra yolo` if you explicitly choose to enable AGPL-3.0 `ultralytics_yolo` support.

## Six workspaces

1. **Data** — Browse local folders (`/api/fs/list`) or register public benchmarks; import folder trees,
   `csv_table`, `coco_detection`, `yolo_detection`, or `vg_survey_scenes` (`vg-survey-scenes/1`); inspect
   grouped multi-view captures, bounding boxes, and masks; triage normal/defect labels (`n` / `d` / `u`).
2. **Annotate** — Draw and edit source-frame boxes with `@vitavision/stage2d`; generate one-click
   proposals with Auto-Label (zero-shot `owlv2_zeroshot` prompts or any scored detector); export COCO JSON or
   YOLO ZIP archives.
3. **Train** — Configure `object_detection` or `anomaly` runs on 1-click presets (`normal_only_train`,
   `class_stratified`) or custom splits; monitor live logs and training metric curves.
4. **Evaluate** — Inspect `mAP@50:95` / `mAP@50` / F1 / Recall for detection or Sample AUROC / Pixel AUROC /
   PRO / Score Histograms for anomaly; filter to mistakes and inspect overlays frame by frame.
5. **Compare** — Benchmark multiple runs of the same split and task side by side, inspect latency vs.
   accuracy trade-offs, and compare synchronized image views on disagreement samples.
6. **Deploy** — Test uploaded or catalog frames live in a 1-stage or 2-stage (**Detector → crop →
   Anomaly**) sandbox, export verified Unified ONNX Bundle v3 packages for the Rust `ort` runner, export
   `vg-scene-proposals/1` files, or bind a live HTTP proposal endpoint for `vision-guidance`.

![One sample with prediction and ground truth](book/src/images/sample.jpg)

## Included methods

| Task | Family | Methods | License tier |
| --- | --- | --- | --- |
| **Object detection** | Transformer detector | `rtdetr_v2` | Apache-2.0 |
| | Feature-pyramid detectors | `torchvision_det` (Faster R-CNN / FCOS / RetinaNet / SSDlite) | BSD-3-Clause |
| | Zero-shot prompt detector | `owlv2_zeroshot` | Apache-2.0 |
| | Classical metrology | `vm_shape_matcher`, `vm_blob_detector` (`vision-metrology`) | MIT |
| | Frozen-DINO / colour baselines | `dino_linear_det`, `color_detector` | Apache-2.0 |
| | Optional YOLO | `ultralytics_yolo` (`--extra yolo`) | AGPL-3.0 opt-in |
| **Anomaly detection** | Statistical floor | `pixel_reference` | MIT |
| | Student–teacher distillation | `efficientad_custom` | MIT |
| | Coreset memory bank | `patchcore_anomalib` | Apache-2.0 |
| | Transformer reconstruction | `dinomaly_custom` | MIT / Apache-2.0 |
| | Frozen DINO patch memory / PCA | `dino_memory`, `subspace_ad` | Apache-2.0 |
| | Learned anomaly synthesis | `glass_anomalib` | Apache-2.0 |
| | Zero-shot foundation model | `anomalyvfm_anomalib` | Apache-2.0 |

See the [Method Catalogue](book/src/generated/methods.md) and [Choosing a Method](book/src/model-selection.md)
for configuration guidance and export capabilities.

## Portable deployment & ecosystem

- **Verified ONNX Bundle v3**: Both anomaly runs (`dinomaly_custom`, `efficientad_custom`, `patchcore_anomalib`,
  `glass_anomalib`, `dino_memory` `per_image`, `pixel_reference`) and detection runs (`rtdetr_v2`,
  `torchvision_det`, `ultralytics_yolo`) export static batch-one ONNX models paired with checksummed
  fixtures and parity tolerances verified by the Rust runner (`deployment/runner/`):

  ```bash
  cargo build --release --manifest-path deployment/runner/Cargo.toml
  deployment/runner/target/release/anomaly-lab-runner verify /path/to/exports/onnx-...
  ```

- **`vision-guidance` bridge**: Export offline proposals (`POST /api/experiments/{id}/export-vg-proposals`)
  or bind a detector / zero-shot OWLv2 model to the live HTTP bridge (`POST /api/ecosystem/vg/propose`).
- **COCO & YOLO interchange**: Import and export detection datasets directly as COCO JSON or YOLO archives.

## Public reference datasets

Place datasets under the top-level `datasets/` directory to enable 1-click registration from the Data
workspace:

- [VisA](https://github.com/amazon-science/spot-diff) — 12 industrial object classes with official splits
  and pixel masks (CC BY 4.0).
- [GKN Blade Surface Defect Dataset](https://doi.org/10.17632/3bh998k78g.1) — blade surface images (CC BY 4.0).
- [MVTec-AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) — 15 classes (CC BY-NC-SA 4.0,
  non-commercial use only).
- [FSS-1000](https://github.com/HKUSTCV/FSS-1000) — object segmentation panel (`datasets/FSS-1000/fewshot_data/`).
- [PKU-Market-PCB](https://robotics.pkusz.edu.cn/resources/datasetENG/) — PCB defect detection boxes
  (`datasets/PKU-PCB/PCB_DATASET/`).

## User guide

Read the complete walkthrough in the **[Smart Vision Lab User Guide](book/src/introduction.md)**, starting
with [Quick start](book/src/quick-start.md) and [A new dataset, end to end](book/src/new-dataset.md), or
build it locally with `mdbook build book`.

## Scope & credits

Visual Anomaly Lab is an experimentation and validation workbench rather than an automated reject controller;
production deployment should start from a verified ONNX Bundle v3 package and validate target execution
providers and source geometry end to end. Model implementations build on the linked papers and upstream
open-source libraries under their respective licences; optional DINOv3 weights require approving the
model card terms on Hugging Face.
