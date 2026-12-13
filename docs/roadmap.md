# Roadmap

Where the Smart Vision Lab stands today, and what remains open. Task-level detail is in
[backlog.md](backlog.md); how any of it works is in the [handbook](architecture/README.md); why it is shaped
that way is in the [decision records](adr/README.md).

Sizing is honest, not aspirational: one developer plus coding agent on an Apple Silicon Mac, evenings and
weekends.

## What it does today

`visual-anomaly-lab` runs as a browser-first workbench served directly by FastAPI (or Vite dev proxy) with
six focused workspaces (`Data`, `Annotate`, `Train`, `Evaluate`, `Compare`, `Deploy`) built on `@vitavision/*`
and deeply integrated with `vision-guidance`, `vision-metrology`, and `lab-ui`.

- **Import & manage datasets** via pluggable adapters — `channel_folders`, `folder_classes`, `csv_table`,
  `coco_detection`, `yolo_detection`, `vg_survey_scenes` (`vg-survey-scenes/1`), and server-side `/api/fs/list`
  directory browsing — or register public benchmarks (`VisA`, `GKN`, `PKU-Market-PCB`, `FSS-1000`) atomically.
  Imported detection boxes materialize directly as initial completed annotation revisions, and annotated
  datasets export to COCO JSON or YOLO ZIP (`GET /api/datasets/{id}/export-annotations`).
- **Browse & annotate in `@vitavision/stage2d`**: inspect grouped multi-view parts, truth boxes/regions and
  anomaly verdicts; draw/edit source-frame bounding boxes (`StageSurface`, `DraftShape`, `ShapeEditor`) with
  optimistic ETag drafts and immutable revisions; request 1-click Auto-Label proposals
  (`POST /api/images/{id}/auto-label`) powered by zero-shot OWLv2 prompts or any scored object detector.
- **Train & evaluate object detection** end to end: pretrained/fine-tuned DL detectors (`rtdetr_v2`,
  `torchvision_det`), zero-shot text-prompted detection (`owlv2_zeroshot`), `vision-metrology` classical
  baselines (`vm_shape_matcher`, `vm_blob_detector`), frozen-DINO/colour baselines (`dino_linear_det`,
  `color_detector`), and optional AGPL-3.0 opt-in `ultralytics_yolo` (`--extra yolo`), with `license` and
  `license_tier` provenance surfaced on every method card.
- **Train & evaluate anomaly detection** across eight methods: `pixel_reference` (numpy floor),
  `efficientad_custom`, `patchcore_anomalib`, `dinomaly_custom`, `glass_anomalib`, `dino_memory`,
  `subspace_ad`, and zero-shot `anomalyvfm_anomalib` ([measurements.md](measurements.md)).
- **Compare runs side by side** on the same split under ADR-0028 (no raw score mixing), with accuracy vs
  latency scatter charts and synchronized `StageCanvas` disagreement panes.
- **Deploy, test in sandbox & bridge to `vision-guidance`**:
  - Run live 1-stage or 2-stage (**Detector → crop → Anomaly**) inference on arbitrary frames via
    `POST /api/sandbox/infer` without polluting DB results.
  - Export **Unified ONNX Bundle v3** packages for both anomaly and object detection runs (`rtdetr_v2`,
    `torchvision_det`, `ultralytics_yolo`, `dino_memory` `per_image`, `dinomaly_custom`, `efficientad_custom`,
    `patchcore_anomalib`, `glass_anomalib`, `pixel_reference`) and verify/execute them with the cross-language
    Rust `ort` runner (`deployment/runner/`).
  - Export offline `vg-scene-proposals/1` files (`POST /api/experiments/{id}/export-vg-proposals`) or bind
    a trained detector / OWLv2 to the live `POST /api/ecosystem/vg/propose` HTTP bridge for `vision-guidance`.

## Open

- **Promotion gates for the new detection plugins**: record predeclared public benchmark gates (COCO/PCB/VisA)
  for `rtdetr_v2`, `torchvision_det`, `owlv2_zeroshot`, `vm_shape_matcher`, and `vm_blob_detector` in
  [measurements.md](measurements.md) before promoting defaults beyond experimental.
- **UI & workflow polish**: see [backlog.md](backlog.md) for few-shot/segmentation cleanup (gated off by default
  behind `ANOMALY_LAB_ENABLE_SEGMENTATION`), thumbnail truth zoom, and method-level ablations.
- **Few-shot & semantic segmentation** (ADR-0039, ADR-0040): backend seams and methods (`proto_seg`, `fss_dino`,
  `color_prototype`, `dino_linear_seg`, `color_classifier`) remain intact behind
  `ANOMALY_LAB_ENABLE_SEGMENTATION=false` so regression gates continue to run while the primary UI stays
  focused on detection and anomaly workflows.

## Deliberately not built

`classical_circular` — a circle-fit, polar-transform baseline that would exploit the showcase dataset's
geometry. The universal goal is served by `pixel_reference` and `vision-metrology` dataset-agnostic detectors
instead.
