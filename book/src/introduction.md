# Visual Anomaly Lab — Smart Vision Lab

Visual Anomaly Lab is a local browser-first workbench for answering a practical question: **which object
detection or anomaly detection approach works best on these images, under one reproducible protocol?**

It imports image datasets (folders, CSV tables, COCO, YOLO, and `vg-survey-scenes/1`), provides source-frame
annotation with one-click Auto-Labeling, prepares deterministic object regions, trains deep-learning and
classical metrology methods, evaluates and compares them fairly, runs interactive 1- and 2-stage sandbox
pipelines, exports verified ONNX Bundle v3 packages for a Rust runtime, and bridges proposals to
`vision-guidance`.

Everything runs locally on your machine. Source images remain in place; the catalogue stores paths and
derived artifacts locally. There are no accounts, cloud services, or telemetry.

![Scored samples filtered to mistakes](images/gallery.jpg)

## Core workflow

1. **Data** — Register VisA/PKU-Market-PCB or import your own folder tree, COCO JSON, or YOLO dataset.
   Browse grouped multi-view images and triage anomaly labels.
2. **Annotate** — Draw bounding boxes, accept zero-shot or detector Auto-Label proposals, and export COCO or
   YOLO archives.
3. **Train** — Create an object detection or anomaly detection run on a preset or custom split and monitor live
   training metrics.
4. **Evaluate** — Inspect `mAP`, `F1`, AUROC, PRO, ROC/PR curves, histograms, and filter directly to mistakes.
5. **Compare** — Compare multiple runs on the same dataset and split side by side.
6. **Deploy** — Test 1-stage or 2-stage (Detector → crop → Anomaly) inference live in the sandbox, export
   verified ONNX Bundle v3 packages for the Rust runner, and connect offline or live `vision-guidance`
   bridges.

## What “universal” means here

The workbench does not assume a fixed product shape, channel count, defect vocabulary, or folder layout. A
logical `Sample` may contain one or many `Image` views; channel names are data, never schema. Import,
annotation, deep methods, classical metrology detectors, evaluation, and deployment remain dataset-agnostic.

## Reading this guide

- Start with [Quick start](quick-start.md) to launch the app and run your first detection or anomaly workflow.
- Follow [A new dataset, end to end](new-dataset.md) for a step-by-step protocol on your own images.
- Check [Supported methods](generated/methods.md) and [Choosing a method](model-selection.md) to pick the
  right model family.
- Read [Portable ONNX deployment](deployment.md) before exporting bundles for hardware runtime integration.
