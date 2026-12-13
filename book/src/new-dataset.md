# A new dataset, end to end

Follow this workflow when approaching a new inspection or robot-guidance problem.

## 1. Define the unit of independence

Decide what constitutes one `Sample` before importing. Every view of the same physical part (brightfield,
darkfield, dome, top/side) should belong to **one sample** so views of the same part never leak across train
and test subsets.

## 2. Import without modifying source files

Open **Import** (or **Data**) and select the adapter matching your layout:

- `coco_detection` or `yolo_detection` for labeled bounding-box datasets (initial box revisions materialize
  on commit);
- `vg_survey_scenes` for `vg-survey-scenes/1` captures;
- `csv_table` when a CSV defines paths, labels, channels, masks, or subsets;
- `folder_classes` for normal / defect / unlabeled directory trees;
- `channel_folders` when filenames align multiple channel folders into one part.

Scan first, review warnings (missing views, duplicate hashes, unreadable files), and commit.

## 3. Verify and complete truth

- For **object detection**, open **Annotate** to verify imported boxes or draw missing ones (`B`), optionally
  bootstrapping boxes via **Auto-Label** (`owlv2` prompts or a scored detector). Click **Complete (`C`)** to
  freeze revisions.
- For **anomaly detection**, open **Data** and inspect sample labels (`n` normal, `d` defect, `u` unlabeled)
  and multi-channel views.

## 4. Create a split and train a baseline ladder

In **Train → New Run**, generate a preset split (or keep an imported split) and progress from fast
baselines to higher-capacity models on the **exact same split**:

- **Object detection**: `vm_shape_matcher` / `vm_blob_detector` or `owlv2_zeroshot` → `rtdetr_v2` /
  `torchvision_det`.
- **Anomaly detection**: `pixel_reference` → `dino_memory` (`global_knn`) / `subspace_ad` →
  `patchcore_anomalib` / `efficientad_custom` / `dinomaly_custom`.

## 5. Inspect mistakes and compare runs

In **Evaluate**, toggle **Mistakes only** to audit false positives, missed defects, and localization alignment
per channel before tuning hyperparameters. Then use **Compare** to inspect metrics and latency-vs-accuracy
trade-offs across runs on the same split.

## 6. Test in the Sandbox and deploy

Open **Deploy** to run uploaded or catalog frames through a 1-stage model or 2-stage **Detector → crop →
Anomaly** pipeline. Export a verified **ONNX Bundle v3**, verify it with `anomaly-lab-runner verify`, or
connect predictions directly to `vision-guidance`.
