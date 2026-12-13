# Quick start

## Requirements

- [uv](https://docs.astral.sh/uv/) for Python dependencies
- [Bun](https://bun.sh/) for the React web interface
- [Rust](https://rustup.rs/) for the ONNX Runtime deployment runner (`deployment/runner/`)

Clone and launch the web application:

```bash
git clone https://github.com/VitalyVorobyev/visual-anomaly-lab.git
cd visual-anomaly-lab
uv sync --directory backend --extra dl
bun install --cwd frontend
./scripts/run-lab.sh
```

Open `http://127.0.0.1:8000` in your browser. Interactive API documentation is at
`http://127.0.0.1:8000/docs`.

Optional extras:

- Omit `--extra dl` for a lightweight torch-free install (`pixel_reference`, `vm_*`, annotation,
  evaluation, comparison, and the web UI all work).
- Install `--extra metrology` (or `vision-metrology`) to enable classical shape/blob baselines
  (`vm_shape_matcher`, `vm_blob_detector`).
- Add `--extra yolo` only when opting into AGPL-3.0 `ultralytics_yolo`.

## 1. Import or register a dataset

Download [VisA](https://github.com/amazon-science/spot-diff) into `datasets/VisA/` or use your own
folder, COCO, or YOLO dataset.

1. Open the **Data** workspace (or click **Import** in the top bar).
2. Browse local folders directly with the server-side folder browser, pick an adapter (`folder_classes`,
   `channel_folders`, `csv_table`, `coco_detection`, `yolo_detection`, or `vg_survey_scenes`), review the
   scanned manifest and warnings, and click **Commit Dataset**.
3. If you placed a public pack under `datasets/`, use the **Register Public Pack** button in **Data**.

## 2. Annotate and triage labels

- In **Data**, browse multi-view samples, switch channels, and assign `normal` / `defect` / `unlabeled`
  labels using hotkeys (`n`, `d`, `u`) or toolbar buttons.
- In **Annotate**, draw bounding boxes (`B`) or adjust existing boxes (`V`), run **Auto-Label** (`owlv2`
  zero-shot prompts or a scored detector), review proposals before accepting, and save/complete revisions
  (`C`). Export annotations as COCO JSON or YOLO ZIP at any time.

## 3. Train your first baseline

1. Open the **Train** workspace and click **New Run**.
2. Pick the task (**Object Detection** or **Anomaly Detection**).
3. Use a 1-click preset in the split bar (`Normal-only Train` for anomaly, `Stratified by Class` for
   detection) if no split exists yet.
4. Pick a starter method (`pixel_reference` or `dino_memory` for anomaly; `rtdetr_v2`, `torchvision_det`,
   or `vm_shape_matcher` for detection), leave default fields blank to use recommended Python defaults, and
   click **Train & Score**.

## 4. Evaluate and compare

- Open **Evaluate** to inspect `mAP` / `F1` / `Recall` (detection) or Sample AUROC / Pixel AUROC / AU-PRO
  (anomaly), toggle **Mistakes only**, adjust the run-local threshold slider, and inspect overlays.
- Train a second method on the same split, then open **Compare** to benchmark both side by side without
  mixing incompatible score scales.

## 5. Sandbox test & export ONNX Bundle v3

Open **Deploy**:

- In **Sandbox**, drop a test image (or pick a catalog frame) to run live 1-stage or 2-stage (**Detector →
  crop → Anomaly**) inference.
- In **Export & Ecosystem**, export a verified ONNX Bundle v3 package and verify it with the Rust runner:

```bash
cargo build --release --manifest-path deployment/runner/Cargo.toml
deployment/runner/target/release/anomaly-lab-runner verify /path/to/exports/onnx-.../
```

## Resetting local state

Catalogue metadata and derived artifacts live under `data/` (or `ANOMALY_LAB_DATA_DIR`). Source images
are never copied there. Stop the server and remove `data/` when you intentionally want a clean workspace.
