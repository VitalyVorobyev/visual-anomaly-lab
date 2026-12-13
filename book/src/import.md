# Import and registration

Import works in two explicit phases: **scan proposes a manifest; commit persists it**. Source directories
are always read in place and never copied or modified.

## Supported layouts

| Adapter | When to use it |
| --- | --- |
| `folder_classes` | Images arranged in normal / defect / unlabeled subdirectories, with optional masks. |
| `channel_folders` | Grouped multi-view parts where each illumination or camera angle sits in its own channel folder matched by stem. |
| `csv_table` | CSV manifests mapping image paths, labels, channels, masks, and published subsets (`train` / `val` / `test`). |
| `coco_detection` | COCO JSON object detection datasets (`instances_*.json` or `_annotations.coco.json`), importing boxes as initial completed revisions and optional subset folders. |
| `yolo_detection` | YOLO / Ultralytics directories (`data.yaml` + normalized `<stem>.txt` labels), denormalized to source pixel boxes on commit. |
| `vg_survey_scenes` | `vision-guidance` `vg-survey-scenes/1` survey frames. |

## Scanning and reviewing

1. Click **Import** in the top header bar to open the Import Drawer.
2. Browse server directories using the built-in folder browser, set the dataset name, and choose an adapter.
3. Configure any adapter options (generated directly from the adapter schema) and click **Scan Folder**.
4. Inspect sample counts, image counts, and warnings (unreadable files, duplicate hashes, variable channel
   counts, unrecognized channels). Acknowledge warnings when present.
5. Click **Commit Dataset** to write the dataset and any imported bounding boxes into the catalogue.

## Public benchmarks

Complete packs under the top-level `datasets/` folder (VisA, GKN, PKU-Market-PCB, FSS-1000) appear in
**Data** for 1-click registration using official splits and ground-truth annotations.

## Verification, export, and deletion

- **Annotation export**: export completed bounding-box annotations back out as COCO JSON or a YOLO ZIP
  archive from the **Annotate** or **Deploy** workspaces.
- **Deleting a dataset**: removes catalogue records, annotations, splits, and derived experiment artifacts
  after confirmation. It never deletes your source images on disk.
