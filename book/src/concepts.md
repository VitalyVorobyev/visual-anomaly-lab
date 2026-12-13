# Core concepts

The workspace organizes every visual inspection project around a consistent hierarchy:

| Concept | Meaning |
| --- | --- |
| `Dataset` | One inspection collection and its source provenance. |
| `Sample` | One physical or logical unit that stays together across train/val/test splits. |
| `Image` | One view or channel belonging to a sample (channel count is data, never fixed). |
| `Split` | An immutable, seeded or imported assignment of samples into subsets. |
| `RegionProfile` | A versioned source-to-prepared crop/padding transform for the dataset. |
| `Experiment` | Dataset + split + task + method + method configuration + preprocessing + pinned region revision. |
| `Job` | One asynchronous import, preparation, training, inference, or export run. |
| `Result` | Predicted boxes (`object_detection`) or anomaly scores and spatial maps (`anomaly`). |

## Labels, annotations, and predictions are distinct

- **Sample labels** (`normal`, `defect`, `unlabeled`) record image-level anomaly truth.
- **Bounding-box / mask annotations** record *where* defects or objects sit in source-frame pixel
  coordinates.
- **Model predictions** are outputs of a single experiment. Editing an annotation or sliding the display
  threshold never overwrites past model results.

## Source frame and prepared frame

Annotations belong to the immutable source image. Models receive a fixed prepared tensor whose size and
padding come from the pinned region profile and preprocessing configuration. Both predicted boxes and raw
anomaly maps are projected back into source-frame coordinates for display, evaluation, and comparison.

## One-class vs supervised training

- **Anomaly detection** learns normal appearance exclusively from `normal` training samples; defective
  samples belong strictly in `val` and `test`.
- **Object detection** learns from completed bounding-box revisions across classes using `class_stratified`
  or `imported` splits.

## Scores belong to their own run

Anomaly scores have arbitrary scales across methods (`pixel_reference` around 14 vs neural models in `[0, 1]`
or quantile-normalized ranges). Compare threshold-independent rankings (`AUROC`, `PR-AUC`, `AU-PRO`,
`mAP@50:95`) or resolve per-run operating points independently rather than mixing raw score thresholds.
