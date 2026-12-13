# Inference, evaluation, and comparison

## Task-specific evaluation

The **Evaluate** workspace adapts automatically to the selected run's task:

- **Object detection**: reports `mAP@50:95` (`ap`), `mAP@50` (`ap50`), `F1` at the F1-optimal confidence cut
  (IoU ≥ 0.5), `Recall`, median inference latency, per-sample hit/miss/FP outcomes, and side-by-side ground
  truth vs predicted box overlays on the image stage.
- **Anomaly detection**: reports Sample ROC-AUC, Pixel ROC-AUC, `F1` at the resolved operating point, AU-PRO,
  median inference latency, per-sample localization verdicts, and interactive anomaly heatmaps overlaid on
  the source image.

Raw numeric maps and predicted boxes are persisted per scored subset (`test`, `val`, `train`). Adjusting the
display cut or heatmap opacity in the UI updates visual inspection interactively without mutating stored
metrics.

## Operating points and threshold-independent metrics

Threshold-independent metrics (AUROC, PR-AUC, AU-PRO, `mAP@50:95`) integrate across thresholds and compare
directly across models on the same split. Threshold-dependent verdicts (`F1`, precision, recall, confusion
outcomes) always resolve per run under an explicit rule printed in the KPI strip.

Anomaly runs also provide an interactive run-local threshold slider calibrated strictly in that run's own
score units.

## Inspecting mistakes

Toggle **Mistakes only** in **Evaluate** to focus on false positives, false negatives, and missed/spurious
detections. Use the sample list to step through problem cases with full image, box, and heatmap inspection.

## Comparing multiple runs

In the **Compare** workspace:

1. Select **Detection** or **Anomaly**, choose the split and subset, and check two or more scored runs.
2. Read the side-by-side metric table and accuracy-vs-latency scatter plot.
3. For anomaly runs, inspect the disagreement sample list alongside synchronized pan/zoom image stages for
   every selected run.

Never subtract or pool raw anomaly scores across different methods—their scales are independent. Always compare
threshold-free rankings or per-run operating rules on the exact same split. See
[Interpreting metrics](metrics.md) for metric definitions and caveats.
