# Interpreting metrics

Metrics answer different questions depending on the task. Always inspect sample-level failures alongside
aggregate numbers.

## Object detection metrics

- **`mAP@50:95` (`ap`)**: mean Average Precision across IoU thresholds `0.50` to `0.95` (headline metric for
  box placement accuracy).
- **`mAP@50` (`ap50`)**: mean Average Precision at IoU ≥ `0.50` (object presence with looser localization).
- **`F1 @ cut` and `Recall`**: evaluated at the F1-optimal confidence cut (IoU ≥ `0.50`) resolved per
  subset.

## Anomaly ranking metrics

- **Image/Sample ROC-AUC**: probability that a randomly chosen defect ranks above a normal part (insensitive
  to prevalence).
- **Image/Sample PR-AUC**: precision–recall area; more informative when defects are rare.
- **Pixel ROC-AUC**: pixel-level ranking over source-frame ground-truth masks.
- **AU-PRO**: per-region overlap integrated under bounded false-positive rates, giving small connected
  defects equal weight.

## Threshold-dependent verdicts

Precision, recall, F1, and hit/miss/FP outcomes depend on a concrete operating threshold. **Evaluate** prints
both the selection rule and resolved cut value, ensuring test metrics are interpreted transparently.

## Seeds and resource footprint

A single run reflects one seed and one split. When evaluating stochastic deep training runs, compare median
inference latency alongside accuracy and verify on at least one holdout subset before exporting for
deployment. See [Public benchmarks](generated/benchmarks.md) for reference protocol measurements.
