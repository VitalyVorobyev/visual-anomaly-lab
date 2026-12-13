# Experiments and jobs

An experiment freezes dataset, split, task (`object_detection` or `anomaly`), method configuration,
preprocessing geometry, and region profile so every result remains reproducible.

## Creating and configuring runs

Open **Train → New Run** inside the active dataset:

- Choose **Object Detection** or **Anomaly Detection**.
- Select an existing split or create a 1-click preset (`Stratified by Class` or `Normal-only Train`).
- Pick a method from the grid (`MethodCard` displays task compatibility, availability, and licence tier).
- Leave hyperparameter fields blank to use the method's defaults, or expand **Run Name & Preprocessing
  Size** to customize naming and resolution.

## Background execution

Scan, training, inference, and ONNX export tasks execute as cancellable background jobs with streamed logs
and live metric plots over WebSocket. Training and scoring are sequential so a failed pass never leaves
incomplete results looking ready.

## Resuming and managing runs

Methods with iterative optimizers (`efficientad_custom`, `dinomaly_custom`, `glass_anomalib`, `rtdetr_v2`,
`torchvision_det`, `ultralytics_yolo`) support exact continuation across checkpoints. Memory-bank and
classical methods fit in a single pass. Deleting an experiment removes its checkpoints, maps, logs, and
exports after confirmation while preserving the underlying dataset and annotations.
