# Portable deployment & ecosystem bridges

Verified **ONNX Bundle v3** packages unify deployment for both **anomaly detection** and **object detection**,
paired with checksummed fixtures and a standalone Rust consumer.

## Exporting a Bundle v3 from Deploy

Open **Deploy → Export & Ecosystem**, select a trained run that supports ONNX export (`rtdetr_v2`,
`torchvision_det`, `ultralytics_yolo`, `dinomaly_custom`, `efficientad_custom`, `patchcore_anomalib`,
`glass_anomalib`, `dino_memory` in `per_image` mode, or `pixel_reference`), and click **Export Verified
ONNX Bundle**.

Every export job runs deterministic verification before publishing:

1. Exports a static batch-one `model.onnx` with experiment preprocessing geometry frozen.
2. Generates a synthetic prepared input tensor (`fixture/input.f32`).
3. Compares Python reference outputs against ONNX Runtime (`CPUExecutionProvider`): anomaly map/score parity
   for anomaly bundles (`fixture/expected-map.f32`) or decoded `boxes`/`scores`/`labels` parity for object
   detection bundles (`fixture/expected-boxes.json`).
4. Records SHA-256 digests for all payloads in `manifest.json` (`format_version: 3`) and publishes atomically.

## Running the Rust reference consumer

Build and run the bundled Rust consumer against any exported bundle directory:

```bash
cargo build --release --manifest-path deployment/runner/Cargo.toml
RUNNER=deployment/runner/target/release/anomaly-lab-runner

# Verify payload hashes and fixture parity
$RUNNER verify /path/to/exports/onnx-.../

# Execute inference on a prepared float32 NCHW tensor
$RUNNER infer /path/to/exports/onnx-.../ /path/to/prepared-input.f32
```

For anomaly bundles, `infer` emits score, verdict, latency, and optional raw map output; for object detection
bundles (`output_contract: "boxes"`), it applies confidence filtering and per-class NMS using the manifest's
class list and emits structured JSON detections.

The reference runner defaults to CPU as a portable conformance baseline. Target deployments using CoreML,
OpenVINO, TensorRT, or CUDA should always run `verify` on the target hardware after changing execution
providers.

## 1-Stage and 2-Stage Interactive Sandbox

In **Deploy → Sandbox**:

- Choose a **Stage 1** model (either a detector or an anomaly model) and optionally a **Stage 2** anomaly
  model to build a **Detector → crop → Anomaly** cascade.
- Drop any local image file onto `FileDrop` or load a catalog sample, adjust confidence and anomaly
  thresholds, and inspect Stage 1 boxes alongside per-crop Stage 2 scores, verdicts, and crop heatmaps.

## `vision-guidance` integration bridges

From **Deploy → Export & Ecosystem**, you can connect object detection directly to `vision-guidance`:

- **Offline proposal export**: click **Export vg-scene-proposals/1** to write scored detector boxes and `8×6`
  spatial brightness grid features into `artifacts/exp-<id>/`.
- **Live HTTP bridge**: bind either a trained detector or zero-shot OWLv2 prompts to serve live proposals at
  `POST /api/ecosystem/vg/propose`.
