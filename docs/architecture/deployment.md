# Portable deployment & ecosystem bridges

The deployable unit is a **verified bundle** (ADR-0034). For anomaly runs, its ONNX graph computes the
prepared-frame anomaly map; for object detection runs, its ONNX graph computes detection boxes/scores/labels
under one unified `format_version: 3` manifest carrying task, pixel layout, operating point or score contract,
region provenance and parity tolerances.

## Unified bundle version 3

```
onnx-YYYYMMDDTHHMMSSZ/
├── manifest.json
├── model.onnx
└── fixture/
    ├── input.f32
    ├── expected-map.f32      # anomaly bundles
    └── expected-boxes.json   # object_detection bundles
```

Every path in the manifest is POSIX-relative and traversal-safe. Every payload file has a byte count and
SHA-256. Float fixtures are little-endian, contiguous `float32`; their shapes and NCHW layout are in the
manifest. `format_version` (`3`) is the compatibility boundary, supporting both `"anomaly"` and
`"object_detection"` `task` fields (`"boxes"` output contract for detectors with `boxes`, `scores`, `labels`
tensors plus class list and confidence cut).

The contract is static-shape, batch-one. An experiment already freezes width, height and colour, so dynamic
dimensions add runtime ambiguity without enabling a current workflow.

**The declared input is the colour the experiment froze, including under `grayscale`.** A method whose
backbone needs three planes replicates the single plane as the graph's own first operation, exactly as it
applies its ImageNet statistics there — so a bundle exported from a one-plane experiment consumes one plane,
and the host is never handed a shape it has to fix up before calling. `portable_reference` performs the same
replication, so parity compares like with like. A method whose fitted state cannot be expressed as one graph
refuses to export and says why: `pixel_reference` under `reference_scope=channel` holds one reference tensor
per channel and a single static graph carries one, and `dino_memory` exports its `per_image` modes while
refusing multi-channel `feature_concat`. The refusal lives in the plugin, because a route that branched on a
method's own configuration would be the leak ADR-0007 forbids.

## Publication

`POST /api/experiments/{id}/export` enqueues the ordinary `export` job. The handler:

1. loads the experiment, pinned prepared-input build and fitted model;
2. checks `Capabilities.portable_formats` and `SupportsOnnxExport` agree;
3. writes into a job-specific staging directory;
4. creates a deterministic, dataset-free tensor and runs the Python reference path;
5. runs the ONNX graph with the CPU execution provider and checks map/score (for anomaly) or box/score/label
   (for object detection) parity;
6. hashes every payload, writes the `format_version: 3` manifest, then atomically renames staging into
   `exports/`.

Cancellation or any exception removes staging. A parity failure publishes no bundle. Export is therefore a
claim about numerical behaviour, not merely about whether an ONNX parser accepts the graph.

## Parity

`deployment/parity.py` (numpy-only) enforces one contract per task:

- **Anomaly**: both sides are handed the same prepared tensor; the map must be `allclose` at the graph's
  declared `atol` and `rtol`, and the scalar image score resolved through the manifest's score contract must
  lie within `atol`.
- **Object detection**: decoded boxes, scores and labels from ONNX Runtime must match the Python reference
  predictions within box/score tolerances.

`scripts/export-parity-gate.py` applies parity on real pixels after a real fit on VisA
([measurements](../measurements.md#export-parity-on-real-pixels--dinomaly_custom-exports)).

## Runtime boundary

The runtime receives **prepared pixels**. Source cropping, contain-resize, padding and inverse projection
belong to the pinned region profile and are identified in the manifest; a production integration must either
materialise that same transform or feed the exact prepared frame. Decode and colour conversion produce the
manifest's `[0,1]` NCHW tensor. Method-specific normalization stays inside the graph.

For anomaly runs, the graph emits a prepared-frame anomaly map and the host applies a linear percentile,
maximum or top-k mean reducer, or reads a named scalar output (e.g. `patchcore_anomalib`). For detection
runs, the graph emits aligned `boxes` / `scores` / `labels` outputs (`output_contract: "boxes"`) paired with
the pinned class list. Supported exporters span both tasks: `pixel_reference`, `efficientad_custom`,
`patchcore_anomalib`, `glass_anomalib`, `dinomaly_custom`, `dino_memory` (portable single-image path),
`torchvision_det`, `rtdetr_v2`, and `ultralytics_yolo` (optional `yolo` extra).

An operating point is resolved from one named subset rather than a mixture: test first, then validation,
then train as an explicit last resort. The chosen subset and rule travel with the value.

## Reference runner

The Rust reference runner validates the Bundle v3 manifest and hashes before executing with pinned `ort`
2.0.0-rc.13 and ONNX Runtime:

- `verify` executes the deterministic fixture for both `anomaly` (`expected-map.f32`) and
  `object_detection` (`expected-boxes.json`) bundles and enforces parity tolerances;
- `infer` accepts a prepared little-endian NCHW float32 tensor and emits JSON with `task`, either `score`/
  `verdict` + optional raw map (for anomaly) or `boxes`/`scores`/`labels` detections (for object detection).

The CI handoff (`tests/test_rust_deployment_handoff.py`) fits and exports Python baselines, then runs the
compiled Rust binary directly against those bundles.

## Interactive Sandbox & `vision-guidance` bridges

`POST /api/sandbox/infer` runs ad-hoc frames (uploaded base64 image or catalog `image_id`) in memory via the
resident sandbox worker without creating DB result rows: either a 1-stage detector/anomaly experiment, or a
2-stage **Detector → crop → Anomaly** cascade that crops high-confidence boxes (bounded by `crop_padding` and
`max_stage2_crops`) and scores each cropped region independently.

Two interfaces connect object detection to the sibling `vision-guidance` repository:

- **Offline proposal handoff** (`POST /api/experiments/{id}/export-vg-proposals`): exports scored
  predictions and `8×6` spatial brightness grid features (`vg-scene-proposals/1`) ready for offline study in
  `vision-guidance`.
- **Live HTTP bridge** (`POST /api/ecosystem/vg/configure`, `GET /api/ecosystem/vg/health`, `POST
  /api/ecosystem/vg/propose`): binds either a trained detection run or zero-shot OWLv2 prompts and serves
  live 2D proposal coordinates from camera frames.

---

[← the handbook](README.md) · [methods](methods.md) · [why it is shaped this way](../adr/0034-portable-models-are-verified-deployment-bundles.md)
