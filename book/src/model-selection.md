# Choosing a method

Choose a small experiment set spanning complementary assumptions rather than tuning one heavy model blindly.

## Object detection

### Deep & zero-shot detectors

- **`rtdetr_v2`**: End-to-end transformer detector (`Apache-2.0`). Strong default accuracy and full Bundle v3
  ONNX export once fine-tuned on your classes.
- **`torchvision_det`**: Configurable FPN detectors (`Faster R-CNN`, `RetinaNet`, `FCOS`, `SSDlite`;
  `BSD-3-Clause`) with ONNX export support.
- **`owlv2_zeroshot`**: Prompt-driven open-vocabulary detector (`Apache-2.0`, requires no training). Ideal for
  initial exploration, **Auto-Label** proposals, or live zero-shot `vision-guidance` bridging.
- **`ultralytics_yolo`**: Optional YOLO wrapper (`--extra yolo`, `AGPL-3.0` opt-in). Only available when
  explicitly installed and selected.

### Classical & frozen-feature baselines

- **`vm_shape_matcher`** & **`vm_blob_detector`**: Classical geometric edge-template matcher and adaptive blob
  detector powered by `vision-metrology` (`MIT`). Fast CPU execution when object contours or contrast blobs
  are consistent.
- **`dino_linear_det`** & **`color_detector`**: Lightweight frozen-DINO / colour-component baselines for fast
  sanity checks.

## Anomaly detection

### Fast & training-free baselines

- **`pixel_reference`**: Fast CPU statistical median/MAD floor. Sensitive to alignment and lighting; ideal as a
  first baseline to diagnose registration vs appearance issues.
- **`dino_memory`**: Frozen DINOv2/DINOv3 patch memory (`global_knn`, `local_knn`, `local_gaussian`).
  - Use **`global_knn`** as the general-purpose anomaly starting point; supports portable ONNX export in
    `per_image` fusion mode.
  - Use **`local_knn`** or **`local_gaussian`** only on spatially registered parts where pixel coordinates
    correspond across captures.
  - Optional DINOv3 backbones require accepting gated model terms on Hugging Face; the default DINOv2 encoder
    needs no account.
- **`subspace_ad`**: Training-free PCA subspace residual over frozen DINO patch tokens (`upper_half` layers).
  Works well even with a small handful of normal images. Set `rotations` to `0` when part orientation is
  defect-significant.
- **`anomalyvfm_anomalib`**: Zero-shot foundation reference (no normal training images required). Useful to
  benchmark how much task-specific normal data improves over a general prior.

### Trainable deep models

- **`patchcore_anomalib`**: Coreset feature memory bank over CNN backbones with verified ONNX export.
- **`efficientad_custom`**: Compact student–teacher distillation + autoencoder with low inference latency,
  exact training continuation, and verified ONNX export.
- **`dinomaly_custom`**: Frozen ViT feature reconstruction with configurable depth and strong semantic
  defect sensitivity; supports resume and verified ONNX export.
- **`glass_anomalib`**: Learned synthetic anomaly discriminator; experimental option with verified ONNX export.

## Practical matrix

| Need | First choice | Contrast |
| --- | --- | --- |
| Fast box annotation bootstrap | `owlv2_zeroshot` (Auto-Label) | Fine-tuned `rtdetr_v2` |
| Controlled industrial geometry / blob | `vm_shape_matcher` / `vm_blob_detector` | `rtdetr_v2` or `torchvision_det` |
| Supervised detection + Bundle v3 export | `rtdetr_v2` | `torchvision_det` |
| Fast anomaly sanity check | `pixel_reference` | `dino_memory` (`global_knn`) |
| Training-free strong anomaly baseline | `dino_memory` (`global_knn`) | `subspace_ad` or `patchcore_anomalib` |
| Compact, low-latency anomaly deployment | `efficientad_custom` | `dino_memory` (`per_image` ONNX) |
| High-capacity semantic anomaly sensitivity | `dinomaly_custom` | `patchcore_anomalib` |
| Two-stage part inspection | Detector (`rtdetr_v2`) → Anomaly (`dino_memory`) | Live in **Deploy → Sandbox** |
