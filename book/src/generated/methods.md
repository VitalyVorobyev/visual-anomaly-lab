<!-- Generated page; do not edit directly. -->
# Supported methods

This catalogue reflects the detection, classical metrology, segmentation, and anomaly methods available in the workbench. Method availability on a machine depends on installed extras (`dl`, `metrology`, `yolo`) and local model assets.

| Key | Method | Family | License | Status | Resume | ONNX/export |
|---|---|---|---|---|---:|---|
| `pixel_reference` | Pixel reference (baseline) | statistical reference | MIT OR Apache-2.0 | floor | no | onnx |
| `efficientad_custom` | EfficientAD (ours) | student–teacher + reconstruction | MIT OR Apache-2.0 | supported | yes | onnx |
| `patchcore_anomalib` | PatchCore (anomalib) | feature memory bank | MIT OR Apache-2.0 | supported | no | onnx |
| `dinomaly_custom` | Dinomaly (ours) | transformer feature reconstruction | MIT OR Apache-2.0 | supported | yes | onnx |
| `glass_anomalib` | GLASS (experimental) | learned anomaly synthesis | MIT OR Apache-2.0 | experimental | yes | onnx |
| `dino_memory` | DINO patch memory | frozen-backbone patch memory | MIT OR Apache-2.0 | supported · default for `anomaly` | no | — |
| `subspace_ad` | SubspaceAD (frozen encoder) | frozen-backbone subspace | MIT OR Apache-2.0 | supported | no | — |
| `anomalyvfm_anomalib` | AnomalyVFM (zero-shot reference) | zero-shot adapted foundation model | MIT OR Apache-2.0 | supported | no | — |
| `color_prototype` | Colour prototype (few-shot floor) | few-shot colour prototype | MIT OR Apache-2.0 | floor | no | — |
| `fss_dino` | FSSDINO (few-shot) | few-shot DINO prototypes | MIT OR Apache-2.0 | experimental | no | — |
| `proto_seg` | Prototype segmenter (few-shot, ours) | few-shot debiased prototypes | MIT OR Apache-2.0 | supported · default for `few_shot_segmentation` | no | — |
| `color_classifier` | Colour classifier (segmentation floor) | segmentation colour classifier | MIT OR Apache-2.0 | floor | no | — |
| `dino_linear_seg` | DINO linear head (segmentation) | segmentation linear head on frozen DINO | MIT OR Apache-2.0 | supported · default for `semantic_segmentation` | no | — |
| `color_detector` | Colour detector (detection floor) | detection colour components | MIT OR Apache-2.0 | floor | no | — |
| `dino_linear_det` | DINO linear head (detection) | detection linear head on frozen DINO | MIT OR Apache-2.0 | experimental | no | — |
| `rtdetr_v2` | RT-DETR v2 | detection RT-DETRv2 transformer | Apache-2.0 | experimental | yes | onnx |
| `torchvision_det` | TorchVision Detector | detection torchvision FPN (Faster R-CNN / FCOS / RetinaNet) | BSD-3-Clause | experimental | yes | — |
| `owlv2_zeroshot` | OWLv2 (zero-shot) | zero-shot open-vocabulary detection | Apache-2.0 | experimental | no | — |
| `vm_shape_matcher` | Shape Matcher (vision-metrology) | classical edge-template detector (vision-metrology) | MIT OR Apache-2.0 | experimental | no | — |
| `vm_blob_detector` | Blob & CCL Detector (vision-metrology) | classical adaptive blob detector (vision-metrology) | MIT OR Apache-2.0 | experimental | no | — |
| `ultralytics_yolo` | Ultralytics YOLO (opt-in AGPL-3.0) | optional YOLO detector (AGPL-3.0 extra) | AGPL-3.0 | experimental | no | — |

**Status guidance:** `recommended` indicates the default starting point for a task; `supported` methods have passed benchmark quality checks; `experimental` methods are usable for evaluation and research; and `floor` methods serve as fast, transparent baselines.

## Pixel reference (baseline)

`pixel_reference` · **statistical reference** · MIT OR Apache-2.0 · floor

Per-pixel median and MAD over the training normals, then a smoothed robust z-map. Trains in seconds on CPU and gives every deep result a floor to beat.

- Tasks: `anomaly`
- Preferred device: `cpu`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: yes
- Exact continuation: no
- Portable formats: onnx

## EfficientAD (ours)

`efficientad_custom` · **student–teacher + reconstruction** · MIT OR Apache-2.0 · supported

Our implementation of student-teacher distillation with an autoencoder branch, measured against the anomalib version rather than copied from it.

- Tasks: `anomaly`
- Preferred device: `mps`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: yes
- Exact continuation: yes
- Portable formats: onnx

## PatchCore (anomalib)

`patchcore_anomalib` · **feature memory bank** · MIT OR Apache-2.0 · supported

A coreset memory bank of patch features from a frozen ImageNet backbone, scored by nearest-neighbour distance. Nothing is trained; the bank is the model.

- Tasks: `anomaly`
- Preferred device: `mps`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: yes
- Exact continuation: no
- Portable formats: onnx

## Dinomaly (ours)

`dinomaly_custom` · **transformer feature reconstruction** · MIT OR Apache-2.0 · supported

Our implementation of Dinomaly: a frozen DINOv2/DINOv3 encoder with a trainable bottleneck and linear-attention decoder that reconstructs normal feature maps. Reconstruction disagreement is the anomaly map.

- Tasks: `anomaly`
- Preferred device: `mps`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: yes
- Exact continuation: yes
- Portable formats: onnx

## GLASS (experimental)

`glass_anomalib` · **learned anomaly synthesis** · MIT OR Apache-2.0 · experimental

A frozen WRN-50 feature extractor with learned global and local anomaly synthesis. Its bounded public gate missed the image-level promotion floor; keep it as an experimental learned-synthesis comparison.

- Tasks: `anomaly`
- Preferred device: `mps`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: yes
- Portable formats: onnx

## DINO patch memory

`dino_memory` · **frozen-backbone patch memory** · MIT OR Apache-2.0 · supported · default for `anomaly`

A frozen DINOv2/DINOv3 backbone whose patch features are held as a memory of normal images and scored globally, per position, or as a per-position Gaussian. Nothing is trained; the memory is the model.

- Tasks: `anomaly`
- Preferred device: `mps`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: yes
- Exact continuation: no
- Portable formats: —

## SubspaceAD (frozen encoder)

`subspace_ad` · **frozen-backbone subspace** · MIT OR Apache-2.0 · supported

PCA of frozen DINO patch features over a few normal images; a patch scores the part of itself the normal subspace cannot reconstruct. Nothing is trained.

- Tasks: `anomaly`
- Preferred device: `mps`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: yes
- Exact continuation: no
- Portable formats: —

## AnomalyVFM (zero-shot reference)

`anomalyvfm_anomalib` · **zero-shot adapted foundation model** · MIT OR Apache-2.0 · supported

A foundation model adapted once for anomaly detection and used as published: it reads no normal images, so every dataset gets the same weights. The zero-shot reference; its public gate has not run yet.

- Tasks: `anomaly`
- Preferred device: `mps`
- Requires fitting: no
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: no
- Portable formats: —

## Colour prototype (few-shot floor)

`color_prototype` · **few-shot colour prototype** · MIT OR Apache-2.0 · floor

Fits one colour model to the class and one to everything else in the references, then paints each query pixel with the class's posterior. CPU, seconds, no torch.

- Tasks: `few_shot_segmentation`
- Preferred device: `cpu`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: no
- Portable formats: —

## FSSDINO (few-shot)

`fss_dino` · **few-shot DINO prototypes** · MIT OR Apache-2.0 · experimental

Cosine prototypes and a Gram matrix for the class and its background, from frozen DINO patch features of the references. Training-free; a published baseline.

- Tasks: `few_shot_segmentation`
- Preferred device: `mps`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: no
- Portable formats: —

## Prototype segmenter (few-shot, ours)

`proto_seg` · **few-shot debiased prototypes** · MIT OR Apache-2.0 · supported · default for `few_shot_segmentation`

Positionally debiased DINO patches matched against a mean-plus-cluster prototype bank per side, or a linear probe; refined to the image's edges.

- Tasks: `few_shot_segmentation`
- Preferred device: `mps`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: no
- Portable formats: —

## Colour classifier (segmentation floor)

`color_classifier` · **segmentation colour classifier** · MIT OR Apache-2.0 · floor

Fits one colour model to each annotated class and one to background, then gives each pixel the class with the highest posterior. CPU, seconds, no torch.

- Tasks: `semantic_segmentation`
- Preferred device: `cpu`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: no
- Portable formats: —

## DINO linear head (segmentation)

`dino_linear_seg` · **segmentation linear head on frozen DINO** · MIT OR Apache-2.0 · supported · default for `semantic_segmentation`

A per-pixel softmax classifier on frozen DINO patch features, fitted on a bounded sample of annotated pixels; logits are upsampled to the image and offset by one constant per class, fitted for IoU on held-out folds, before the argmax.

- Tasks: `semantic_segmentation`
- Preferred device: `mps`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: no
- Portable formats: —

## Colour detector (detection floor)

`color_detector` · **detection colour components** · MIT OR Apache-2.0 · floor

Fits one colour model to the inside of each class's boxes and one to everything outside them, then boxes each connected region of a class. CPU, seconds, no torch.

- Tasks: `object_detection`
- Preferred device: `cpu`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: no
- Portable formats: —

## DINO linear head (detection)

`dino_linear_det` · **detection linear head on frozen DINO** · MIT OR Apache-2.0 · experimental

Paints each class's boxes as its pixels, fits the DINO linear segmentation head on a bounded sample of them, then boxes each connected region of a class; a region's confidence is the mean probability of its class.

- Tasks: `object_detection`
- Preferred device: `mps`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: no
- Portable formats: —

## RT-DETR v2

`rtdetr_v2` · **detection RT-DETRv2 transformer** · Apache-2.0 · experimental

End-to-end NMS-free transformer object detector (PekingU RT-DETR v2) with MPS training, resume support, and verified static-shape ONNX export.

- Tasks: `object_detection`
- Preferred device: `mps`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: yes
- Portable formats: onnx

## TorchVision Detector

`torchvision_det` · **detection torchvision FPN (Faster R-CNN / FCOS / RetinaNet)** · BSD-3-Clause · experimental

Lightweight CNN/FPN object detectors (SSDLite-MobileNetV3, FasterRCNN-MobileNetV3, FCOS-ResNet50) under BSD-3-Clause.

- Tasks: `object_detection`
- Preferred device: `mps`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: yes
- Portable formats: —

## OWLv2 (zero-shot)

`owlv2_zeroshot` · **zero-shot open-vocabulary detection** · Apache-2.0 · experimental

Open-vocabulary zero-shot detector (google/owlv2-base-patch16-ensemble, Apache-2.0); scores pinned class names without training.

- Tasks: `object_detection`
- Preferred device: `mps`
- Requires fitting: no
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: no
- Portable formats: —

## Shape Matcher (vision-metrology)

`vm_shape_matcher` · **classical edge-template detector (vision-metrology)** · MIT OR Apache-2.0 · experimental

Classical subpixel edge-template detector from vision-metrology (`ShapeModel` + `ShapeMatcher`); rotation- and scale-invariant CPU baseline.

- Tasks: `object_detection`
- Preferred device: `cpu`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: no
- Portable formats: —

## Blob & CCL Detector (vision-metrology)

`vm_blob_detector` · **classical adaptive blob detector (vision-metrology)** · MIT OR Apache-2.0 · experimental

Classical Otsu/adaptive thresholding + connected-component blob descriptors (area, circularity, solidity, rectangularity) via vision-metrology.

- Tasks: `object_detection`
- Preferred device: `cpu`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: no
- Portable formats: —

## Ultralytics YOLO (opt-in AGPL-3.0)

`ultralytics_yolo` · **optional YOLO detector (AGPL-3.0 extra)** · AGPL-3.0 · experimental

Optional external adapter for Ultralytics YOLO (AGPL-3.0, requires `--extra yolo`); reads the same prepared frames and COCO evaluator.

- Tasks: `object_detection`
- Preferred device: `mps`
- Requires fitting: yes
- Anomaly map: yes
- Diagnostics: no
- Exact continuation: no
- Portable formats: —
