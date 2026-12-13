# Backlog

Open work only. Anything shipped is described in the [handbook](architecture/README.md), not here.
[roadmap.md](roadmap.md) says where the workbench stands; this says what to do next.

**Sizes.** `S` ≈ half a day. `M` ≈ one focused day. `L` = multi-day, and should be split before it
is started rather than after. Sizes include reading the generated code properly — a task is not done
until its output has been reviewed.

## Object detection & ecosystem gates

- [ ] **Record predeclared detection benchmark gates** (M): run reproducible PKU-Market-PCB / COCO subset gates
      for `rtdetr_v2`, `torchvision_det`, `owlv2_zeroshot`, `vm_shape_matcher`, and `vm_blob_detector` and
      record the verdicts in [measurements.md](measurements.md) to promote a default `RECOMMENDED` detector.
- [ ] **Real-pixel ONNX parity sweep for Bundle v3 detectors** (S): extend `scripts/export-parity-gate.py`
      (which gates anomaly bundles today) to check real-image box/score parity on exported `rtdetr_v2` and
      `torchvision_det` bundles through `deployment/runner/`.
- [ ] **Playwright visual pass on rebuilt workspaces** (S): extend `scripts/e2e-seed.py` and refresh
      visual screenshot baselines for the six rebuilt workspaces (`data`, `annotate`, `train`, `evaluate`,
      `compare`, `deploy`).

## Interface

- [ ] **Show truth overlays cleanly at thumbnail size** (S): serve zoomed or thumbnail-resolution overlays so
      tiny VisA defects and thin PKU-Market-PCB boxes remain legible in grid tiles.
- [ ] **Few-shot presets from coverage, as readiness counts it** (S): align `class_counts` and coverage reads
      so few-shot split presets appear consistently when segmentation mode is enabled (`ANOMALY_LAB_ENABLE_SEGMENTATION=true`).

## Few-shot & supervised segmentation (optional, gated off by default)

The second task (ADR-0040), in dependency order. Each item is one PR.

- [ ] **Gate the mask on presence** (S): on FSS-1000 `proto_seg` ranks presence perfectly (ROC-AUC
      1.000), yet its `>= 0.5` mask marks foreground on 99.7 % of absent images
      ([measurements.md](measurements.md)). Write an empty mask where the run's presence score falls
      below a cut resolved on the references by one printed rule, predeclare a rerun of the FSS-1000
      and VisA protocols, and compare with the recorded verdicts.

Later, each behind a measured gate:
- INSID3 upstream and FSS-SAM3 as quality references.
- SAM-assisted pseudo-labelling at scale.
- A learned boundary refiner, or a dense CRF (which needs a maintained package chosen first).
- ONNX export with a mask output contract.

## Supervised tasks

Planned in ADR-0039. Supervised segmentation's slice runs — pinned classes, label targets, label
maps, the confusion-matrix evaluator, the `color_classifier` floor, the `dino_linear_seg` deep head,
the `class_stratified` split, its result screens and its public gates (`measurements.md`). Detection
runs end to end torch-free — box truth, box targets, stored boxes, COCO's AP, the `color_detector`
floor, the `class_stratified` split and its result screens — and the `dino_linear_det` deep detector
runs on the frozen-DINO path and has had its public gates on VisA and PKU-Market-PCB. What remains:

- [ ] **A box-regression head on the frozen DINO features** (M): on PKU-Market-PCB `dino_linear_det`
      finds defects (AP50 0.105, against the floor's 0.0001) but boxes connected regions of a 14-px
      grid, so its AP75 is 0.005 ([measurements.md](measurements.md)). Add a head that regresses box
      edges from the patch features, as a field of the detector, and predeclare a rerun of the PCB
      protocol against the recorded verdict.

## Methods

- [ ] **Give PatchCore focused hyperparameter ablations** (M): compare `backbone`, `layer_set`,
      `coreset_ratio`, and `max_candidate_vectors` (including frame-aware caps at 768 × 768 where
      the default keeps ~2% of patches; [measurements.md](measurements.md)).
- [ ] **Run anomaly benchmarks on `official-1cls` split 2** (S): benchmark candidates directly on
      the official published protocol.
- [ ] **Measure the custom EfficientAD hypotheses in order** (S each, mostly unattended compute):
      step-budget curve (`calibration_holdout`, `score_reduction`).
- [ ] **Teacher distillation protocol sweep** (M, deferred): optional controlled study using `protocol.py`
      over an explicit step budget.
- [ ] **Make the custom autoencoder resolution-agnostic** (M): replace the hard-coded `//64 - 1`
      upsample ladder and the 8×8 bottleneck so the 256 px floor goes away. The guard refusing
      smaller inputs is honest, but it refuses a configuration the architecture could support.
- [ ] **Batch inference for the deep methods** (M): one image per forward pass today. PatchCore's
      backbone forward is 7 ms of a ~22 ms image — worth it only once inference is the bottleneck in
      a comparison.
- [ ] **Sweep the three axes the campaign held fixed** (S): per-layer L2 normalization before
      pooling, `concat` instead of `mean` aggregation, and `final_norm=False`. Each is already a
      flag in `research/subspace_ad`, none is a plugin field, and all three change what the PCA sees
      rather than how it is read — so unlike τ and ρ they cost a forward pass each. Note before
      starting that `concat` is infeasible on a wide window at ViT-L: `upper_half` is thirteen
      blocks of 1 024, and a 13 312-dimensional covariance is 1.4 GB.
- [ ] **Measure `rotation_fill=masked`** (S): the campaign held it at `zeros` throughout, which is
      what a literal reading of the paper does, so the option that excludes a rotation's invented
      corners is shipped unmeasured. It is a one-axis rerun of one phase, and the honest expectation
      is that it matters most where the part does not fill the frame.
- [ ] **Decide what a `subspace_ad` bundle can promise** (S): the graph failed the real-pixel
      export-parity gate at `atol = rtol = 1e-4` with the ranking unchanged
      ([measurements.md](measurements.md)). Either predeclare a gate whose tolerance is sized to a
      24-block encoder feeding a residual — and say why that bound still separates rounding from a
      different operation — or measure the ViT-B and ViT-S configurations, whose encoders are half as
      deep, under the existing bound and let the plugin declare ONNX only for those. A fit over several
      channels stays refused; one graph per channel would need a bundle contract with a channel input.

## Evaluation

- [ ] **Give `TrainContext` labelled validation data**, so a method can report validation AUROC per
      epoch (M) — ADR-0007, handbook `evaluation.md`. The training chart wanted it and could not have it: `val` is
      filtered to normals and carries no labels, so there is one class and no AUROC. A
      plugin-interface decision, not a chart.

## Deployment

- [ ] **Test a dedicated-hardware handoff** (M): copy only the bundle and the runner, run offline on
      a second target, record latency, memory, provider and parity.

## Upstream

- [ ] **Report anomalib's non-reproducible coreset** (S): `SparseRandomProjection` is constructed
      with no `random_state`, so `KCenterGreedy` selects a different bank on every run at a fixed
      `torch.manual_seed`. Worked around here by pinning both streams; the library's own users have
      no way to know.
- [ ] **Revisit our training loop against anomalib's Lightning path** (S) if their module stops
      reaching into `trainer.datamodule`. Ours exists only because that coupling would cost the
      preprocessing bridge.

## Optional, later

- [ ] **`classical_circular`** — circle detection (Hough seed → radial-ray subpixel edges → robust
      fit), polar transform with FFT angular-correlation orientation, per-channel robust reference,
      and an inverse-polar z-map. The only plugin permitted to assume the showcase dataset's
      geometry, and the one place its design is written down is
      [methods.md](architecture/methods.md).
