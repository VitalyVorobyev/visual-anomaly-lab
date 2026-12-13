<!-- Generated page; do not edit directly. -->
# Public benchmarks

These reference measurements summarise benchmark evaluations on public inspection datasets. Compare rows **within one protocol block only**, as prepared image sizes and sampling budgets differ across blocks.

## Dinomaly promotion gate

**Protocol:** VisA official one-class split; 392 × 392 RGB identity; seed `20260812`. Same prepared pixels within each class. Dinomaly: 5,000 steps. PatchCore: WRN-50, 256 images, 50,000 candidates, 10% coreset.

![Dinomaly promotion gate](dinomaly-gate.svg)

| Class | Method | Image ROC-AUC | Pixel ROC-AUC | AU-PRO | Train | Infer | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| candle | Dinomaly | 0.9618 | 0.9940 | 0.9541 | 611.7 s | 13.7 s | 1.13 GiB |
| candle | PatchCore | 0.7082 | 0.9437 | 0.8452 | 16.3 s | 13.6 s | 1.61 GiB |
| pcb1 | Dinomaly | 0.9649 | 0.9966 | 0.9488 | 596.0 s | 15.6 s | 1.15 GiB |
| pcb1 | PatchCore | 0.6710 | 0.9816 | 0.7560 | 16.8 s | 15.9 s | 1.61 GiB |

## GLASS bounded public gate

**Protocol:** VisA official one-class split; 288 × 288 RGB identity; seed `20260812`. Same prepared pixels within each class. GLASS: 5,000 updates, batch 1. PatchCore is the paired reference for this gate.

![GLASS bounded public gate](glass-gate.svg)

| Class | Method | Image ROC-AUC | Pixel ROC-AUC | AU-PRO | Train | Infer | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| candle | GLASS | 0.8293 | 0.9122 | 0.5505 | 1146.0 s | 15.5 s | 1.34 GiB |
| candle | PatchCore | 0.9371 | 0.9887 | 0.9467 | 16.3 s | 10.0 s | 1.62 GiB |
| pcb1 | GLASS | 0.7583 | 0.8850 | 0.6598 | 1203.0 s | 14.8 s | 1.07 GiB |
| pcb1 | PatchCore | 0.8654 | 0.9934 | 0.8058 | 16.7 s | 12.9 s | 1.62 GiB |

## DINO patch memory promotion gate

**Protocol:** VisA official one-class split; 448 × 448 RGB identity; seed `20260812`. Same prepared pixels within each class; 448 divides both patch sizes. dino_memory: DINOv2 ViT-S/14-reg4, global_knn, last_two layers, k=1, 256 images, 50,000 candidates, 10% coreset. PatchCore control: WRN-50, same caps. The DINOv3 and per-position ablation rows live in measurements.md; this block is the recorded, ungated pair.

![DINO patch memory promotion gate](dino-memory-gate.svg)

| Class | Method | Image ROC-AUC | Pixel ROC-AUC | AU-PRO | Train | Infer | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| candle | DINO memory | 0.9085 | 0.9890 | 0.9378 | 20.8 s | 11.4 s | 0.98 GiB |
| candle | PatchCore | 0.9377 | 0.9836 | 0.9505 | 14.0 s | 13.2 s | 1.65 GiB |
| pcb1 | DINO memory | 0.8914 | 0.9952 | 0.9252 | 13.0 s | 13.4 s | 0.91 GiB |
| pcb1 | PatchCore | 0.7754 | 0.9943 | 0.8987 | 15.0 s | 15.9 s | 1.62 GiB |

## Dinomaly (ours) parity gate

**Protocol:** VisA official one-class split; 392 × 392 RGB identity; seed `20260812`. The wrapper's exact protocol: DINOv2 ViT-S/14-reg4 encoder, 5,000 steps, paired PatchCore control (WRN-50, 256 images, 50,000 candidates, 10% coreset). Means match the wrapper's recorded run to the third decimal; parity retires the wrapper.

![Dinomaly (ours) parity gate](dinomaly-custom-gate.svg)

| Class | Method | Image ROC-AUC | Pixel ROC-AUC | AU-PRO | Train | Infer | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| candle | Dinomaly (ours) | 0.9624 | 0.9935 | 0.9534 | 573.0 s | 10.0 s | 0.91 GiB |
| candle | PatchCore | 0.7082 | 0.9437 | 0.8452 | 14.0 s | 8.2 s | 1.65 GiB |
| pcb1 | Dinomaly (ours) | 0.9648 | 0.9966 | 0.9488 | 566.0 s | 10.2 s | 0.90 GiB |
| pcb1 | PatchCore | 0.6710 | 0.9816 | 0.7560 | 13.0 s | 8.2 s | 1.65 GiB |

## Resource measurements

![MPS inference latency by method and prepared size](mps-inference.svg)

Prepared size determines compute load, so these bars illustrate Mac execution latency and memory footprint across frame sizes.

| Method | Device | Prepared | Inference | Peak RSS | MPS driver |
|---|---|---:|---:|---:|---:|
| Dinomaly | MPS | 196² | 13.7 ms | 0.82 GiB | 0.52 GiB |
| Dinomaly | MPS | 392² | 42.3 ms | 0.82 GiB | 0.62 GiB |
| GLASS | MPS | 144² | 12.7 ms | 1.04 GiB | 1.20 GiB |
| GLASS | MPS | 288² | 30.9 ms | 1.05 GiB | 1.19 GiB |
| AnomalyVFM | MPS | 256² | 88.4 ms | 3.18 GiB | 2.08 GiB |
| AnomalyVFM | MPS | 512² | 260.5 ms | 3.18 GiB | 2.07 GiB |
| AnomalyVFM | MPS | 768² | 591.3 ms | 3.18 GiB | 2.07 GiB |

## Practical takeaways

- Dinomaly delivers strong transformer reconstruction quality on public VisA splits at a longer training time than PatchCore.
- GLASS excels at pixel localization while trailing image-level AUROC on bounded runs.
- Benchmark results on two classes do not guarantee performance on new parts; evaluate with your own split, annotations, baselines, and failure inspection.
