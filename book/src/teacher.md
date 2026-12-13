# Distilling an EfficientAD teacher

`efficientad_custom` distils a compact student PDN from a frozen teacher network. Swapping between published
teacher weights can shift downstream anomaly rankings, so the workbench lets you distil a custom teacher
offline against your own image corpus when needed. Inference latency stays identical because only the compact
PDN runs at inference time.

## Distil via CLI

Run distillation against an image corpus (for example Imagenette, COCO `train2017`, or ImageNet-1K):

```bash
uv run --directory backend python -m anomaly_lab.cli distill \
  --name wrn-imagenette --steps 10000 --batch-size 4 \
  > data/jobs/logs/distill-wrn-imagenette.log 2>&1
```

To distil from a custom directory of training images:

```bash
uv run --directory backend python -m anomaly_lab.cli distill \
  --name custom-teacher --corpus directory \
  --corpus-path /path/to/corpus \
  --steps 60000 --batch-size 16 --normalization-images 10000 \
  > data/jobs/logs/distill-custom-teacher.log 2>&1
```

Re-running with the same `--name` resumes from the saved checkpoint unless `--no-resume` is specified.

## Use your distilled teacher in Train

1. Open **Train → New Run** and choose **Anomaly Detection → `efficientad_custom`**.
2. Set **Teacher source** to `distilled` and set **Distilled teacher** to the `--name` you used above.
3. Launch training and evaluate as usual. The workbench automatically verifies architecture and preprocessing
   compatibility before loading the teacher weights.
