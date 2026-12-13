"""Pure-numpy shared utilities for object-detection plugins (torch-free)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from anomaly_lab.models.base import Box, PredictedInstance


def box_iou(a: Box, b: Box) -> float:
    """Intersection-over-union for two pixel-edge `(x0, y0, x1, y1)` boxes."""
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def nms_per_class(
    instances: Sequence[PredictedInstance],
    iou_threshold: float,
    *,
    max_detections: int | None = None,
) -> list[PredictedInstance]:
    """Greedy per-class non-maximum suppression, returning most confident detections first."""
    by_class: dict[str, list[PredictedInstance]] = {}
    for inst in sorted(instances, key=lambda item: -item.confidence):
        by_class.setdefault(inst.label_key, []).append(inst)
    kept: list[PredictedInstance] = []
    for items in by_class.values():
        chosen: list[PredictedInstance] = []
        for cand in items:
            if all(box_iou(cand.box, prev.box) <= iou_threshold for prev in chosen):
                chosen.append(cand)
        kept.extend(chosen)
    kept.sort(key=lambda item: -item.confidence)
    return kept[:max_detections] if max_detections is not None else kept


def boxes_confidence_map(
    instances: Sequence[PredictedInstance],
    height: int,
    width: int,
) -> np.ndarray:
    """Paint detected boxes onto a `(H, W)` float32 confidence map for visual inspection."""
    canvas = np.zeros((height, width), dtype=np.float32)
    for inst in instances:
        x0 = max(0, min(width, int(np.floor(inst.box[0]))))
        y0 = max(0, min(height, int(np.floor(inst.box[1]))))
        x1 = max(0, min(width, int(np.ceil(inst.box[2]))))
        y1 = max(0, min(height, int(np.ceil(inst.box[3]))))
        if x1 > x0 and y1 > y0:
            canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], float(inst.confidence))
    return canvas
