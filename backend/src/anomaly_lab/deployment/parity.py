"""The Python-versus-portable parity rule, for every method and every caller (ADR-0034).

One definition of "the exported graph computes what the method computes", used by the export
job on its dataset-free fixture and by `scripts/export-parity-gate.py` on every test image of
a real fit. Both sides of a comparison are handed the same prepared `[0, 1]` NCHW tensor; the
Python side is the method's `portable_reference`, the portable side is the graph's outputs
read through the manifest's score or detection contract. Numpy only: a bundle is checked
without torch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from anomaly_lab.deployment.schema import (
    DetectionOutputContract,
    MaxReducer,
    PercentileReducer,
    ScoreContract,
    TensorScore,
    TopKMeanReducer,
)
from anomaly_lab.models.base import PredictedInstance


@dataclass(frozen=True)
class ParityReading:
    """One input's disagreement between the Python path and the portable runtime."""

    map_max_absolute_error: float
    score_absolute_error: float
    map_within: bool
    score_within: bool

    @property
    def passed(self) -> bool:
        return self.map_within and self.score_within


def compare_outputs(
    expected_map: np.ndarray,
    expected_score: float,
    actual_map: np.ndarray,
    actual_score: float,
    *,
    absolute_tolerance: float,
    relative_tolerance: float,
) -> ParityReading:
    """Map by `allclose(atol, rtol)`, score by `atol` alone."""
    expected = np.asarray(expected_map, dtype=np.float32)
    actual = np.asarray(actual_map, dtype=np.float32)
    if expected.shape != actual.shape:
        raise ValueError(
            f"portable map has shape {actual.shape} and the Python map {expected.shape}"
        )
    difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    map_error = float(np.max(difference)) if difference.size else 0.0
    score_error = abs(float(actual_score) - float(expected_score))
    map_within = bool(
        np.allclose(actual, expected, atol=absolute_tolerance, rtol=relative_tolerance)
    )
    return ParityReading(
        map_max_absolute_error=map_error if np.isfinite(map_error) else float("inf"),
        score_absolute_error=score_error if np.isfinite(score_error) else float("inf"),
        map_within=map_within,
        score_within=bool(score_error <= absolute_tolerance),
    )


def portable_score(
    outputs: Mapping[str, np.ndarray],
    anomaly_map: np.ndarray,
    score: ScoreContract,
) -> float:
    """The image score a host resolves from a graph's outputs under the manifest's contract."""
    if isinstance(score, PercentileReducer):
        return float(np.percentile(anomaly_map, score.percentile))
    if isinstance(score, MaxReducer):
        return float(np.max(anomaly_map))
    if isinstance(score, TopKMeanReducer):
        flat = np.asarray(anomaly_map).ravel()
        count = min(score.top_k, flat.size)
        return float(np.partition(flat, flat.size - count)[-count:].mean())
    if isinstance(score, TensorScore):
        if score.tensor.name not in outputs:
            raise ValueError(f"exported graph has no declared score output {score.tensor.name!r}")
        value = np.asarray(outputs[score.tensor.name], dtype=np.float32).squeeze()
        if value.ndim != 0:
            raise ValueError(f"exported score tensor has invalid shape {value.shape}")
        return float(value)
    raise AssertionError(f"unhandled score contract {type(score).__name__}")


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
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


def _nms_per_class(
    instances: list[PredictedInstance], iou_threshold: float
) -> list[PredictedInstance]:
    kept: list[PredictedInstance] = []
    by_class: dict[str, list[PredictedInstance]] = {}
    for inst in sorted(instances, key=lambda item: -item.confidence):
        by_class.setdefault(inst.label_key, []).append(inst)
    for class_items in by_class.values():
        chosen: list[PredictedInstance] = []
        for candidate in class_items:
            if all(_box_iou(candidate.box, prev.box) <= iou_threshold for prev in chosen):
                chosen.append(candidate)
        kept.extend(chosen)
    kept.sort(key=lambda item: -item.confidence)
    return kept


def decode_detection_outputs(
    outputs: Mapping[str, np.ndarray],
    contract: DetectionOutputContract,
    classes: Sequence[str],
    *,
    width: int,
    height: int,
    confidence_threshold: float | None = None,
) -> list[PredictedInstance]:
    """Decode raw ONNX detection outputs into prepared-pixel `PredictedInstance`s (numpy only)."""
    thresh = (
        contract.default_confidence_threshold
        if confidence_threshold is None
        else confidence_threshold
    )
    if contract.boxes_tensor.name not in outputs:
        raise ValueError(f"exported graph missing boxes tensor {contract.boxes_tensor.name!r}")
    if contract.scores_tensor.name not in outputs:
        raise ValueError(f"exported graph missing scores tensor {contract.scores_tensor.name!r}")

    raw_boxes = np.asarray(outputs[contract.boxes_tensor.name], dtype=np.float32)
    if raw_boxes.ndim == 3 and raw_boxes.shape[0] == 1:
        raw_boxes = raw_boxes[0]
    raw_scores = np.asarray(outputs[contract.scores_tensor.name], dtype=np.float32)
    if (
        raw_scores.ndim >= 2
        and raw_scores.shape[0] == 1
        and contract.format == "rtdetr_logits_cxcywh"
    ):
        raw_scores = raw_scores[0]

    candidates: list[PredictedInstance] = []
    if contract.format == "rtdetr_logits_cxcywh":
        if contract.apply_sigmoid:
            probs = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -60.0, 60.0)))
        else:
            probs = raw_scores
        if probs.ndim != 2 or probs.shape[0] != raw_boxes.shape[0]:
            raise ValueError(
                f"unexpected rtdetr scores shape {probs.shape} vs boxes {raw_boxes.shape}"
            )
        cls_indices = np.argmax(probs, axis=-1)
        confs = probs[np.arange(probs.shape[0]), cls_indices]
    else:
        if contract.labels_tensor is None or contract.labels_tensor.name not in outputs:
            raise ValueError("boxes_scores_labels contract requires labels_tensor in outputs")
        if raw_scores.ndim == 2 and raw_scores.shape[0] == 1:
            raw_scores = raw_scores[0]
        raw_labels = np.asarray(outputs[contract.labels_tensor.name], dtype=np.int64)
        if raw_labels.ndim == 2 and raw_labels.shape[0] == 1:
            raw_labels = raw_labels[0]
        confs = (
            1.0 / (1.0 + np.exp(-np.clip(raw_scores, -60.0, 60.0)))
            if contract.apply_sigmoid
            else raw_scores
        )
        cls_indices = raw_labels

    sx = float(width) if contract.box_coords == "normalized" else 1.0
    sy = float(height) if contract.box_coords == "normalized" else 1.0

    for idx in range(raw_boxes.shape[0]):
        conf = float(confs[idx])
        cls_idx = int(cls_indices[idx])
        if conf < thresh or cls_idx < 0 or cls_idx >= len(classes):
            continue
        b0, b1, b2, b3 = (float(v) for v in raw_boxes[idx])
        if contract.box_format == "cxcywh":
            x0 = (b0 - 0.5 * b2) * sx
            y0 = (b1 - 0.5 * b3) * sy
            x1 = (b0 + 0.5 * b2) * sx
            y1 = (b1 + 0.5 * b3) * sy
        else:
            x0, y0, x1, y1 = b0 * sx, b1 * sy, b2 * sx, b3 * sy
        x0 = max(0.0, min(float(width), x0))
        y0 = max(0.0, min(float(height), y0))
        x1 = max(0.0, min(float(width), x1))
        y1 = max(0.0, min(float(height), y1))
        if x1 > x0 and y1 > y0:
            candidates.append(
                PredictedInstance(label_key=classes[cls_idx], box=(x0, y0, x1, y1), confidence=conf)
            )

    candidates.sort(key=lambda item: -item.confidence)
    if contract.nms_iou_threshold is not None and candidates:
        candidates = _nms_per_class(candidates, contract.nms_iou_threshold)
    return candidates[: contract.max_detections]


@dataclass(frozen=True)
class DetectionParityReading:
    max_box_error: float
    max_score_error: float
    matched: int
    expected_count: int
    actual_count: int
    passed: bool


def compare_detections(
    expected: Sequence[PredictedInstance],
    actual: Sequence[PredictedInstance],
    *,
    box_atol: float,
    score_atol: float,
    min_iou: float,
) -> DetectionParityReading:
    """Match decoded detections by class and highest IoU, asserting box/score tolerances."""
    if len(expected) != len(actual):
        return DetectionParityReading(
            max_box_error=float("inf"),
            max_score_error=float("inf"),
            matched=0,
            expected_count=len(expected),
            actual_count=len(actual),
            passed=False,
        )
    if not expected:
        return DetectionParityReading(
            max_box_error=0.0,
            max_score_error=0.0,
            matched=0,
            expected_count=0,
            actual_count=0,
            passed=True,
        )

    used: set[int] = set()
    worst_box = 0.0
    worst_score = 0.0
    matched = 0
    for exp in expected:
        best_idx = -1
        best_iou = -1.0
        for idx, act in enumerate(actual):
            if idx in used or act.label_key != exp.label_key:
                continue
            iou = _box_iou(exp.box, act.box)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx < 0 or best_iou < min_iou:
            return DetectionParityReading(
                max_box_error=float("inf"),
                max_score_error=float("inf"),
                matched=matched,
                expected_count=len(expected),
                actual_count=len(actual),
                passed=False,
            )
        used.add(best_idx)
        act = actual[best_idx]
        box_err = max(abs(a - b) for a, b in zip(exp.box, act.box, strict=True))
        score_err = abs(exp.confidence - act.confidence)
        worst_box = max(worst_box, box_err)
        worst_score = max(worst_score, score_err)
        matched += 1

    passed = worst_box <= box_atol and worst_score <= score_atol
    return DetectionParityReading(
        max_box_error=worst_box,
        max_score_error=worst_score,
        matched=matched,
        expected_count=len(expected),
        actual_count=len(actual),
        passed=passed,
    )


@dataclass(frozen=True)
class ParitySummary:
    """Many readings as the handful of numbers a verdict is stated in."""

    inputs: int
    failures: int
    worst_map_absolute_error: float
    worst_score_absolute_error: float

    @property
    def passed(self) -> bool:
        return self.inputs > 0 and self.failures == 0


def summarize(readings: Sequence[ParityReading]) -> ParitySummary:
    """No readings is not a pass: a gate that compared nothing has proven nothing."""
    return ParitySummary(
        inputs=len(readings),
        failures=sum(1 for reading in readings if not reading.passed),
        worst_map_absolute_error=max(
            (reading.map_max_absolute_error for reading in readings), default=0.0
        ),
        worst_score_absolute_error=max(
            (reading.score_absolute_error for reading in readings), default=0.0
        ),
    )
