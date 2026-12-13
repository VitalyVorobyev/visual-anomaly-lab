"""The method-owned half of the generic portable-export boundary."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel

from anomaly_lab.deployment.schema import DetectionOutputContract, ScoreContract
from anomaly_lab.models.base import PredictedInstance
from anomaly_lab.models.preprocessing import PreprocessingConfig


class OnnxGraphContract(BaseModel):
    """What the generic bundler needs to execute and describe an exported anomaly graph."""

    opset: int
    input_name: str
    output_name: str
    score: ScoreContract
    absolute_tolerance: float = 2e-5
    relative_tolerance: float = 2e-5


class DetectionOnnxGraphContract(BaseModel):
    """What the generic bundler needs to execute and decode an exported detection graph."""

    opset: int
    input_name: str
    classes: list[str]
    detection: DetectionOutputContract
    box_atol: float = 1e-3
    score_atol: float = 1e-4
    min_iou: float = 0.99


@runtime_checkable
class SupportsOnnxExport(Protocol):
    """A fitted anomaly method that can write its map computation as ONNX (ADR-0034)."""

    def export_onnx(
        self,
        destination: Path,
        preprocessing: PreprocessingConfig,
    ) -> OnnxGraphContract:
        """Write a fitted, static-shape graph and return its public tensor contract."""
        ...

    def portable_reference(self, input_nchw: np.ndarray) -> tuple[np.ndarray, float]:
        """Run the fitted Python semantics on an already-prepared fixture tensor."""
        ...


@runtime_checkable
class SupportsDetectionOnnxExport(Protocol):
    """A fitted detection method that can export a static-shape ONNX graph (Bundle v3)."""

    def export_detection_onnx(
        self,
        destination: Path,
        preprocessing: PreprocessingConfig,
    ) -> DetectionOnnxGraphContract:
        """Write a fitted, static-shape detection graph and return its tensor contract."""
        ...

    def portable_detect_reference(
        self,
        input_nchw: np.ndarray,
        *,
        confidence_threshold: float,
    ) -> list[PredictedInstance]:
        """Run the fitted Python detection semantics on a prepared `[1, C, H, W]` tensor."""
        ...
