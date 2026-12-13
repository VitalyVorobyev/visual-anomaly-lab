"""The version-three portable deployment manifest (Anomaly + Object Detection).

This is deliberately more explicit than an ONNX graph. The graph computes a map or raw
detection tensors; this contract says which pixels enter it, what its tensors mean, how
scores or boxes are decoded, what license/provenance applies, and which immutable
experiment produced it.
"""

from __future__ import annotations

import re
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from anomaly_lab.models.base import PortableFormat
from anomaly_lab.models.preprocessing import ColorMode
from anomaly_lab.schemas import API_MODEL_CONFIG

BUNDLE_FORMAT_VERSION = 3
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class TensorDtype(StrEnum):
    FLOAT32 = "float32"
    INT64 = "int64"


class TensorLayout(StrEnum):
    NCHW = "NCHW"
    RAW = "RAW"


class CoordinateFrame(StrEnum):
    PREPARED = "prepared"


class TensorSpec(BaseModel):
    model_config = API_MODEL_CONFIG

    name: str
    dtype: TensorDtype
    layout: TensorLayout = TensorLayout.NCHW
    shape: list[int]


class ScalarTensorSpec(BaseModel):
    model_config = API_MODEL_CONFIG

    name: str
    dtype: TensorDtype
    shape: list[int] = Field(default_factory=lambda: [1])


class PixelInputContract(BaseModel):
    model_config = API_MODEL_CONFIG

    coordinate_frame: CoordinateFrame = CoordinateFrame.PREPARED
    color: ColorMode
    value_min: float = 0.0
    value_max: float = 1.0
    width: int
    height: int
    tensor: TensorSpec
    method_normalization: str = "inside_graph"


class MapOutputContract(BaseModel):
    model_config = API_MODEL_CONFIG

    coordinate_frame: CoordinateFrame = CoordinateFrame.PREPARED
    tensor: TensorSpec
    higher_is_more_anomalous: bool = True


class PercentileReducer(BaseModel):
    model_config = API_MODEL_CONFIG

    kind: Literal["percentile_linear"] = "percentile_linear"
    percentile: float = Field(ge=0.0, le=100.0)


class MaxReducer(BaseModel):
    model_config = API_MODEL_CONFIG

    kind: Literal["max"] = "max"


class TopKMeanReducer(BaseModel):
    model_config = API_MODEL_CONFIG

    kind: Literal["top_k_mean"] = "top_k_mean"
    top_k: int = Field(ge=1)


class TensorScore(BaseModel):
    model_config = API_MODEL_CONFIG

    kind: Literal["tensor"] = "tensor"
    tensor: ScalarTensorSpec


ScoreContract = Annotated[
    PercentileReducer | MaxReducer | TopKMeanReducer | TensorScore,
    Field(discriminator="kind"),
]


class DetectionOutputContract(BaseModel):
    """How a detection ONNX graph's raw outputs decode into prepared-pixel boxes."""

    model_config = API_MODEL_CONFIG

    coordinate_frame: CoordinateFrame = CoordinateFrame.PREPARED
    format: Literal["rtdetr_logits_cxcywh", "boxes_scores_labels"]
    boxes_tensor: TensorSpec
    scores_tensor: TensorSpec
    labels_tensor: TensorSpec | None = None
    box_format: Literal["cxcywh", "xyxy"]
    box_coords: Literal["normalized", "prepared_px"]
    apply_sigmoid: bool = True
    default_confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    nms_iou_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    max_detections: int = Field(default=100, ge=1, le=300)


class OperatingPointContract(BaseModel):
    model_config = API_MODEL_CONFIG

    rule: str
    value: float
    subset: str | None = None


class RegionContract(BaseModel):
    model_config = API_MODEL_CONFIG

    profile_revision_id: int
    manifest_sha256: str
    runtime_input_is_prepared: bool = True

    @field_validator("manifest_sha256")
    @classmethod
    def _valid_digest(cls, value: str) -> str:
        if not _SHA256.fullmatch(value):
            raise ValueError("manifest_sha256 must be a lowercase SHA-256 digest")
        return value


class ProvenanceContract(BaseModel):
    """Licence and compute footprint carried with every v3 bundle."""

    model_config = API_MODEL_CONFIG

    license: str
    license_tier: str
    onnx_bytes: int = Field(ge=0)
    param_count: int | None = Field(default=None, ge=0)
    measured_cpu_ms: float | None = Field(default=None, ge=0.0)
    weights_fingerprint: str | None = None


class FileDigest(BaseModel):
    model_config = API_MODEL_CONFIG

    path: str
    bytes: int = Field(ge=0)
    sha256: str

    @field_validator("path")
    @classmethod
    def _safe_relative_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or not value or ".." in path.parts or "\\" in value:
            raise ValueError("bundle file paths must be safe POSIX-relative paths")
        return value

    @field_validator("sha256")
    @classmethod
    def _valid_sha256(cls, value: str) -> str:
        if not _SHA256.fullmatch(value):
            raise ValueError("sha256 must be a lowercase SHA-256 digest")
        return value


class ParityFixture(BaseModel):
    model_config = API_MODEL_CONFIG

    input_path: str
    expected_map_path: str
    expected_score: float
    absolute_tolerance: float = Field(gt=0.0)
    relative_tolerance: float = Field(ge=0.0)
    max_absolute_error: float = Field(ge=0.0)
    score_absolute_error: float = Field(ge=0.0)

    @field_validator("input_path", "expected_map_path")
    @classmethod
    def _safe_fixture_path(cls, value: str) -> str:
        return FileDigest._safe_relative_path(value)


class DetectionParityFixture(BaseModel):
    model_config = API_MODEL_CONFIG

    input_path: str
    expected_detections_path: str
    confidence_threshold: float = Field(ge=0.0, le=1.0)
    box_atol: float = Field(gt=0.0)
    score_atol: float = Field(gt=0.0)
    min_iou: float = Field(default=0.99, gt=0.0, le=1.0)
    max_box_error: float = Field(ge=0.0)
    max_score_error: float = Field(ge=0.0)

    @field_validator("input_path", "expected_detections_path")
    @classmethod
    def _safe_fixture_path(cls, value: str) -> str:
        return FileDigest._safe_relative_path(value)


class SourceExperiment(BaseModel):
    model_config = API_MODEL_CONFIG

    id: int
    model_type: str
    method_config: dict[str, object]
    preprocessing: dict[str, object]


class DeploymentManifest(BaseModel):
    """Everything a non-Python consumer needs to reproduce one fitted method."""

    model_config = API_MODEL_CONFIG

    format_version: int = BUNDLE_FORMAT_VERSION
    task: Literal["anomaly", "object_detection"] = "anomaly"
    portable_format: PortableFormat = PortableFormat.ONNX
    created_at: str
    source: SourceExperiment
    graph_path: str
    opset: int
    input: PixelInputContract
    anomaly_map: MapOutputContract | None = None
    score: ScoreContract | None = None
    operating_point: OperatingPointContract | None = None
    classes: list[str] | None = None
    detection: DetectionOutputContract | None = None
    region: RegionContract
    provenance: ProvenanceContract | None = None
    runtime: str = "ONNX Runtime compatible"
    files: list[FileDigest] = Field(default_factory=list)
    parity: ParityFixture | None = None
    detection_parity: DetectionParityFixture | None = None

    @field_validator("graph_path")
    @classmethod
    def _safe_graph_path(cls, value: str) -> str:
        return FileDigest._safe_relative_path(value)

    @model_validator(mode="after")
    def _check_task_fields(self) -> DeploymentManifest:
        if self.task == "anomaly":
            if self.anomaly_map is None or self.score is None or self.parity is None:
                raise ValueError("anomaly bundle requires anomaly_map, score, and parity")
        elif self.task == "object_detection" and (
            not self.classes or self.detection is None or self.detection_parity is None
        ):
            raise ValueError(
                "object_detection bundle requires classes, detection, and detection_parity"
            )
        return self
