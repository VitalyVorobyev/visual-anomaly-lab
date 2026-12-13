//! Verified reader and ONNX Runtime executor for deployment bundle versions 1, 2, and 3
//! (supporting both Anomaly Detection and Object Detection bundles).

use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Component, Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use ort::{
    inputs,
    session::{Session, SessionOutputs, builder::GraphOptimizationLevel},
    value::TensorRef,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const MIN_FORMAT_VERSION: u32 = 1;
const MAX_FORMAT_VERSION: u32 = 3;

#[derive(Debug, Deserialize)]
pub struct Manifest {
    pub format_version: u32,
    #[serde(default = "default_anomaly_task")]
    pub task: String,
    pub portable_format: String,
    pub graph_path: String,
    pub input: PixelInput,
    pub anomaly_map: Option<MapOutput>,
    pub score: Option<ScoreContract>,
    pub operating_point: Option<OperatingPoint>,
    pub classes: Option<Vec<String>>,
    pub detection: Option<DetectionOutputContract>,
    pub provenance: Option<ProvenanceContract>,
    pub files: Vec<FileDigest>,
    pub parity: Option<ParityFixture>,
    pub detection_parity: Option<DetectionParityFixture>,
}

fn default_anomaly_task() -> String {
    "anomaly".to_owned()
}

#[derive(Debug, Deserialize)]
pub struct PixelInput {
    pub coordinate_frame: String,
    pub color: String,
    pub value_min: f32,
    pub value_max: f32,
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub tensor: TensorSpec,
}

#[derive(Debug, Deserialize)]
pub struct MapOutput {
    pub coordinate_frame: String,
    pub higher_is_more_anomalous: bool,
    pub tensor: TensorSpec,
}

#[derive(Debug, Deserialize)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: String,
    pub layout: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Deserialize)]
pub struct ScoreContract {
    pub kind: String,
    pub percentile: Option<f64>,
    pub top_k: Option<usize>,
    pub tensor: Option<ScalarTensorSpec>,
}

#[derive(Debug, Deserialize)]
pub struct ScalarTensorSpec {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Deserialize)]
pub struct DetectionOutputContract {
    pub coordinate_frame: String,
    pub format: String,
    pub boxes_tensor: TensorSpec,
    pub scores_tensor: TensorSpec,
    pub labels_tensor: Option<TensorSpec>,
    pub box_format: String,
    pub box_coords: String,
    pub apply_sigmoid: bool,
    pub default_confidence_threshold: f32,
    pub nms_iou_threshold: Option<f32>,
    pub max_detections: usize,
}

#[derive(Debug, Deserialize)]
pub struct ProvenanceContract {
    pub license: String,
    pub license_tier: String,
    pub onnx_bytes: u64,
    pub param_count: Option<u64>,
    pub measured_cpu_ms: Option<f64>,
    pub weights_fingerprint: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct OperatingPoint {
    pub rule: String,
    pub value: f32,
    pub subset: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct FileDigest {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Deserialize)]
pub struct ParityFixture {
    pub input_path: String,
    pub expected_map_path: String,
    pub expected_score: f32,
    pub absolute_tolerance: f32,
    pub relative_tolerance: f32,
}

#[derive(Debug, Deserialize)]
pub struct DetectionParityFixture {
    pub input_path: String,
    pub expected_detections_path: String,
    pub confidence_threshold: f32,
    pub box_atol: f32,
    pub score_atol: f32,
    pub min_iou: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DetectionInstance {
    pub label_key: String,
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
    pub confidence: f32,
}

#[derive(Debug, Deserialize)]
struct ExpectedDetectionsPayload {
    instances: Vec<DetectionInstance>,
}

/// Anomaly-detection bundle handle (kept as `Bundle` for backwards compatibility).
#[derive(Debug)]
pub struct Bundle {
    root: PathBuf,
    pub manifest: Manifest,
}

/// Object-detection bundle handle (Bundle v3).
#[derive(Debug)]
pub struct DetectionBundle {
    root: PathBuf,
    pub manifest: Manifest,
}

/// Unified handle over either an Anomaly or Object Detection deployment bundle.
#[derive(Debug)]
pub enum LoadedBundle {
    Anomaly(Bundle),
    Detection(DetectionBundle),
}

#[derive(Debug, Serialize)]
pub struct InferenceReport {
    pub status: &'static str,
    pub provider: &'static str,
    pub score: f32,
    pub operating_point: Option<f32>,
    pub predicted_defect: Option<bool>,
    pub inference_ms: f64,
    pub map_elements: usize,
    pub map_min: f32,
    pub map_max: f32,
}

#[derive(Debug, Serialize)]
pub struct DetectionReport {
    pub status: &'static str,
    pub task: &'static str,
    pub provider: &'static str,
    pub inference_ms: f64,
    pub count: usize,
    pub detections: Vec<DetectionInstance>,
}

#[derive(Debug, Serialize)]
pub struct VerificationReport {
    pub status: &'static str,
    pub task: &'static str,
    pub format_version: u32,
    pub provider: &'static str,
    pub checked_files: usize,
    pub map_max_absolute_error: f32,
    pub score_absolute_error: f32,
    pub inference_ms: f64,
}

#[derive(Debug, Serialize)]
pub struct DetectionVerificationReport {
    pub status: &'static str,
    pub task: &'static str,
    pub format_version: u32,
    pub provider: &'static str,
    pub checked_files: usize,
    pub detections_matched: usize,
    pub max_box_error: f32,
    pub max_score_error: f32,
    pub inference_ms: f64,
}

impl LoadedBundle {
    /// Open and checksum-verify any supported Anomaly (v1–v3) or Detection (v3) bundle.
    ///
    /// # Errors
    ///
    /// Returns an error if the manifest is invalid, payloads fail SHA-256 verification,
    /// or required files are missing.
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let (canonical_root, manifest) = load_and_verify_files(root.as_ref())?;
        match manifest.task.as_str() {
            "anomaly" => {
                validate_anomaly_manifest(&manifest)?;
                ensure_checksummed(&manifest)?;
                Ok(Self::Anomaly(Bundle {
                    root: canonical_root,
                    manifest,
                }))
            }
            "object_detection" => {
                validate_detection_manifest(&manifest)?;
                ensure_detection_checksummed(&manifest)?;
                Ok(Self::Detection(DetectionBundle {
                    root: canonical_root,
                    manifest,
                }))
            }
            other => bail!("unsupported bundle task {other}"),
        }
    }
}

impl Bundle {
    /// Read an anomaly bundle, validate its version and semantics, and verify every payload hash.
    ///
    /// # Errors
    ///
    /// Returns an error for an unreadable or unsupported manifest, unsafe payload path,
    /// symlink, missing file, byte-count mismatch, or SHA-256 mismatch.
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        match LoadedBundle::open(root)? {
            LoadedBundle::Anomaly(bundle) => Ok(bundle),
            LoadedBundle::Detection(_) => {
                bail!(
                    "bundle task is object_detection; use LoadedBundle::open or DetectionBundle::open"
                )
            }
        }
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Execute one already-prepared little-endian NCHW float32 tensor.
    ///
    /// # Errors
    ///
    /// Returns an error when the input cannot be read or violates the manifest, or
    /// when ONNX Runtime cannot load or execute the graph.
    pub fn infer_file(&self, input_path: impl AsRef<Path>) -> Result<(InferenceReport, Vec<f32>)> {
        let input = read_f32(
            input_path.as_ref(),
            element_count(&self.manifest.input.tensor.shape)?,
        )?;
        self.infer(&input)
    }

    /// Execute one already-prepared NCHW float32 tensor held in memory.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid input values or shape, graph/runtime failures,
    /// output-contract violations, or an unsupported score reducer.
    pub fn infer(&self, input: &[f32]) -> Result<(InferenceReport, Vec<f32>)> {
        let anomaly_map = self
            .manifest
            .anomaly_map
            .as_ref()
            .context("manifest missing anomaly_map")?;
        let expected_input = element_count(&self.manifest.input.tensor.shape)?;
        ensure!(
            input.len() == expected_input,
            "input has {} float32 values; expected {expected_input}",
            input.len()
        );
        ensure!(
            input.iter().all(|value| value.is_finite()),
            "input contains a non-finite value"
        );
        let shape = to_i64_shape(&self.manifest.input.tensor.shape)?;
        let graph = resolve_payload(&self.root, &self.manifest.graph_path)?;
        let mut session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?
            .commit_from_file(graph)
            .context("load ONNX graph")?;
        let tensor = TensorRef::from_array_view((shape, input))?;
        let started = Instant::now();
        let outputs = session.run(inputs![self.manifest.input.tensor.name.as_str() => tensor])?;
        let output = outputs
            .get(anomaly_map.tensor.name.as_str())
            .context("graph did not return the declared anomaly-map tensor")?;
        let (actual_shape, map) = output.try_extract_tensor::<f32>()?;
        let expected_output_shape = to_i64_shape(&anomaly_map.tensor.shape)?;
        ensure!(
            actual_shape.as_ref() == expected_output_shape,
            "anomaly-map shape {actual_shape:?} does not match manifest {:?}",
            anomaly_map.tensor.shape
        );
        ensure!(!map.is_empty(), "anomaly map is empty");
        ensure!(
            map.iter().all(|value| value.is_finite()),
            "anomaly map contains a non-finite value"
        );
        let map = map.to_vec();
        let score = self.resolve_score(&outputs, &map)?;
        let operating_point = self
            .manifest
            .operating_point
            .as_ref()
            .map(|point| point.value);
        let report = InferenceReport {
            status: "ok",
            provider: "CPUExecutionProvider",
            score,
            operating_point,
            predicted_defect: operating_point.map(|threshold| score >= threshold),
            inference_ms: started.elapsed().as_secs_f64() * 1_000.0,
            map_elements: map.len(),
            map_min: map.iter().copied().fold(f32::INFINITY, f32::min),
            map_max: map.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        };
        Ok((report, map))
    }

    fn resolve_score(&self, outputs: &SessionOutputs<'_>, map: &[f32]) -> Result<f32> {
        let score_cfg = self
            .manifest
            .score
            .as_ref()
            .context("manifest missing score contract")?;
        match score_cfg.kind.as_str() {
            "percentile_linear" => percentile_linear(
                map,
                score_cfg
                    .percentile
                    .context("percentile score contract has no percentile")?,
            ),
            "max" => Ok(map.iter().copied().fold(f32::NEG_INFINITY, f32::max)),
            "top_k_mean" => top_k_mean(
                map,
                score_cfg
                    .top_k
                    .context("top-k score contract has no top_k")?,
            ),
            "tensor" => {
                let tensor = score_cfg
                    .tensor
                    .as_ref()
                    .context("tensor score contract has no tensor")?;
                let output = outputs
                    .get(tensor.name.as_str())
                    .context("graph did not return the declared score tensor")?;
                let (shape, values) = output.try_extract_tensor::<f32>()?;
                let expected = to_i64_shape(&tensor.shape)?;
                ensure!(
                    shape.as_ref() == expected,
                    "score shape {shape:?} does not match manifest {:?}",
                    tensor.shape
                );
                ensure!(values.len() == 1, "score tensor must contain one value");
                let score = values[0];
                ensure!(
                    score.is_finite(),
                    "score tensor contains a non-finite value"
                );
                Ok(score)
            }
            kind => bail!("unsupported score contract {kind}"),
        }
    }

    /// Run the bundled deterministic fixture and enforce its published tolerances.
    ///
    /// # Errors
    ///
    /// Returns an error when inference fails or any anomaly-map or score value exceeds
    /// the manifest's parity tolerance.
    pub fn verify_fixture(&self) -> Result<VerificationReport> {
        let parity = self
            .manifest
            .parity
            .as_ref()
            .context("manifest missing parity fixture")?;
        let anomaly_map = self
            .manifest
            .anomaly_map
            .as_ref()
            .context("manifest missing anomaly_map")?;
        let input = resolve_payload(&self.root, &parity.input_path)?;
        let expected_map_path = resolve_payload(&self.root, &parity.expected_map_path)?;
        let expected_map = read_f32(
            &expected_map_path,
            element_count(&anomaly_map.tensor.shape)?,
        )?;
        let (report, actual_map) = self.infer_file(input)?;
        let map_max_absolute_error = actual_map
            .iter()
            .zip(&expected_map)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        for (index, (actual, expected)) in actual_map.iter().zip(&expected_map).enumerate() {
            let allowed = parity.absolute_tolerance + parity.relative_tolerance * expected.abs();
            ensure!(
                (actual - expected).abs() <= allowed,
                "fixture map parity failed at element {index}: actual {actual}, expected {expected}, allowed {allowed}"
            );
        }
        let score_absolute_error = (report.score - parity.expected_score).abs();
        ensure!(
            score_absolute_error <= parity.absolute_tolerance,
            "fixture score parity failed: actual {}, expected {}, tolerance {}",
            report.score,
            parity.expected_score,
            parity.absolute_tolerance
        );
        Ok(VerificationReport {
            status: "ok",
            task: "anomaly",
            format_version: self.manifest.format_version,
            provider: report.provider,
            checked_files: self.manifest.files.len(),
            map_max_absolute_error,
            score_absolute_error,
            inference_ms: report.inference_ms,
        })
    }
}

impl DetectionBundle {
    /// Read and validate an object-detection Bundle v3.
    ///
    /// # Errors
    ///
    /// Returns an error if the bundle is not an `object_detection` bundle or fails checksums.
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        match LoadedBundle::open(root)? {
            LoadedBundle::Detection(bundle) => Ok(bundle),
            LoadedBundle::Anomaly(_) => bail!("bundle task is anomaly, not object_detection"),
        }
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Execute one already-prepared little-endian NCHW float32 tensor.
    ///
    /// # Errors
    ///
    /// Returns an error if the input file is invalid or ORT execution fails.
    pub fn infer_file(
        &self,
        input_path: impl AsRef<Path>,
        confidence_override: Option<f32>,
    ) -> Result<DetectionReport> {
        let input = read_f32(
            input_path.as_ref(),
            element_count(&self.manifest.input.tensor.shape)?,
        )?;
        self.infer(&input, confidence_override)
    }

    /// Execute one already-prepared NCHW float32 tensor held in memory.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid input shape/values or ONNX Runtime output mismatches.
    pub fn infer(
        &self,
        input: &[f32],
        confidence_override: Option<f32>,
    ) -> Result<DetectionReport> {
        let det_cfg = self
            .manifest
            .detection
            .as_ref()
            .context("manifest missing detection contract")?;
        let classes = self
            .manifest
            .classes
            .as_ref()
            .context("manifest missing classes")?;
        let expected_input = element_count(&self.manifest.input.tensor.shape)?;
        ensure!(
            input.len() == expected_input,
            "input has {} float32 values; expected {expected_input}",
            input.len()
        );
        ensure!(
            input.iter().all(|value| value.is_finite()),
            "input contains a non-finite value"
        );
        let shape = to_i64_shape(&self.manifest.input.tensor.shape)?;
        let graph = resolve_payload(&self.root, &self.manifest.graph_path)?;
        let mut session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?
            .commit_from_file(graph)
            .context("load ONNX graph")?;
        let tensor = TensorRef::from_array_view((shape, input))?;
        let started = Instant::now();
        let outputs = session.run(inputs![self.manifest.input.tensor.name.as_str() => tensor])?;
        let inference_ms = started.elapsed().as_secs_f64() * 1_000.0;

        let height = self.manifest.input.tensor.shape[2];
        let width = self.manifest.input.tensor.shape[3];
        let detections = decode_detection_outputs(
            &outputs,
            det_cfg,
            classes,
            width,
            height,
            confidence_override,
        )?;
        Ok(DetectionReport {
            status: "ok",
            task: "object_detection",
            provider: "CPUExecutionProvider",
            inference_ms,
            count: detections.len(),
            detections,
        })
    }

    /// Verify the bundled deterministic detection parity fixture.
    ///
    /// # Errors
    ///
    /// Returns an error if counts, matched `IoUs`, boxes, or scores violate manifest tolerances.
    pub fn verify_fixture(&self) -> Result<DetectionVerificationReport> {
        let parity = self
            .manifest
            .detection_parity
            .as_ref()
            .context("manifest missing detection_parity fixture")?;
        let input = resolve_payload(&self.root, &parity.input_path)?;
        let expected_path = resolve_payload(&self.root, &parity.expected_detections_path)?;
        let expected: ExpectedDetectionsPayload = serde_json::from_slice(
            &fs::read(&expected_path)
                .with_context(|| format!("read {}", expected_path.display()))?,
        )
        .context("parse expected-detections.json")?;
        let report = self.infer_file(input, Some(parity.confidence_threshold))?;
        let actual = &report.detections;
        ensure!(
            actual.len() == expected.instances.len(),
            "detection parity count mismatch: expected {}, actual {}",
            expected.instances.len(),
            actual.len()
        );
        let mut used = vec![false; actual.len()];
        let mut max_box_error = 0.0_f32;
        let mut max_score_error = 0.0_f32;
        for exp in &expected.instances {
            let mut best_idx: Option<usize> = None;
            let mut best_iou = -1.0_f32;
            for (idx, act) in actual.iter().enumerate() {
                if used[idx] || act.label_key != exp.label_key {
                    continue;
                }
                let iou = box_iou(exp.bbox, act.bbox);
                if iou > best_iou {
                    best_iou = iou;
                    best_idx = Some(idx);
                }
            }
            let idx = best_idx.with_context(|| {
                format!("no matching detection for expected class {}", exp.label_key)
            })?;
            ensure!(
                best_iou >= parity.min_iou,
                "detection IoU {best_iou} below min_iou {}",
                parity.min_iou
            );
            used[idx] = true;
            let act = &actual[idx];
            for c in 0..4 {
                max_box_error = max_box_error.max((exp.bbox[c] - act.bbox[c]).abs());
            }
            max_score_error = max_score_error.max((exp.confidence - act.confidence).abs());
        }
        ensure!(
            max_box_error <= parity.box_atol,
            "detection max box error {max_box_error} exceeds tolerance {}",
            parity.box_atol
        );
        ensure!(
            max_score_error <= parity.score_atol,
            "detection max score error {max_score_error} exceeds tolerance {}",
            parity.score_atol
        );
        Ok(DetectionVerificationReport {
            status: "ok",
            task: "object_detection",
            format_version: self.manifest.format_version,
            provider: report.provider,
            checked_files: self.manifest.files.len(),
            detections_matched: expected.instances.len(),
            max_box_error,
            max_score_error,
            inference_ms: report.inference_ms,
        })
    }
}

#[allow(clippy::cast_precision_loss)]
fn decode_detection_outputs(
    outputs: &SessionOutputs<'_>,
    contract: &DetectionOutputContract,
    classes: &[String],
    width: usize,
    height: usize,
    confidence_override: Option<f32>,
) -> Result<Vec<DetectionInstance>> {
    let thresh = confidence_override.unwrap_or(contract.default_confidence_threshold);
    let boxes_out = outputs
        .get(contract.boxes_tensor.name.as_str())
        .with_context(|| format!("missing boxes tensor {}", contract.boxes_tensor.name))?;
    let (boxes_shape, boxes_flat) = boxes_out.try_extract_tensor::<f32>()?;
    ensure!(
        boxes_shape.len() >= 2 && boxes_shape[boxes_shape.len() - 1] == 4,
        "boxes tensor has invalid shape {boxes_shape:?}"
    );
    let num_queries = usize::try_from(boxes_shape[boxes_shape.len() - 2])?;

    let scores_out = outputs
        .get(contract.scores_tensor.name.as_str())
        .with_context(|| format!("missing scores tensor {}", contract.scores_tensor.name))?;
    let (scores_shape, scores_flat) = scores_out.try_extract_tensor::<f32>()?;

    let sx = if contract.box_coords == "normalized" {
        width as f32
    } else {
        1.0
    };
    let sy = if contract.box_coords == "normalized" {
        height as f32
    } else {
        1.0
    };
    let bounds = (sx, sy, width as f32, height as f32);

    let mut candidates = if contract.format == "rtdetr_logits_cxcywh" {
        let num_classes = usize::try_from(*scores_shape.last().context("empty scores shape")?)?;
        ensure!(
            scores_flat.len() == num_queries * num_classes,
            "rtdetr scores length mismatch"
        );
        decode_rtdetr(
            boxes_flat,
            scores_flat,
            num_queries,
            num_classes,
            contract,
            classes,
            thresh,
            bounds,
        )
    } else {
        let labels_spec = contract
            .labels_tensor
            .as_ref()
            .context("boxes_scores_labels format requires labels_tensor")?;
        let labels_out = outputs
            .get(labels_spec.name.as_str())
            .with_context(|| format!("missing labels tensor {}", labels_spec.name))?;
        let (_ls, labels_flat) = labels_out.try_extract_tensor::<i64>()?;
        ensure!(
            scores_flat.len() == num_queries && labels_flat.len() == num_queries,
            "boxes_scores_labels tensor lengths disagree"
        );
        decode_boxes_scores_labels(
            boxes_flat,
            scores_flat,
            labels_flat,
            num_queries,
            contract,
            classes,
            thresh,
            bounds,
        )
    };

    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    if let Some(iou_thresh) = contract.nms_iou_threshold {
        candidates = nms_per_class(candidates, iou_thresh);
    }
    candidates.truncate(contract.max_detections);
    Ok(candidates)
}

#[allow(clippy::too_many_arguments)]
fn decode_rtdetr(
    boxes_flat: &[f32],
    scores_flat: &[f32],
    num_queries: usize,
    num_classes: usize,
    contract: &DetectionOutputContract,
    classes: &[String],
    thresh: f32,
    (sx, sy, max_w, max_h): (f32, f32, f32, f32),
) -> Vec<DetectionInstance> {
    let mut out = Vec::new();
    for q in 0..num_queries {
        let slice = &scores_flat[q * num_classes..(q + 1) * num_classes];
        let mut best_c = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for (c, &val) in slice.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_c = c;
            }
        }
        let conf = if contract.apply_sigmoid {
            sigmoid(best_val)
        } else {
            best_val
        };
        if conf < thresh || best_c >= classes.len() {
            continue;
        }
        let raw = &boxes_flat[q * 4..(q + 1) * 4];
        if let Some(bbox) = to_xyxy_clipped(raw, &contract.box_format, sx, sy, max_w, max_h) {
            out.push(DetectionInstance {
                label_key: classes[best_c].clone(),
                bbox,
                confidence: conf,
            });
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn decode_boxes_scores_labels(
    boxes_flat: &[f32],
    scores_flat: &[f32],
    labels_flat: &[i64],
    num_queries: usize,
    contract: &DetectionOutputContract,
    classes: &[String],
    thresh: f32,
    (sx, sy, max_w, max_h): (f32, f32, f32, f32),
) -> Vec<DetectionInstance> {
    let mut out = Vec::new();
    for q in 0..num_queries {
        let conf = if contract.apply_sigmoid {
            sigmoid(scores_flat[q])
        } else {
            scores_flat[q]
        };
        let Ok(cls_idx) = usize::try_from(labels_flat[q]) else {
            continue;
        };
        if conf < thresh || cls_idx >= classes.len() {
            continue;
        }
        let raw = &boxes_flat[q * 4..(q + 1) * 4];
        if let Some(bbox) = to_xyxy_clipped(raw, &contract.box_format, sx, sy, max_w, max_h) {
            out.push(DetectionInstance {
                label_key: classes[cls_idx].clone(),
                bbox,
                confidence: conf,
            });
        }
    }
    out
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-60.0, 60.0)).exp())
}

fn to_xyxy_clipped(
    raw: &[f32],
    box_format: &str,
    sx: f32,
    sy: f32,
    max_w: f32,
    max_h: f32,
) -> Option<[f32; 4]> {
    let (x0, y0, x1, y1) = if box_format == "cxcywh" {
        (
            (raw[0] - 0.5 * raw[2]) * sx,
            (raw[1] - 0.5 * raw[3]) * sy,
            (raw[0] + 0.5 * raw[2]) * sx,
            (raw[1] + 0.5 * raw[3]) * sy,
        )
    } else {
        (raw[0] * sx, raw[1] * sy, raw[2] * sx, raw[3] * sy)
    };
    let cx0 = x0.clamp(0.0, max_w);
    let cy0 = y0.clamp(0.0, max_h);
    let cx1 = x1.clamp(0.0, max_w);
    let cy1 = y1.clamp(0.0, max_h);
    (cx1 > cx0 && cy1 > cy0).then_some([cx0, cy0, cx1, cy1])
}

fn box_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    let iw = (ix1 - ix0).max(0.0);
    let ih = (iy1 - iy0).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

fn nms_per_class(
    mut instances: Vec<DetectionInstance>,
    iou_threshold: f32,
) -> Vec<DetectionInstance> {
    instances.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut by_class: HashMap<String, Vec<DetectionInstance>> = HashMap::new();
    for inst in instances {
        by_class
            .entry(inst.label_key.clone())
            .or_default()
            .push(inst);
    }
    let mut kept = Vec::new();
    for (_, group) in by_class {
        let mut chosen: Vec<DetectionInstance> = Vec::new();
        for cand in group {
            if chosen
                .iter()
                .all(|prev| box_iou(cand.bbox, prev.bbox) <= iou_threshold)
            {
                chosen.push(cand);
            }
        }
        kept.extend(chosen);
    }
    kept.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    kept
}

fn load_and_verify_files(root: &Path) -> Result<(PathBuf, Manifest)> {
    ensure!(
        root.is_dir(),
        "bundle root is not a directory: {}",
        root.display()
    );
    let canonical = root
        .canonicalize()
        .with_context(|| format!("canonicalize bundle root {}", root.display()))?;
    let manifest_path = canonical.join("manifest.json");
    reject_symlink(&manifest_path)?;
    let manifest: Manifest = serde_json::from_slice(
        &fs::read(&manifest_path).with_context(|| format!("read {}", manifest_path.display()))?,
    )
    .context("parse manifest.json")?;
    validate_common_manifest(&manifest)?;

    let mut seen = HashSet::new();
    for item in &manifest.files {
        ensure!(
            seen.insert(item.path.as_str()),
            "duplicate payload path {}",
            item.path
        );
        let path = resolve_payload(&canonical, &item.path)?;
        reject_symlink(&path)?;
        let content = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        ensure!(
            u64::try_from(content.len())? == item.bytes,
            "byte count mismatch for {}: manifest {}, actual {}",
            item.path,
            item.bytes,
            content.len()
        );
        ensure!(
            sha256(&content) == item.sha256,
            "SHA-256 mismatch for {}",
            item.path
        );
    }
    Ok((canonical, manifest))
}

fn ensure_checksummed(manifest: &Manifest) -> Result<()> {
    let parity = manifest.parity.as_ref().context("missing parity")?;
    let paths: HashSet<&str> = manifest.files.iter().map(|f| f.path.as_str()).collect();
    for required in [
        manifest.graph_path.as_str(),
        parity.input_path.as_str(),
        parity.expected_map_path.as_str(),
    ] {
        ensure!(
            paths.contains(required),
            "required payload {required} is not checksummed"
        );
    }
    Ok(())
}

fn ensure_detection_checksummed(manifest: &Manifest) -> Result<()> {
    let parity = manifest
        .detection_parity
        .as_ref()
        .context("missing detection_parity")?;
    let paths: HashSet<&str> = manifest.files.iter().map(|f| f.path.as_str()).collect();
    for required in [
        manifest.graph_path.as_str(),
        parity.input_path.as_str(),
        parity.expected_detections_path.as_str(),
    ] {
        ensure!(
            paths.contains(required),
            "required payload {required} is not checksummed"
        );
    }
    Ok(())
}

/// Write contiguous little-endian float32 values.
///
/// # Errors
///
/// Returns an error when the destination cannot be written.
pub fn write_f32(path: impl AsRef<Path>, values: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path.as_ref(), bytes).with_context(|| format!("write {}", path.as_ref().display()))
}

#[allow(clippy::float_cmp)] // The bundle contract names the exact canonical range [0, 1].
fn validate_common_manifest(manifest: &Manifest) -> Result<()> {
    ensure!(
        (MIN_FORMAT_VERSION..=MAX_FORMAT_VERSION).contains(&manifest.format_version),
        "unsupported bundle format version {}; runner supports {} through {}",
        manifest.format_version,
        MIN_FORMAT_VERSION,
        MAX_FORMAT_VERSION
    );
    ensure!(
        manifest.portable_format == "onnx",
        "portable_format must be onnx"
    );
    let tensor = &manifest.input.tensor;
    ensure!(tensor.dtype == "float32", "input dtype must be float32");
    ensure!(tensor.layout == "NCHW", "input layout must be NCHW");
    ensure!(tensor.shape.len() == 4, "input must have four dimensions");
    ensure!(
        tensor.shape.iter().all(|&dimension| dimension > 0),
        "input has a zero dimension"
    );
    ensure!(tensor.shape[0] == 1, "input batch dimension must be one");
    ensure!(!tensor.name.is_empty(), "input tensor name is empty");
    ensure!(
        manifest.input.coordinate_frame == "prepared",
        "input frame must be prepared"
    );
    ensure!(
        manifest.input.value_min == 0.0 && manifest.input.value_max == 1.0,
        "input range must be [0, 1]"
    );
    let expected_channels = match manifest.input.color.as_str() {
        "rgb" => 3,
        "grayscale" => 1,
        color => bail!("unsupported input color mode {color}"),
    };
    ensure!(
        manifest.input.tensor.shape[1] == expected_channels,
        "input color and channel count disagree"
    );
    Ok(())
}

fn validate_anomaly_manifest(manifest: &Manifest) -> Result<()> {
    let anomaly_map = manifest
        .anomaly_map
        .as_ref()
        .context("anomaly manifest missing anomaly_map")?;
    let score = manifest
        .score
        .as_ref()
        .context("anomaly manifest missing score")?;
    let parity = manifest
        .parity
        .as_ref()
        .context("anomaly manifest missing parity")?;
    let tensor = &anomaly_map.tensor;
    ensure!(
        tensor.dtype == "float32",
        "anomaly_map dtype must be float32"
    );
    ensure!(tensor.layout == "NCHW", "anomaly_map layout must be NCHW");
    ensure!(
        tensor.shape.len() == 4 && tensor.shape[0] == 1 && tensor.shape[1] == 1,
        "anomaly_map must have shape [1, 1, H, W]"
    );
    ensure!(
        manifest.input.tensor.shape[2..] == tensor.shape[2..],
        "input and anomaly map spatial dimensions differ"
    );
    ensure!(
        anomaly_map.coordinate_frame == "prepared",
        "anomaly-map frame must be prepared"
    );
    ensure!(
        anomaly_map.higher_is_more_anomalous,
        "unsupported score direction"
    );
    match score.kind.as_str() {
        "percentile_linear" => ensure!(
            (0.0..=100.0).contains(
                &score
                    .percentile
                    .context("percentile score contract has no percentile")?
            ),
            "score percentile is outside [0, 100]"
        ),
        "max" => {}
        "top_k_mean" => ensure!(
            score.top_k.context("top-k score contract has no top_k")? > 0,
            "score top_k must be positive"
        ),
        "tensor" => {
            let t = score
                .tensor
                .as_ref()
                .context("tensor score contract has no tensor")?;
            ensure!(t.dtype == "float32", "score dtype must be float32");
            ensure!(t.shape == [1], "score tensor shape must be [1]");
            ensure!(!t.name.is_empty(), "score tensor name is empty");
        }
        kind => bail!("unsupported score contract {kind}"),
    }
    ensure!(
        parity.absolute_tolerance > 0.0,
        "absolute tolerance must be positive"
    );
    ensure!(
        parity.relative_tolerance >= 0.0,
        "relative tolerance must be non-negative"
    );
    Ok(())
}

fn validate_detection_manifest(manifest: &Manifest) -> Result<()> {
    ensure!(
        manifest.format_version >= 3,
        "object_detection bundles require format_version >= 3"
    );
    let classes = manifest
        .classes
        .as_ref()
        .context("detection manifest missing classes")?;
    ensure!(!classes.is_empty(), "detection manifest has empty classes");
    let det = manifest
        .detection
        .as_ref()
        .context("detection manifest missing detection contract")?;
    let parity = manifest
        .detection_parity
        .as_ref()
        .context("detection manifest missing detection_parity")?;
    ensure!(
        det.coordinate_frame == "prepared",
        "detection coordinate_frame must be prepared"
    );
    ensure!(
        matches!(
            det.format.as_str(),
            "rtdetr_logits_cxcywh" | "boxes_scores_labels"
        ),
        "unsupported detection output format {}",
        det.format
    );
    ensure!(
        matches!(det.box_format.as_str(), "cxcywh" | "xyxy"),
        "unsupported box_format {}",
        det.box_format
    );
    ensure!(
        matches!(det.box_coords.as_str(), "normalized" | "prepared_px"),
        "unsupported box_coords {}",
        det.box_coords
    );
    ensure!(
        parity.box_atol > 0.0 && parity.score_atol > 0.0,
        "tolerances must be positive"
    );
    Ok(())
}

fn to_i64_shape(shape: &[usize]) -> Result<Vec<i64>> {
    shape
        .iter()
        .map(|&dimension| i64::try_from(dimension))
        .collect::<std::result::Result<_, _>>()
        .map_err(Into::into)
}

fn resolve_payload(root: &Path, relative: &str) -> Result<PathBuf> {
    let relative_path = Path::new(relative);
    ensure!(!relative.is_empty(), "bundle payload path is empty");
    ensure!(
        relative_path
            .components()
            .all(|component| matches!(component, Component::Normal(_))),
        "unsafe bundle payload path {relative}"
    );
    Ok(root.join(relative_path))
}

fn reject_symlink(path: &Path) -> Result<()> {
    let metadata =
        fs::symlink_metadata(path).with_context(|| format!("inspect {}", path.display()))?;
    ensure!(
        metadata.file_type().is_file(),
        "payload is not a regular file: {}",
        path.display()
    );
    ensure!(
        !metadata.file_type().is_symlink(),
        "payload is a symlink: {}",
        path.display()
    );
    Ok(())
}

fn sha256(content: &[u8]) -> String {
    format!("{:x}", Sha256::digest(content))
}

fn element_count(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1_usize, |count, &dimension| {
        count
            .checked_mul(dimension)
            .context("tensor element count overflows usize")
    })
}

fn read_f32(path: &Path, expected: usize) -> Result<Vec<f32>> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let expected_bytes = expected
        .checked_mul(size_of::<f32>())
        .context("tensor byte count overflows usize")?;
    ensure!(
        bytes.len() == expected_bytes,
        "{} has {} bytes; expected {}",
        path.display(),
        bytes.len(),
        expected_bytes
    );
    let (words, remainder) = bytes.as_chunks::<{ size_of::<f32>() }>();
    debug_assert!(
        remainder.is_empty(),
        "the length check above rules this out"
    );
    Ok(words.iter().copied().map(f32::from_le_bytes).collect())
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn percentile_linear(values: &[f32], percentile: f64) -> Result<f32> {
    ensure!(!values.is_empty(), "cannot reduce an empty anomaly map");
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "cannot reduce non-finite values"
    );
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    let position = (sorted.len() - 1) as f64 * percentile / 100.0;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let fraction = (position - lower as f64) as f32;
    Ok(sorted[lower] + (sorted[upper] - sorted[lower]) * fraction)
}

#[allow(clippy::cast_precision_loss)]
fn top_k_mean(values: &[f32], top_k: usize) -> Result<f32> {
    ensure!(!values.is_empty(), "cannot reduce an empty anomaly map");
    ensure!(top_k > 0, "top_k must be positive");
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "cannot reduce non-finite values"
    );
    let count = top_k.min(values.len());
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    Ok(sorted[sorted.len() - count..].iter().sum::<f32>() / count as f32)
}

#[cfg(test)]
mod tests {
    use super::{
        DetectionInstance, box_iou, nms_per_class, percentile_linear, resolve_payload, top_k_mean,
    };
    use std::path::Path;

    #[test]
    fn linear_percentile_matches_numpy_definition() {
        let values = [0.0, 10.0, 20.0, 30.0];
        for (percentile, expected) in [(0.0, 0.0), (50.0, 15.0), (95.0, 28.5), (100.0, 30.0)] {
            let actual = percentile_linear(&values, percentile).unwrap();
            assert!((actual - expected).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn bundle_paths_are_posix_relative() {
        let root = Path::new("bundle");
        assert!(resolve_payload(root, "fixture/input.f32").is_ok());
        assert!(resolve_payload(root, "../secret").is_err());
        assert!(resolve_payload(root, "/tmp/model.onnx").is_err());
    }

    #[test]
    fn top_k_mean_caps_at_the_map_size() {
        assert!((top_k_mean(&[1.0, 4.0, 2.0, 3.0], 2).unwrap() - 3.5).abs() < f32::EPSILON);
        assert!((top_k_mean(&[1.0, 3.0], 20).unwrap() - 2.0).abs() < f32::EPSILON);
        assert!(top_k_mean(&[1.0], 0).is_err());
    }

    #[test]
    fn nms_suppresses_same_class_overlap_and_keeps_other_class() {
        let a = DetectionInstance {
            label_key: "part".to_owned(),
            bbox: [10.0, 10.0, 30.0, 30.0],
            confidence: 0.9,
        };
        let b = DetectionInstance {
            label_key: "part".to_owned(),
            bbox: [11.0, 11.0, 31.0, 31.0],
            confidence: 0.7,
        };
        let c = DetectionInstance {
            label_key: "screw".to_owned(),
            bbox: [10.0, 10.0, 30.0, 30.0],
            confidence: 0.8,
        };
        assert!(box_iou(a.bbox, b.bbox) > 0.8);
        let kept = nms_per_class(vec![b, a, c], 0.5);
        assert_eq!(kept.len(), 2);
        assert!((kept[0].confidence - 0.9).abs() < f32::EPSILON);
        assert_eq!(kept[1].label_key, "screw");
    }
}
