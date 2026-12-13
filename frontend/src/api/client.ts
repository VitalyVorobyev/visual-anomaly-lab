/**
 * The typed HTTP client, and readable names for the schemas it speaks.
 *
 * `generated.ts` is produced from the backend's OpenAPI schema by
 * `scripts/gen-api-types.sh` and committed, so `tsc` and CI work without a running
 * backend. Regenerate it whenever a route or schema changes; the diff *is* the API
 * contract changing.
 *
 * Every type below is an alias into that file rather than a hand-written interface. A
 * field the backend renames becomes a type error here, which is the whole point (ADR-0012).
 */

import createClient from "openapi-fetch";

import { resolveApiBaseUrl } from "./baseUrl";
import type { components, paths } from "./generated";

export const apiBaseUrl = resolveApiBaseUrl();

export const api = createClient<paths>({ baseUrl: apiBaseUrl });

type Schemas = components["schemas"];

export type HealthResponse = Schemas["HealthResponse"];

export type Label = Schemas["Label"];
export type TruthKind = Schemas["TruthKind"];
export type ClassGeometry = Schemas["ClassGeometry"];
export type ClassCount = Schemas["ClassCount"];
export type LabelSource = Schemas["LabelSource"];
export type Subset = Schemas["Subset"];
export type Channel = Schemas["Channel"];

export type BulkLabelFilter = Schemas["BulkLabelFilter"];
export type BulkLabelRequest = Schemas["BulkLabelRequest"];

export type DatasetSummary = Schemas["DatasetSummary"];
export type DatasetDetail = Schemas["DatasetDetail"];
export type DatasetDeletionPreview = Schemas["DatasetDeletionPreview"];
export type DatasetDeletionResult = Schemas["DatasetDeletionResult"];
export type DatasetUpdate = Schemas["DatasetUpdate"];
export type ReferencePackCatalog = Schemas["ReferencePackCatalog"];
export type ReferencePackInfo = Schemas["ReferencePackInfo"];
export type ReferenceDatasetInfo = Schemas["ReferenceDatasetInfo"];
export type RegisterReferencePacksParams = Schemas["RegisterReferencePacksParams"];
export type SampleSummary = Schemas["SampleSummary"];
export type SamplePage = Schemas["SamplePage"];
export type ImageSummary = Schemas["ImageSummary"];

export type AnnotationDraft = Schemas["AnnotationDraft"];
export type AnnotationSampleDraft = Schemas["AnnotationSampleDraft"];
export type AnnotationScope = Schemas["AnnotationScope"];
export type AnnotationScopeState = Schemas["AnnotationScopeState"];
export type OpenDraftUnit = Schemas["OpenDraftUnit"];
export type AnnotationState = Schemas["AnnotationState"];
export type AnnotationDocument = Schemas["AnnotationDocument-Output"];
export type AnnotationDocumentInput = Schemas["AnnotationDocument-Input"];
export type AnnotationLabel = Schemas["AnnotationLabel"];
export type AnnotationLabelCreate = Schemas["AnnotationLabelCreate"];
export type AnnotationRevision = Schemas["AnnotationRevision"];
export type AnnotationPoint = Schemas["AnnotationPoint"];
export type PolygonShape = Schemas["PolygonShape-Output"];
export type BoxShape = Schemas["BoxShape-Output"];
export type BitmapShape = Schemas["BitmapShape-Output"];
export type AnnotationShape = PolygonShape | BoxShape | BitmapShape;
export type CopyRegionsResult = Schemas["CopyRegionsResult"];
export type AssistPoint = Schemas["AssistPoint"];
export type AssistBox = Schemas["AssistBox"];
export type SegmentAssistRequest = Schemas["SegmentAssistRequest"];
export type SegmentAssistResponse = Schemas["SegmentAssistResponse"];
export type SegmentCandidate = Schemas["SegmentCandidate"];
export type SegmentAssistCapability = Schemas["SegmentAssistCapability"];

export type ExploreCapability = Schemas["ExploreCapability"];
export type ExploreBackbone = Schemas["ExploreBackbone"];
export type ExploreRequest = Schemas["ExploreRequest"];
export type ExploreResponse = Schemas["ExploreResponse"];
export type ExploreShape = Schemas["ExploreShape"];
export type ExploreShapeRequest = Schemas["ExploreShapeRequest"];
export type ExploreTextCapability = Schemas["ExploreTextCapability"];
export type ExploreTextRequest = Schemas["ExploreTextRequest"];
export type ExploreTextResponse = Schemas["ExploreTextResponse"];
export type ExploreInstance = Schemas["ExploreInstance"];
export type ImageTruth = Schemas["ImageTruthResponse"];
export type TruthClass = Schemas["TruthClass"];

export type ModelAssetCatalog = Schemas["ModelAssetCatalog"];
export type ModelAssetInfo = Schemas["ModelAssetInfo"];

export type RegionExtractorDescription = Schemas["RegionExtractorDescription"];
export type RegionProfileCreate = Schemas["RegionProfileCreate"];
export type RegionProfileRevision = Schemas["RegionProfileRevision"];
export type RegionProfileDeletionPreview = Schemas["RegionProfileDeletionPreview"];
export type RegionProfileDeletionResult = Schemas["RegionProfileDeletionResult"];
export type RegionBuildSummary = Schemas["RegionBuildSummary"];
export type InputSizeAnswer = Schemas["InputSizeAnswer"];
export type RegionPreparationEntry = Schemas["RegionPreparationEntry"];
export type RegionCheckRequest = Schemas["RegionCheckRequest"];
/** A profile's configuration, saved or not: where to look and how to cut it out. No size. */
export type RegionRecipe = Omit<RegionCheckRequest, "width" | "height">;
export type RegionLivePreview = Schemas["RegionLivePreview"];
export type RegionPreviewImage = Schemas["RegionPreviewImage"];
export type RegionPreviewImages = Schemas["RegionPreviewImages"];
export type SpatialTransform = Schemas["SpatialTransform"];
export type SpatialResample = Schemas["SpatialResample"];
export type SampleAlignment = Schemas["SampleAlignment"];

export type JobSummary = Schemas["JobSummary"];
export type JobDetail = Schemas["JobDetail"];
export type JobStatus = Schemas["JobStatus"];
export type JobKind = Schemas["JobKind"];
export type JobMetrics = Schemas["JobMetrics"];
export type MetricSeries = Schemas["MetricSeries"];
export type MetricPoint = Schemas["MetricPoint"];

export type AdapterInfo = Schemas["AdapterInfo"];
/**
 * A model used in both directions gets two schemas: `-Output` requires everything the
 * server always emits, `-Input` allows a client to omit anything with a default. The
 * review screen reads an Output and posts it straight back, which type-checks because
 * every Output is a valid Input.
 */
export type Manifest = Schemas["Manifest-Output"];
export type ManifestSample = Schemas["ManifestSample-Output"];
export type ManifestImage = Schemas["ManifestImage-Output"];
export type ManifestWarning = Schemas["ManifestWarning-Output"];
export type ChannelMapping = Schemas["ChannelMapping"];
export type WarningCode = Schemas["WarningCode"];
export type CommitResponse = Schemas["CommitResponse"];

export type SplitDetail = Schemas["SplitDetail"];
export type SplitParams = Schemas["SplitParams-Output"];
export type SplitParamsInput = Schemas["SplitParams-Input"];
export type SubsetComposition = Schemas["SubsetComposition"];
export type SplitPreset = Schemas["SplitPreset"];
export type SplitPreview = Schemas["SplitPreview"];
export type SplitDeletionPreview = Schemas["SplitDeletionPreview"];
export type SplitDeletionResult = Schemas["SplitDeletionResult"];

export type ImageTier = Schemas["ImageTier"];

export type ModelDescription = Schemas["ModelDescription"];
export type Task = Schemas["Task"];
export type Capabilities = Schemas["Capabilities"];
export type PortableFormat = Schemas["PortableFormat"];
export type MethodCatalog = Schemas["MethodCatalog"];
export type ExperimentSummary = Schemas["ExperimentSummary"];
export type ExperimentDetail = Schemas["ExperimentDetail"];
export type ExperimentDeletionPreview = Schemas["ExperimentDeletionPreview"];
export type ExperimentDeletionResult = Schemas["ExperimentDeletionResult"];
export type TrainingState = Schemas["TrainingState"];
export type ExperimentStatus = Schemas["ExperimentStatus"];
export type ExperimentSort = Schemas["ExperimentSort"];
export type MetricSummary = Schemas["MetricSummary"];
export type ResultsPage = Schemas["ResultsPage"];
export type SampleVerdict = Schemas["SampleVerdict"];
export type ThresholdReport = Schemas["ThresholdReport"];
export type ExperimentPage = Schemas["ExperimentPage"];
export type FewShotComparison = Schemas["FewShotComparison"];
export type FewShotRun = Schemas["FewShotRun"];
export type DetectionComparison = Schemas["DetectionComparison"];
export type DetectionRun = Schemas["DetectionRun"];
export type ClassPresence = Schemas["ClassPresence"];
export type SegmentationOutcomes = Schemas["SegmentationOutcomes"];
export type SegmentationVerdict = Schemas["SegmentationVerdict"];
export type DetectionOutcomes = Schemas["DetectionOutcomes"];
export type DetectionVerdict = Schemas["DetectionVerdict"];
export type ImageBoxes = Schemas["ImageBoxes"];
export type PredictedBox = Schemas["PredictedBox"];
export type TrueBox = Schemas["TrueBox"];
export type ImageScore = Schemas["ImageScore"];
export type MapScale = Schemas["MapScale"];
export type SamplePreview = Schemas["SamplePreview"];
export type ArtifactListing = Schemas["ArtifactListing"];
export type ArtifactGroup = Schemas["ArtifactGroup"];
export type MapRender = Schemas["MapRender"];
export type DiagnosticIndex = Schemas["DiagnosticIndex"];
export type DiagnosticEntry = Schemas["DiagnosticEntry"];
export type DiagnosticKind = Schemas["DiagnosticKind"];
export type DiagnosticScope = Schemas["DiagnosticScope"];
export type DiagnosticOrigin = Schemas["DiagnosticOrigin"];
export type DiagnoseResponse = Schemas["DiagnoseResponse"];
export type PruneResult = Schemas["PruneResult"];
export type PruneScope = Schemas["PruneScope"];
export type Curve = Schemas["Curve"];
export type CurveSet = Schemas["CurveSet"];

export type LicenseTier = Schemas["LicenseTier"];
export type FsRoot = Schemas["FsRoot"];
export type FsEntry = Schemas["FsEntry"];
export type FsListResponse = Schemas["FsListResponse"];

export type AutoLabelRequest = Schemas["AutoLabelRequest"];
export type AutoLabelProposal = Schemas["AutoLabelProposal"];
export type AutoLabelResponse = Schemas["AutoLabelResponse"];

export type SandboxInferRequest = Schemas["SandboxInferRequest"];
export type SandboxInstance = Schemas["SandboxInstance"];
export type SandboxStage1Result = Schemas["SandboxStage1Result"];
export type SandboxStage2CropResult = Schemas["SandboxStage2CropResult"];
export type SandboxInferResponse = Schemas["SandboxInferResponse"];

export type VgConfigRequest = Schemas["VgConfigRequest"];
export type VgHealthResponse = Schemas["VgHealthResponse"];
export type VgExportRequest = Schemas["VgExportRequest"];
export type VgExportResponse = Schemas["VgExportResponse"];
export type VgPriorProposal = Schemas["VgPriorProposal"];

export type ComparisonReport = Schemas["ComparisonReport"];
export type ComparedRun = Schemas["ComparedRun"];
export type ComparedSample = Schemas["ComparedSample"];
export type OperatingPoint = Schemas["OperatingPoint"];
export type ConfusionCounts = Schemas["ConfusionCounts"];

/**
 * Turn an openapi-fetch result into a value or an exception.
 *
 * The client returns `{ data, error }` rather than throwing, which is right for a
 * library and wrong for a TanStack Query `queryFn` — Query decides between its success
 * and error states by whether the function threw. Every hook funnels through here so
 * that decision is made the same way once.
 */
/**
 * A failed request, carrying the status the caller may need to branch on.
 *
 * The message stays exactly what `describeError` produced, so anything matching on prose keeps
 * working. The status is what lets a caller tell a precondition failure (412 — the draft moved,
 * offer to reload or to force) from a missing one (428) or a vanished resource (404), none of
 * which are distinguishable from the detail string alone.
 */
export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function unwrap<T>(
  result: { data?: T; error?: unknown; response?: Response },
  what: string,
): T {
  if (result.error !== undefined || result.data === undefined) {
    throw apiError(result, what);
  }
  return result.data;
}

/**
 * The exception `unwrap` would have thrown, for a route with no body to unwrap.
 *
 * A `204` carries nothing, so `unwrap` cannot speak for it — its "no data" test would treat
 * success as failure.
 */
export function apiError(
  result: { error?: unknown; response?: Response },
  what: string,
): ApiError {
  return new ApiError(describeError(result.error, what), result.response?.status ?? 0);
}

function describeError(error: unknown, what: string): string {
  if (error && typeof error === "object" && "detail" in error) {
    const { detail } = error as { detail?: unknown };
    if (typeof detail === "string") return detail;
    if (detail && typeof detail === "object" && "reason" in detail) {
      const { reason } = detail as { reason?: unknown };
      if (typeof reason === "string") return reason;
    }
    // FastAPI's validation errors are a list of per-field objects; the first one is
    // almost always the one worth showing.
    if (Array.isArray(detail) && detail.length > 0) {
      const first = detail[0] as { msg?: unknown };
      if (typeof first?.msg === "string") return first.msg;
    }
  }
  return `The backend did not return ${what}.`;
}
