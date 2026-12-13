/**
 * Query and mutation hooks for Studio-specific & ecosystem endpoints.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  api,
  apiBaseUrl,
  unwrap,
  type AdapterInfo,
  type AutoLabelRequest,
  type AutoLabelResponse,
  type CommitResponse,
  type ExperimentDetail,
  type FsListResponse,
  type JobSummary,
  type Manifest,
  type SandboxInferRequest,
  type SandboxInferResponse,
  type VgConfigRequest,
  type VgExportRequest,
  type VgExportResponse,
  type VgHealthResponse,
} from "../api/client";
import { queryKeys } from "../api/queryKeys";

export function useFsList(path: string | null) {
  return useQuery<FsListResponse>({
    queryKey: ["fs", "list", path ?? ""],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/fs/list", {
          params: { query: path ? { path } : {} },
        }),
        "directory listing",
      ),
  });
}

export function useImportAdapters() {
  return useQuery<AdapterInfo[]>({
    queryKey: ["import", "adapters"],
    queryFn: async () => unwrap(await api.GET("/api/import/adapters"), "import adapters"),
    staleTime: 60_000,
  });
}

export function useStartScan() {
  return useMutation<
    JobSummary,
    Error,
    { root_path: string; dataset_name: string; adapter: string; options: Record<string, unknown> }
  >({
    mutationFn: async (body) =>
      unwrap(await api.POST("/api/import/scan", { body }), "scan job"),
  });
}

export function useManifest(manifestId: string | null) {
  return useQuery<Manifest>({
    queryKey: ["import", "manifest", manifestId ?? ""],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/import/manifests/{manifest_id}", {
          params: { path: { manifest_id: manifestId as string } },
        }),
        "import manifest",
      ),
    enabled: Boolean(manifestId),
  });
}

export function useCommitManifest() {
  const qc = useQueryClient();
  return useMutation<CommitResponse, Error, { manifest: Manifest; dataset_id?: number | null }>({
    mutationFn: async (body) =>
      unwrap(await api.POST("/api/import/commit", { body }), "dataset commit"),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.datasets() });
    },
  });
}

export function useLaunchExperimentRun() {
  const qc = useQueryClient();
  return useMutation<
    { experiment: ExperimentDetail; job: JobSummary },
    Error,
    {
      name: string;
      dataset_id: number;
      split_id: number;
      model_type: string;
      task: "anomaly" | "object_detection";
      config: Record<string, unknown>;
      input_size?: number | undefined;
      then_score?: boolean | undefined;
    }
  >({
    mutationFn: async (input) => {
      const created = unwrap(
        await api.POST("/api/experiments", {
          body: {
            name: input.name,
            dataset_id: input.dataset_id,
            split_id: input.split_id,
            model_type: input.model_type,
            task: input.task,
            config: input.config,
            preprocessing: {},
            evaluation: {},
            channels: [],
            ...(input.input_size !== undefined
              ? { width: input.input_size, height: input.input_size }
              : {}),
          },
        }),
        "create experiment",
      );
      const job = unwrap(
        await api.POST("/api/experiments/{experiment_id}/train", {
          params: { path: { experiment_id: created.id } },
          body: {
            experiment_id: created.id,
            diagnostics: true,
            then_score: input.then_score ?? true,
          },
        }),
        "start training job",
      );
      return { experiment: created, job };
    },
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.experimentLists() });
    },
  });
}

export function useSandboxInfer() {
  return useMutation<SandboxInferResponse, Error, SandboxInferRequest>({
    mutationFn: async (body) =>
      unwrap(await api.POST("/api/sandbox/infer", { body }), "sandbox inference"),
  });
}

export function useAutoLabel() {
  return useMutation<AutoLabelResponse, Error, { imageId: number; body: AutoLabelRequest }>({
    mutationFn: async ({ imageId, body }) =>
      unwrap(
        await api.POST("/api/images/{image_id}/auto-label", {
          params: { path: { image_id: imageId } },
          body,
        }),
        "auto-label proposals",
      ),
  });
}

export function useExportVgProposals() {
  return useMutation<
    VgExportResponse,
    Error,
    { experimentId: number; body?: VgExportRequest }
  >({
    mutationFn: async ({ experimentId, body }) =>
      unwrap(
        await api.POST("/api/experiments/{experiment_id}/export-vg-proposals", {
          params: { path: { experiment_id: experimentId } },
          body: body ?? { fidelity: "full" },
        }),
        "export vision-guidance proposals",
      ),
  });
}

export function useVgHealth() {
  return useQuery<VgHealthResponse>({
    queryKey: ["ecosystem", "vg", "health"],
    queryFn: async () =>
      unwrap(await api.GET("/api/ecosystem/vg/health"), "vision-guidance bridge health"),
    refetchInterval: 10_000,
    retry: false,
  });
}

export function useVgConfigure() {
  const qc = useQueryClient();
  return useMutation<VgHealthResponse, Error, VgConfigRequest>({
    mutationFn: async (body) =>
      unwrap(await api.POST("/api/ecosystem/vg/config", { body }), "configure bridge"),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["ecosystem", "vg", "health"] });
    },
  });
}

export function exportDatasetAnnotationsUrl(
  datasetId: number,
  format: "coco" | "yolo",
): string {
  return `${apiBaseUrl}/api/datasets/${datasetId}/export-annotations?format=${format}`;
}
