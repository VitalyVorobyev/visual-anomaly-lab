/**
 * Central URL-synced workspace store for the Smart Vision Lab Studio.
 *
 * Replaces `react-router` route trees with a clean single-window workbench state:
 * workspace tab + active dataset + active experiment + selected sample/image + compare set.
 */

import { create } from "zustand";

export const WORKSPACES = ["data", "annotate", "train", "evaluate", "compare", "deploy"] as const;
export type WorkspaceId = (typeof WORKSPACES)[number];

export type TaskFilter = "all" | "object_detection" | "anomaly";

export interface LabSelectionState {
  ws: WorkspaceId;
  datasetId: number | null;
  experimentId: number | null;
  sampleId: number | null;
  imageId: number | null;
  compareIds: number[];
  taskFilter: TaskFilter;
  importDrawerOpen: boolean;
}

export interface LabStore extends LabSelectionState {
  setWorkspace: (ws: WorkspaceId) => void;
  selectDataset: (datasetId: number | null) => void;
  selectExperiment: (experimentId: number | null) => void;
  selectSample: (sampleId: number | null, imageId?: number | null) => void;
  selectImage: (imageId: number | null) => void;
  setCompareIds: (ids: number[]) => void;
  toggleCompareId: (id: number) => void;
  setTaskFilter: (taskFilter: TaskFilter) => void;
  setImportDrawerOpen: (open: boolean) => void;
  openInAnnotate: (sampleId: number | null, imageId: number | null) => void;
  openExperimentInEvaluate: (experimentId: number) => void;
  openExperimentInSandbox: (experimentId: number) => void;
  syncFromLocation: () => void;
}

function parseIntOrNull(raw: string | null): number | null {
  if (!raw) return null;
  const n = Number(raw);
  return Number.isInteger(n) && n > 0 ? n : null;
}

function parseCompareIds(raw: string | null): number[] {
  if (!raw) return [];
  const out: number[] = [];
  for (const part of raw.split(",")) {
    const n = parseIntOrNull(part.trim());
    if (n !== null && !out.includes(n)) out.push(n);
  }
  return out;
}

export function readStateFromSearch(search: string): Partial<LabSelectionState> {
  const params = new URLSearchParams(search);
  const rawWs = params.get("ws");
  const ws: WorkspaceId =
    rawWs !== null && (WORKSPACES as readonly string[]).includes(rawWs)
      ? (rawWs as WorkspaceId)
      : "data";
  const rawTask = params.get("task");
  const taskFilter: TaskFilter =
    rawTask === "object_detection" || rawTask === "anomaly" || rawTask === "all"
      ? rawTask
      : "all";
  return {
    ws,
    datasetId: parseIntOrNull(params.get("ds")),
    experimentId: parseIntOrNull(params.get("run")),
    sampleId: parseIntOrNull(params.get("sample")),
    imageId: parseIntOrNull(params.get("image")),
    compareIds: parseCompareIds(params.get("compare")),
    taskFilter,
  };
}

export function writeSearchFromState(state: LabSelectionState): string {
  const params = new URLSearchParams();
  if (state.ws !== "data") params.set("ws", state.ws);
  if (state.datasetId !== null) params.set("ds", String(state.datasetId));
  if (state.experimentId !== null) params.set("run", String(state.experimentId));
  if (state.sampleId !== null) params.set("sample", String(state.sampleId));
  if (state.imageId !== null) params.set("image", String(state.imageId));
  if (state.compareIds.length > 0) params.set("compare", state.compareIds.join(","));
  if (state.taskFilter !== "all") params.set("task", state.taskFilter);
  const qs = params.toString();
  return qs ? `?${qs}` : "";
}

function pushUrl(state: LabSelectionState): void {
  if (typeof globalThis.window === "undefined" || !globalThis.window.history) return;
  const search = writeSearchFromState(state);
  const target = `${globalThis.window.location.pathname}${search}${globalThis.window.location.hash}`;
  if (`${globalThis.window.location.pathname}${globalThis.window.location.search}${globalThis.window.location.hash}` !== target) {
    globalThis.window.history.replaceState(null, "", target);
  }
}

const initialUrl =
  typeof globalThis.window !== "undefined"
    ? readStateFromSearch(globalThis.window.location.search)
    : {};

const INITIAL_STATE: LabSelectionState = {
  ws: initialUrl.ws ?? "data",
  datasetId: initialUrl.datasetId ?? null,
  experimentId: initialUrl.experimentId ?? null,
  sampleId: initialUrl.sampleId ?? null,
  imageId: initialUrl.imageId ?? null,
  compareIds: initialUrl.compareIds ?? [],
  taskFilter: initialUrl.taskFilter ?? "all",
  importDrawerOpen: false,
};

export const useLabStore = create<LabStore>((set, get) => {
  const patch = (next: Partial<LabSelectionState>) => {
    set(next);
    pushUrl(get());
  };

  return {
    ...INITIAL_STATE,
    setWorkspace: (ws) => patch({ ws }),
    selectDataset: (datasetId) =>
      patch({
        datasetId,
        experimentId: null,
        sampleId: null,
        imageId: null,
        compareIds: [],
      }),
    selectExperiment: (experimentId) => patch({ experimentId }),
    selectSample: (sampleId, imageId = null) =>
      patch({ sampleId, imageId: imageId ?? null }),
    selectImage: (imageId) => patch({ imageId }),
    setCompareIds: (compareIds) => patch({ compareIds }),
    toggleCompareId: (id) => {
      const prev = get().compareIds;
      const compareIds = prev.includes(id)
        ? prev.filter((x) => x !== id)
        : [...prev, id];
      patch({ compareIds });
    },
    setTaskFilter: (taskFilter) => patch({ taskFilter }),
    setImportDrawerOpen: (importDrawerOpen) => set({ importDrawerOpen }),
    openInAnnotate: (sampleId, imageId) =>
      patch({ ws: "annotate", sampleId, imageId }),
    openExperimentInEvaluate: (experimentId) =>
      patch({ ws: "evaluate", experimentId }),
    openExperimentInSandbox: (experimentId) =>
      patch({ ws: "deploy", experimentId }),
    syncFromLocation: () => {
      if (typeof globalThis.window === "undefined") return;
      set(readStateFromSearch(globalThis.window.location.search));
    },
  };
});
