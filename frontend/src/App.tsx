/**
 * Smart Vision Lab Studio shell built on `@vitavision/workbench`.
 */

import { useEffect, useMemo } from "react";
import {
  BarChart3,
  Cpu,
  Database,
  FolderPlus,
  GitCompare,
  PencilRuler,
  Rocket,
} from "lucide-react";

import {
  Badge,
  Button,
  Select,
  ThemeToggle,
  Toaster,
  TooltipProvider,
  type ReadoutItem,
} from "@vitavision/ui";
import { AppShell, NavRail, NavRailItem, StatusBar } from "@vitavision/workbench";

import { ImportDrawer } from "./components/ImportDrawer";
import { useDatasets } from "./hooks/useCatalog";
import { useHealth } from "./hooks/useHealth";
import { useLabStore, type WorkspaceId } from "./store/useLabStore";
import { THEME_STORAGE_KEY } from "./themeStorageKey";
import { AnnotateWorkspace } from "./workspaces/annotate/AnnotateWorkspace";
import { CompareWorkspace } from "./workspaces/compare/CompareWorkspace";
import { DataWorkspace } from "./workspaces/data/DataWorkspace";
import { DeployWorkspace } from "./workspaces/deploy/DeployWorkspace";
import { EvaluateWorkspace } from "./workspaces/evaluate/EvaluateWorkspace";
import { TrainWorkspace } from "./workspaces/train/TrainWorkspace";

const WORKSPACE_META: Record<WorkspaceId, { label: string; subtitle: string }> = {
  data: { label: "Data", subtitle: "Browse frames, channels, truth, and anomaly triage" },
  annotate: { label: "Annotate", subtitle: "Draw boxes, refine masks, and run auto-labeling" },
  train: { label: "Train", subtitle: "Compose detection & anomaly runs with live curves" },
  evaluate: { label: "Evaluate", subtitle: "Inspect KPI metrics, PR/ROC curves, and mistakes" },
  compare: { label: "Compare", subtitle: "Benchmark runs side by side on the same split" },
  deploy: { label: "Deploy", subtitle: "Test 1-/2-stage inference & export ONNX / vision-guidance" },
};

export default function App() {
  const ws = useLabStore((s) => s.ws);
  const datasetId = useLabStore((s) => s.datasetId);
  const setWorkspace = useLabStore((s) => s.setWorkspace);
  const selectDataset = useLabStore((s) => s.selectDataset);
  const setImportDrawerOpen = useLabStore((s) => s.setImportDrawerOpen);
  const syncFromLocation = useLabStore((s) => s.syncFromLocation);

  const healthQuery = useHealth();
  const datasetsQuery = useDatasets();
  const datasets = useMemo(() => datasetsQuery.data ?? [], [datasetsQuery.data]);

  useEffect(() => {
    const onPopState = () => syncFromLocation();
    globalThis.addEventListener("popstate", onPopState);
    return () => globalThis.removeEventListener("popstate", onPopState);
  }, [syncFromLocation]);

  useEffect(() => {
    if (datasetId === null && datasets.length > 0) {
      selectDataset(datasets[0]!.id);
    }
  }, [datasetId, datasets, selectDataset]);

  const activeDataset = datasets.find((d) => d.id === datasetId) ?? null;
  const health = healthQuery.data;

  const statusStart: ReadoutItem[] = [
    {
      label: "Backend",
      value: healthQuery.isError
        ? "offline"
        : health
          ? `v${health.version}`
          : "connecting…",
    },
    {
      label: "Device",
      value: health?.preferred_device ?? "—",
    },
    {
      label: "Extras",
      value: health?.extras
        ? Object.entries(health.extras)
            .filter(([, ok]) => ok)
            .map(([k]) => k)
            .join(", ") || "core"
        : "—",
    },
  ];

  const statusEnd: ReadoutItem[] = activeDataset
    ? [
        { label: "Dataset", value: activeDataset.name },
        { label: "Samples", value: String(activeDataset.samples) },
        { label: "Images", value: String(activeDataset.images) },
      ]
    : [{ label: "Dataset", value: "none selected" }];

  return (
    <TooltipProvider>
      <AppShell
        storageKey="alab:shell"
        header={
          <div className="flex items-center justify-between gap-3 border-b border-line bg-surface px-4 py-2">
            <div className="flex items-center gap-3">
              <span className="text-sm font-semibold tracking-tight text-fg">
                Smart Vision Lab
              </span>
              <Badge tone="info">{WORKSPACE_META[ws].label}</Badge>
              <span className="hidden text-xs text-fg-subtle md:inline">
                {WORKSPACE_META[ws].subtitle}
              </span>
            </div>

            <div className="flex items-center gap-2">
              <Select
                aria-label="Active dataset"
                value={datasetId !== null ? String(datasetId) : ""}
                onValueChange={(v) => selectDataset(v ? Number(v) : null)}
                options={datasets.map((d) => ({
                  value: String(d.id),
                  label: `${d.name} (${d.samples})`,
                }))}
                placeholder={datasets.length === 0 ? "No datasets" : "Choose dataset"}
                className="min-w-52"
              />
              <Button
                size="sm"
                variant="secondary"
                icon={<FolderPlus className="size-3.5" />}
                onClick={() => setImportDrawerOpen(true)}
              >
                Import
              </Button>
              <ThemeToggle storageKey={THEME_STORAGE_KEY} />
            </div>
          </div>
        }
        rail={
          <NavRail
            value={ws}
            onValueChange={(next) => setWorkspace(next as WorkspaceId)}
          >
            <NavRailItem value="data" label="Data" icon={<Database className="size-4" />} />
            <NavRailItem
              value="annotate"
              label="Annotate"
              icon={<PencilRuler className="size-4" />}
            />
            <NavRailItem value="train" label="Train" icon={<Cpu className="size-4" />} />
            <NavRailItem
              value="evaluate"
              label="Evaluate"
              icon={<BarChart3 className="size-4" />}
            />
            <NavRailItem
              value="compare"
              label="Compare"
              icon={<GitCompare className="size-4" />}
            />
            <NavRailItem value="deploy" label="Deploy" icon={<Rocket className="size-4" />} />
          </NavRail>
        }
        main={
          <>
            {ws === "data" && <DataWorkspace />}
            {ws === "annotate" && <AnnotateWorkspace />}
            {ws === "train" && <TrainWorkspace />}
            {ws === "evaluate" && <EvaluateWorkspace />}
            {ws === "compare" && <CompareWorkspace />}
            {ws === "deploy" && <DeployWorkspace />}
            <ImportDrawer />
          </>
        }
        bottom={<StatusBar start={statusStart} end={statusEnd} />}
      />
      <Toaster />
    </TooltipProvider>
  );
}
