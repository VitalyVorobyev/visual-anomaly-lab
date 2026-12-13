/**
 * Compare Workspace: same-split N-run ADR-0028 benchmark table, latency scatter, disagreements,
 * and synchronized `@vitavision/stage2d` StageCanvas panes.
 */

import { useMemo, useState } from "react";
import { ScatterChart } from "@vitavision/charts";
import type { StageView } from "@vitavision/stage2d";
import {
  Badge,
  Checkbox,
  Empty,
  ErrorBox,
  SegmentedControl,
  Select,
  Table,
  type Column,
} from "@vitavision/ui";
import { SplitPane } from "@vitavision/workbench";

import type { Subset } from "../../api/client";
import { imageContentUrl } from "../../api/imageUrl";
import { StageCanvas } from "../../components/StageCanvas";
import { useSplits } from "../../hooks/useCatalog";
import {
  useComparison,
  useDetectionComparison,
  useSampleImageSets,
} from "../../hooks/useComparison";
import { useExperiments } from "../../hooks/useExperiments";
import { useLabStore } from "../../store/useLabStore";

interface MatrixRow {
  id: number;
  name: string;
  model: string;
  headline: string;
  secondary: string;
  latency: string;
  scored: boolean;
}

function renderRunName(r: MatrixRow) {
  return <span className="font-medium">{r.name}</span>;
}

function renderModelName(r: MatrixRow) {
  return <span className="font-mono text-xs">{r.model}</span>;
}

function renderHeadline(r: MatrixRow) {
  return <span className="font-mono">{r.headline}</span>;
}

function renderSecondary(r: MatrixRow) {
  return <span className="font-mono">{r.secondary}</span>;
}

function renderLatency(r: MatrixRow) {
  return <span className="font-mono">{r.latency}</span>;
}

function renderScoredStatus(r: MatrixRow) {
  return <Badge tone={r.scored ? "normal" : "warning"}>{r.scored ? "Scored" : "Missing"}</Badge>;
}

const DETECTION_COLUMNS: Column<MatrixRow>[] = [
  { key: "name", header: "Run", cell: renderRunName },
  { key: "model", header: "Method", cell: renderModelName },
  { key: "headline", header: "mAP@50:95", cell: renderHeadline },
  { key: "secondary", header: "mAP@50", cell: renderSecondary },
  { key: "latency", header: "Median Latency", cell: renderLatency },
  { key: "scored", header: "Status", cell: renderScoredStatus },
];

const ANOMALY_COLUMNS: Column<MatrixRow>[] = [
  { key: "name", header: "Run", cell: renderRunName },
  { key: "model", header: "Method", cell: renderModelName },
  { key: "headline", header: "Sample AUROC", cell: renderHeadline },
  { key: "secondary", header: "Pixel AUROC", cell: renderSecondary },
  { key: "latency", header: "Median Latency", cell: renderLatency },
  { key: "scored", header: "Status", cell: renderScoredStatus },
];

export function CompareWorkspace() {
  const datasetId = useLabStore((s) => s.datasetId);
  const compareIds = useLabStore((s) => s.compareIds);
  const setCompareIds = useLabStore((s) => s.setCompareIds);
  const toggleCompareId = useLabStore((s) => s.toggleCompareId);

  const [selectedSplitId, setSelectedSplitId] = useState<number | null>(null);
  const [taskMode, setTaskMode] = useState<"object_detection" | "anomaly">("object_detection");
  const [subset, setSubset] = useState<Subset>("test");
  const [activeSampleId, setActiveSampleId] = useState<number | null>(null);
  const [sharedView, setSharedView] = useState<StageView | null>(null);

  const splitsQuery = useSplits(datasetId ?? undefined);
  const experimentsQuery = useExperiments(datasetId !== null ? { datasetId } : {});

  const splits = useMemo(() => splitsQuery.data ?? [], [splitsQuery.data]);
  const effectiveSplitId =
    selectedSplitId !== null && splits.some((s) => s.id === selectedSplitId)
      ? selectedSplitId
      : (splits[0]?.id ?? null);

  const compatibleRuns = useMemo(
    () =>
      (experimentsQuery.data?.items ?? []).filter(
        (e) =>
          e.status === "trained" &&
          e.task === taskMode &&
          (effectiveSplitId === null || e.split_id === effectiveSplitId),
      ),
    [experimentsQuery.data, taskMode, effectiveSplitId],
  );

  const activeIds = useMemo(() => {
    const matched = compareIds.filter((id) => compatibleRuns.some((r) => r.id === id));
    if (matched.length > 0 || compareIds.length > 0 || compatibleRuns.length < 2) {
      return matched;
    }
    return compatibleRuns.slice(0, 2).map((r) => r.id);
  }, [compareIds, compatibleRuns]);

  const detCompareQuery = useDetectionComparison(
    activeIds,
    subset,
    taskMode === "object_detection" && activeIds.length >= 2,
  );
  const anomCompareQuery = useComparison({
    ids: activeIds,
    subset,
    at: "f1",
    recallTarget: 0.9,
    enabled: taskMode === "anomaly" && activeIds.length >= 2,
  });

  const matrixRows = useMemo<MatrixRow[]>(() => {
    if (taskMode === "object_detection" && detCompareQuery.data) {
      return detCompareQuery.data.runs.map((r) => ({
        id: r.id,
        name: r.name,
        model: r.model_type,
        headline:
          typeof r.metrics["ap"] === "number" ? r.metrics["ap"].toFixed(3) : "—",
        secondary:
          typeof r.metrics["ap50"] === "number" ? r.metrics["ap50"].toFixed(3) : "—",
        latency:
          typeof r.metrics["median_inference_ms"] === "number"
            ? `${r.metrics["median_inference_ms"].toFixed(1)} ms`
            : "—",
        scored: r.scored,
      }));
    }
    if (taskMode === "anomaly" && anomCompareQuery.data) {
      return anomCompareQuery.data.runs.map((r) => {
        const roc = r.metrics["sample_roc_auc"];
        const pix = r.metrics["pixel_roc_auc"];
        const lat = r.metrics["median_inference_ms"];
        return {
          id: r.id,
          name: r.name,
          model: r.model_type,
          headline: typeof roc === "number" ? roc.toFixed(3) : "—",
          secondary: typeof pix === "number" ? pix.toFixed(3) : "—",
          latency: typeof lat === "number" ? `${lat.toFixed(1)} ms` : "—",
          scored: r.scored,
        };
      });
    }
    return [];
  }, [taskMode, detCompareQuery.data, anomCompareQuery.data]);

  const scatterSeries = useMemo(() => {
    const sourceRuns =
      taskMode === "object_detection"
        ? detCompareQuery.data?.runs ?? []
        : anomCompareQuery.data?.runs ?? [];
    const pts = sourceRuns
      .map((r) => {
        const y =
          taskMode === "object_detection"
            ? r.metrics["ap"]
            : r.metrics["sample_roc_auc"];
        const x = r.metrics["median_inference_ms"];
        if (typeof x !== "number" || typeof y !== "number") return null;
        return { x, y };
      })
      .filter((pt): pt is { x: number; y: number } => pt !== null);
    return pts.length > 0 ? [{ name: "Runs", points: pts }] : [];
  }, [taskMode, detCompareQuery.data, anomCompareQuery.data]);

  const sampleList = useMemo(() => {
    if (taskMode === "anomaly" && anomCompareQuery.data) {
      return [...anomCompareQuery.data.samples].sort((a, b) => Number(a.agree) - Number(b.agree));
    }
    return [];
  }, [taskMode, anomCompareQuery.data]);

  const effectiveSampleId =
    activeSampleId !== null && sampleList.some((s) => s.sample_id === activeSampleId)
      ? activeSampleId
      : (sampleList[0]?.sample_id ?? null);

  const sampleImageSets = useSampleImageSets(activeIds, effectiveSampleId ?? undefined);
  const columns = taskMode === "object_detection" ? DETECTION_COLUMNS : ANOMALY_COLUMNS;

  return (
    <SplitPane
      orientation="horizontal"
      defaultSize={270}
      minSize={210}
      maxSize={400}
      storageKey="alab:compare-split"
    >
      <div className="flex h-full flex-col gap-3 overflow-y-auto border-r border-line bg-surface p-3">
        <SegmentedControl
          aria-label="Compare task"
          size="sm"
          value={taskMode}
          onValueChange={(v) =>
            setTaskMode(v === "anomaly" ? "anomaly" : "object_detection")
          }
          options={[
            { value: "object_detection", label: "Detection" },
            { value: "anomaly", label: "Anomaly" },
          ]}
        />

        <Select
          aria-label="Compare split"
          value={effectiveSplitId !== null ? String(effectiveSplitId) : ""}
          onValueChange={(v) => setSelectedSplitId(Number(v))}
          options={splits.map((s) => ({ value: String(s.id), label: s.name }))}
          placeholder="All splits"
        />

        <SegmentedControl
          aria-label="Compare subset"
          size="sm"
          value={subset}
          onValueChange={(v) => setSubset(v as Subset)}
          options={[
            { value: "test", label: "Test" },
            { value: "val", label: "Val" },
          ]}
        />

        <div className="space-y-1.5 border-t border-line pt-2">
          <div className="text-xs font-semibold uppercase tracking-wide text-fg-muted">
            Runs on Split ({compatibleRuns.length})
          </div>
          {compatibleRuns.map((run) => (
            <div key={run.id} className="rounded-control border border-line bg-ground/60 px-2 py-1.5">
              <Checkbox
                checked={activeIds.includes(run.id)}
                onCheckedChange={() => {
                  if (compareIds.length === 0) {
                    setCompareIds(activeIds.filter((id) => id !== run.id));
                  } else {
                    toggleCompareId(run.id);
                  }
                }}
                label={run.name}
                description={run.model_type}
              />
            </div>
          ))}
        </div>
      </div>

      <div className="flex h-full flex-col gap-4 overflow-y-auto bg-ground p-4">
        {(detCompareQuery.error || anomCompareQuery.error) && (
          <ErrorBox>
            {(detCompareQuery.error ?? anomCompareQuery.error)?.message}
          </ErrorBox>
        )}

        {activeIds.length < 2 ? (
          <Empty>
            Select at least two scored runs of the same task &amp; split to compare metrics side by side.
          </Empty>
        ) : (
          <>
            <Table
              caption="Threshold-free cross-run metrics (ADR-0028: raw score units never cross columns)"
              columns={columns}
              rows={matrixRows}
              rowKey={(r) => r.id}
            />

            {scatterSeries.length > 0 && (
              <div className="rounded-panel border border-line bg-surface p-3">
                <ScatterChart
                  label="Accuracy vs Median Inference Latency"
                  xLabel="Latency (ms)"
                  yLabel={taskMode === "object_detection" ? "mAP@50:95" : "Sample AUROC"}
                  series={scatterSeries}
                  height={200}
                />
              </div>
            )}

            {taskMode === "anomaly" && sampleList.length > 0 && (
              <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
                <div className="max-h-72 space-y-1 overflow-y-auto rounded-panel border border-line bg-surface p-2">
                  <div className="px-1 text-xs font-semibold uppercase tracking-wide text-fg-muted">
                    Disagreements &amp; Samples
                  </div>
                  {sampleList.slice(0, 60).map((s) => (
                    <button
                      key={s.sample_id}
                      type="button"
                      onClick={() => {
                        setSharedView(null);
                        setActiveSampleId(s.sample_id);
                      }}
                      className={
                        s.sample_id === effectiveSampleId
                          ? "flex w-full items-center justify-between rounded-control border border-signal bg-signal/10 px-2 py-1 text-left text-xs"
                          : "flex w-full items-center justify-between rounded-control px-2 py-1 text-left text-xs hover:bg-raised"
                      }
                    >
                      <span className="truncate font-mono text-fg">{s.external_id}</span>
                      <Badge tone={s.agree ? "normal" : "warning"}>
                        {s.agree ? "agree" : "disagree"}
                      </Badge>
                    </button>
                  ))}
                </div>

                <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:col-span-2">
                  {activeIds.map((expId, idx) => {
                    const imgData = sampleImageSets[idx]?.data?.[0];
                    const runName =
                      compatibleRuns.find((r) => r.id === expId)?.name ?? `#${expId}`;
                    return (
                      <div key={expId} className="flex h-72 flex-col gap-1">
                        <span className="text-xs font-medium text-fg-muted">{runName}</span>
                        <div className="min-h-0 flex-1">
                          {imgData ? (
                            <StageCanvas
                              imageSrc={imageContentUrl(imgData.image_id)}
                              width={512}
                              height={512}
                              view={sharedView}
                              onViewChange={setSharedView}
                            />
                          ) : (
                            <Empty>No image</Empty>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </SplitPane>
  );
}
