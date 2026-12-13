/**
 * Evaluate Workspace: KPI ReadoutStrip, PR/ROC/Score curves, ADR-0028 threshold & mistake triage.
 */

import { useEffect, useMemo, useState } from "react";
import { LineChart, ScoreHistogram } from "@vitavision/charts";
import {
  Badge,
  Button,
  Disclosure,
  Empty,
  ErrorBox,
  ReadoutStrip,
  SegmentedControl,
  Select,
  Slider,
  Switch,
} from "@vitavision/ui";
import { SplitPane } from "@vitavision/workbench";
import { PencilRuler } from "lucide-react";

import type { Subset } from "../../api/client";
import { imageContentUrl } from "../../api/imageUrl";
import { StageCanvas, type StageBoxOverlay } from "../../components/StageCanvas";
import {
  useCurves,
  useDetectionOutcomes,
  useExperiment,
  useExperiments,
  useImageBoxes,
  useResults,
  useSampleImages,
  useThreshold,
} from "../../hooks/useExperiments";
import { useAnomalyValues } from "../../hooks/useMapValues";
import { useLabStore } from "../../store/useLabStore";

function fmtMetric(value: unknown, decimals = 3): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(decimals)
    : "—";
}

function outcomeTone(outcome: string): "normal" | "defect" | "warning" | "neutral" {
  if (outcome === "tp" || outcome === "tn" || outcome === "hit" || outcome === "correct_absence") {
    return "normal";
  }
  if (outcome === "fp" || outcome === "fn" || outcome === "miss" || outcome === "false_presence") {
    return "defect";
  }
  if (outcome === "mixed") return "warning";
  return "neutral";
}

export function EvaluateWorkspace() {
  const datasetId = useLabStore((s) => s.datasetId);
  const experimentId = useLabStore((s) => s.experimentId);
  const sampleId = useLabStore((s) => s.sampleId);
  const imageId = useLabStore((s) => s.imageId);
  const selectExperiment = useLabStore((s) => s.selectExperiment);
  const selectSample = useLabStore((s) => s.selectSample);
  const selectImage = useLabStore((s) => s.selectImage);
  const openInAnnotate = useLabStore((s) => s.openInAnnotate);

  const [subset, setSubset] = useState<Subset>("test");
  const [mistakesOnly, setMistakesOnly] = useState(false);
  const [thresholdOverride, setThresholdOverride] = useState<{
    expId: number;
    value: number;
  } | null>(null);
  const [heatmapOpacity, setHeatmapOpacity] = useState(0.6);
  const [showHeatmap, setShowHeatmap] = useState(true);

  const experimentsQuery = useExperiments(datasetId !== null ? { datasetId } : {});
  const trainedRuns = useMemo(
    () => (experimentsQuery.data?.items ?? []).filter((e) => e.status === "trained"),
    [experimentsQuery.data],
  );

  useEffect(() => {
    if (experimentId === null && trainedRuns[0]) {
      selectExperiment(trainedRuns[0].id);
    }
  }, [experimentId, trainedRuns, selectExperiment]);

  const expQuery = useExperiment(experimentId ?? undefined);
  const exp = expQuery.data;
  const isDetection = exp?.task === "object_detection";

  const resultsQuery = useResults(experimentId ?? undefined, subset, exp !== undefined);
  const detOutcomesQuery = useDetectionOutcomes(
    experimentId ?? undefined,
    subset,
    Boolean(exp && isDetection),
  );
  const curvesQuery = useCurves(experimentId ?? undefined, subset, exp !== undefined);

  const threshold =
    exp && thresholdOverride?.expId === exp.id
      ? thresholdOverride.value
      : (resultsQuery.data?.suggested_threshold ?? 0.5);

  const thresholdQuery = useThreshold(
    experimentId ?? undefined,
    subset,
    threshold,
    Boolean(exp && !isDetection && resultsQuery.data !== undefined),
  );

  const rows = useMemo(() => {
    if (isDetection && detOutcomesQuery.data) {
      return detOutcomesQuery.data.samples.map((s) => ({
        sample_id: s.sample_id,
        external_id: s.external_id,
        label: s.label,
        score: s.score,
        outcome: s.outcome,
        detail: `${s.matched} hit · ${s.missed} miss · ${s.false_positives} fp`,
        isMistake: s.missed > 0 || s.false_positives > 0 || s.outcome === "fp" || s.outcome === "fn",
      }));
    }
    const items = thresholdQuery.data?.samples ?? resultsQuery.data?.samples ?? [];
    return items.map((s) => ({
      sample_id: s.sample_id,
      external_id: s.external_id,
      label: s.label,
      score: s.score,
      outcome: s.outcome,
      detail: s.localized === true ? "localized" : s.localized === false ? "peak miss" : s.label,
      isMistake: s.outcome === "fp" || s.outcome === "fn",
    }));
  }, [isDetection, detOutcomesQuery.data, thresholdQuery.data, resultsQuery.data]);

  const visibleRows = useMemo(
    () => (mistakesOnly ? rows.filter((r) => r.isMistake) : rows),
    [mistakesOnly, rows],
  );

  const activeSampleId = useMemo(() => {
    if (visibleRows.some((r) => r.sample_id === sampleId)) return sampleId;
    return visibleRows[0]?.sample_id ?? null;
  }, [visibleRows, sampleId]);

  const sampleImagesQuery = useSampleImages(
    experimentId ?? undefined,
    activeSampleId ?? undefined,
  );
  const sampleImages = useMemo(
    () => sampleImagesQuery.data ?? [],
    [sampleImagesQuery.data],
  );

  const activeImg = useMemo(
    () => sampleImages.find((i) => i.image_id === imageId) ?? sampleImages[0] ?? null,
    [sampleImages, imageId],
  );

  const anomalyPlaneQuery = useAnomalyValues(
    experimentId ?? undefined,
    activeImg?.image_id,
    Boolean(activeImg && !isDetection && exp?.status === "trained"),
  );
  const imageBoxesQuery = useImageBoxes(
    experimentId ?? undefined,
    activeImg?.image_id,
    Boolean(activeImg && isDetection),
  );

  if (trainedRuns.length === 0 && !exp) {
    return (
      <div className="flex h-full items-center justify-center p-6">
        <Empty>
          No trained &amp; scored runs yet. Train a run in the Train workspace first.
        </Empty>
      </div>
    );
  }

  const subsetMetric = exp?.metrics.find((m) => m.subset === subset)?.metrics;
  const kpiItems = isDetection
    ? [
        { label: "mAP@50:95", value: fmtMetric(subsetMetric?.["ap"]) },
        { label: "mAP@50", value: fmtMetric(subsetMetric?.["ap50"]) },
        { label: "F1 @ cut", value: fmtMetric(subsetMetric?.["f1_at_cut"]) },
        { label: "Recall", value: fmtMetric(subsetMetric?.["recall"]) },
        {
          label: "Cut rule",
          value: detOutcomesQuery.data?.threshold_rule ?? "F1-max IoU≥0.5",
        },
        {
          label: "Latency",
          value:
            subsetMetric?.["median_inference_ms"] !== undefined
              ? `${fmtMetric(subsetMetric["median_inference_ms"], 1)} ms`
              : "—",
        },
      ]
    : [
        { label: "Sample AUROC", value: fmtMetric(subsetMetric?.["sample_roc_auc"]) },
        { label: "Pixel AUROC", value: fmtMetric(subsetMetric?.["pixel_roc_auc"]) },
        {
          label: "F1 @ threshold",
          value: fmtMetric(thresholdQuery.data?.f1 ?? subsetMetric?.["best_f1"]),
        },
        {
          label: "PRO",
          value: fmtMetric(subsetMetric?.["pixel_pro"]),
        },
        {
          label: "Rule",
          value: resultsQuery.data?.threshold_rationale ?? "Normal-percentile",
        },
        {
          label: "Latency",
          value:
            subsetMetric?.["median_inference_ms"] !== undefined
              ? `${fmtMetric(subsetMetric["median_inference_ms"], 1)} ms`
              : "—",
        },
      ];

  const overlays: StageBoxOverlay[] = isDetection && imageBoxesQuery.data
    ? [
        ...(imageBoxesQuery.data.truth ?? []).map((t, idx) => ({
          id: `t-${idx}`,
          label: `truth: ${t.label_key}`,
          box: [t.box[0] ?? 0, t.box[1] ?? 0, t.box[2] ?? 0, t.box[3] ?? 0] as const,
          role: "reference" as const,
        })),
        ...(imageBoxesQuery.data.predictions ?? [])
          .filter((p) => p.kept)
          .map((p, idx) => ({
            id: `p-${idx}`,
            label: p.label_key,
            box: [p.box[0] ?? 0, p.box[1] ?? 0, p.box[2] ?? 0, p.box[3] ?? 0] as const,
            confidence: p.confidence,
            role: p.matched ? ("detection" as const) : ("roi" as const),
          })),
      ]
    : [];

  const normalScores = (thresholdQuery.data?.samples ?? resultsQuery.data?.samples ?? [])
    .filter((s) => s.label === "normal")
    .map((s) => s.score);
  const defectScores = (thresholdQuery.data?.samples ?? resultsQuery.data?.samples ?? [])
    .filter((s) => s.label === "defect")
    .map((s) => s.score);

  const rocCurve = curvesQuery.data?.sample_roc ?? curvesQuery.data?.image_roc ?? null;
  const prCurve = curvesQuery.data?.sample_pr ?? curvesQuery.data?.image_pr ?? null;

  return (
    <div className="flex h-full flex-col overflow-hidden bg-ground">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line bg-surface px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <Select
            aria-label="Evaluated experiment"
            value={exp ? String(exp.id) : ""}
            onValueChange={(v) => selectExperiment(Number(v))}
            options={trainedRuns.map((r) => ({
              value: String(r.id),
              label: `${r.name} (${r.model_type})`,
            }))}
            placeholder="Choose trained run"
            className="min-w-60"
          />

          <SegmentedControl
            aria-label="Evaluation subset"
            size="sm"
            value={subset}
            onValueChange={(v) => setSubset(v as Subset)}
            options={[
              { value: "test", label: "Test" },
              { value: "val", label: "Val" },
              { value: "train", label: "Train" },
            ]}
          />

          <Switch
            checked={mistakesOnly}
            onCheckedChange={setMistakesOnly}
            label="Mistakes only"
          />
        </div>

        <ReadoutStrip items={kpiItems} />
      </div>

      {!isDetection && resultsQuery.data && resultsQuery.data.score_max > resultsQuery.data.score_min && (
        <div className="flex flex-wrap items-center gap-4 border-b border-line bg-surface/60 px-4 py-2">
          <div className="min-w-64 flex-1">
            <Slider
              aria-label="Run anomaly threshold"
              value={threshold}
              min={resultsQuery.data.score_min}
              max={resultsQuery.data.score_max}
              step={(resultsQuery.data.score_max - resultsQuery.data.score_min) / 100 || 0.01}
              readout={`${threshold.toFixed(3)} (run units)`}
              onValueChange={(v) => {
                if (exp) setThresholdOverride({ expId: exp.id, value: v });
              }}
            />
          </div>
          <span className="text-[11px] text-fg-subtle">
            Run-local scale only (ADR-0028); suggested threshold: {resultsQuery.data.suggested_threshold.toFixed(3)}
          </span>
        </div>
      )}

      <div className="min-h-0 flex-1">
        <SplitPane
          orientation="horizontal"
          defaultSize={300}
          minSize={220}
          maxSize={460}
          storageKey="alab:evaluate-split"
        >
          <div className="flex h-full flex-col gap-2 overflow-y-auto border-r border-line bg-surface p-3">
            <div className="text-xs font-semibold uppercase tracking-wide text-fg-muted">
              Scored Samples ({visibleRows.length})
            </div>

            {resultsQuery.error && <ErrorBox>{resultsQuery.error.message}</ErrorBox>}

            <div className="space-y-1">
              {visibleRows.map((row) => {
                const selected = row.sample_id === activeSampleId;
                return (
                  <button
                    key={row.sample_id}
                    type="button"
                    onClick={() => selectSample(row.sample_id, null)}
                    className={
                      selected
                        ? "flex w-full items-center justify-between gap-2 rounded-control border border-signal bg-signal/10 px-2.5 py-1.5 text-left"
                        : "flex w-full items-center justify-between gap-2 rounded-control border border-line px-2.5 py-1.5 text-left hover:bg-raised"
                    }
                  >
                    <div className="min-w-0 flex-1">
                      <div className="truncate font-mono text-xs font-medium text-fg">
                        {row.external_id}
                      </div>
                      <div className="text-[11px] text-fg-subtle">{row.detail}</div>
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5">
                      <span className="font-mono text-xs text-fg-muted">
                        {row.score.toFixed(2)}
                      </span>
                      <Badge tone={outcomeTone(row.outcome)}>{row.outcome}</Badge>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex h-full flex-col gap-3 overflow-y-auto p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                {sampleImages.length > 1 && (
                  <SegmentedControl
                    aria-label="Evaluated image channel"
                    size="sm"
                    value={activeImg ? String(activeImg.image_id) : ""}
                    onValueChange={(v) => selectImage(Number(v))}
                    options={sampleImages.map((img, i) => ({
                      value: String(img.image_id),
                      label: img.channel ?? `ch ${i + 1}`,
                    }))}
                  />
                )}
                {!isDetection && (
                  <>
                    <Switch
                      checked={showHeatmap}
                      onCheckedChange={setShowHeatmap}
                      label="Heatmap"
                    />
                    <div className="w-32">
                      <Slider
                        aria-label="Heatmap opacity"
                        value={heatmapOpacity}
                        min={0}
                        max={1}
                        step={0.05}
                        onValueChange={setHeatmapOpacity}
                      />
                    </div>
                  </>
                )}
              </div>

              {activeSampleId !== null && activeImg && (
                <Button
                  size="sm"
                  variant="secondary"
                  icon={<PencilRuler className="size-3.5" />}
                  onClick={() => openInAnnotate(activeSampleId, activeImg.image_id)}
                >
                  Fix in Annotate
                </Button>
              )}
            </div>

            <div className="min-h-80 flex-1">
              {activeImg ? (
                <StageCanvas
                  imageSrc={imageContentUrl(activeImg.image_id)}
                  width={imageBoxesQuery.data?.width ?? 512}
                  height={imageBoxesQuery.data?.height ?? 512}
                  valuePlane={!isDetection ? (anomalyPlaneQuery.data ?? null) : null}
                  heatmapOpacity={heatmapOpacity}
                  showHeatmap={showHeatmap}
                  boxes={overlays}
                />
              ) : (
                <Empty>Select a scored sample on the left to inspect predictions.</Empty>
              )}
            </div>

            {(rocCurve || prCurve || (!isDetection && (normalScores.length > 0 || defectScores.length > 0))) && (
              <Disclosure summary="ROC, PR & Score Distributions" defaultOpen={false}>
                <div className="grid grid-cols-1 gap-3 pt-2 lg:grid-cols-2">
                  {rocCurve && (
                    <LineChart
                      label="ROC Curve"
                      xLabel="FPR"
                      yLabel="TPR"
                      xDomain={[0, 1]}
                      yDomain={[0, 1]}
                      series={[
                        {
                          name: "ROC",
                          points: rocCurve.x.map((x, i) => ({ x, y: rocCurve.y[i] ?? 0 })),
                        },
                      ]}
                      height={190}
                    />
                  )}
                  {prCurve && (
                    <LineChart
                      label="Precision–Recall Curve"
                      xLabel="Recall"
                      yLabel="Precision"
                      xDomain={[0, 1]}
                      yDomain={[0, 1]}
                      series={[
                        {
                          name: "PR",
                          points: prCurve.x.map((x, i) => ({ x, y: prCurve.y[i] ?? 0 })),
                        },
                      ]}
                      height={190}
                    />
                  )}
                  {!isDetection && (normalScores.length > 0 || defectScores.length > 0) && (
                    <ScoreHistogram
                      label="Normal vs Defect Score Distribution"
                      normal={normalScores}
                      defect={defectScores}
                      threshold={threshold}
                    />
                  )}
                </div>
              </Disclosure>
            )}
          </div>
        </SplitPane>
      </div>
    </div>
  );
}
