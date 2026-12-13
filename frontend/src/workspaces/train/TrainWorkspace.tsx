/**
 * Train Workspace: single-screen Run Composer + Live Job console & metric curves.
 */

import { useEffect, useMemo, useState } from "react";
import { LineChart } from "@vitavision/charts";
import {
  describeFields,
  initialValues,
  SchemaForm,
  toOptions,
  type OptionsSchema,
  type RawValues,
} from "@vitavision/forms";
import {
  Badge,
  Button,
  Disclosure,
  Empty,
  ErrorBox,
  Input,
  NumberInput,
  SegmentedControl,
  ToggleChip,
} from "@vitavision/ui";
import { SplitPane } from "@vitavision/workbench";
import { BarChart3, FlaskConical, Play, Plus } from "lucide-react";

import type { ExperimentSummary, ModelDescription, Task } from "../../api/client";
import { isRecommended } from "../../api/methodChoice";
import { notifyError, notifySuccess } from "../../api/notify";
import { experimentStatusTone } from "../../api/statusTone";
import { JobProgress } from "../../components/JobProgress";
import { MethodCard } from "../../components/MethodCard";
import { SplitSummaryBar } from "../../components/SplitSummaryBar";
import { useAnnotationLabels } from "../../hooks/useAnnotations";
import { useSplits } from "../../hooks/useCatalog";
import {
  useExperiment,
  useExperiments,
  useModelTypes,
  useStartRun,
} from "../../hooks/useExperiments";
import { useHealth } from "../../hooks/useHealth";
import { useJob } from "../../hooks/useJob";
import { useLaunchExperimentRun } from "../../hooks/useLabApis";
import { useLabStore } from "../../store/useLabStore";

type TrainTask = "object_detection" | "anomaly";

export function TrainWorkspace() {
  const datasetId = useLabStore((s) => s.datasetId);
  const experimentId = useLabStore((s) => s.experimentId);
  const selectExperiment = useLabStore((s) => s.selectExperiment);
  const openExperimentInEvaluate = useLabStore((s) => s.openExperimentInEvaluate);
  const openExperimentInSandbox = useLabStore((s) => s.openExperimentInSandbox);
  const setImportDrawerOpen = useLabStore((s) => s.setImportDrawerOpen);

  const healthQuery = useHealth();
  const catalogQuery = useMethodCatalogSafe();
  const experimentsQuery = useExperiments(
    datasetId !== null ? { datasetId } : {},
  );
  const splitsQuery = useSplits(datasetId ?? undefined);
  const labelsQuery = useAnnotationLabels(datasetId ?? undefined);

  const [composing, setComposing] = useState(false);
  const [taskFilter, setTaskFilter] = useState<string>("");
  const [task, setTask] = useState<TrainTask>("object_detection");
  const [chosenSplitId, setSelectedSplitId] = useState<number | null>(null);
  const [chosenMethodKey, setMethodKey] = useState<string>("");
  const [rawValuesState, setRawValuesState] = useState<{
    key: string;
    values: RawValues;
  } | null>(null);
  const [runName, setRunName] = useState("");
  const [inputSize, setInputSize] = useState<number | null>(null);
  const [chosenPinnedClasses, setPinnedClasses] = useState<string[] | null>(null);
  const [activeJobId, setActiveJobId] = useState<number | null>(null);

  const launchMutation = useLaunchExperimentRun();
  const selectedExpQuery = useExperiment(experimentId ?? undefined);
  const startRunMutation = useStartRun(experimentId ?? -1);

  const runs = useMemo(() => {
    const items = experimentsQuery.data?.items ?? [];
    if (!taskFilter) return items;
    return items.filter((e) => e.task === taskFilter);
  }, [experimentsQuery.data, taskFilter]);

  useEffect(() => {
    if (!composing && experimentId === null && runs[0]) {
      selectExperiment(runs[0].id);
    }
  }, [composing, experimentId, runs, selectExperiment]);

  const enabledTasks = useMemo(
    () => healthQuery.data?.enabled_tasks ?? ["object_detection", "anomaly"],
    [healthQuery.data?.enabled_tasks],
  );
  const taskOptions = useMemo(() => {
    const opts: { value: string; label: string }[] = [];
    if (enabledTasks.includes("object_detection")) {
      opts.push({ value: "object_detection", label: "Object Detection" });
    }
    if (enabledTasks.includes("anomaly")) {
      opts.push({ value: "anomaly", label: "Anomaly Detection" });
    }
    return opts.length > 0
      ? opts
      : [
          { value: "object_detection", label: "Object Detection" },
          { value: "anomaly", label: "Anomaly Detection" },
        ];
  }, [enabledTasks]);

  const catalogMethods = useMemo<ModelDescription[]>(() => {
    const all = catalogQuery.data?.methods ?? [];
    return all.filter((m) => m.capabilities.tasks.includes(task as Task));
  }, [catalogQuery.data, task]);

  const methodKey = useMemo(() => {
    if (catalogMethods.some((m) => m.key === chosenMethodKey)) return chosenMethodKey;
    const rec = catalogMethods.find((m) => isRecommended(m, task))?.key;
    const firstAvail = catalogMethods.find((m) => m.availability.available);
    return rec ?? firstAvail?.key ?? catalogMethods[0]?.key ?? "";
  }, [catalogMethods, chosenMethodKey, task]);

  const activeMethod = useMemo(
    () => catalogMethods.find((m) => m.key === methodKey) ?? catalogMethods[0] ?? null,
    [catalogMethods, methodKey],
  );

  const fields = useMemo(
    () =>
      activeMethod
        ? describeFields(activeMethod.config_schema as unknown as OptionsSchema)
        : [],
    [activeMethod],
  );

  const rawValues = useMemo(
    () =>
      rawValuesState && rawValuesState.key === (activeMethod?.key ?? "")
        ? rawValuesState.values
        : initialValues(fields),
    [rawValuesState, activeMethod?.key, fields],
  );
  const setRawValues = (next: RawValues) => {
    setRawValuesState({ key: activeMethod?.key ?? "", values: next });
  };

  const selectedSplitId = useMemo(() => {
    const splits = splitsQuery.data ?? [];
    if (splits.length === 0) return null;
    if (chosenSplitId !== null && splits.some((s) => s.id === chosenSplitId)) {
      return chosenSplitId;
    }
    const match = splits.find((s) =>
      task === "object_detection"
        ? s.strategy === "class_stratified" || s.strategy === "imported"
        : s.strategy === "normal_only_train" || s.strategy === "imported",
    );
    return match?.id ?? splits[0]!.id;
  }, [splitsQuery.data, chosenSplitId, task]);

  const pinnedClasses = useMemo(
    () => chosenPinnedClasses ?? (labelsQuery.data ?? []).map((l) => l.key),
    [chosenPinnedClasses, labelsQuery.data],
  );

  const latestJobId = useMemo(() => {
    const jobs = selectedExpQuery.data?.jobs ?? [];
    return jobs.length > 0 ? Math.max(...jobs.map((j) => j.id)) : null;
  }, [selectedExpQuery.data?.jobs]);
  const currentJobId = activeJobId ?? latestJobId;
  const liveJob = useJob(currentJobId ?? undefined);

  const handleLaunch = async () => {
    if (datasetId === null || selectedSplitId === null || !activeMethod) return;
    const effectiveName =
      runName.trim() ||
      `${activeMethod.key}-${new Date().toISOString().slice(11, 16).replace(":", "")}`;
    try {
      const { experiment, job } = await launchMutation.mutateAsync({
        name: effectiveName,
        dataset_id: datasetId,
        split_id: selectedSplitId,
        model_type: activeMethod.key,
        task,
        config: toOptions(fields, rawValues),
        ...(inputSize !== null && inputSize >= 8 ? { input_size: inputSize } : {}),
        then_score: true,
      });
      setActiveJobId(job.id);
      selectExperiment(experiment.id);
      setComposing(false);
      notifySuccess(`Started "${experiment.name}"`);
    } catch (err) {
      notifyError(err instanceof Error ? err.message : "Could not launch run");
    }
  };

  if (datasetId === null) {
    return (
      <div className="flex h-full items-center justify-center p-6">
        <Empty
          action={
            <Button variant="primary" onClick={() => setImportDrawerOpen(true)}>
              Import Dataset
            </Button>
          }
        >
          Select or import a dataset first to train detection or anomaly models.
        </Empty>
      </div>
    );
  }

  const activeRun: ExperimentSummary | null =
    runs.find((r) => r.id === experimentId) ?? null;

  return (
    <SplitPane
      orientation="horizontal"
      defaultSize={280}
      minSize={220}
      maxSize={420}
      storageKey="alab:train-split"
    >
      <div className="flex h-full flex-col gap-2.5 overflow-hidden border-r border-line bg-surface p-3">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-semibold uppercase tracking-wide text-fg-muted">
            Experiments
          </span>
          <Button
            size="sm"
            variant="primary"
            icon={<Plus className="size-3.5" />}
            onClick={() => {
              setComposing(true);
              setActiveJobId(null);
            }}
          >
            New Run
          </Button>
        </div>

        <SegmentedControl
          aria-label="Run task filter"
          size="sm"
          value={taskFilter}
          onValueChange={setTaskFilter}
          options={[
            { value: "", label: "All" },
            { value: "object_detection", label: "Detect" },
            { value: "anomaly", label: "Anomaly" },
          ]}
        />

        <div className="flex-1 space-y-1 overflow-y-auto pr-1">
          {runs.map((run) => {
            const active = !composing && run.id === experimentId;
            return (
              <button
                key={run.id}
                type="button"
                onClick={() => {
                  setComposing(false);
                  setActiveJobId(null);
                  selectExperiment(run.id);
                }}
                className={
                  active
                    ? "flex w-full flex-col gap-1 rounded-control border border-signal bg-signal/10 p-2 text-left"
                    : "flex w-full flex-col gap-1 rounded-control border border-line bg-ground/60 p-2 text-left hover:border-line-strong"
                }
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-xs font-semibold text-fg">{run.name}</span>
                  <Badge tone={experimentStatusTone(run.status)}>{run.status}</Badge>
                </div>
                <div className="flex items-center justify-between gap-1 text-[11px] text-fg-muted">
                  <span className="font-mono">{run.model_type}</span>
                  <span>{run.task === "object_detection" ? "Detect" : "Anomaly"}</span>
                </div>
              </button>
            );
          })}
          {!experimentsQuery.isLoading && runs.length === 0 && (
            <div className="py-8 text-center text-xs text-fg-subtle">
              No runs yet. Click New Run to compose one.
            </div>
          )}
        </div>
      </div>

      <div className="flex h-full flex-col gap-4 overflow-y-auto bg-ground p-4">
        {composing || (!activeRun && !selectedExpQuery.data) ? (
          <div className="mx-auto flex w-full max-w-4xl flex-col gap-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-semibold text-fg">Configure Training Run</h2>
                <p className="text-xs text-fg-muted">
                  Defaults are preselected from the method registry; choose a split and method.
                </p>
              </div>
              <SegmentedControl
                aria-label="Experiment task"
                value={task}
                onValueChange={(v) =>
                  setTask(v === "anomaly" ? "anomaly" : "object_detection")
                }
                options={taskOptions}
              />
            </div>

            <SplitSummaryBar
              datasetId={datasetId}
              task={task}
              pinnedClasses={pinnedClasses}
              splitId={selectedSplitId}
              onSelectSplit={setSelectedSplitId}
            />

            {task === "object_detection" && (labelsQuery.data?.length ?? 0) > 0 && (
              <div className="flex flex-wrap items-center gap-2 rounded-panel border border-line bg-surface p-3">
                <span className="text-xs font-medium text-fg-muted">Classes</span>
                {(labelsQuery.data ?? []).map((lbl) => (
                  <ToggleChip
                    key={lbl.key}
                    size="sm"
                    swatch={lbl.color}
                    checked={pinnedClasses.includes(lbl.key)}
                    onCheckedChange={(on) => {
                      setPinnedClasses((prev) => {
                        const base = prev ?? pinnedClasses;
                        return on ? [...base, lbl.key] : base.filter((k) => k !== lbl.key);
                      });
                    }}
                  >
                    {lbl.name}
                  </ToggleChip>
                ))}
              </div>
            )}

            <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
              {catalogMethods.map((method) => (
                <MethodCard
                  key={method.key}
                  method={method}
                  recommended={isRecommended(method, task)}
                  selected={activeMethod?.key === method.key}
                  onSelect={() => setMethodKey(method.key)}
                />
              ))}
            </div>

            {activeMethod && (
              <div className="flex flex-col gap-3 rounded-panel border border-line bg-surface p-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wide text-fg-muted">
                    {activeMethod.title} Hyperparameters
                  </span>
                  <Badge tone={activeMethod.license_tier === "permissive" ? "neutral" : "warning"}>
                    {activeMethod.license}
                  </Badge>
                </div>
                <SchemaForm fields={fields} values={rawValues} onChange={setRawValues} />
              </div>
            )}

            <Disclosure summary="Run Name & Preprocessing Size">
              <div className="grid grid-cols-1 gap-3 pt-2 sm:grid-cols-2">
                <label className="flex flex-col gap-1">
                  <span className="text-xs text-fg-muted">Experiment Name</span>
                  <Input
                    aria-label="Experiment name"
                    value={runName}
                    onChange={(e) => setRunName(e.target.value)}
                    placeholder={activeMethod ? `${activeMethod.key}-run` : "run"}
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="text-xs text-fg-muted">Square Input Size (px)</span>
                  <NumberInput
                    aria-label="Input size"
                    value={inputSize}
                    onValueChange={setInputSize}
                    min={16}
                    max={2048}
                    placeholder="Method native default"
                  />
                </label>
              </div>
            </Disclosure>

            {launchMutation.error && <ErrorBox>{launchMutation.error.message}</ErrorBox>}

            <div className="flex justify-end gap-2">
              <Button
                variant="primary"
                loading={launchMutation.isPending}
                disabled={
                  selectedSplitId === null ||
                  !activeMethod ||
                  !activeMethod.availability.available
                }
                icon={<Play className="size-4" />}
                onClick={() => void handleLaunch()}
              >
                Train &amp; Score
              </Button>
            </div>
          </div>
        ) : (
          <div className="mx-auto flex w-full max-w-4xl flex-col gap-4">
            {selectedExpQuery.data && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-panel border border-line bg-surface p-4">
                <div>
                  <div className="flex items-center gap-2">
                    <h2 className="text-base font-semibold text-fg">
                      {selectedExpQuery.data.name}
                    </h2>
                    <Badge tone={experimentStatusTone(selectedExpQuery.data.status)}>
                      {selectedExpQuery.data.status}
                    </Badge>
                  </div>
                  <div className="mt-1 flex flex-wrap gap-2 text-xs text-fg-muted">
                    <span className="font-mono">{selectedExpQuery.data.model_type}</span>
                    <span>· {selectedExpQuery.data.task}</span>
                    <span>
                      ·{" "}
                      {typeof selectedExpQuery.data.preprocessing["input_size"] === "number"
                        ? `${selectedExpQuery.data.preprocessing["input_size"]} px`
                        : "native size"}
                    </span>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    size="sm"
                    variant="secondary"
                    loading={startRunMutation.isPending}
                    onClick={() => {
                      void startRunMutation
                        .mutateAsync({ kind: "infer" })
                        .then((job) => {
                          setActiveJobId(job.id);
                          notifySuccess("Scoring job started");
                        })
                        .catch((err) => {
                          notifyError(err instanceof Error ? err.message : "Could not score");
                        });
                    }}
                  >
                    Re-Score
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    icon={<BarChart3 className="size-3.5" />}
                    onClick={() => openExperimentInEvaluate(selectedExpQuery.data.id)}
                  >
                    Evaluate
                  </Button>
                  <Button
                    size="sm"
                    variant="primary"
                    icon={<FlaskConical className="size-3.5" />}
                    onClick={() => openExperimentInSandbox(selectedExpQuery.data.id)}
                  >
                    Test in Sandbox
                  </Button>
                </div>
              </div>
            )}

            {currentJobId !== null && liveJob.job && (
              <JobProgress
                jobId={currentJobId}
                job={liveJob.job}
                lines={liveJob.lines}
                error={liveJob.error}
              />
            )}

            {liveJob.series.length > 0 && (
              <div className="rounded-panel border border-line bg-surface p-4">
                <LineChart
                  label="Training metrics"
                  xLabel="Step"
                  yLabel="Value"
                  series={liveJob.series.map((s) => ({
                    name: s.name,
                    points: s.points.map((pt) => ({ x: pt.step, y: pt.value })),
                  }))}
                  height={240}
                  showLegend
                />
              </div>
            )}
          </div>
        )}
      </div>
    </SplitPane>
  );
}

function useMethodCatalogSafe() {
  return useModelTypes();
}
