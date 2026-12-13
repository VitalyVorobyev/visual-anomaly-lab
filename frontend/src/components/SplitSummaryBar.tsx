/**
 * Inline split selector + composition preview + 1-click split preset builder for TrainWorkspace.
 */

import { useState } from "react";

import { Button, ErrorBox, Select } from "@vitavision/ui";

import { notifyError, notifySuccess } from "../api/notify";

import { useAnnotationLabels } from "../hooks/useAnnotations";
import { useSplits } from "../hooks/useCatalog";
import { DEFAULT_SPLIT_PARAMS, useCreateSplit } from "../hooks/useSplitPresets";
import { SplitComposition, compositionMode } from "./SplitComposition";

export function SplitSummaryBar({
  datasetId,
  task,
  pinnedClasses,
  splitId,
  onSelectSplit,
}: {
  datasetId: number;
  task: "anomaly" | "object_detection";
  pinnedClasses?: readonly string[];
  splitId: number | null;
  onSelectSplit: (id: number) => void;
}) {
  const { data: splits = [], isLoading, error } = useSplits(datasetId);
  const { data: labels = [] } = useAnnotationLabels(datasetId);
  const createSplit = useCreateSplit(datasetId);
  const [presetBusy, setPresetBusy] = useState(false);

  const selected = splits.find((s) => s.id === splitId) ?? splits[0] ?? null;

  const handleQuickCreate = async (preset: "normal_only" | "stratified") => {
    setPresetBusy(true);
    try {
      const stamp = new Date().toISOString().slice(11, 16).replace(":", "");
      const classes =
        pinnedClasses && pinnedClasses.length > 0
          ? [...pinnedClasses]
          : labels.map((l) => l.key);
      const created = await createSplit.mutateAsync(
        preset === "normal_only"
          ? {
              name: `normal-train-${stamp}`,
              seed: 42,
              params: {
                ...DEFAULT_SPLIT_PARAMS,
                strategy: "normal_only_train",
              },
            }
          : {
              name: `det-split-${stamp}`,
              seed: 42,
              params: {
                ...DEFAULT_SPLIT_PARAMS,
                strategy: "class_stratified",
                classes: classes.length > 0 ? classes : ["defect"],
              },
            },
      );
      onSelectSplit(created.id);
      notifySuccess(`Created split "${created.name}"`);
    } catch (err) {
      notifyError(err instanceof Error ? err.message : "Could not create split");
    } finally {
      setPresetBusy(false);
    }
  };

  if (error) {
    return <ErrorBox>{error.message}</ErrorBox>;
  }

  const options = splits.map((s) => ({
    value: String(s.id),
    label: `${s.name} (${s.strategy})`,
  }));

  const mode = selected
    ? compositionMode(selected.strategy, selected.params, selected.composition)
    : ({ kind: "labels" } as const);

  return (
    <div className="flex flex-col gap-2.5 rounded-panel border border-line bg-surface p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-56 flex-1 items-center gap-2">
          <span className="text-xs font-medium text-fg-muted">Split</span>
          <Select
            aria-label="Training split"
            value={selected ? String(selected.id) : ""}
            onValueChange={(v) => {
              const id = Number(v);
              if (Number.isInteger(id) && id > 0) onSelectSplit(id);
            }}
            options={options}
            placeholder={isLoading ? "Loading splits…" : "No split yet"}
            className="min-w-48"
          />
        </div>

        <div className="flex items-center gap-1.5">
          {task === "anomaly" ? (
            <Button
              size="sm"
              variant="secondary"
              loading={presetBusy}
              onClick={() => void handleQuickCreate("normal_only")}
            >
              + Normal Train Split
            </Button>
          ) : (
            <Button
              size="sm"
              variant="secondary"
              loading={presetBusy}
              onClick={() => void handleQuickCreate("stratified")}
            >
              + Stratified Class Split
            </Button>
          )}
        </div>
      </div>

      {selected && (
        <SplitComposition
          composition={selected.composition}
          mode={mode}
          classes={labels}
        />
      )}
    </div>
  );
}
