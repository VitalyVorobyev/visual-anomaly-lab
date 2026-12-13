/**
 * Server-side folder browser + Adapter SchemaForm + Scan Review + Commit Drawer.
 */

import { useMemo, useState } from "react";
import { ArrowUp, Folder, FolderOpen } from "lucide-react";

import {
  describeFields,
  initialValues,
  SchemaForm,
  toOptions,
  type OptionsSchema,
  type RawValues,
} from "@vitavision/forms";
import { Badge, Button, Dialog, ErrorBox, Input, Progress, Select } from "@vitavision/ui";

import { notifyError, notifySuccess } from "../api/notify";
import { useJob } from "../hooks/useJob";
import {
  useCommitManifest,
  useFsList,
  useImportAdapters,
  useManifest,
  useStartScan,
} from "../hooks/useLabApis";
import { useLabStore } from "../store/useLabStore";
import { commitBlocked, WarningsPanel } from "./WarningsPanel";

export function ImportDrawer() {
  const open = useLabStore((s) => s.importDrawerOpen);
  const setOpen = useLabStore((s) => s.setImportDrawerOpen);
  const selectDataset = useLabStore((s) => s.selectDataset);
  const setWorkspace = useLabStore((s) => s.setWorkspace);

  const [browsePath, setBrowsePath] = useState<string | null>(null);
  const [rootPathInput, setRootPathInput] = useState<string | null>(null);
  const [datasetName, setDatasetName] = useState<string | null>(null);
  const [adapterName, setAdapterName] = useState("folder_classes");
  const [rawValuesState, setRawValuesState] = useState<{
    adapter: string;
    values: RawValues;
  } | null>(null);
  const [scanJobId, setScanJobId] = useState<number | null>(null);
  const [warningsAcknowledged, setWarningsAcknowledged] = useState(false);

  const fsQuery = useFsList(browsePath);
  const adaptersQuery = useImportAdapters();
  const startScan = useStartScan();
  const commitMutation = useCommitManifest();
  const scanJob = useJob(scanJobId ?? undefined);

  const effectiveRootPath = rootPathInput ?? fsQuery.data?.current ?? "";
  const effectiveDatasetName =
    datasetName ?? (effectiveRootPath.split("/").filter(Boolean).pop() || "dataset");

  const adapters = useMemo(() => adaptersQuery.data ?? [], [adaptersQuery.data]);
  const activeAdapter = useMemo(
    () => adapters.find((a) => a.name === adapterName) ?? adapters[0],
    [adapters, adapterName],
  );

  const fields = useMemo(
    () =>
      activeAdapter
        ? describeFields(activeAdapter.options_schema as unknown as OptionsSchema)
        : [],
    [activeAdapter],
  );

  const rawValues = useMemo(
    () =>
      rawValuesState && rawValuesState.adapter === (activeAdapter?.name ?? "")
        ? rawValuesState.values
        : initialValues(fields),
    [rawValuesState, activeAdapter?.name, fields],
  );
  const setRawValues = (next: RawValues) => {
    setRawValuesState({ adapter: activeAdapter?.name ?? "", values: next });
  };

  const resultManifestId =
    scanJob.job?.status === "succeeded" &&
    scanJob.job.result &&
    typeof scanJob.job.result["manifest_id"] === "string"
      ? String(scanJob.job.result["manifest_id"])
      : null;

  const manifestQuery = useManifest(resultManifestId);

  const handleChooseDir = (nextPath: string) => {
    setBrowsePath(nextPath);
    setRootPathInput(nextPath);
    const leaf = nextPath.split("/").filter(Boolean).pop();
    if (leaf) setDatasetName(leaf);
    setScanJobId(null);
  };

  const handleScan = async () => {
    if (!effectiveRootPath.trim() || !effectiveDatasetName.trim() || !activeAdapter) return;
    setWarningsAcknowledged(false);
    try {
      const job = await startScan.mutateAsync({
        root_path: effectiveRootPath.trim(),
        dataset_name: effectiveDatasetName.trim(),
        adapter: activeAdapter.name,
        options: toOptions(fields, rawValues),
      });
      setScanJobId(job.id);
    } catch (err) {
      notifyError(err instanceof Error ? err.message : "Could not start scan");
    }
  };

  const handleCommit = async () => {
    if (!manifestQuery.data) return;
    try {
      const committed = await commitMutation.mutateAsync({ manifest: manifestQuery.data });
      notifySuccess(
        `Imported "${effectiveDatasetName}": ${committed.samples_created + committed.samples_updated} samples` +
          (committed.boxes > 0 ? `, ${committed.boxes} boxes` : ""),
      );
      selectDataset(committed.dataset_id);
      setWorkspace("data");
      setScanJobId(null);
      setOpen(false);
    } catch (err) {
      notifyError(err instanceof Error ? err.message : "Commit failed");
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={setOpen}
      title="Import Dataset"
      description="Browse a local directory on disk, configure its folder or COCO/YOLO/vision-guidance adapter, inspect warnings, and commit to the catalog."
      className="max-w-4xl"
      footer={
        <div className="flex items-center justify-between gap-2">
          <div className="text-xs text-fg-subtle">
            Files remain in place; only metadata and rendered revisions enter the catalog.
          </div>
          <div className="flex items-center gap-2">
            <Button variant="ghost" onClick={() => setOpen(false)}>
              Cancel
            </Button>
            <Button
              variant="secondary"
              loading={startScan.isPending}
              disabled={!effectiveRootPath.trim() || !effectiveDatasetName.trim()}
              onClick={() => void handleScan()}
            >
              Scan Folder
            </Button>
            <Button
              variant="primary"
              loading={commitMutation.isPending}
              disabled={
                !manifestQuery.data ||
                commitBlocked(manifestQuery.data.warnings, warningsAcknowledged)
              }
              onClick={() => void handleCommit()}
            >
              Commit Dataset
            </Button>
          </div>
        </div>
      }
    >
      <div className="grid max-h-[70vh] grid-cols-1 gap-4 overflow-y-auto pr-1 md:grid-cols-2">
        <div className="flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide text-fg-muted">
              Local Folder Browser
            </span>
            <div className="flex flex-wrap gap-1">
              {(fsQuery.data?.roots ?? []).map((r) => (
                <Button
                  key={r.path}
                  size="sm"
                  variant="ghost"
                  onClick={() => handleChooseDir(r.path)}
                >
                  {r.label}
                </Button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <Button
              size="sm"
              variant="secondary"
              aria-label="Parent directory"
              disabled={!fsQuery.data?.parent}
              icon={<ArrowUp className="size-3.5" />}
              onClick={() => {
                if (fsQuery.data?.parent) handleChooseDir(fsQuery.data.parent);
              }}
            />
            <Input
              aria-label="Dataset root directory"
              value={effectiveRootPath}
              onChange={(e) => {
                setRootPathInput(e.target.value);
                setBrowsePath(e.target.value);
              }}
              placeholder="/path/to/dataset"
              className="font-mono text-xs"
            />
          </div>

          {fsQuery.error && <ErrorBox>{fsQuery.error.message}</ErrorBox>}

          <div className="flex h-52 flex-col gap-0.5 overflow-y-auto rounded-control border border-line bg-ground p-1.5">
            {(fsQuery.data?.entries ?? []).length === 0 ? (
              <div className="flex h-full items-center justify-center text-xs text-fg-subtle">
                {fsQuery.isLoading ? "Listing directory…" : "No subdirectories here"}
              </div>
            ) : (
              (fsQuery.data?.entries ?? []).map((entry) => (
                <button
                  key={entry.path}
                  type="button"
                  onClick={() => handleChooseDir(entry.path)}
                  className="flex items-center gap-2 rounded-control px-2 py-1 text-left text-xs text-fg hover:bg-raised"
                >
                  {entry.path === effectiveRootPath ? (
                    <FolderOpen className="size-3.5 shrink-0 text-signal" />
                  ) : (
                    <Folder className="size-3.5 shrink-0 text-fg-muted" />
                  )}
                  <span className="truncate font-mono">{entry.name}</span>
                </button>
              ))
            )}
          </div>

          <label className="flex flex-col gap-1">
            <span className="text-xs font-medium text-fg-muted">Dataset Name</span>
            <Input
              aria-label="Dataset name"
              value={effectiveDatasetName}
              onChange={(e) => setDatasetName(e.target.value)}
              placeholder="my-inspection-set"
            />
          </label>
        </div>

        <div className="flex flex-col gap-3">
          <div className="flex flex-col gap-1">
            <span className="text-xs font-medium text-fg-muted">Import Adapter</span>
            <Select
              aria-label="Import adapter"
              value={activeAdapter?.name ?? adapterName}
              onValueChange={setAdapterName}
              options={adapters.map((a) => ({ value: a.name, label: a.name }))}
            />
            {activeAdapter && (
              <p className="text-xs leading-snug text-fg-muted">{activeAdapter.summary}</p>
            )}
          </div>

          <div className="rounded-control border border-line bg-surface p-3">
            <SchemaForm fields={fields} values={rawValues} onChange={setRawValues} />
          </div>

          {scanJob.job && (
            <div className="flex flex-col gap-2 rounded-control border border-line bg-raised p-2.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-fg">
                  Scan {scanJob.job.status}
                </span>
                <span className="font-mono text-fg-subtle">
                  {Math.round(scanJob.job.progress * 100)}%
                </span>
              </div>
              <Progress value={Math.round(scanJob.job.progress * 100)} max={100} />
              {scanJob.job.error && <ErrorBox>{scanJob.job.error}</ErrorBox>}
            </div>
          )}

          {manifestQuery.data && (
            <div className="flex flex-col gap-2 rounded-control border border-line bg-surface p-3">
              <div className="flex flex-wrap items-center gap-1.5">
                <Badge tone="normal">{manifestQuery.data.stats.samples} samples</Badge>
                <Badge tone="info">{manifestQuery.data.stats.images} images</Badge>
                {manifestQuery.data.stats.masks > 0 && (
                  <Badge tone="neutral">{manifestQuery.data.stats.masks} masks</Badge>
                )}
              </div>
              <WarningsPanel
                warnings={manifestQuery.data.warnings}
                acknowledged={warningsAcknowledged}
                onAcknowledge={setWarningsAcknowledged}
              />
            </div>
          )}
        </div>
      </div>
    </Dialog>
  );
}
