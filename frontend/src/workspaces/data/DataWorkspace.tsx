/**
 * Data Workspace: browse samples/channels, inspect truth boxes/masks, triage anomaly labels.
 */

import { useEffect, useMemo, useState } from "react";
import { FolderPlus, Grid, Image as ImageIcon, PencilRuler } from "lucide-react";

import {
  Badge,
  Button,
  Empty,
  ErrorBox,
  Input,
  SegmentedControl,
} from "@vitavision/ui";
import { SequenceNavigator, SplitPane } from "@vitavision/workbench";

import type { Label, SampleSummary } from "../../api/client";
import { imageContentUrl, imageThumbnailUrl } from "../../api/imageUrl";
import { notifyError, notifySuccess } from "../../api/notify";
import { StageCanvas, type StageBoxOverlay } from "../../components/StageCanvas";
import {
  useDatasets,
  useReferencePacks,
  useRegisterReferencePacks,
  useSamples,
  useSetLabel,
} from "../../hooks/useCatalog";
import { useHotkeys } from "../../hooks/useHotkeys";
import { useImageTruth } from "../../hooks/useImageTruth";
import { useLabStore } from "../../store/useLabStore";

export function DataWorkspace() {
  const datasetId = useLabStore((s) => s.datasetId);
  const sampleId = useLabStore((s) => s.sampleId);
  const imageId = useLabStore((s) => s.imageId);
  const selectSample = useLabStore((s) => s.selectSample);
  const selectImage = useLabStore((s) => s.selectImage);
  const selectDataset = useLabStore((s) => s.selectDataset);
  const setImportDrawerOpen = useLabStore((s) => s.setImportDrawerOpen);
  const openInAnnotate = useLabStore((s) => s.openInAnnotate);

  const [labelFilter, setLabelFilter] = useState<string>("");
  const [search, setSearch] = useState("");
  const [viewMode, setViewMode] = useState<"detail" | "grid">("detail");

  const { data: datasets = [] } = useDatasets();
  const packsQuery = useReferencePacks();
  const registerPack = useRegisterReferencePacks();

  const samplesQuery = useSamples(datasetId ?? undefined, {
    ...(labelFilter === "normal" || labelFilter === "defect" || labelFilter === "unlabeled"
      ? { label: labelFilter }
      : {}),
    limit: 200,
    offset: 0,
  });

  const filteredSamples = useMemo(() => {
    const raw = samplesQuery.data?.items ?? [];
    const q = search.trim().toLowerCase();
    if (!q) return raw;
    return raw.filter(
      (s) =>
        s.external_id.toLowerCase().includes(q) ||
        s.group_key.toLowerCase().includes(q) ||
        (s.notes ?? "").toLowerCase().includes(q),
    );
  }, [samplesQuery.data, search]);

  const activeSample: SampleSummary | null = useMemo(
    () =>
      filteredSamples.find((s) => s.id === sampleId) ??
      filteredSamples[0] ??
      null,
    [filteredSamples, sampleId],
  );

  useEffect(() => {
    if (activeSample && activeSample.id !== sampleId) {
      selectSample(activeSample.id, activeSample.images[0]?.id ?? null);
    }
  }, [activeSample, sampleId, selectSample]);

  const activeImage = useMemo(() => {
    if (!activeSample) return null;
    return (
      activeSample.images.find((img) => img.id === imageId) ??
      activeSample.images[0] ??
      null
    );
  }, [activeSample, imageId]);

  const truthQuery = useImageTruth(activeImage?.id);
  const setLabelMutation = useSetLabel(datasetId ?? -1);

  const assignLabel = async (next: Label) => {
    if (!activeSample || datasetId === null) return;
    try {
      await setLabelMutation.mutateAsync({ sampleId: activeSample.id, label: next });
      notifySuccess(`${activeSample.external_id} marked ${next}`);
    } catch (err) {
      notifyError(err instanceof Error ? err.message : "Could not update sample label");
    }
  };

  useHotkeys((ev) => {
    if (datasetId === null || filteredSamples.length === 0) return;
    const key = ev.key.toLowerCase();
    if (key === "n") void assignLabel("normal");
    else if (key === "d") void assignLabel("defect");
    else if (key === "u") void assignLabel("unlabeled");
    else if (ev.key === "ArrowRight" || ev.key === "ArrowDown") {
      const idx = filteredSamples.findIndex((s) => s.id === activeSample?.id);
      const next = filteredSamples[Math.min(filteredSamples.length - 1, idx + 1)];
      if (next) selectSample(next.id, next.images[0]?.id ?? null);
    } else if (ev.key === "ArrowLeft" || ev.key === "ArrowUp") {
      const idx = filteredSamples.findIndex((s) => s.id === activeSample?.id);
      const prev = filteredSamples[Math.max(0, idx - 1)];
      if (prev) selectSample(prev.id, prev.images[0]?.id ?? null);
    }
  });

  if (datasetId === null) {
    const packs = packsQuery.data?.packs ?? [];
    return (
      <div className="flex h-full items-center justify-center p-6">
        <Empty
          action={
            <div className="flex flex-wrap justify-center gap-2">
              <Button
                variant="primary"
                icon={<FolderPlus className="size-4" />}
                onClick={() => setImportDrawerOpen(true)}
              >
                Import Folder / COCO / YOLO
              </Button>
              {packs.length > 0 && (
                <Button
                  variant="secondary"
                  loading={registerPack.isPending}
                  onClick={() => {
                    void registerPack
                      .mutateAsync({ pack_keys: packs.slice(0, 1).map((p) => p.key) })
                      .then(() => {
                        notifySuccess("Reference pack registration job queued");
                        const first = datasets[0];
                        if (first) selectDataset(first.id);
                      })
                      .catch((err) => {
                        notifyError(err instanceof Error ? err.message : "Registration failed");
                      });
                  }}
                >
                  Register Public Pack ({packs[0]?.key})
                </Button>
              )}
            </div>
          }
        >
          {datasets.length === 0
            ? "No datasets imported yet. Import a folder or COCO/YOLO dataset to begin."
            : "Choose a dataset from the header bar to inspect samples and labels."}
        </Empty>
      </div>
    );
  }

  const truthBoxes: StageBoxOverlay[] = (truthQuery.data?.boxes ?? []).map((b, idx) => ({
    id: `truth-${idx}`,
    label: b.label_key,
    box: [b.x, b.y, b.x + b.width, b.y + b.height] as const,
    role: "reference",
  }));

  const seqItems = filteredSamples.map((s) => ({
    id: String(s.id),
    label: s.external_id,
    ...(s.images[0] ? { thumbnail: imageThumbnailUrl(s.images[0].id) } : {}),
    status: { tone: s.label, label: s.label },
  }));

  return (
    <SplitPane
      orientation="horizontal"
      defaultSize={270}
      minSize={210}
      maxSize={420}
      storageKey="alab:data-split"
    >
      <div className="flex h-full flex-col gap-2.5 overflow-hidden border-r border-line bg-surface p-3">
        <Input
          aria-label="Filter samples"
          placeholder="Search sample id or notes…"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />

        <SegmentedControl
          aria-label="Sample label filter"
          size="sm"
          value={labelFilter}
          onValueChange={setLabelFilter}
          options={[
            { value: "", label: "All" },
            { value: "normal", label: "Normal" },
            { value: "defect", label: "Defect" },
            { value: "unlabeled", label: "Unlabeled" },
          ]}
        />

        {samplesQuery.error && <ErrorBox>{samplesQuery.error.message}</ErrorBox>}

        <div className="flex-1 space-y-1 overflow-y-auto pr-1">
          {filteredSamples.map((sample) => {
            const selected = sample.id === activeSample?.id;
            const thumb = sample.images[0];
            return (
              <button
                key={sample.id}
                type="button"
                onClick={() => selectSample(sample.id, sample.images[0]?.id ?? null)}
                className={
                  selected
                    ? "flex w-full items-center gap-2 rounded-control border border-signal bg-signal/10 px-2 py-1.5 text-left"
                    : "flex w-full items-center gap-2 rounded-control border border-transparent px-2 py-1.5 text-left hover:bg-raised"
                }
              >
                {thumb ? (
                  <img
                    src={imageThumbnailUrl(thumb.id)}
                    alt=""
                    className="size-9 shrink-0 rounded-control object-cover bg-ground"
                  />
                ) : (
                  <div className="size-9 shrink-0 rounded-control bg-ground" />
                )}
                <div className="min-w-0 flex-1">
                  <div className="truncate font-mono text-xs font-medium text-fg">
                    {sample.external_id}
                  </div>
                  <div className="flex items-center gap-1.5 text-[11px] text-fg-subtle">
                    <span>{sample.images.length} view{sample.images.length === 1 ? "" : "s"}</span>
                    {sample.notes && <span className="truncate">· {sample.notes}</span>}
                  </div>
                </div>
                <Badge tone={sample.label}>{sample.label}</Badge>
              </button>
            );
          })}
          {!samplesQuery.isLoading && filteredSamples.length === 0 && (
            <div className="py-8 text-center text-xs text-fg-subtle">
              No matching samples.
            </div>
          )}
        </div>
      </div>

      <div className="flex h-full flex-col gap-3 overflow-hidden bg-ground p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            {activeSample && (
              <>
                <span className="font-mono text-sm font-semibold text-fg">
                  {activeSample.external_id}
                </span>
                <Badge tone={activeSample.label}>{activeSample.label}</Badge>
                {truthQuery.data?.classes.map((cls) => {
                  const count = (truthQuery.data?.boxes ?? []).filter(
                    (b) => b.label_key === cls.key,
                  ).length;
                  return (
                    <Badge key={cls.key} tone="info">
                      {cls.name} ({count})
                    </Badge>
                  );
                })}
              </>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {activeSample && activeSample.images.length > 1 && (
              <SegmentedControl
                aria-label="Channel"
                size="sm"
                value={activeImage ? String(activeImage.id) : ""}
                onValueChange={(v) => selectImage(Number(v))}
                options={activeSample.images.map((img, i) => ({
                  value: String(img.id),
                  label: img.channel ?? `ch ${i + 1}`,
                }))}
              />
            )}

            <Button
              size="sm"
              variant="secondary"
              disabled={!activeSample}
              onClick={() => void assignLabel("normal")}
            >
              Normal (N)
            </Button>
            <Button
              size="sm"
              variant="secondary"
              disabled={!activeSample}
              onClick={() => void assignLabel("defect")}
            >
              Defect (D)
            </Button>
            <Button
              size="sm"
              variant="secondary"
              disabled={!activeSample}
              onClick={() => void assignLabel("unlabeled")}
            >
              Unlabeled (U)
            </Button>
            <Button
              size="sm"
              variant="primary"
              disabled={!activeSample || !activeImage}
              icon={<PencilRuler className="size-3.5" />}
              onClick={() => {
                if (activeSample && activeImage) openInAnnotate(activeSample.id, activeImage.id);
              }}
            >
              Open in Annotate
            </Button>

            <SegmentedControl
              aria-label="Data view mode"
              size="sm"
              value={viewMode}
              onValueChange={(v) => setViewMode(v === "grid" ? "grid" : "detail")}
              options={[
                { value: "detail", label: "Stage" },
                { value: "grid", label: "Grid" },
              ]}
            />
          </div>
        </div>

        <div className="min-h-0 flex-1">
          {viewMode === "grid" ? (
            <div className="grid h-full grid-cols-2 gap-3 overflow-y-auto sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
              {filteredSamples.map((s) => {
                const thumb = s.images[0];
                return (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => {
                      selectSample(s.id, s.images[0]?.id ?? null);
                      setViewMode("detail");
                    }}
                    className="flex flex-col overflow-hidden rounded-panel border border-line bg-surface text-left hover:border-signal"
                  >
                    <div className="aspect-square w-full bg-canvas">
                      {thumb ? (
                        <img
                          src={imageThumbnailUrl(thumb.id)}
                          alt={s.external_id}
                          className="h-full w-full object-contain"
                        />
                      ) : (
                        <div className="flex h-full items-center justify-center text-fg-subtle">
                          <ImageIcon className="size-6" />
                        </div>
                      )}
                    </div>
                    <div className="flex items-center justify-between gap-1 px-2 py-1.5">
                      <span className="truncate font-mono text-xs text-fg">{s.external_id}</span>
                      <Badge tone={s.label}>{s.label}</Badge>
                    </div>
                  </button>
                );
              })}
            </div>
          ) : activeImage ? (
            <StageCanvas
              imageSrc={imageContentUrl(activeImage.id)}
              width={activeImage.width}
              height={activeImage.height}
              alt={activeSample?.external_id ?? "Sample image"}
              boxes={truthBoxes}
              toolbarExtra={
                <span className="inline-flex items-center gap-1 px-2 text-xs text-fg-muted">
                  <Grid className="size-3.5" />
                  {activeImage.width}×{activeImage.height}
                </span>
              }
            />
          ) : (
            <Empty>Select a sample to preview its frames and ground truth.</Empty>
          )}
        </div>

        {seqItems.length > 0 && (
          <SequenceNavigator
            aria-label="Dataset samples"
            items={seqItems}
            value={activeSample ? String(activeSample.id) : null}
            onValueChange={(id) => {
              const found = filteredSamples.find((s) => String(s.id) === id);
              if (found) selectSample(found.id, found.images[0]?.id ?? null);
            }}
          />
        )}
      </div>
    </SplitPane>
  );
}
