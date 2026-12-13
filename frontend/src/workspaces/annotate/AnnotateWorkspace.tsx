/**
 * Annotate Workspace: native `@vitavision/stage2d` box & region editor + Auto-Label + COCO/YOLO export.
 */

import { useEffect, useMemo, useState } from "react";
import {
  DraftShape,
  ShapeEditor,
  StageSurface,
  type Point,
  type StagePress,
} from "@vitavision/stage2d";
import {
  Badge,
  Button,
  Empty,
  ErrorBox,
  Input,
  SegmentedControl,
  Select,
} from "@vitavision/ui";
import { SplitPane } from "@vitavision/workbench";
import { Box, Check, Download, MousePointer, Plus, Sparkles, Trash2 } from "lucide-react";

import type {
  AnnotationDocument,
  AnnotationShape,
  AutoLabelProposal,
  BoxShape,
} from "../../api/client";
import { nextClassColour } from "../../api/classPalette";
import { imageContentUrl, imageThumbnailUrl } from "../../api/imageUrl";
import { notifyError, notifyInfo, notifySuccess } from "../../api/notify";
import { StageCanvas, type StageBoxOverlay } from "../../components/StageCanvas";
import {
  useAnnotationLabels,
  useAnnotationScope,
  useCompleteDraft,
  useCreateAnnotationLabel,
  useDiscardDraft,
  useEditorDraft,
  useSaveDraft,
  type DraftTarget,
} from "../../hooks/useAnnotations";
import { useSamples } from "../../hooks/useCatalog";
import { useExperiments } from "../../hooks/useExperiments";
import { useHotkeys } from "../../hooks/useHotkeys";
import { exportDatasetAnnotationsUrl, useAutoLabel } from "../../hooks/useLabApis";
import { useLabStore } from "../../store/useLabStore";

function shapeKey(prefix: string): string {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return `${prefix}-${globalThis.crypto.randomUUID().slice(0, 8)}`;
  }
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
}

function clampBoxToFrame(
  x: number,
  y: number,
  w: number,
  h: number,
  frameW: number,
  frameH: number,
): { x: number; y: number; width: number; height: number } | null {
  const x0 = Math.max(0, Math.min(frameW - 1, x));
  const y0 = Math.max(0, Math.min(frameH - 1, y));
  const x1 = Math.max(0, Math.min(frameW, x + w));
  const y1 = Math.max(0, Math.min(frameH, y + h));
  const cw = x1 - x0;
  const ch = y1 - y0;
  if (cw < 2 || ch < 2) return null;
  return { x: x0, y: y0, width: cw, height: ch };
}

function shapeOverlay(
  shape: AnnotationShape,
  colorMap: ReadonlyMap<string, string>,
): StageBoxOverlay | null {
  if (shape.kind === "box") {
    return {
      id: shape.id,
      label: shape.label_key,
      box: [shape.x, shape.y, shape.x + shape.width, shape.y + shape.height],
      stroke: colorMap.get(shape.label_key),
      role: "detection",
    };
  }
  if (shape.kind === "polygon" && shape.points.length > 0) {
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const p of shape.points) {
      minX = Math.min(minX, p.x);
      minY = Math.min(minY, p.y);
      maxX = Math.max(maxX, p.x);
      maxY = Math.max(maxY, p.y);
    }
    return {
      id: shape.id,
      label: shape.label_key,
      box: [minX, minY, maxX, maxY],
      stroke: colorMap.get(shape.label_key),
      role: "feature",
    };
  }
  return null;
}

export function AnnotateWorkspace() {
  const datasetId = useLabStore((s) => s.datasetId);
  const sampleId = useLabStore((s) => s.sampleId);
  const imageId = useLabStore((s) => s.imageId);
  const selectSample = useLabStore((s) => s.selectSample);
  const setImportDrawerOpen = useLabStore((s) => s.setImportDrawerOpen);

  const [tool, setTool] = useState<"select" | "box">("box");
  const [selectedClassKey, setActiveClassKey] = useState<string>("defect");
  const [newClassName, setNewClassName] = useState("");
  const [docOverride, setDocOverride] = useState<{
    source: AnnotationDocument;
    doc: AnnotationDocument;
  } | null>(null);
  const [selectedShapeId, setSelectedShapeId] = useState<string | null>(null);
  const [hoveredShapeId, setHoveredShapeId] = useState<string | null>(null);
  const [draftRect, setDraftRect] = useState<{ from: Point; to: Point } | null>(null);
  const [proposalsState, setProposalsState] = useState<{
    imageId: number;
    items: AutoLabelProposal[];
  } | null>(null);
  const [autoMode, setAutoMode] = useState<"experiment" | "owlv2">("experiment");
  const [selectedAutoExpId, setAutoExpId] = useState<number | null>(null);
  const [autoPrompts, setAutoPrompts] = useState("");

  const samplesQuery = useSamples(datasetId ?? undefined, { limit: 200, offset: 0 });
  const scopeQuery = useAnnotationScope(datasetId ?? undefined);
  const labelsQuery = useAnnotationLabels(datasetId ?? undefined);
  const createLabelMutation = useCreateAnnotationLabel(datasetId ?? -1);
  const experimentsQuery = useExperiments(datasetId !== null ? { datasetId } : {});
  const autoLabelMutation = useAutoLabel();

  const samples = useMemo(() => samplesQuery.data?.items ?? [], [samplesQuery.data]);
  const activeSample = useMemo(
    () => samples.find((s) => s.id === sampleId) ?? samples[0] ?? null,
    [samples, sampleId],
  );
  const activeImage = useMemo(() => {
    if (!activeSample) return null;
    return (
      activeSample.images.find((img) => img.id === imageId) ??
      activeSample.images[0] ??
      null
    );
  }, [activeSample, imageId]);

  useEffect(() => {
    if (activeSample && activeSample.id !== sampleId) {
      selectSample(activeSample.id, activeSample.images[0]?.id ?? null);
    }
  }, [activeSample, sampleId, selectSample]);

  const scope = scopeQuery.data?.scope ?? "image";
  const draftTarget: DraftTarget | undefined = useMemo(() => {
    if (!activeSample || !activeImage) return undefined;
    return scope === "sample"
      ? { scope: "sample", sampleId: activeSample.id }
      : { scope: "image", imageId: activeImage.id };
  }, [activeImage, activeSample, scope]);

  const draftQuery = useEditorDraft(draftTarget);
  const saveDraftMutation = useSaveDraft(
    draftTarget ?? { scope: "image", imageId: -1 },
  );
  const discardDraftMutation = useDiscardDraft(
    draftTarget ?? { scope: "image", imageId: -1 },
  );
  const sampleImageIds = useMemo(
    () => (activeSample ? activeSample.images.map((i) => i.id) : []),
    [activeSample],
  );
  const completeDraftMutation = useCompleteDraft(
    draftTarget ?? { scope: "image", imageId: -1 },
    scope === "sample" ? sampleImageIds : activeImage ? [activeImage.id] : [],
  );

  const sourceDoc = draftQuery.data?.document ?? null;
  const isLocalForCurrent = Boolean(sourceDoc && docOverride?.source === sourceDoc);
  const localDoc = isLocalForCurrent ? docOverride!.doc : sourceDoc;
  const dirty = isLocalForCurrent;

  const labels = useMemo(() => labelsQuery.data ?? [], [labelsQuery.data]);
  const activeClassKey = useMemo(() => {
    if (labels.length === 0 || labels.some((l) => l.key === selectedClassKey)) {
      return selectedClassKey;
    }
    return labels[0]!.key;
  }, [labels, selectedClassKey]);

  const colorMap = useMemo(() => {
    const m = new Map<string, string>();
    for (const lbl of labels) m.set(lbl.key, lbl.color);
    return m;
  }, [labels]);

  const trainedDetectors = useMemo(
    () =>
      (experimentsQuery.data?.items ?? []).filter(
        (e) => e.task === "object_detection" && e.status === "trained",
      ),
    [experimentsQuery.data],
  );

  const autoExpId =
    selectedAutoExpId !== null && trainedDetectors.some((d) => d.id === selectedAutoExpId)
      ? selectedAutoExpId
      : (trainedDetectors[0]?.id ?? null);

  const proposals = useMemo(
    () =>
      activeImage && proposalsState?.imageId === activeImage.id ? proposalsState.items : [],
    [activeImage, proposalsState],
  );
  const setProposals = (next: AutoLabelProposal[]) => {
    if (activeImage) setProposalsState({ imageId: activeImage.id, items: next });
  };

  const commitLocalDoc = (updater: (doc: AnnotationDocument) => AnnotationDocument) => {
    if (!sourceDoc) return;
    const base = docOverride?.source === sourceDoc ? docOverride.doc : sourceDoc;
    setDocOverride({ source: sourceDoc, doc: updater(base) });
  };

  const handleSave = async () => {
    if (!localDoc || !draftQuery.data || !draftTarget) return null;
    try {
      const saved = await saveDraftMutation.mutateAsync({
        document: localDoc,
        etag: draftQuery.data.etag,
      });
      setDocOverride(null);
      notifySuccess("Draft saved");
      return saved;
    } catch (err) {
      notifyError(err instanceof Error ? err.message : "Could not save draft");
      return null;
    }
  };

  const handleComplete = async () => {
    if (!localDoc || !draftQuery.data || !draftTarget) return;
    let etag = draftQuery.data.etag;
    if (dirty || etag === null) {
      const saved = await handleSave();
      if (!saved?.etag) return;
      etag = saved.etag;
    }
    try {
      await completeDraftMutation.mutateAsync(etag);
      setDocOverride(null);
      notifySuccess("Annotation completed & frozen");
    } catch (err) {
      notifyError(err instanceof Error ? err.message : "Could not complete annotation");
    }
  };

  const handleDeleteSelected = () => {
    if (!selectedShapeId) return;
    commitLocalDoc((doc) => ({
      ...doc,
      shapes: doc.shapes.filter((s) => s.id !== selectedShapeId),
    }));
    setSelectedShapeId(null);
  };

  const handleAutoLabel = async () => {
    if (!activeImage) return;
    const promptsList = autoPrompts
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    try {
      const res = await autoLabelMutation.mutateAsync({
        imageId: activeImage.id,
        body: {
          mode: autoMode,
          ...(autoMode === "experiment" && autoExpId !== null
            ? { experiment_id: autoExpId }
            : {}),
          ...(autoMode === "owlv2" && promptsList.length > 0
            ? { prompts: promptsList }
            : {}),
          confidence_threshold: 0.25,
        },
      });
      setProposals(res.proposals);
      notifyInfo(
        `Proposed ${res.proposals.length} box${res.proposals.length === 1 ? "" : "es"} in ${res.wall_ms.toFixed(0)} ms`,
      );
    } catch (err) {
      notifyError(err instanceof Error ? err.message : "Auto-label failed");
    }
  };

  const acceptProposals = () => {
    if (!localDoc || proposals.length === 0) return;
    const knownKeys = new Set(labels.map((l) => l.key));
    const additions: BoxShape[] = [];
    for (const p of proposals) {
      const box = clampBoxToFrame(
        p.x,
        p.y,
        p.width,
        p.height,
        localDoc.image_width,
        localDoc.image_height,
      );
      if (!box) continue;
      additions.push({
        id: shapeKey("auto"),
        label_key: knownKeys.has(p.label_key) ? p.label_key : activeClassKey,
        kind: "box",
        operation: "add",
        ...box,
      });
    }
    commitLocalDoc((doc) => ({ ...doc, shapes: [...doc.shapes, ...additions] }));
    setProposals([]);
    notifySuccess(`Accepted ${additions.length} proposed boxes`);
  };

  const handleAddClass = async () => {
    const raw = newClassName.trim();
    if (!raw || datasetId === null) return;
    const key = raw
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, "_")
      .replace(/^[^a-z]+/, "");
    if (!key) return;
    try {
      const created = await createLabelMutation.mutateAsync({
        key: key.slice(0, 64),
        name: raw.slice(0, 80),
        color: nextClassColour(labels),
        position: labels.length,
      });
      setActiveClassKey(created.key);
      setNewClassName("");
    } catch (err) {
      notifyError(err instanceof Error ? err.message : "Could not add class");
    }
  };

  useHotkeys(
    (ev) => {
      if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "s") {
        ev.preventDefault();
        void handleSave();
        return;
      }
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      const k = ev.key.toLowerCase();
      if (k === "b") setTool("box");
      else if (k === "v") setTool("select");
      else if (k === "c") void handleComplete();
      else if (ev.key === "Delete" || ev.key === "Backspace") handleDeleteSelected();
      else if (/^[1-9]$/.test(ev.key)) {
        const lbl = labels[Number(ev.key) - 1];
        if (lbl) setActiveClassKey(lbl.key);
      }
    },
    { allowModifiers: true },
  );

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
          Select or import a dataset to annotate boxes and regions.
        </Empty>
      </div>
    );
  }

  const shapes = localDoc?.shapes ?? [];
  const boxOverlays: StageBoxOverlay[] = [
    ...shapes
      .map((s) => shapeOverlay(s, colorMap))
      .filter((x): x is StageBoxOverlay => x !== null),
    ...proposals.map((p, idx) => ({
      id: `proposal-${idx}`,
      label: `auto: ${p.label_key}`,
      box: [p.x, p.y, p.x + p.width, p.y + p.height] as const,
      confidence: p.confidence,
      role: "roi" as const,
    })),
  ];

  const selectedShape = shapes.find((s) => s.id === selectedShapeId) ?? null;

  const handleDrawPress = (press: StagePress) => {
    if (tool !== "box" || !localDoc) return null;
    const start: Point = { x: press.point.x, y: press.point.y };
    setDraftRect({ from: start, to: start });
    return {
      onMove: (pt: Point) => setDraftRect({ from: start, to: pt }),
      onEnd: (pt: Point, _event: PointerEvent, moved: boolean) => {
        setDraftRect(null);
        if (!moved) return;
        const x = Math.min(start.x, pt.x) + 0.5;
        const y = Math.min(start.y, pt.y) + 0.5;
        const w = Math.abs(pt.x - start.x);
        const h = Math.abs(pt.y - start.y);
        const clamped = clampBoxToFrame(
          x,
          y,
          w,
          h,
          localDoc.image_width,
          localDoc.image_height,
        );
        if (!clamped) return;
        const nextBox: BoxShape = {
          id: shapeKey("box"),
          label_key: activeClassKey,
          kind: "box",
          operation: "add",
          ...clamped,
        };
        commitLocalDoc((doc) => ({ ...doc, shapes: [...doc.shapes, nextBox] }));
        setSelectedShapeId(nextBox.id);
      },
      onCancel: () => setDraftRect(null),
    };
  };

  return (
    <SplitPane
      orientation="horizontal"
      defaultSize={280}
      minSize={220}
      maxSize={420}
      storageKey="alab:annotate-split"
    >
      <div className="flex h-full flex-col gap-3 overflow-y-auto border-r border-line bg-surface p-3">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-semibold uppercase tracking-wide text-fg-muted">
            Tool
          </span>
          <div className="flex gap-1">
            <Button
              size="sm"
              variant={tool === "select" ? "primary" : "secondary"}
              icon={<MousePointer className="size-3.5" />}
              onClick={() => setTool("select")}
            >
              Select (V)
            </Button>
            <Button
              size="sm"
              variant={tool === "box" ? "primary" : "secondary"}
              icon={<Box className="size-3.5" />}
              onClick={() => setTool("box")}
            >
              Box (B)
            </Button>
          </div>
        </div>

        <div className="flex flex-col gap-1.5">
          <span className="text-xs font-semibold uppercase tracking-wide text-fg-muted">
            Classes (1–9)
          </span>
          <div className="space-y-1">
            {labels.map((lbl, idx) => {
              const active = lbl.key === activeClassKey;
              return (
                <button
                  key={lbl.key}
                  type="button"
                  onClick={() => setActiveClassKey(lbl.key)}
                  className={
                    active
                      ? "flex w-full items-center gap-2 rounded-control border border-signal bg-signal/10 px-2 py-1 text-left text-xs text-fg"
                      : "flex w-full items-center gap-2 rounded-control border border-line px-2 py-1 text-left text-xs text-fg-muted hover:bg-raised"
                  }
                >
                  <span
                    className="size-2.5 shrink-0 rounded-full"
                    style={{ backgroundColor: lbl.color }}
                  />
                  <span className="flex-1 truncate font-medium">{lbl.name}</span>
                  {idx < 9 && <span className="font-mono text-[10px]">{idx + 1}</span>}
                </button>
              );
            })}
          </div>
          <div className="flex items-center gap-1 pt-1">
            <Input
              aria-label="New class name"
              placeholder="Add class…"
              value={newClassName}
              onChange={(e) => setNewClassName(e.target.value)}
            />
            <Button
              size="sm"
              variant="secondary"
              aria-label="Add class"
              icon={<Plus className="size-3.5" />}
              onClick={() => void handleAddClass()}
            />
          </div>
        </div>

        <div className="flex flex-col gap-2 rounded-control border border-line bg-ground/70 p-2.5">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-fg">
            <Sparkles className="size-3.5 text-signal" />
            Auto-Label Proposals
          </div>
          <SegmentedControl
            aria-label="Auto-label mode"
            size="sm"
            value={autoMode}
            onValueChange={(v) => setAutoMode(v === "owlv2" ? "owlv2" : "experiment")}
            options={[
              { value: "experiment", label: "Detector" },
              { value: "owlv2", label: "OWLv2" },
            ]}
          />
          {autoMode === "experiment" ? (
            <Select
              aria-label="Detector for auto-label"
              value={autoExpId !== null ? String(autoExpId) : ""}
              onValueChange={(v) => setAutoExpId(Number(v))}
              options={trainedDetectors.map((e) => ({
                value: String(e.id),
                label: `${e.name} (${e.model_type})`,
              }))}
              placeholder="No trained detector"
            />
          ) : (
            <Input
              aria-label="OWLv2 text prompts"
              value={autoPrompts}
              onChange={(e) => setAutoPrompts(e.target.value)}
              placeholder="Comma prompts (blank = taxonomy)"
            />
          )}
          <div className="flex flex-wrap gap-1.5">
            <Button
              size="sm"
              variant="secondary"
              loading={autoLabelMutation.isPending}
              disabled={!activeImage || (autoMode === "experiment" && autoExpId === null)}
              onClick={() => void handleAutoLabel()}
            >
              Suggest Boxes
            </Button>
            {proposals.length > 0 && (
              <>
                <Button size="sm" variant="primary" onClick={acceptProposals}>
                  Accept {proposals.length}
                </Button>
                <Button size="sm" variant="ghost" onClick={() => setProposals([])}>
                  Clear
                </Button>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-col gap-1">
          <span className="text-xs font-semibold uppercase tracking-wide text-fg-muted">
            Frames ({samples.length})
          </span>
          <div className="max-h-48 space-y-1 overflow-y-auto pr-1">
            {samples.map((s) => {
              const firstImg = s.images[0];
              const selected = s.id === activeSample?.id;
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => selectSample(s.id, firstImg?.id ?? null)}
                  className={
                    selected
                      ? "flex w-full items-center gap-2 rounded-control border border-signal bg-signal/10 px-2 py-1 text-left"
                      : "flex w-full items-center gap-2 rounded-control px-2 py-1 text-left hover:bg-raised"
                  }
                >
                  {firstImg && (
                    <img
                      src={imageThumbnailUrl(firstImg.id)}
                      alt=""
                      className="size-7 shrink-0 rounded-control object-cover"
                    />
                  )}
                  <span className="flex-1 truncate font-mono text-xs text-fg">
                    {s.external_id}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="mt-auto flex flex-wrap gap-1.5 border-t border-line pt-2">
          <a
            href={exportDatasetAnnotationsUrl(datasetId, "coco")}
            download
            className="inline-flex items-center gap-1 rounded-control border border-line px-2 py-1 text-xs text-fg hover:bg-raised"
          >
            <Download className="size-3" /> COCO JSON
          </a>
          <a
            href={exportDatasetAnnotationsUrl(datasetId, "yolo")}
            download
            className="inline-flex items-center gap-1 rounded-control border border-line px-2 py-1 text-xs text-fg hover:bg-raised"
          >
            <Download className="size-3" /> YOLO ZIP
          </a>
        </div>
      </div>

      <div className="flex h-full flex-col gap-2.5 overflow-hidden bg-ground p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="font-mono text-sm font-semibold text-fg">
              {activeSample?.external_id ?? "No sample"}
            </span>
            <Badge tone={dirty ? "warning" : "normal"}>
              {dirty ? "Unsaved changes" : `${shapes.length} shapes`}
            </Badge>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {selectedShapeId && (
              <Button
                size="sm"
                variant="secondary"
                icon={<Trash2 className="size-3.5" />}
                onClick={handleDeleteSelected}
              >
                Delete Box
              </Button>
            )}
            <Button
              size="sm"
              variant="secondary"
              disabled={!draftQuery.data?.etag}
              loading={discardDraftMutation.isPending}
              onClick={() => {
                if (!draftQuery.data?.etag) return;
                void discardDraftMutation.mutateAsync({ etag: draftQuery.data.etag });
              }}
            >
              Discard
            </Button>
            <Button
              size="sm"
              variant="secondary"
              loading={saveDraftMutation.isPending}
              disabled={!dirty || !localDoc}
              onClick={() => void handleSave()}
            >
              Save Draft
            </Button>
            <Button
              size="sm"
              variant="primary"
              loading={completeDraftMutation.isPending}
              disabled={!localDoc}
              icon={<Check className="size-3.5" />}
              onClick={() => void handleComplete()}
            >
              Complete (C)
            </Button>
          </div>
        </div>

        {draftQuery.error && <ErrorBox>{draftQuery.error.message}</ErrorBox>}

        <div className="min-h-0 flex-1">
          {activeImage && localDoc ? (
            <StageCanvas
              imageSrc={imageContentUrl(activeImage.id)}
              width={activeImage.width}
              height={activeImage.height}
              boxes={boxOverlays}
              selectedBoxId={selectedShapeId}
              hoveredBoxId={hoveredShapeId}
              onHoverBox={setHoveredShapeId}
              onSelectBox={(id) => {
                if (!id.startsWith("proposal-")) setSelectedShapeId(id);
              }}
            >
              {tool === "box" && (
                <StageSurface cursor="crosshair" onPress={handleDrawPress} />
              )}

              {draftRect && (
                <DraftShape shape={{ kind: "rect", from: draftRect.from, to: draftRect.to }} />
              )}

              {tool === "select" && selectedShape?.kind === "box" && (
                <ShapeEditor
                  kind="rect"
                  rotatable={false}
                  value={{
                    cx: selectedShape.x + selectedShape.width / 2 - 0.5,
                    cy: selectedShape.y + selectedShape.height / 2 - 0.5,
                    width: selectedShape.width,
                    height: selectedShape.height,
                    rotation: 0,
                  }}
                  onValueChange={(next) => {
                    const clamped = clampBoxToFrame(
                      next.cx - next.width / 2 + 0.5,
                      next.cy - next.height / 2 + 0.5,
                      next.width,
                      next.height,
                      localDoc.image_width,
                      localDoc.image_height,
                    );
                    if (!clamped) return;
                    commitLocalDoc((doc) => ({
                      ...doc,
                      shapes: doc.shapes.map((s) =>
                        s.id === selectedShape.id && s.kind === "box"
                          ? { ...s, ...clamped }
                          : s,
                      ),
                    }));
                  }}
                />
              )}
            </StageCanvas>
          ) : (
            <Empty>Select a sample frame to begin annotating.</Empty>
          )}
        </div>

        {shapes.length > 0 && (
          <div className="flex flex-wrap gap-1.5 rounded-panel border border-line bg-surface p-2">
            {shapes.map((s) => (
              <button
                key={s.id}
                type="button"
                onMouseEnter={() => setHoveredShapeId(s.id)}
                onMouseLeave={() => setHoveredShapeId(null)}
                onClick={() => {
                  setTool("select");
                  setSelectedShapeId(s.id);
                }}
                className={
                  selectedShapeId === s.id
                    ? "inline-flex items-center gap-1.5 rounded-control border border-signal bg-signal/10 px-2 py-0.5 text-xs text-fg"
                    : "inline-flex items-center gap-1.5 rounded-control border border-line px-2 py-0.5 text-xs text-fg-muted hover:text-fg"
                }
              >
                <span
                  className="size-2 rounded-full"
                  style={{ backgroundColor: colorMap.get(s.label_key) ?? "currentColor" }}
                />
                <span>{s.label_key}</span>
                {s.kind === "box" && (
                  <span className="font-mono text-[10px]">
                    {Math.round(s.width)}×{Math.round(s.height)}
                  </span>
                )}
              </button>
            ))}
          </div>
        )}
      </div>
    </SplitPane>
  );
}
