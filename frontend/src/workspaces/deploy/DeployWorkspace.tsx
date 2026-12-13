/**
 * Deploy Workspace: Live 1-stage & 2-stage Sandbox + Verified ONNX Bundle v3 & vision-guidance Export.
 */

import { useMemo, useState } from "react";
import {
  Badge,
  Button,
  Empty,
  ErrorBox,
  ReadoutStrip,
  Select,
  Slider,
  Table,
  Tabs,
  type Column,
} from "@vitavision/ui";
import { FileDrop } from "@vitavision/workbench";
import { Box, Cpu, Download, Play, Share2 } from "lucide-react";

import type { SandboxStage2CropResult } from "../../api/client";
import { apiBaseUrl } from "../../api/client";
import { imageContentUrl } from "../../api/imageUrl";
import { notifyError, notifySuccess } from "../../api/notify";
import { JobProgress } from "../../components/JobProgress";
import { StageCanvas, type StageBoxOverlay } from "../../components/StageCanvas";
import { useSamples } from "../../hooks/useCatalog";
import { useExperiments, useStartExport } from "../../hooks/useExperiments";
import { useJob } from "../../hooks/useJob";
import {
  exportDatasetAnnotationsUrl,
  useExportVgProposals,
  useSandboxInfer,
  useVgConfigure,
  useVgHealth,
} from "../../hooks/useLabApis";
import { useLabStore } from "../../store/useLabStore";

function readFileAsDataUrl(file: File): Promise<{ dataUrl: string; width: number; height: number }> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = typeof reader.result === "string" ? reader.result : "";
      const img = new globalThis.Image();
      img.onload = () => resolve({ dataUrl, width: img.naturalWidth, height: img.naturalHeight });
      img.onerror = () => resolve({ dataUrl, width: 512, height: 512 });
      img.src = dataUrl;
    };
    reader.onerror = () => reject(new Error("Could not read image file"));
    reader.readAsDataURL(file);
  });
}

function renderStage2Idx(r: SandboxStage2CropResult) {
  return <span className="font-mono">{r.index + 1}</span>;
}

function renderStage2Label(r: SandboxStage2CropResult) {
  return r.label_key;
}

function renderStage2DetConf(r: SandboxStage2CropResult) {
  return <span className="font-mono">{(r.detector_confidence * 100).toFixed(1)}%</span>;
}

function renderStage2AnomScore(r: SandboxStage2CropResult) {
  return <span className="font-mono">{r.anomaly_score.toFixed(3)}</span>;
}

function renderStage2Verdict(r: SandboxStage2CropResult) {
  return (
    <Badge tone={r.verdict === "defect" ? "defect" : r.verdict === "normal" ? "normal" : "neutral"}>
      {r.verdict ?? "scored"}
    </Badge>
  );
}

function renderStage2Heatmap(r: SandboxStage2CropResult) {
  return r.heatmap_png_b64 ? (
    <img
      src={`data:image/png;base64,${r.heatmap_png_b64}`}
      alt=""
      className="size-10 rounded-control border border-line object-contain bg-canvas"
    />
  ) : (
    "—"
  );
}

const STAGE2_COLUMNS: Column<SandboxStage2CropResult>[] = [
  { key: "idx", header: "#", cell: renderStage2Idx },
  { key: "label", header: "Object", cell: renderStage2Label },
  { key: "det_conf", header: "Det Conf", cell: renderStage2DetConf },
  { key: "anom_score", header: "Anomaly Score", cell: renderStage2AnomScore },
  { key: "verdict", header: "Verdict", cell: renderStage2Verdict },
  { key: "heatmap", header: "Crop Heatmap", cell: renderStage2Heatmap },
];

export function DeployWorkspace() {
  const datasetId = useLabStore((s) => s.datasetId);
  const experimentId = useLabStore((s) => s.experimentId);

  const [tab, setTab] = useState<"sandbox" | "export">("sandbox");
  const [selectedStage1Id, setStage1Id] = useState<number | null>(null);
  const [stage2Id, setStage2Id] = useState<number | null>(null);
  const [confThresh, setConfThresh] = useState(0.25);
  const [anomThresh, setAnomThresh] = useState(0.5);
  const [previewSrc, setPreviewSrc] = useState<string | null>(null);
  const [previewBase64, setPreviewBase64] = useState<string | null>(null);
  const [previewSize, setPreviewSize] = useState<{ width: number; height: number }>({
    width: 512,
    height: 512,
  });
  const [catalogImgId, setCatalogImgId] = useState<number | null>(null);
  const [exportJobId, setExportJobId] = useState<number | null>(null);
  const [vgOutPath, setVgOutPath] = useState<string | null>(null);

  const experimentsQuery = useExperiments({});
  const samplesQuery = useSamples(datasetId ?? undefined, { limit: 50, offset: 0 });
  const sandboxMutation = useSandboxInfer();
  const vgHealthQuery = useVgHealth();
  const vgConfigMutation = useVgConfigure();
  const vgExportMutation = useExportVgProposals();
  const exportJob = useJob(exportJobId ?? undefined);

  const allTrained = useMemo(
    () => (experimentsQuery.data?.items ?? []).filter((e) => e.status === "trained"),
    [experimentsQuery.data],
  );
  const anomalyRuns = useMemo(
    () => allTrained.filter((e) => e.task === "anomaly"),
    [allTrained],
  );
  const detectionRuns = useMemo(
    () => allTrained.filter((e) => e.task === "object_detection"),
    [allTrained],
  );
  const stage1Id = selectedStage1Id ?? experimentId ?? allTrained[0]?.id ?? null;

  const exportOnnxMutation = useStartExport(stage1Id ?? -1);

  const handleFiles = async (files: File[]) => {
    const file = files[0];
    if (!file) return;
    try {
      const { dataUrl, width, height } = await readFileAsDataUrl(file);
      setPreviewSrc(dataUrl);
      setPreviewBase64(dataUrl);
      setPreviewSize({ width, height });
      setCatalogImgId(null);
    } catch (err) {
      notifyError(err instanceof Error ? err.message : "Could not load dropped image");
    }
  };

  const handleUseFirstSample = () => {
    const img = samplesQuery.data?.items[0]?.images[0];
    if (!img) return;
    setCatalogImgId(img.id);
    setPreviewBase64(null);
    setPreviewSrc(imageContentUrl(img.id));
    setPreviewSize({ width: img.width, height: img.height });
  };

  const handleRunSandbox = async () => {
    if (stage1Id === null || (previewBase64 === null && catalogImgId === null)) return;
    try {
      await sandboxMutation.mutateAsync({
        experiment_id: stage1Id,
        ...(stage2Id !== null ? { stage2_experiment_id: stage2Id } : {}),
        ...(previewBase64 !== null
          ? { image_base64: previewBase64 }
          : { image_id: catalogImgId }),
        confidence_threshold: confThresh,
        anomaly_threshold: anomThresh,
        crop_padding: 0.05,
        max_stage2_crops: 16,
      });
    } catch (err) {
      notifyError(err instanceof Error ? err.message : "Sandbox inference failed");
    }
  };

  const sbx = sandboxMutation.data;
  const stage1Boxes: StageBoxOverlay[] = (sbx?.stage1.instances ?? []).map((inst, idx) => ({
    id: `sbx-${idx}`,
    label: inst.label_key,
    box: [
      inst.box[0] ?? 0,
      inst.box[1] ?? 0,
      inst.box[2] ?? 0,
      inst.box[3] ?? 0,
    ] as const,
    confidence: inst.confidence,
    role: "detection",
  }));

  const stage2Columns = STAGE2_COLUMNS;

  const bundleResultDir =
    exportJob.job?.status === "succeeded" &&
    exportJob.job.result &&
    typeof exportJob.job.result["bundle_dir"] === "string"
      ? String(exportJob.job.result["bundle_dir"])
      : null;

  return (
    <div className="flex h-full flex-col gap-3 overflow-hidden bg-ground p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Tabs
          label="Deploy and Sandbox views"
          active={tab}
          onSelect={setTab}
          items={[
            { id: "sandbox", label: "Live Sandbox (1- & 2-Stage)" },
            { id: "export", label: "ONNX v3 & Ecosystem" },
          ]}
        />
        {sbx && (
          <ReadoutStrip
            items={[
              { label: "Total Wall", value: `${sbx.wall_ms.toFixed(1)} ms` },
              { label: "Stage-1 Inf", value: `${sbx.stage1.inference_ms.toFixed(1)} ms` },
              { label: "Warm", value: sbx.stage1.warm ? "yes" : "cold load" },
              { label: "Detections", value: String(sbx.stage1.instances.length) },
            ]}
          />
        )}
      </div>

      {tab === "sandbox" ? (
        <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 overflow-y-auto lg:grid-cols-3">
          <div className="flex flex-col gap-3 rounded-panel border border-line bg-surface p-3">
            <FileDrop
              accept="image/*"
              multiple={false}
              buttonLabel="Choose Image…"
              onFiles={(files) => void handleFiles(files)}
            >
              Drop test PNG/JPEG here, or
            </FileDrop>

            {datasetId !== null && (samplesQuery.data?.items.length ?? 0) > 0 && (
              <Button size="sm" variant="secondary" onClick={handleUseFirstSample}>
                Load Sample Frame from Dataset
              </Button>
            )}

            <label className="flex flex-col gap-1">
              <span className="text-xs font-medium text-fg-muted">
                Stage 1 Model (Detector or Anomaly)
              </span>
              <Select
                aria-label="Stage 1 model"
                value={stage1Id !== null ? String(stage1Id) : ""}
                onValueChange={(v) => setStage1Id(Number(v))}
                options={allTrained.map((e) => ({
                  value: String(e.id),
                  label: `${e.name} [${e.task === "object_detection" ? "Det" : "Anom"} · ${e.model_type}]`,
                }))}
                placeholder="No trained models"
              />
            </label>

            <label className="flex flex-col gap-1">
              <span className="text-xs font-medium text-fg-muted">
                Stage 2 Crop Anomaly Inspector (Optional)
              </span>
              <Select
                aria-label="Stage 2 anomaly model"
                value={stage2Id !== null ? String(stage2Id) : ""}
                unsetLabel="None (single stage)"
                onValueChange={(v) => setStage2Id(v ? Number(v) : null)}
                options={anomalyRuns.map((e) => ({
                  value: String(e.id),
                  label: `${e.name} (${e.model_type})`,
                }))}
                placeholder="None (single stage)"
              />
            </label>

            <Slider
              aria-label="Detection confidence cutoff"
              value={confThresh}
              min={0}
              max={1}
              step={0.05}
              readout={`Det conf ≥ ${(confThresh * 100).toFixed(0)}%`}
              onValueChange={setConfThresh}
            />

            {stage2Id !== null && (
              <Slider
                aria-label="Stage 2 anomaly threshold"
                value={anomThresh}
                min={0}
                max={2}
                step={0.05}
                readout={`Stage-2 score ≥ ${anomThresh.toFixed(2)}`}
                onValueChange={setAnomThresh}
              />
            )}

            {sandboxMutation.error && <ErrorBox>{sandboxMutation.error.message}</ErrorBox>}

            <Button
              variant="primary"
              loading={sandboxMutation.isPending}
              disabled={stage1Id === null || (previewBase64 === null && catalogImgId === null)}
              icon={<Play className="size-4" />}
              onClick={() => void handleRunSandbox()}
            >
              Run Inference
            </Button>
          </div>

          <div className="flex flex-col gap-3 lg:col-span-2">
            <div className="min-h-80 flex-1">
              {previewSrc ? (
                <StageCanvas
                  imageSrc={previewSrc}
                  width={sbx?.width ?? previewSize.width}
                  height={sbx?.height ?? previewSize.height}
                  heatmapPngB64={sbx?.stage1.heatmap_png_b64 ?? null}
                  boxes={stage1Boxes}
                />
              ) : (
                <Empty>
                  Drop or select an image on the left to test single-stage or 2-stage Detector → Anomaly inference.
                </Empty>
              )}
            </div>

            {sbx && sbx.stage2.length > 0 && (
              <Table
                caption="Stage 2 crop anomaly inspection results"
                columns={stage2Columns}
                rows={sbx.stage2}
                rowKey={(r) => r.index}
              />
            )}
          </div>
        </div>
      ) : (
        <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 overflow-y-auto lg:grid-cols-2">
          <div className="flex flex-col gap-3 rounded-panel border border-line bg-surface p-4">
            <div className="flex items-center gap-2">
              <Cpu className="size-4 text-signal" />
              <h3 className="text-sm font-semibold text-fg">
                Verified ONNX Bundle v3 (Rust `ort` Runner)
              </h3>
            </div>
            <p className="text-xs text-fg-muted">
              Exports a self-contained Bundle v3 (`model.onnx`, `bundle.json`, `fixture/input.npy` &amp; parity fixture) verified against `anomaly-lab-runner`.
            </p>
            <Select
              aria-label="Experiment to export"
              value={stage1Id !== null ? String(stage1Id) : ""}
              onValueChange={(v) => setStage1Id(Number(v))}
              options={allTrained.map((e) => ({
                value: String(e.id),
                label: `${e.name} (${e.model_type} · ${e.task})`,
              }))}
              placeholder="Choose trained model"
            />
            <Button
              variant="primary"
              loading={exportOnnxMutation.isPending}
              disabled={stage1Id === null}
              onClick={() => {
                void exportOnnxMutation
                  .mutateAsync()
                  .then((job) => {
                    setExportJobId(job.id);
                    notifySuccess("ONNX v3 export job queued");
                  })
                  .catch((err) => {
                    notifyError(err instanceof Error ? err.message : "Export failed");
                  });
              }}
            >
              Export Verified ONNX Bundle
            </Button>

            {exportJobId !== null && exportJob.job && (
              <JobProgress
                jobId={exportJobId}
                job={exportJob.job}
                lines={exportJob.lines}
                error={exportJob.error}
              />
            )}

            {bundleResultDir && (
              <div className="rounded-control border border-normal/40 bg-normal/5 p-2.5 font-mono text-xs text-fg">
                anomaly-lab-runner verify &quot;{bundleResultDir}&quot;
              </div>
            )}
          </div>

          <div className="flex flex-col gap-3 rounded-panel border border-line bg-surface p-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Share2 className="size-4 text-signal" />
                <h3 className="text-sm font-semibold text-fg">
                  vision-guidance &amp; Ecosystem Bridges
                </h3>
              </div>
              <Badge tone={vgHealthQuery.data?.ok ? "normal" : "neutral"}>
                {vgHealthQuery.data?.ok ? "Bridge Ready" : "Not Bound"}
              </Badge>
            </div>

            <div className="flex flex-col gap-2 rounded-control border border-line bg-ground/60 p-3">
              <span className="text-xs font-medium text-fg">
                1. Export Frozen `vg-scene-proposals/1`
              </span>
              <div className="flex flex-wrap items-center gap-2">
                <Select
                  aria-label="Detection run for vg proposals"
                  value={stage1Id !== null ? String(stage1Id) : ""}
                  onValueChange={(v) => setStage1Id(Number(v))}
                  options={detectionRuns.map((e) => ({
                    value: String(e.id),
                    label: `${e.name} (${e.model_type})`,
                  }))}
                  placeholder="Choose scored detection run"
                  className="min-w-52 flex-1"
                />
                <Button
                  size="sm"
                  variant="secondary"
                  loading={vgExportMutation.isPending}
                  disabled={stage1Id === null}
                  onClick={() => {
                    if (stage1Id === null) return;
                    void vgExportMutation
                      .mutateAsync({ experimentId: stage1Id })
                      .then((res) => {
                        setVgOutPath(res.path);
                        notifySuccess(
                          `Wrote ${res.proposal_count} proposals across ${res.scene_count} scenes`,
                        );
                      })
                      .catch((err) => {
                        notifyError(err instanceof Error ? err.message : "Export failed");
                      });
                  }}
                >
                  Export vg-scene-proposals/1
                </Button>
              </div>
              {vgOutPath && (
                <div className="truncate font-mono text-[11px] text-fg-muted">{vgOutPath}</div>
              )}
            </div>

            <div className="flex flex-col gap-2 rounded-control border border-line bg-ground/60 p-3">
              <span className="text-xs font-medium text-fg">
                2. Live HTTP Bridge (`POST /api/ecosystem/vg/propose`)
              </span>
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={stage1Id === null}
                  loading={vgConfigMutation.isPending}
                  onClick={() => {
                    if (stage1Id === null) return;
                    void vgConfigMutation
                      .mutateAsync({
                        mode: "experiment",
                        experiment_id: stage1Id,
                        confidence_threshold: confThresh,
                      })
                      .then(() => notifySuccess("Bound experiment to live vg bridge"))
                      .catch((err) => notifyError(err instanceof Error ? err.message : "Failed"));
                  }}
                >
                  Bind Selected Detector
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  loading={vgConfigMutation.isPending}
                  onClick={() => {
                    void vgConfigMutation
                      .mutateAsync({ mode: "owlv2", confidence_threshold: 0.15 })
                      .then(() => notifySuccess("Bound zero-shot OWLv2 to live vg bridge"))
                      .catch((err) => notifyError(err instanceof Error ? err.message : "Failed"));
                  }}
                >
                  Bind OWLv2 Zero-Shot
                </Button>
              </div>
              <div className="font-mono text-[11px] text-fg-subtle">
                {`${apiBaseUrl || globalThis.location?.origin || "http://127.0.0.1:8000"}/api/ecosystem/vg/propose`}
              </div>
            </div>

            {datasetId !== null && (
              <div className="flex flex-wrap items-center gap-2 border-t border-line pt-2">
                <Box className="size-3.5 text-fg-muted" />
                <span className="text-xs text-fg-muted">Dataset Annotation Export:</span>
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
            )}
          </div>
        </div>
      )}
    </div>
  );
}
