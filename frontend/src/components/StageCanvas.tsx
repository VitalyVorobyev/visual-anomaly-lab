/**
 * Reusable `@vitavision/stage2d` canvas for browsing, evaluating, comparing, and sandbox inspection.
 */

import { useEffect, useMemo, useState, type ReactNode } from "react";

import { colormapRgb } from "@vitavision/charts";
import {
  AreaSet,
  HeatmapLayer,
  ImageLayer,
  ImageStage,
  StageReadout,
  StageToolbar,
  type AreaSetItem,
  type OverlayRole,
  type StageView,
  type ValuePlane,
} from "@vitavision/stage2d";

export interface StageBoxOverlay {
  id: string;
  label: string;
  /** Pixel-edge box `[x0, y0, x1, y1]` in source-image pixel coordinates. */
  box: readonly [number, number, number, number];
  stroke?: string | undefined;
  role?: "feature" | "detection" | "roi" | "reference" | undefined;
  confidence?: number | undefined;
}

const INFERNO_MAP = (t: number) => colormapRgb("inferno", t);

function decodeGrayscalePngToRgba(
  pngB64: string,
): Promise<{ rgba: Uint8Array; width: number; height: number } | null> {
  if (typeof globalThis.document === "undefined") return Promise.resolve(null);
  return new Promise((resolve) => {
    const img = new globalThis.Image();
    img.onload = () => {
      const w = img.naturalWidth;
      const h = img.naturalHeight;
      if (w <= 0 || h <= 0) {
        resolve(null);
        return;
      }
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        resolve(null);
        return;
      }
      ctx.drawImage(img, 0, 0);
      const pixels = ctx.getImageData(0, 0, w, h).data;
      const rgba = new Uint8Array(w * h * 4);
      for (let i = 0; i < w * h; i += 1) {
        const t = (pixels[i * 4] ?? 0) / 255;
        const [r, g, b] = colormapRgb("inferno", t);
        rgba[i * 4] = r;
        rgba[i * 4 + 1] = g;
        rgba[i * 4 + 2] = b;
        // Fade lowest noise floor slightly so normal regions remain legible underneath.
        rgba[i * 4 + 3] = t < 0.08 ? Math.round(t * 2.5 * 255) : 220;
      }
      resolve({ rgba, width: w, height: h });
    };
    img.onerror = () => resolve(null);
    img.src = `data:image/png;base64,${pngB64}`;
  });
}

const ROLE_TO_OVERLAY: Record<NonNullable<StageBoxOverlay["role"]>, OverlayRole> = {
  detection: "feature",
  feature: "feature",
  reference: "label",
  roi: "selection",
};

function areaForBox(overlay: StageBoxOverlay): AreaSetItem {
  const [x0, y0, x1, y1] = overlay.box;
  const confText =
    overlay.confidence !== undefined ? ` ${(overlay.confidence * 100).toFixed(0)}%` : "";
  return {
    id: overlay.id,
    points: [x0 - 0.5, y0 - 0.5, x1 - 0.5, y0 - 0.5, x1 - 0.5, y1 - 0.5, x0 - 0.5, y1 - 0.5],
    label: `${overlay.label}${confText}`,
    ...(overlay.stroke ? { stroke: overlay.stroke, fill: overlay.stroke } : {}),
    ...(overlay.role ? { role: ROLE_TO_OVERLAY[overlay.role] } : {}),
  };
}

export function StageCanvas({
  imageSrc,
  width,
  height,
  alt = "Inspection frame",
  valuePlane,
  heatmapPngB64,
  heatmapOpacity = 0.6,
  showHeatmap = true,
  boxes = [],
  selectedBoxId,
  hoveredBoxId,
  onHoverBox,
  onSelectBox,
  view: controlledView,
  onViewChange,
  toolbarExtra,
  banner,
  children,
}: {
  imageSrc: string;
  width: number;
  height: number;
  alt?: string;
  valuePlane?: ValuePlane | null;
  heatmapPngB64?: string | null;
  heatmapOpacity?: number;
  showHeatmap?: boolean;
  boxes?: readonly StageBoxOverlay[];
  selectedBoxId?: string | null;
  hoveredBoxId?: string | null;
  onHoverBox?: (id: string | null) => void;
  onSelectBox?: (id: string) => void;
  view?: StageView | null;
  onViewChange?: (view: StageView) => void;
  toolbarExtra?: ReactNode;
  banner?: ReactNode;
  children?: ReactNode;
}) {
  const viewKey = `${imageSrc}|${width}|${height}`;
  const [internalViewState, setInternalViewState] = useState<{
    key: string;
    view: StageView;
  } | null>(null);
  const [decodedHeatmap, setDecodedHeatmap] = useState<{
    src: string;
    data: { rgba: Uint8Array; width: number; height: number } | null;
  } | null>(null);

  useEffect(() => {
    if (!heatmapPngB64) return;
    let cancelled = false;
    void decodeGrayscalePngToRgba(heatmapPngB64).then((decoded) => {
      if (!cancelled) setDecodedHeatmap({ src: heatmapPngB64, data: decoded });
    });
    return () => {
      cancelled = true;
    };
  }, [heatmapPngB64]);

  const rgbaHeatmap =
    heatmapPngB64 && decodedHeatmap?.src === heatmapPngB64 ? decodedHeatmap.data : null;
  const internalView =
    internalViewState?.key === viewKey ? internalViewState.view : null;
  const view = controlledView !== undefined ? controlledView : internalView;
  const handleView = (next: StageView) => {
    if (onViewChange) onViewChange(next);
    if (controlledView === undefined) setInternalViewState({ key: viewKey, view: next });
  };

  const areaItems = useMemo(() => boxes.map(areaForBox), [boxes]);
  const selectedIds = useMemo(
    () => (selectedBoxId ? [selectedBoxId] : []),
    [selectedBoxId],
  );

  return (
    <div className="relative h-full w-full overflow-hidden rounded-panel border border-line bg-canvas">
      <ImageStage
        image={{ width: Math.max(1, width), height: Math.max(1, height) }}
        view={view}
        onView={(next) => handleView(next)}
        banner={banner}
        toolbar={<StageToolbar>{toolbarExtra}</StageToolbar>}
        readout={<StageReadout />}
      >
        <ImageLayer src={imageSrc} alt={alt} />

        {valuePlane && (
          <HeatmapLayer
            plane={valuePlane}
            colormap={INFERNO_MAP}
            opacity={heatmapOpacity}
            visible={showHeatmap}
          />
        )}

        {!valuePlane && rgbaHeatmap && (
          <HeatmapLayer
            rgba={rgbaHeatmap.rgba}
            width={rgbaHeatmap.width}
            height={rgbaHeatmap.height}
            rect={{ x: -0.5, y: -0.5, width: Math.max(1, width), height: Math.max(1, height) }}
            opacity={heatmapOpacity}
            visible={showHeatmap}
          />
        )}

        {areaItems.length > 0 && (
          <AreaSet
            items={areaItems}
            hoveredId={hoveredBoxId ?? null}
            onHoverChange={onHoverBox ? (id) => onHoverBox(id === null ? null : String(id)) : undefined}
            selectedIds={selectedIds}
            onItemPress={
              onSelectBox ? (id) => onSelectBox(String(id)) : undefined
            }
          />
        )}

        {children}
      </ImageStage>
    </div>
  );
}
