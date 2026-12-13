# Annotation

Annotations are versioned source-frame truth. In the **Annotate** workspace, controls and sample navigation
frame a full-height canvas so drawing and reviewing bounding boxes stays fast.

## Bounding-box editing

- Switch between **Select (`V`)** and **Draw Box (`B`)** tools in the toolbar.
- In **Draw Box**, drag across the image to draw a box for the active class; under **Select**, click any
  box to move or resize its corners directly on the canvas (`ShapeEditor`).
- Pick or create classes in the left rail (each class keeps a distinct colour).
- Drag with mouse/trackpad to pan and zoom inside the canvas (`1:1` and `Fit` controls stay in the toolbar).
- Step smoothly across samples and switch multi-channel views from the left sample strip.
- For grouped multi-view datasets, switch between per-image and sample-wide annotation scope as configured
  for the dataset.

## One-click Auto-Label proposals

Use the **Auto-Label** section in the **Annotate** toolbar to speed up labelling:

- **`owlv2` mode**: enter comma-separated text prompts (for example `"defect, scratch, connector"`) to get
  zero-shot bounding-box proposals from OWLv2.
- **`experiment` mode**: select any already-trained object detector in the workspace to propose boxes on
  the current frame.

Proposals appear as highlighted overlays until you click **Accept N Proposals** to copy them into the active
draft for editing, or discard them.

## Saving, completing, and exporting

- **Save Draft (`Ctrl/Cmd+S`)** stores your work in progress without finalizing a revision.
- **Complete (`C`)** freezes the draft as an immutable completed revision used by training splits and COCO/YOLO
  exports.
- Export completed annotations across the dataset at any time using the **COCO JSON** or **YOLO ZIP** buttons
  in the toolbar.

## Quality checks before training

1. Verify boxes tightly enclose the target object or defect at zoomed views.
2. Confirm multi-channel views keep the intended label scope.
3. Export a quick COCO JSON sample if interoperating with external tools.
