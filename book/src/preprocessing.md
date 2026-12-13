# Object regions and preprocessing

The workbench separates spatial preparation into three clear stages:

1. **Region localization** selects where the model looks (full frame or a cropped region around the part).
2. **Shared preparation** deterministically crops, resizes, and pads images to the experiment's input size.
3. **Method normalization** applies model-specific scaling inside the model itself.

## Region profiles and native sizes

Every dataset includes a default **Full frame** (identity) region profile. Each experiment pins its chosen
region profile and preprocessing resolution once created. Leaving the **Square Input Size** blank lets the
chosen method pick its native resolution; entering a size applies uniformly across runs so models can be
compared on identical pixels.

## Grouped multi-view parts

On multi-channel datasets, shared sample transforms keep views aligned when comparing spatial positions
across channels (`local_knn` or channel fusion). Source-frame inverse projection maps every prepared anomaly
map or predicted box back into original source pixel coordinates for overlays, evaluation metrics, and
exports.
