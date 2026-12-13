# Model assets and offline replay

Some methods require downloaded backbones, teachers, or detection checkpoints. Visual Anomaly Lab tracks
every downloaded asset with expected file sizes, licences, and SHA-256 checksums.

## Install vs external source

- **Managed install**: fetches weights atomically via a cancellable background job and verifies size and
  SHA-256 before marking the asset ready.
- **External source**: verifies an existing local file by checksum and references it in place without copying.

## Offline guarantees

- Trained experiments record the exact asset identities used during fitting.
- Checksums are verified before training or inference starts.
- Exported **ONNX Bundle v3** packages embed everything required for inference plus deterministic fixture
  payloads, so the standalone Rust runner needs no network access or training asset cache.
- Removing a managed asset frees disk space while leaving already trained checkpoints and exported ONNX
  bundles intact.
