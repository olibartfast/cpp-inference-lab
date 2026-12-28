# Offline checkpoint conversion (FFW1 v2)

`convert_checkpoint.py` converts the upstream `foundationflow_v1.pth` checkpoint into the
little-endian `FFW1` v2 container consumed by the C++ LibTorch engine. Python/torch are used
only offline; inference has no Python dependency.

```bash
python3 deploy/convert_checkpoint.py \
  --checkpoint /path/to/foundationflow_v1.pth \
  --out /path/to/foundationflow_v1.ffweights \
  --overwrite
```

## Container layout

1. Header: `"FFW1"`, `uint32 version = 2`, `uint32 tensor_count`, `uint32 reserved = 0`,
   `uint32 config_len`, and the fixed-layout config blob (version, dimensions, iteration
   counts, feature layers, correlation/rigid-prior settings, fusion enabled flag and
   iterations).
2. `tensor_count` tensor entries: `uint16 name_len`, UTF-8 name, `uint8 dtype = 0` (float32),
   `uint8 reserved = 0`, `uint32 ndim`, `ndim` × `uint64` shape, `uint64 byte_offset`,
   `uint64 byte_count`. Offsets are relative to the 64-byte-aligned start of tensor data and
   must be 64-byte aligned.
3. 64-byte-aligned tensor data.

The C++ `WeightStore` also accepts legacy version 1 files with default config values, and
strictly validates the v2 config, tensor shape/byte-extent arithmetic, file bounds, alignment,
non-overlap, duplicate names, and the exact required 466-tensor key set. Missing or unexpected
tensors are rejected rather than ignored. A `.manifest.json` sidecar records source hashes and
tensor metadata for auditing.

## License notice

The checkpoint and converted weights are not included in this repository. Upstream
FoundationFlow code/weights are governed by the NVIDIA License in
`LICENSES/FoundationFlow-NVIDIA-LICENSE.txt`; the embedded DINOv3 ViT-L/16 weights are under
`LICENSES/DINOv3-LICENSE.md`. Review both before use or redistribution.
