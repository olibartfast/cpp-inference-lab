# Offline checkpoint conversion

`convert_checkpoint.py` converts the upstream `foundationflow_v1.pth` checkpoint to
[safetensors](https://github.com/huggingface/safetensors), the format the C++ LibTorch engine
loads. Python is used only offline; inference has no Python dependency.

```bash
python3 -m pip install torch safetensors
python3 deploy/convert_checkpoint.py \
  --checkpoint /path/to/foundationflow_v1.pth \
  --out /path/to/foundationflow_v1.safetensors \
  --overwrite
```

The `safetensors` library creates the file readable by its owner only (mode `0600`); `chmod` it if
another user runs the engine.

## File contents

- The 466 checkpoint tensors under their upstream names, all stored as `F32`.
- Metadata: `config` (the checkpoint's model config as a JSON string), `source_format`
  (`foundationflow.model.v1`) and `format` (`pt`, the usual marker for PyTorch weights).

Any safetensors tool can read it, for example:

```python
from safetensors import safe_open

with safe_open("foundationflow_v1.safetensors", "pt") as f:
    print(f.metadata()["config"])
    print(f.get_tensor("backbone.dinov3.vit.cls_token").shape)
```

## What the C++ loader checks

`WeightStore` (`src/models/weights.cpp`) rejects a file unless the header is valid, tensor names are
unique, every tensor is `F32` with a byte range matching its shape, the tensors cover the data
section exactly (no overlaps, holes or truncation), the model config is present and valid, and the
tensor names are exactly the 466 that the model needs.

Files in the earlier `.ffweights` format are no longer supported; convert the `.pth` again.

## License notice

The checkpoint and converted weights are not included in this repository. Upstream
FoundationFlow code/weights are governed by the NVIDIA License in
`LICENSES/FoundationFlow-NVIDIA-LICENSE.txt`; the embedded DINOv3 ViT-L/16 weights are under
`LICENSES/DINOv3-LICENSE.md`. Review both before use or redistribution.
