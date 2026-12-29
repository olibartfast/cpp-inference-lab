# Reference Oracle — Upstream FoundationFlow

`generate_reference.py` records upstream PyTorch outputs for C++ parity checks. It is an
offline tool; nothing here is needed at C++ inference time.

## Prerequisites

- Local checkout of <https://github.com/nvidia-isaac/FoundationFlow> at the recorded commit
  (`62f8dfbddf5872aba05513385640edcb49d37aca` unless a packet records a change).
- Upstream Python environment (`torch`, `numpy`, `opencv-python-headless`, `pyyaml`) and the
  access-restricted `foundationflow_v1.pth` checkpoint.
- Input pair: two images, two depth maps (`.npy` metres or 16-bit PNG millimetres), and a 3x3
  intrinsics file.

## Generate a reference

```bash
python3 reference/generate_reference.py \
  --upstream-dir /path/to/FoundationFlow \
  --checkpoint /path/to/foundationflow_v1.pth \
  --image1 assets/demo/image1.png --image2 assets/demo/image2.png \
  --depth1 assets/demo/depth1.png --depth2 assets/demo/depth2.png \
  --intrinsics assets/demo/intrinsics.txt \
  --precision fp32 --device cuda --out-dir reference/fixtures/demo-fp32
```

Use `--depth-scale 2.0` for indoor/tabletop/room-scale data or about `0.19` for driving scenes.
Record FP32 and BF16 references separately; BF16 outputs are compared against the BF16 reference,
not against FP32.

## Outputs

`manifest.json` records the upstream commit and dirty state, checkpoint SHA-256, environment,
settings, preprocessing padding, and every saved array's shape/range. Arrays (float32 `.npy`):

- `flow2d`, `inverse_depth_change`, `flow3d`, `depth2` — public `predict()` outputs with default
  camera-motion fusion;
- `prepared_image1`, `prepared_image2`, `prepared_depth1`, `prepared_depth2` — padded normalized
  inputs and model-unit depth;
- `backbone_layer{4,11,17,23}_f{1,2}` — DINOv3 features used by context/matching pyramids;
- `matching_scale{0..3}_f{1,2}`, `context_scale{0..3}` — pyramid outputs;
- `raw_flow_padded_no_fusion`, `raw_flow_no_fusion` — network output with camera-motion fusion
  disabled, before and after cropping to the input size.

Per-iteration decoder tensors are intentionally not dumped by default: at demo resolution they
are large; compact small-resolution stage fixtures can be added later once the
runtime boundary and tolerances are frozen.

## Tolerances

Tolerances are owned by the test/reference maintainers (`tests/parity/**`, `tests/fixtures/**`) and require owner
approval to change. Initial comparison policy:

- **FP32:** compare against the FP32 reference with a tight stage-dependent tolerance; record
  max absolute error and relative error per stage. Start with `atol=1e-4`, `rtol=1e-3` for
  prepared inputs and deterministic helpers; tighten calibration kernels and final outputs from
  observed backend numerics.
- **BF16 (later tier):** compare against the BF16 reference; do not compare BF16 outputs against
  FP32 reference pixels.
- Do not assert exact equality for GPU floating-point kernels; do not loosen a tolerance to mask
  a convention error.

## Current status

The oracle has been executed against the upstream commit and `foundationflow_v1.pth`
on the DROID demo pair (`tests/fixtures/demo_640_fp32`, 640×352 FP32, CPU); `manifest.json`
records commit, checkpoint SHA-256, environment, settings, and arrays (the large `.npy` arrays
are gitignored and reproducible offline). C++ CPU output matches that regenerated reference to
`flow2d` MAE `2.0e-6 px` (`evidence/showcase/parity_report.txt`). CI additionally runs a
access-restricted-weight-free random-initialization parity test against the upstream code
(`tests/parity/random_weights_parity.py`).
