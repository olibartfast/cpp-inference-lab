# Mission — FoundationFlow C++ Inference

## Problem

FoundationFlow estimates dense 3D scene flow from two RGB-D frames and is distributed as a
Python/PyTorch model. C++ robotics and perception users need the released model behind a native
library and CLI with no Python runtime at inference time.

## Audience

For C++ robotics and perception engineers deploying on NVIDIA CUDA workstations and cloud GPUs.
Explicitly not for training, synthetic dataset generation, or rebuilding the paper's benchmark
datasets.

## Product promise

Given two BGR frames, two depth maps in metres, and shared camera intrinsics, the C++ engine
reproduces the released `foundationflow_v1.pth` inference pipeline and returns dense optical
flow, inverse-depth change, metric 3D flow, and frame-2 depth, with recorded parity against the
upstream PyTorch reference.

## Success criteria

- `cmake --preset default && cmake --build build && ctest --test-dir build --output-on-failure`
  succeeds on a clean Linux machine.
- Unit tests cover preprocessing, padding, normalization, postprocessing, and specifiable
  kernels without requiring model weights.
- An upstream reference script generates per-stage and end-to-end reference outputs for the
  upstream demo pair and edge cases.
- C++ outputs match the upstream reference at recorded tolerances: FP32 against FP32,
  and BF16 against the BF16 reference when that tier is enabled.
- Inference launches from C++ with no Python runtime dependency; Python is used only offline for
  export and reference generation.
- Latency and peak GPU memory are measured on the target NVIDIA GPU. Temporary cloud GPU runs
  are single-shot, evidence is copied locally, and the instance is closed immediately afterwards.
- License constraints are documented: MIT for the original C++ port code, NVIDIA non-commercial
  research license for upstream FoundationFlow code/weights, and the DINOv3 license for
  backbone weights.

## Principles

- Reference parity before optimization; no unverified accuracy or performance claims.
- Stage-level reference comparisons because errors compound over 20 recurrent updates.
- One maintainer owns integration and evidence; independent checks own reference fixtures.
- Thin, runnable slices; close every phase with exact commands and recorded results.
- No Python at inference, no bundled weights, no remote state assumed to survive.

## Resolved runtime questions

- Runtime/export boundary and backend selection: resolved 2026-12-29 — LibTorch C++ baseline
  selected as the core runtime; an ONNX Runtime hybrid prototype (exported subgraphs +
  C++/CUDA loops) was benchmarked on the demo pair and was 4.13× slower and used more
  host/GPU memory, so it is not selected. Full-model ONNX export is blocked at
  `aten::linalg_solve_ex` (see `specs/2026-12-28-runtime-evaluation/validation.md`). Optional
  ONNX Runtime depth pre-stage remains separate.
- Access-restricted `foundationflow_v1.pth` checkpoint and temporary cloud GPU validation:
  resolved — checkpoint was accessed locally, reference fixture `tests/fixtures/demo_640_fp32`
  generated, and bounded temporary cloud A6000 runs recorded latency/agreement/memory evidence
  and were deleted after copying artifacts locally.
