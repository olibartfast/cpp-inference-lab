# Tech Stack — FoundationFlow C++ Inference

This document records fixed choices, preferred patterns, open decisions, and non-choices.
Fixed items change only with a recorded decision.

## Fixed choices

- **Language:** C++20, GCC 12+ or Clang 16+, with `-Wall -Wextra -Wpedantic` and related
  warnings clean; `WERROR` and sanitizers supported as options.
- **Build:** CMake ≥ 3.21 with `CMakePresets.json` (`default` Release, `debug-sanitizers`).
- **Libraries:** OpenCV 4.x for image containers and I/O; GoogleTest/CTest for tests.
- **Python:** offline only, for reference dumps and model export/validation. Never required at
  inference time.
- **Inputs:** OpenCV BGR `uint8` images, two depth maps in metres (`CV_32F`/`CV_64F`), and one
  shared pinhole intrinsics set `(fx, fy, cx, cy)` or 3x3 K.
- **Upstream parity target:** `nvidia-isaac/FoundationFlow` pinned at commit
  `62f8dfbddf5872aba05513385640edcb49d37aca` unless a later packet records a new pin.
- **License posture:** FoundationFlow code and weights are non-commercial research use; the
  frozen DINOv3 ViT-L/16 weights remain under the DINOv3 License. No weights are committed.
- **GPU testing:** NVIDIA Brev is ephemeral. One bounded run at a time; copy evidence locally;
  close the instance immediately after the run, including on failure.
- **Core runtime (Wave 0 decision, 2026-12-29):** LibTorch C++ baseline (FP32; CPU/CUDA device
  selectable at runtime). No ONNX Runtime/TensorRT hybrid for the core recurrent graph.
- **Runtime depth frontend:** optional ONNX Runtime pre-stage (`FOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON`),
  separate from the core runtime; `precomputed` depth remains the default.

## Preferred patterns

- Public API in `include/foundationflow/`, implementation in `src/core/`; one library target
  `ff_inference_lib` with alias `foundationflow::inference`.
- Backend-independent core types and preprocessing/postprocessing code first. The Wave 0
  decision kept the LibTorch C++ baseline as the core runtime; any future graph/backend split
  would be defined by a new dated packet.
- Upstream semantics are copied deliberately, not "improved": replicate padding, ImageNet
  normalization after BGR→RGB swap, depth model units, 10× depth-ratio clamp, exact clamp order,
  and output scaling.
- Data-oriented `std::vector<float>` buffers with explicit dimensions for initial core helpers;
  OpenCV types at the public I/O boundary.
- GoogleTest unit tests deterministic and headless; golden/reference tests live under
  verifier-owned paths (`reference/**`, `tests/parity/**`, `tests/fixtures/**`).

## Wave 0 decisions (frozen 2026-12-29)

- **Runtime boundary:** **LibTorch C++ baseline** selected for the core (`src/models/**`,
  `FoundationFlow::predict`), using FFW1 v2 weights on CPU or CUDA. The ONNX Runtime/TensorRT
  hybrid was not selected for Wave 0: the bounded export feasibility probe
  (`evidence/wave0/onnx_export_feasibility.log`) shows full-model ONNX export fails at
  `aten::linalg_solve_ex` (rigid-prior Gauss-Newton; opsets 17/20), and the recurrent loop,
  correlation lookup, robust rigid fit, and seeded float64 camera-motion fusion would require
  native C++/CUDA reimplementation (Wave 1 T1/T2 scope) alongside exported neural subgraphs,
  while TensorRT is unavailable on the CPU spike host. The tech-stack escape clause
  ("LibTorch first if the hybrid split is not viable within the spike") applies.
- **Backend default:** LibTorch C++ engine for core inference (`FOUNDATIONFLOW_WITH_TORCH=ON`
  for `ff_demo`/`ff_batch`/engine; the default CMake build remains the no-Torch
  preprocessing/postprocessing scaffold). ONNX Runtime is optional for the depth pre-stage
  only (`FOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON`); one compile-time backend per binary. TensorRT
  core optimization is deferred.
- **Precision policy:** FP32 is the validated reference tier (against the pinned upstream FP32
  reference). BF16 remains deferred until a BF16 upstream reference and separate tolerances
  are established.
- **Graph partition and exported I/O contracts:** no core ONNX/TensorRT graph export is
  frozen or produced. The C++ stage boundaries in `docs/pipeline-contract.md` (prepared NCHW
  images, scaled depths `(1,Hp,Wp)`, intrinsics `(1,4)`, DINOv3 layers 4/11/17/23,
  matching/context pyramids, projective flow `(1,Hp,Wp,3)`, and FFW1 v2 weights/config) are
  the frozen internal contracts. If the hybrid is revisited, export neural subgraphs outside
  the solver/loop boundaries; the full-graph export blocker and required native solver work
  are recorded in `specs/2026-12-28-runtime-spike/validation.md` V-8.

## Explicit non-choices

- No Python runtime dependency at inference.
- No training, dataset generation, or benchmark dataset rebuilding in this repository.
- No bundled model weights.
- No multi-backend binary if backend libraries conflict at link/runtime; one compile-time
  backend per binary.
- No fabricated GPU numbers or reliance on remote caches surviving a Brev instance.

## Cross-cutting constraints

- Padding rounds inputs up to multiples of 16 using replicate padding; depth zeros/negatives
  are preserved as missing values through preprocessing.
- Model config defaults mirror upstream `foundationflow/configs/foundationflow.yaml`: decoder
  width 256, hidden 256, context 768, iterations `[4, 5, 5, 6]`, correlation 2 levels radius 4,
  rigid prior 4 steps, camera-motion fusion 25 iterations.
- Outputs are cropped back to input resolution before backprojection; default depth scale is
  `2.0` model units per metre; maximum frame-2 depth ratio is `10.0`.
- All parity claims record precision tier, tolerance, exact commands, and evidence path.
