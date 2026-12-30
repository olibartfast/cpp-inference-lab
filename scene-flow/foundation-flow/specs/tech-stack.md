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
- **Upstream parity target:** `nvidia-isaac/FoundationFlow` at commit
  `62f8dfbddf5872aba05513385640edcb49d37aca` unless a later packet records a new pin.
- **License posture:** FoundationFlow code and weights are non-commercial research use; the
  frozen DINOv3 ViT-L/16 weights remain under the DINOv3 License. No weights are committed.
- **GPU testing:** Cloud GPU testing is temporary. One bounded run at a time; copy evidence locally;
  close the instance immediately after the run, including on failure.
- **Core runtime (decision, 2026-12-29):** LibTorch C++ baseline (FP32; CPU/CUDA device
  selectable at runtime). An ONNX Runtime hybrid was prototyped and compared as a prototype,
  but is not selected: it was 4.13× slower and used more host/GPU memory than LibTorch C++.
- **Weight format (decision, 2026-12-29):** safetensors, written offline by
  `deploy/convert_checkpoint.py` and read in C++ through safetensors-io (`stio::Reader` /
  `stio::torch::to_tensor`, with nlohmann/json internal to the library and config parsing).
  Tensor values are unchanged from the original checkpoint, so all parity and benchmark evidence
  still describes the same model.
- **Runtime depth frontend:** optional ONNX Runtime pre-stage (`FOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON`),
  separate from the core runtime; `precomputed` depth remains the default. External mode can
  instead build the fetched depth libraries with their native TensorRT 11 engine backends
  (`FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON`, pre-staged TensorRT root, no download); this does
  not change the LibTorch core runtime decision.

## Preferred patterns

- Public API in `include/foundationflow/`, implementation in `src/core/`; one library target
  `ff_inference_lib` with alias `foundationflow::inference`.
- Backend-independent core types and preprocessing/postprocessing code first. This
  decision kept the LibTorch C++ baseline as the core runtime; any future graph/backend split
  would be defined by a new dated packet.
- Upstream semantics are copied deliberately, not "improved": replicate padding, ImageNet
  normalization after BGR→RGB swap, depth model units, 10× depth-ratio clamp, exact clamp order,
  and output scaling.
- Data-oriented `std::vector<float>` buffers with explicit dimensions for initial core helpers;
  OpenCV types at the public I/O boundary.
- GoogleTest unit tests deterministic and headless; reference/reference tests live under
  reference paths (`reference/**`, `tests/parity/**`, `tests/fixtures/**`).

## Runtime decisions (frozen 2026-12-29)

- **Runtime boundary:** **LibTorch C++ baseline** selected for the core (`src/models/**`,
  `FoundationFlow::predict`), using converted FP32 weights on CPU or CUDA. An ONNX Runtime hybrid
  was implemented and benchmarked for the runtime comparison: full-model ONNX export fails
  at `aten::linalg_solve_ex` (rigid-prior Gauss-Newton; opsets 17/20,
  `evidence/runtime_comparison/onnx_export_feasibility.log`), so the prototype exports the neural subgraphs
  (backbone/context/matching encoder, update block, mask head via
  `scripts/export_hybrid_onnx.py`) and keeps correlation, depth sampling, robust rigid fit,
  convex upsampling, and camera-motion fusion in C++/CUDA (`apps/ff_hybrid_demo.cpp`). On the
  same 640×352 demo-pair reference output on an RTX A6000, the hybrid took **3829 ms** (3-run
  median) vs LibTorch C++ **927 ms**, with host max RSS **3018.7 vs 1720.0 MiB** and peak GPU
  memory **6842 vs 4194 MiB**; both produced finite outputs matching the reference fixture
  (`flow2d` MAE 2.27e-4 vs 1.73e-4 px; `evidence/runtime_comparison/hybrid_comparison/`). The ONNX Runtime
  hybrid was 4.13× slower and heavier, so LibTorch C++ remains selected. TensorRT provider
  libraries were not installed for that comparison; TensorRT optimization is deferred.
- **Backend default:** LibTorch C++ engine for core inference (`FOUNDATIONFLOW_WITH_TORCH=ON`
  for `ff_demo`/`ff_batch`/engine; the default CMake build remains the Torch-free
  preprocessing/postprocessing library). ONNX Runtime is optional for the depth pre-stage
  only (`FOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON`); one compile-time backend per binary. TensorRT
  core optimization is deferred.
- **Precision policy:** FP32 is the validated reference tier (against the upstream FP32
  reference). BF16 remains deferred until a BF16 upstream reference and separate tolerances
  are established.
- **Graph partition and exported I/O contracts:** no core ONNX/TensorRT graph export is a
  frozen production contract. The C++ stage boundaries in `docs/pipeline-contract.md`
  (prepared NCHW images, scaled depths `(1,Hp,Wp)`, intrinsics `(1,4)`, DINOv3 layers
  4/11/17/23, matching/context pyramids, projective flow `(1,Hp,Wp,3)`, and safetensors
  weights/config) are the frozen internal contracts. The prototype's hybrid partition (encoder
  12 outputs, dynamic-shape update block inputs/outputs, dynamic mask head) is recorded in
  `evidence/runtime_comparison/hybrid_comparison/hybrid_onnx_manifest.json` for reproducibility; full-model
  export blocker and comparison details are in `specs/2026-12-28-runtime-evaluation/validation.md`.

## Explicit non-choices

- No Python runtime dependency at inference.
- No training, dataset generation, or benchmark dataset rebuilding in this repository.
- No bundled model weights.
- No multi-backend binary if backend libraries conflict at link/runtime; one compile-time
  backend per binary.
- No fabricated GPU numbers or reliance on remote caches surviving a temporary cloud instance.

## Cross-cutting constraints

- Padding rounds inputs up to multiples of 16 using replicate padding; depth zeros/negatives
  are preserved as missing values through preprocessing.
- Model config defaults mirror upstream `foundationflow/configs/foundationflow.yaml`: decoder
  width 256, hidden 256, context 768, iterations `[4, 5, 5, 6]`, correlation 2 levels radius 4,
  rigid prior 4 steps, camera-motion fusion 25 iterations.
- Outputs are cropped back to input resolution before backprojection; default depth scale is
  `2.0` model units per metre; maximum frame-2 depth ratio is `10.0`.
- All parity claims record precision tier, tolerance, exact commands, and evidence path.
