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

## Preferred patterns

- Public API in `include/foundationflow/`, implementation in `src/core/`; one library target
  `ff_inference_lib` with alias `foundationflow::inference`.
- Backend-independent core type and preprocessing/postprocessing code first; graph/backend
  interfaces are added after the Wave 0 runtime boundary is frozen.
- Upstream semantics are copied deliberately, not "improved": replicate padding, ImageNet
  normalization after BGR→RGB swap, depth model units, 10× depth-ratio clamp, exact clamp order,
  and output scaling.
- Data-oriented `std::vector<float>` buffers with explicit dimensions for initial core helpers;
  OpenCV types at the public I/O boundary.
- GoogleTest unit tests deterministic and headless; golden/reference tests live under
  verifier-owned paths (`reference/**`, `tests/parity/**`, `tests/fixtures/**`).

## Open decisions (resolve in Wave 0 spike)

- **Runtime boundary:** LibTorch C++ baseline, or exported neural subgraphs executed by ONNX
  Runtime/TensorRT with C++/CUDA correlation, rigid-fit, and camera-motion-fusion code.
- **Backend default:** ONNX Runtime default and TensorRT opt-in, or LibTorch first if the
  hybrid split is not viable within the spike.
- **Precision policy:** FP32 is the reference tier; BF16 is validated against a BF16 upstream
  reference with separate tolerances if adopted.
- **Graph partition and exported I/O contracts** once the runtime is chosen.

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
