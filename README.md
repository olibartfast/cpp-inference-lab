# FoundationFlow C++ Inference

C++20 inference port of [FoundationFlow](https://github.com/nvidia-isaac/FoundationFlow)
([paper](https://arxiv.org/abs/2612.02196)) for dense 3D scene flow from two RGB-D frames. The
target is the released `foundationflow_v1.pth` pipeline with no Python runtime at inference.

## Status

- **Wave 0 complete (2026-12-29):** CMake scaffold, core preprocessing/postprocessing, unit
  tests, the offline upstream reference oracle, and the LibTorch C++ functional engine
  (`ff_demo` / `ff_batch` / `FoundationFlow::predict`) are implemented with CPU and CUDA
  (`--device cuda`) execution. The runtime decision is the **LibTorch C++ baseline** after a
  bounded ONNX export feasibility probe (full-model export is blocked by
  `aten::linalg_solve_ex` in the rigid-prior solver); the core ONNX Runtime/TensorRT hybrid is
  deferred, and ONNX Runtime remains optional for the depth pre-stage only. Closure evidence:
  [specs/2026-12-28-runtime-spike/validation.md](specs/2026-12-28-runtime-spike/validation.md)
  V-8.
- **Showcase:** a **30.0 s real-video-sequence showcase per task** (six domains, 1,656
  consecutive source frames, 1,650 C++ pair inferences) is published in the
  [`showcase-2026-12-28` GitHub Release](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/tag/showcase-2026-12-28)
  — [watch/download the 3:21.6 MP4](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/foundationflow_cpp_long_sequence_showcase.mp4)
  · [preview contact sheet](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/preview_sequence_contact_sheet.jpg)
  — with benchmark/parity evidence in [docs/benchmarks.md](docs/benchmarks.md) and tracked logs
  under [evidence/sequence_showcase](evidence/sequence_showcase/). All 1,650 pair outputs were
  finite; generated media and raw outputs live in the release, not Git.
- **Headline validation:** CPU FP32 demo fixture `flow2d` MAE **1.97e-6 px** vs pinned upstream
  ([parity report](evidence/showcase/parity_report.txt)); A6000 CUDA FP32 six-domain pair
  parity mean **1.71e-4 px**, C++ 720–979 ms/pair, geometric-mean **1.17×** vs upstream
  PyTorch FP32. All GPU runs used ephemeral NVIDIA Brev hosts that were deleted after copying
  artifacts; the local host has no GPU.
- **Depth frontend:** an optional ONNX Runtime pre-stage lets `ff_demo`/`ff_batch` switch at
  runtime between `precomputed` (default), Depth Anything V2, Depth Anything V3 metric, and
  FoundationStereo ONNX models (see [docs/depth-frontends.md](docs/depth-frontends.md)). The
  validated inline frontend is the configure-time offline/default path (no FetchContent
  clone); an opt-in pinned FetchContent mode can consume the external DA2/DA3/FoundationStereo
  C++ libraries instead.
- **CI and tests:** CI builds/tests the default scaffold, the Torch-enabled engine with CPU
  LibTorch 2.8.0 on Python 3.11 plus a gated-weight-free random-initialization upstream parity
  check, and the ONNX Runtime inline/external depth frontends with `FOUNDATIONFLOW_WITH_TORCH=OFF`
  (a combined Torch + ONNX Runtime build is supported but not a separate CI job). CTest reports
  `1/1 UnitTests` per build configuration, wrapping 17 GoogleTest cases without Torch
  (pre/postprocessing plus depth-frontend contracts) and 34 with the Torch engine.

See:

- [Showcase release](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/tag/showcase-2026-12-28) — MP4 videos, contact sheets, panels, and evidence packs
- [docs/showcase.md](docs/showcase.md) — C++ multi-domain video-sequence showcase, outputs, and provenance
- [docs/depth-frontends.md](docs/depth-frontends.md) — runtime-switchable depth models (`precomputed`, DA V2, DA V3, FoundationStereo)
- [docs/benchmarks.md](docs/benchmarks.md) — speedups, parity, Panoptic sample metric, memory, upstream reference metrics
- [docs/foundationflow-vs-classic-cv.md](docs/foundationflow-vs-classic-cv.md) — FoundationFlow vs classic CV pipeline, and this repo's benchmark vs paper Appendix C evaluation benchmarks
- [LICENSE](LICENSE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [LICENSES/DINOv3-LICENSE.md](LICENSES/DINOv3-LICENSE.md) — licensing
- [specs/mission.md](specs/mission.md), [specs/tech-stack.md](specs/tech-stack.md), [specs/roadmap.md](specs/roadmap.md) — project constitution
- [specs/2026-12-28-runtime-spike/](specs/2026-12-28-runtime-spike/) — Wave 0 packet, validation, and closure evidence
- [specs/waves/current.md](specs/waves/current.md) — live task plan
- [docs/pipeline-contract.md](docs/pipeline-contract.md) — upstream inputs, outputs, stage map, and frozen runtime boundary
- [docs/agent-harness.md](docs/agent-harness.md), [docs/methodology.md](docs/methodology.md), [docs/harness-spec/](docs/harness-spec/) — agent coordination and
  development-method records

[![Long-sequence showcase contact sheet](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/preview_sequence_contact_sheet.jpg)](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/tag/showcase-2026-12-28)

## Inference pipeline

Given two RGB frames (with optional runtime-estimated depth) and shared intrinsics, FoundationFlow
predicts dense 2D flow, inverse-depth change, 3D scene flow, and frame-2 depth:

```mermaid
flowchart LR
    IN["Frame 1 and frame 2<br/>BGR CV_8UC3 + intrinsics K"] --> SEL{"Depth source<br/>selected at runtime"}
    SEL -->|"precomputed (default)"| FILES["depth1, depth2 files<br/>metres (.npy f32/f64) or 16-bit PNG"]
    SEL -->|"da2 / da3"| MONO["Depth Anything V2 / V3 Metric<br/>ONNX Runtime on RGB pair<br/>da3 uses intrinsics K"]
    SEL -->|"foundationstereo"| STEREO["FoundationStereo ONNX<br/>rectified left/right + baseline"]
    FILES --> DEPTH["Metric depth 1 and depth 2"]
    MONO --> DEPTH
    STEREO --> DEPTH
    IN -->|"BGR pair"| PREP["Preprocessing<br/>replicate pad to ÷16, ImageNet norm<br/>depth × depth_scale"]
    DEPTH --> PREP
    PREP --> BACKBONE["DINOv3 ViT-L/16 backbone<br/>context pyramid + CNN/DINOv3 matching pyramids<br/>strides 16/8/4/2"]
    BACKBONE --> DECODER["Recurrent motion decoder<br/>4 scales, iterations 4/5/5/6<br/>correlation + depth residual + rigid prior<br/>consumes depth + K"]
    DECODER --> FUSION["Camera-motion fusion<br/>default on, updates d(1/Z) only"]
    FUSION --> POST["Crop + projective backprojection<br/>inv_depth2 ≥ inv_depth1 / 10<br/>(max 10× depth-increase clamp; uses depth1 + K)"]
    POST --> OUT["SceneFlowResult<br/>flow2d, inverse_depth_change,<br/>flow3d, depth2"]
```

Full input shapes, stage handoffs, tensor contracts, and loop details:
[docs/pipeline-contract.md](docs/pipeline-contract.md). Runtime depth model contracts:
[docs/depth-frontends.md](docs/depth-frontends.md).

## Quickstart (checkpoint conversion and single-pair inference)

The converted weight container (`FFW1` v2) is created offline; it is not bundled. Python with
`torch` and `numpy` is required only for this conversion and the reference oracle, never for
C++ inference. See [deploy/README.md](deploy/README.md) for the container layout and checks.

```bash
# Once, offline: convert the gated upstream checkpoint to FFW1 v2
python3 deploy/convert_checkpoint.py \
  --checkpoint /path/to/foundationflow_v1.pth \
  --out /path/to/foundationflow_v1.ffweights --overwrite
```

After building the Torch-enabled engine (below), run one RGB-D pair:

```bash
build-torch/ff_demo \
  --weights /path/to/foundationflow_v1.ffweights \
  --image1 /path/to/image1.png --image2 /path/to/image2.png \
  --depth1 /path/to/depth1.npy --depth2 /path/to/depth2.npy \
  --intrinsics /path/to/intrinsics.txt \
  --depth-scale 2.0 --device cpu --out-dir /tmp/ff_out
```

`ff_demo` writes `flow2d.npy`, `inverse_depth_change.npy`, `flow3d.npy`, and `depth2.npy`.
Use `--device cuda` with a CUDA LibTorch build; `--no-fusion`/`--fusion`, `--repeats N`, and
the runtime depth flags (`--depth-backend`, `--depth-model`, `--depth-device`,
`--save-depth-out`, or FoundationStereo stereo flags) are also available — see
[docs/depth-frontends.md](docs/depth-frontends.md) and `ff_demo --help`. Depth inputs for
`--depth-backend precomputed` are float32/float64 `.npy` arrays in metres or 16-bit PNGs.

## Build and test

The default release build contains the preprocessing/postprocessing/depth-API scaffold and 17
GoogleTest cases (6 preprocessing, 5 postprocessing, 6 depth-backend contract tests; CTest
reports `1/1 UnitTests` wrapping those cases):

```bash
cmake --preset default
cmake --build build
ctest --test-dir build --output-on-failure
```

Debug with ASan/UBSan and warnings-as-errors:

```bash
cmake --preset debug-sanitizers
cmake --build build-san
ctest --test-dir build-san --output-on-failure
```

Build and test the Torch-enabled C++ engine (34 GoogleTest cases including weight-loader
hardening, demo I/O, fusion RNG isolation, and runtime depth backend helpers; CTest still shows
`1/1 UnitTests`). This requires **Python 3 with PyTorch installed** for the `TORCH_CMAKE`
lookup below; alternatively set `CMAKE_PREFIX_PATH` directly to a LibTorch distribution's
`share/cmake` directory if you do not want Python on the build host. Python is still not needed
at C++ inference time.

**CPU build** — install a CPU PyTorch/LibTorch wheel matching your compiler's C++ ABI (for
example from the [CPU wheel index](https://download.pytorch.org/whl/cpu); CI uses
`torch==2.8.0` with Python 3.11 on Ubuntu):

```bash
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu  # offline build prerequisite only
TORCH_CMAKE=$(python3 -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "share" / "cmake")')
cmake -S . -B build-torch -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
cmake --build build-torch
ctest --test-dir build-torch --output-on-failure
```

Add `-DFOUNDATIONFLOW_WERROR=ON` if you want warnings treated as errors (CI and the recorded
Brev builds use it; omit it if a newer compiler/header combination triggers unrelated strict
warnings).

**CUDA build** — install a CUDA-enabled PyTorch wheel matching the target GPU driver/CUDA
version (the evidence in [docs/benchmarks.md](docs/benchmarks.md) used PyTorch/LibTorch
`2.8.0+cu128` with CUDA 12.8; [CUDA wheel index](https://download.pytorch.org/whl/cu128)) and
have the matching CUDA runtime/toolchain available to the linker. The build's device support
comes from the linked LibTorch wheel: a CPU-only wheel produces an engine that cannot run
`--device cuda`; use a separate build directory when switching between CPU and CUDA wheels:

```bash
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cu128  # choose the CUDA build matching your host
python3 -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
TORCH_CMAKE=$(python3 -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "share" / "cmake")')
cmake -S . -B build-torch-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
cmake --build build-torch-cuda
ctest --test-dir build-torch-cuda --output-on-failure
```

**Torch engine + runtime depth frontends** — combine `FOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON` with
an ONNX Runtime installation (`FOUNDATIONFLOW_ONNXRUNTIME_ROOT` cache variable or
`ONNXRUNTIME_ROOT` environment variable containing `include/onnxruntime_cxx_api.h` and
`lib/libonnxruntime.so*`; see [docs/depth-frontends.md](docs/depth-frontends.md)):

```bash
cmake -S . -B build-depth -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON \
  -DFOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON \
  -DFOUNDATIONFLOW_ONNXRUNTIME_ROOT=/path/to/onnxruntime \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
cmake --build build-depth
ctest --test-dir build-depth --output-on-failure
```

The default ONNX Runtime build compiles the validated inline frontend and is the
configure-time offline path (no FetchContent clone); it still requires the local ONNX Runtime
installation above. Optional `-DFOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON` instead consumes
the pinned external DA2/DA3/FoundationStereo libraries through FetchContent (requires the same
ONNX Runtime root; apps/tests for the external repos stay off). Local source overrides are
available via
`FETCHCONTENT_SOURCE_DIR_{DEPTHANYTHINGV2_INFERENCE,DA3_INFERENCE,FOUNDATIONSTEREO_INFERENCE}`.
CI tests the ONNX Runtime inline/external depth builds with `FOUNDATIONFLOW_WITH_TORCH=OFF`
(17 unit tests) and the CPU LibTorch engine build separately (34 unit tests), not a combined
Torch + ONNX Runtime job.

Prerequisites: CMake ≥ 3.21, Ninja, a C++20 compiler (GCC/Clang; the CMake warning flags use
GCC/Clang-style options), OpenCV 4.x (`core`, `imgproc`, `imgcodecs`), and GoogleTest (system
package preferred; CMake fetches pinned GoogleTest 1.12.1 if missing). Building the Torch
engine additionally requires Python 3 and the matching PyTorch/LibTorch wheel (CPU or CUDA;
see above), or a LibTorch C++ distribution on `CMAKE_PREFIX_PATH`. Runtime depth backends
additionally require an ONNX Runtime installation ([docs/depth-frontends.md](docs/depth-frontends.md)).
Build directory names are arbitrary; this README uses `build-torch`, `build-torch-cuda`, and
`build-depth` (other docs use `build-engine`/`build-depth` for the same configurations).

## Current C++ slice

- [include/foundationflow/api.hpp](include/foundationflow/api.hpp) — `FoundationFlow::from_pretrained(path, device)` and `predict`
- [include/foundationflow/config.hpp](include/foundationflow/config.hpp) — model defaults matching upstream config
- [include/foundationflow/types.hpp](include/foundationflow/types.hpp) — `Intrinsics` and `SceneFlowResult`
- [include/foundationflow/depth_frontend.hpp](include/foundationflow/depth_frontend.hpp) — runtime-switchable depth frontend (`precomputed`,
  DA V2, DA V3 metric, FoundationStereo)
- [include/foundationflow/preprocessing.hpp](include/foundationflow/preprocessing.hpp) — replicate padding, RGB/ImageNet normalization,
  NCHW layout, depth scaling, cropping
- [include/foundationflow/postprocessing.hpp](include/foundationflow/postprocessing.hpp) — projective-flow backprojection,
  `inv_depth2 ≥ inv_depth1 / 10` clamp (max 10× depth-increase cap), cropped decoding to metric scene flow
- [src/core/](src/core/) — preprocessing and postprocessing implementations
- [src/depth/depth_frontend.cpp](src/depth/depth_frontend.cpp) — optional runtime depth backends (`precomputed`, DA V2, DA V3 metric, FoundationStereo)
- [src/models/](src/models/) — LibTorch functional port of DINOv3 backbone, pyramids, decoder, rigid prior,
  camera-motion fusion, strict FFW1 v2 weight/config loader; CPU and CUDA execution
- [deploy/convert_checkpoint.py](deploy/convert_checkpoint.py) + [deploy/README.md](deploy/README.md) — offline FFW1 v2 conversion and format
- [apps/ff_demo.cpp](apps/ff_demo.cpp) — single-pair CLI (e.g. `--device cpu|cuda`, `--repeats N`, `--depth-scale`, `--no-fusion|--fusion`, `--depth-backend`, `--depth-model`, `--depth-device`, `--save-depth-out`, and stereo flags; writes `.npy` outputs)
- [apps/ff_batch.cpp](apps/ff_batch.cpp) — batch TSV runner with runtime depth switching and right-stereo columns
- [tests/unit/](tests/unit/) — 34 GoogleTest cases with the Torch engine (17 without Torch: pre/postprocessing, depth-frontend contracts; plus weight/config loader, fusion RNG, demo I/O)
- [tests/parity/random_weights_parity.py](tests/parity/random_weights_parity.py) — upstream/C++ parity without gated weights (CI)
- [tests/parity/depth_runtime_smoke.py](tests/parity/depth_runtime_smoke.py) — synthetic ONNX smoke test for runtime depth switching
- [tests/parity/depth_{da2,da3,foundationstereo}_real_check.py](tests/parity/depth_da2_real_check.py) — optional real-model Python ONNX Runtime checks for the runtime depth backends ([DA2](tests/parity/depth_da2_real_check.py), [DA3](tests/parity/depth_da3_real_check.py), [FoundationStereo](tests/parity/depth_foundationstereo_real_check.py))
- [scripts/](scripts/) — sequence prep, batched depth prep, benchmark, parity evaluation, render tools, and the Wave 0 [ONNX export feasibility probe](scripts/onnx_export_feasibility_probe.py)

## Reference oracle (offline)

[reference/generate_reference.py](reference/generate_reference.py) runs the pinned upstream PyTorch implementation and records
final outputs plus selected stage tensors and a manifest. Only the fixture manifest
([tests/fixtures/demo_640_fp32/manifest.json](tests/fixtures/demo_640_fp32/manifest.json)) is
tracked in Git; the 30 `.npy` reference arrays are gitignored and must be regenerated offline
from the upstream checkout and gated checkpoint. The regenerated CPU fixture matches C++
`flow2d` to `1.97e-6 px` MAE ([evidence/showcase/parity_report.txt](evidence/showcase/parity_report.txt));
see [reference/README.md](reference/README.md). Python is never required at C++ inference time.

## Licensing

The original C++ code in this repository is released under the MIT License in
[LICENSE](LICENSE). FoundationFlow itself is an NVIDIA project; the upstream FoundationFlow
code, checkpoint weights, and anything derived from them (e.g. tracked fixture manifests/logs
under [tests/fixtures/](tests/fixtures/) and [evidence/](evidence/), plus generated media/raw
outputs distributed through the showcase release) remain subject to NVIDIA's FoundationFlow
license, reproduced in
[LICENSES/FoundationFlow-NVIDIA-LICENSE.txt](LICENSES/FoundationFlow-NVIDIA-LICENSE.txt).
Raw model outputs and generated media/archives are not tracked in Git; Git holds only
manifests, logs, JSON/text evidence, and source. Other third-party code, model weights and
showcase data remain under their own licenses as detailed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the DINOv3 License text is in
[LICENSES/DINOv3-LICENSE.md](LICENSES/DINOv3-LICENSE.md). This repository does not bundle the
FoundationFlow or DINOv3 weights. Review all licenses before use or redistribution.
