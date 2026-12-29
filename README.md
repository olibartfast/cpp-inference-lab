# FoundationFlow C++ Inference

C++20 inference port of [FoundationFlow](https://github.com/nvidia-isaac/FoundationFlow)
([paper](https://arxiv.org/abs/2612.02196)) for dense 3D scene flow from two RGB-D frames. The
target is the released `foundationflow_v1.pth` pipeline with no Python runtime at inference.

## Status

**Wave 0 (in progress):** CMake scaffold, core preprocessing/postprocessing, unit tests, the
offline upstream reference oracle, and the LibTorch C++ functional engine (`ff_demo` /
`ff_batch` / `FoundationFlow::predict`) are implemented with CPU and CUDA (`--device cuda`)
execution. A **30.0 s real-video-sequence showcase per task** (six domains, 1,656 consecutive
source frames, 1,650 C++ pair inferences) is published in the
[`showcase-2026-12-28` GitHub Release](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/tag/showcase-2026-12-28)
— [watch/download the 3:21.6 MP4](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/download/showcase-2026-12-28/foundationflow_cpp_long_sequence_showcase.mp4)
— with benchmark/parity evidence in `docs/benchmarks.md` and tracked logs under
`evidence/sequence_showcase/`. CI builds and tests the
Torch-enabled engine with `-Werror` and runs a gated-weight-free random-initialization parity
check against pinned upstream FoundationFlow; the local engine suite has 34 tests. An optional
ONNX Runtime depth frontend lets `ff_demo`/`ff_batch` switch at runtime between
`precomputed`, Depth Anything V2, Depth Anything V3 metric, and FoundationStereo ONNX models
(see `docs/depth-frontends.md`). The validated inline frontend remains the offline/default
fallback; an opt-in pinned FetchContent mode can consume the external DA2/DA3/FoundationStereo
C++ libraries instead. The runtime/export decision (ORT/TensorRT comparison) remains
pending; all GPU runs used an ephemeral NVIDIA Brev host that was closed after copying
artifacts.

See:

- [Showcase release](https://github.com/olibartfast/foundation-flow-cpp-inference/releases/tag/showcase-2026-12-28) — MP4 videos, contact sheets, panels, and evidence packs
- `docs/showcase.md` — C++ multi-domain video-sequence showcase, outputs, and provenance
- `docs/depth-frontends.md` — runtime-switchable depth models (`precomputed`, DA V2, DA V3, FoundationStereo)
- `docs/benchmarks.md` — speedups, parity, Panoptic sample metric, memory, upstream reference metrics
- `docs/foundationflow-vs-classic-cv.md` — FoundationFlow vs classic CV pipeline, and this repo's benchmark vs paper Appendix C evaluation benchmarks
- `LICENSE`, `THIRD_PARTY_NOTICES.md`, `LICENSES/DINOv3-LICENSE.md` — licensing
- `specs/mission.md`, `specs/tech-stack.md`, `specs/roadmap.md` — project constitution
- `specs/2026-12-28-runtime-spike/` — current Wave 0 packet and evidence
- `specs/waves/current.md` — live task plan
- `docs/pipeline-contract.md` — upstream inputs, outputs, stage map, and pending runtime boundary
- `docs/agent-harness.md`, `docs/methodology.md`, `docs/harness-spec/` — agent coordination and
  development-method records

## Inference pipeline

Given two RGB frames (with optional runtime-estimated depth) and shared intrinsics, FoundationFlow
predicts dense 2D flow, inverse-depth change, 3D scene flow, and frame-2 depth:

```mermaid
flowchart LR
    IN["Frame 1 and frame 2<br/>BGR CV_8UC3 + intrinsics K"] --> SEL{"Depth source<br/>selected at runtime"}
    SEL -->|"precomputed (default)"| FILES["depth1, depth2 files<br/>metres or 16-bit PNG"]
    SEL -->|"da2 / da3"| MONO["Depth Anything V2 / V3 Metric<br/>ONNX Runtime on RGB pair"]
    SEL -->|"foundationstereo"| STEREO["FoundationStereo ONNX<br/>rectified left/right + baseline"]
    FILES --> DEPTH["Metric depth 1 and depth 2"]
    MONO --> DEPTH
    STEREO --> DEPTH
    IN -->|"BGR pair"| PREP
    DEPTH --> PREP["Preprocessing<br/>replicate pad to ÷16, ImageNet norm<br/>depth × depth_scale"]
    PREP --> BACKBONE["DINOv3 ViT-L/16 backbone<br/>context + matching pyramids<br/>strides 16/8/4/2"]
    BACKBONE --> DECODER["Recurrent motion decoder<br/>4 scales, iterations 4/5/5/6<br/>correlation + depth residual + rigid prior"]
    DECODER --> FUSION["Camera-motion fusion<br/>default on, updates d(1/Z) only"]
    FUSION --> POST["Crop + projective backprojection<br/>10× inverse-depth clamp"]
    POST --> OUT["SceneFlowResult<br/>flow2d, inverse_depth_change,<br/>flow3d, depth2"]
```

Full input shapes, stage handoffs, tensor contracts, and loop details:
[docs/pipeline-contract.md](docs/pipeline-contract.md). Runtime depth model contracts:
[docs/depth-frontends.md](docs/depth-frontends.md).

## Build and test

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

Build and test the Torch-enabled C++ engine (34 tests including weight-loader hardening, demo
I/O, fusion RNG isolation, and runtime depth backend helpers):

```bash
TORCH_CMAKE=$(python3 -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "share" / "cmake")')
cmake -S . -B build-engine -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON \
  -DFOUNDATIONFLOW_WERROR=ON -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
cmake --build build-engine
ctest --test-dir build-engine --output-on-failure
```

Add `-DFOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON -DFOUNDATIONFLOW_ONNXRUNTIME_ROOT=/path/to/onnxruntime`
to enable runtime depth backend switching (`precomputed`, DA V2, DA V3, FoundationStereo); see
`docs/depth-frontends.md`. The default ONNX Runtime build uses the validated inline frontend and
stays the offline fallback. Optional `-DFOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON` instead
consumes the pinned external DA2/DA3/FoundationStereo libraries through FetchContent (requires
the same ONNX Runtime root; apps/tests for the external repos stay off). Local source overrides
are available via `FETCHCONTENT_SOURCE_DIR_{DEPTHANYTHINGV2_INFERENCE,DA3_INFERENCE,FOUNDATIONSTEREO_INFERENCE}`.

Prerequisites: CMake ≥ 3.21, Ninja, a C++20 compiler, OpenCV 4.x, and GoogleTest (system
package preferred; CMake fetches pinned GoogleTest 1.12.1 if missing).

## Current C++ slice

- `include/foundationflow/api.hpp` — `FoundationFlow::from_pretrained(path, device)` and `predict`
- `include/foundationflow/config.hpp` — model defaults matching upstream config
- `include/foundationflow/types.hpp` — `Intrinsics` and `SceneFlowResult`
- `include/foundationflow/depth_frontend.hpp` — runtime-switchable depth frontend (`precomputed`,
  DA V2, DA V3 metric, FoundationStereo)
- `include/foundationflow/preprocessing.hpp` — replicate padding, RGB/ImageNet normalization,
  NCHW layout, depth scaling, cropping
- `include/foundationflow/postprocessing.hpp` — projective-flow backprojection, 10× depth clamp,
  cropped decoding to metric scene flow
- `src/models/` — LibTorch functional port of DINOv3 backbone, pyramids, decoder, rigid prior,
  camera-motion fusion, strict FFW1 v2 weight/config loader; CPU and CUDA execution
- `deploy/convert_checkpoint.py` + `deploy/README.md` — offline FFW1 v2 conversion and format
- `apps/ff_demo.cpp` — single-pair CLI (`--device cpu|cuda`, `--depth-backend`, `--repeats N`, `--no-fusion`, `.npy` outputs)
- `apps/ff_batch.cpp` — batch TSV runner with runtime depth switching and right-stereo columns
- `tests/unit/` — 34 unit tests (pre/postprocessing, depth frontend, weight/config loader, fusion RNG, demo I/O)
- `tests/parity/random_weights_parity.py` — upstream/C++ parity without gated weights (CI)
- `tests/parity/depth_runtime_smoke.py` — synthetic ONNX smoke test for runtime depth switching
- `tests/parity/depth_{da2,da3,foundationstereo}_real_check.py` — optional real-model Python ONNX Runtime checks for the runtime depth backends
- `scripts/` — sequence prep, batched depth prep, benchmark, parity evaluation, and render tools

## Reference oracle (offline)

`reference/generate_reference.py` runs the pinned upstream PyTorch implementation and records
final outputs plus selected stage tensors and a manifest. The regenerated CPU fixture
`tests/fixtures/demo_640_fp32` matches C++ `flow2d` to `2.0e-6 px` MAE
(`evidence/showcase/parity_report.txt`); see `reference/README.md`. Python is never required at
C++ inference time.

## Licensing

The original C++ code in this repository is released under the MIT License in
[`LICENSE`](LICENSE). FoundationFlow itself is an NVIDIA project; the upstream FoundationFlow
code, checkpoint weights, and anything derived from them (e.g. reference fixtures and raw model
outputs in `evidence/`) remain subject to NVIDIA's FoundationFlow license, reproduced in
[`LICENSES/FoundationFlow-NVIDIA-LICENSE.txt`](LICENSES/FoundationFlow-NVIDIA-LICENSE.txt).
Other third-party code, model weights and showcase data remain under their own licenses as
detailed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md); the DINOv3 License text is in
[`LICENSES/DINOv3-LICENSE.md`](LICENSES/DINOv3-LICENSE.md). This repository does not bundle the
FoundationFlow or DINOv3 weights. Review all licenses before use or redistribution.
