# FoundationFlow C++ Inference

C++20 inference port of [FoundationFlow](https://github.com/nvidia-isaac/FoundationFlow)
([paper](https://arxiv.org/abs/2612.02196)) for dense 3D scene flow from two RGB-D frames. The
target is the released `foundationflow_v1.pth` pipeline with no Python runtime at inference.

## Status

**Wave 0 (in progress):** CMake scaffold, core preprocessing/postprocessing, unit tests, the
offline upstream reference oracle, and the LibTorch C++ functional engine (`ff_demo` /
`ff_batch` / `FoundationFlow::predict`) are implemented with CPU and CUDA (`--device cuda`)
execution. A **30.0 s real-video-sequence showcase per task** (six domains, 1,656 consecutive
source frames, 1,650 C++ pair inferences) is in `evidence/sequence_showcase/` — a 3:21.6
video — with benchmark/parity evidence in `docs/benchmarks.md`. CI builds and tests the
Torch-enabled engine with `-Werror` and runs a gated-weight-free random-initialization parity
check against pinned upstream FoundationFlow; the local engine suite has 28 tests. The
runtime/export decision (ORT/TensorRT comparison) remains pending; all GPU runs used an
ephemeral NVIDIA Brev host that was closed after copying artifacts.

See:

- `docs/showcase.md` — C++ multi-domain video-sequence showcase, outputs, and provenance
- `docs/benchmarks.md` — speedups, parity, Panoptic sample metric, memory, upstream reference metrics
- `docs/foundationflow-vs-classic-cv.md` — FoundationFlow vs classic CV pipeline, and this repo's benchmark vs paper Appendix C evaluation benchmarks
- `LICENSE`, `THIRD_PARTY_NOTICES.md`, `LICENSES/DINOv3-LICENSE.md` — licensing
- `specs/mission.md`, `specs/tech-stack.md`, `specs/roadmap.md` — project constitution
- `specs/2026-12-28-runtime-spike/` — current Wave 0 packet and evidence
- `specs/waves/current.md` — live task plan
- `docs/pipeline-contract.md` — upstream inputs, outputs, stage map, and pending runtime boundary
- `docs/agent-harness.md`, `docs/methodology.md`, `docs/harness-spec/` — agent coordination and
  development-method records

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

Build and test the Torch-enabled C++ engine (28 tests including weight-loader hardening, demo
I/O, and fusion RNG isolation):

```bash
TORCH_CMAKE=$(python3 -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "share" / "cmake")')
cmake -S . -B build-engine -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON \
  -DFOUNDATIONFLOW_WERROR=ON -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
cmake --build build-engine
ctest --test-dir build-engine --output-on-failure
```

Prerequisites: CMake ≥ 3.21, Ninja, a C++20 compiler, OpenCV 4.x, and GoogleTest (system
package preferred; CMake fetches pinned GoogleTest 1.12.1 if missing).

## Current C++ slice

- `include/foundationflow/api.hpp` — `FoundationFlow::from_pretrained(path, device)` and `predict`
- `include/foundationflow/config.hpp` — model defaults matching upstream config
- `include/foundationflow/types.hpp` — `Intrinsics` and `SceneFlowResult`
- `include/foundationflow/preprocessing.hpp` — replicate padding, RGB/ImageNet normalization,
  NCHW layout, depth scaling, cropping
- `include/foundationflow/postprocessing.hpp` — projective-flow backprojection, 10× depth clamp,
  cropped decoding to metric scene flow
- `src/models/` — LibTorch functional port of DINOv3 backbone, pyramids, decoder, rigid prior,
  camera-motion fusion, strict FFW1 v2 weight/config loader; CPU and CUDA execution
- `deploy/convert_checkpoint.py` + `deploy/README.md` — offline FFW1 v2 conversion and format
- `apps/ff_demo.cpp` — single-pair CLI (`--device cpu|cuda`, `--repeats N`, `--no-fusion`, `.npy` outputs)
- `apps/ff_batch.cpp` — batch TSV runner that loads weights once for long sequences
- `tests/unit/` — 28 unit tests (pre/postprocessing, weight/config loader, fusion RNG, demo I/O)
- `tests/parity/random_weights_parity.py` — upstream/C++ parity without gated weights (CI)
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
