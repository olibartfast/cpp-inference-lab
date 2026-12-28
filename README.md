# FoundationFlow C++ Inference

C++20 inference port of [FoundationFlow](https://github.com/nvidia-isaac/FoundationFlow)
([paper](https://arxiv.org/abs/2612.02196)) for dense 3D scene flow from two RGB-D frames. The
target is the released `foundationflow_v1.pth` pipeline with no Python runtime at inference.

## Status

**Wave 0 (in progress):** CMake scaffold, core preprocessing/postprocessing, unit tests, the
offline upstream reference oracle, and the LibTorch C++ functional engine (`ff_demo` /
`FoundationFlow::predict`) are implemented with CPU and CUDA (`--device cuda`) execution. A
multi-domain video-sequence showcase, raw outputs, benchmark/parity measurements, and speedups
are available under `evidence/sequence_showcase/` (long-form 3:16 video, 31+ s per task) and
`docs/benchmarks.md`. The runtime/export decision (ORT/TensorRT comparison) remains pending;
all GPU runs used an ephemeral NVIDIA Brev host that was closed after copying artifacts.

See:

- `docs/showcase.md` — C++ multi-domain video-sequence showcase, outputs, and provenance
- `docs/benchmarks.md` — speedups, parity, Panoptic sample metric, memory, upstream reference metrics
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
  camera-motion fusion, FFW1 weight loader; CPU and CUDA execution
- `apps/ff_demo.cpp` — CLI (`--device cpu|cuda`, `--repeats N`, `--no-fusion`, `.npy` outputs)
- Unit tests under `tests/unit/`; benchmark/parity scripts under `scripts/`

## Reference oracle (offline)

`reference/generate_reference.py` runs the pinned upstream PyTorch implementation and records
final outputs plus selected stage tensors and a manifest. See `reference/README.md`. Python is
never required at C++ inference time.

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
