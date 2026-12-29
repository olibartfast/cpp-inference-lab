# FoundationFlow C++ Inference

C++20 inference port of [FoundationFlow](https://github.com/nvidia-isaac/FoundationFlow)
([paper](https://arxiv.org/abs/2612.02196)) for dense 3D scene flow from two RGB-D frames.
The engine runs the released `foundationflow_v1.pth` graph with LibTorch on CPU or CUDA,
supports optional runtime ONNX depth frontends, and has no Python dependency at inference.

[![FoundationFlow in C++: 30 Seconds of Real Scene Flow on 6 Tasks (RTX A6000)](https://img.youtube.com/vi/bB128nS1a-U/hqdefault.jpg)](https://www.youtube.com/watch?v=bB128nS1a-U)

**Showcase:** 30.0 s of real consecutive video per task across six domains (1,656 source
frames, 1,650 C++ CUDA pair inferences), all outputs finite — [watch the 3:21.6 video on
YouTube](https://www.youtube.com/watch?v=bB128nS1a-U).

## Results

| Check | Result |
|---|---|
| CPU FP32 demo pair (640×352, one pair) | `flow2d` MAE **1.97e-6 px** vs pinned upstream reference ([report](evidence/showcase/parity_report.txt)) |
| A6000 CUDA FP32 parity (6 showcase `pair_0000` inputs, resized 640×152 / 640×360 / 512×512) | `flow2d` MAE mean **1.71e-4 px** (median 7.50e-5), EPE2D 2.91e-4 px, all 6 pairs pass ([JSON](evidence/sequence_showcase/parity_long_sequences.json)) |
| A6000 CUDA FP32 latency & memory (same 6 pairs, 5 warmed runs) | C++ **720–979 ms/pair** vs upstream PyTorch FP32 849–1143 ms; geometric-mean **1.17×** speedup; C++ host RSS 1.7 GiB; PyTorch peak allocated 1.9–2.5 GiB ([benchmarks](docs/benchmarks.md)) |
| CPU baseline (KITTI/DROID showcase pairs) | C++ 21.2 / 45.2 s vs PyTorch CPU 19.1 / 42.0 s (0.90–0.93×); CUDA is the practical path |
| Showcase | 1,650 consecutive C++ CUDA FP32 pair inferences, 6 domains × 30.0 s, all finite; 3:21.6 video on [YouTube](https://www.youtube.com/watch?v=bB128nS1a-U) |

Caveats:

- The C++ engine is **FP32-only** today. Upstream defaults to BF16 and supports `torch.compile`
  plus an optional compiled CUDA correlation extension; the C++ port uses the grid-sample
  correlation fallback and has no BF16/TensorRT core tier yet.
- Benchmarks use resized showcase frames (640×152, 640×360, 512×512), not native full
  resolutions. Precision/latency/memory details and upstream context are in
  [docs/benchmarks.md](docs/benchmarks.md).
- `ff_demo` performs one unconditional warmup inference before `--repeats` timed runs; on CPU
  that means a default `--repeats 1` invocation runs `predict()` twice (~42–90 s total).
- Runtime ONNX depth frontends (`da2`, `da3`, `foundationstereo`) are an optional pre-stage;
  `precomputed` metric depth remains the default and the pinned-parity path.

## Pipeline

```mermaid
flowchart LR
    IN["BGR pair + metric depth + K"] --> PREP["Preprocess<br/>pad to multiple of 16, ImageNet norm<br/>depth × depth_scale"]
    PREP --> BACKBONE["DINOv3 ViT-L/16 backbone<br/>context + matching pyramids"]
    BACKBONE --> DECODER["Recurrent decoder (depth + K)<br/>correlation + depth residual<br/>+ rigid prior"]
    DECODER --> FUSION["Camera-motion fusion<br/>(depth + K)"]
    FUSION --> POST["Crop + projective backprojection<br/>inv_depth2 ≥ inv_depth1 / 10<br/>(depth1 + K)"]
    POST --> OUT["SceneFlowResult<br/>flow2d, inverse_depth_change,<br/>flow3d, depth2"]
```

Inputs are two OpenCV BGR `uint8` images, two depth maps in metres (`CV_32FC1`/`CV_64FC1`),
shared pinhole intrinsics, and `depth_scale`. For RGB-only input, an optional ONNX Runtime
pre-stage can estimate depth with Depth Anything V2, Depth Anything V3 metric, or
FoundationStereo before the unchanged RGB-D core; see
[docs/depth-frontends.md](docs/depth-frontends.md) and the tensor-level
[pipeline contract](docs/pipeline-contract.md).

## Quick start

### Prerequisites

| Requirement | Notes |
|---|---|
| CMake ≥ 3.21, Ninja | Build system |
| C++20 compiler | GCC or Clang; warning flags use GCC/Clang options |
| OpenCV 4.x | Components `core`, `imgproc`, `imgcodecs` |
| GoogleTest | System package preferred; CMake fetches 1.12.1 if missing |
| Python 3 + PyTorch/LibTorch | Offline build/checkpoint-conversion prerequisite only; CPU or CUDA wheel matching the target device |
| ONNX Runtime | Optional, only for runtime depth frontends; needs `include/onnxruntime_cxx_api.h` and `lib/libonnxruntime.so` (or CMake's searched versioned names) |

### Build the inference engine

A CPU-only PyTorch/LibTorch wheel produces a CPU engine; for `--device cuda`, install a
CUDA-enabled wheel matching the target driver/CUDA version (the recorded A6000 runs used
PyTorch/LibTorch `2.8.0+cu128`, CUDA 12.8). PyTorch 2.7/2.8 wheels use the C++11 ABI
(`_GLIBCXX_USE_CXX11_ABI=1`), matching modern system OpenCV. Use a virtual environment for the
build-time Python dependency if the system Python is externally managed.

```bash
# CPU build
python3 -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
TORCH_CMAKE=$(python3 -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "share" / "cmake")')
cmake -S . -B build-torch -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
cmake --build build-torch
ctest --test-dir build-torch --output-on-failure
```

```bash
# CUDA build: install a CUDA-enabled torch wheel first (e.g. index .../whl/cu128),
# then use a separate build directory.
TORCH_CMAKE=$(python3 -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "share" / "cmake")')
cmake -S . -B build-torch-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
cmake --build build-torch-cuda
ctest --test-dir build-torch-cuda --output-on-failure
```

Add `-DFOUNDATIONFLOW_WERROR=ON` to treat warnings as errors (CI and recorded Brev builds use
it; omit it if a newer compiler/header combination triggers unrelated strict warnings). If you
have a standalone LibTorch distribution instead of a Python wheel, point `CMAKE_PREFIX_PATH` at
its `share/cmake` directory.

To add the optional runtime ONNX depth frontends, combine Torch with
`FOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON` and an ONNX Runtime root (`FOUNDATIONFLOW_ONNXRUNTIME_ROOT`
or the `ONNXRUNTIME_ROOT` environment variable):

```bash
TORCH_CMAKE=$(python3 -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "share" / "cmake")')
cmake -S . -B build-depth -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON \
  -DFOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON \
  -DFOUNDATIONFLOW_ONNXRUNTIME_ROOT=/path/to/onnxruntime \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
cmake --build build-depth
ctest --test-dir build-depth --output-on-failure
```

The inline depth frontend is the default (no FetchContent clone). Add
`-DFOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON` to consume the pinned external
DA2/DA3/FoundationStereo C++ libraries through FetchContent; local overrides are available via
`FETCHCONTENT_SOURCE_DIR_{DEPTHANYTHINGV2_INFERENCE,DA3_INFERENCE,FOUNDATIONSTEREO_INFERENCE}`.
See [docs/depth-frontends.md](docs/depth-frontends.md) for provider selection and model
contracts.

For the Torch-free preprocessing/postprocessing scaffold and sanitizer checks:

```bash
cmake --preset default && cmake --build build && ctest --test-dir build --output-on-failure
cmake --preset debug-sanitizers && cmake --build build-san && ctest --test-dir build-san --output-on-failure
```

### Get and convert the checkpoint

The weights are not bundled. Request access to the gated
[`nvidia/FoundationFlow`](https://huggingface.co/nvidia/FoundationFlow) checkpoint
`foundationflow_v1.pth`, then convert it once, offline, to the C++ `FFW1` v2 container (see
[deploy/README.md](deploy/README.md) for the format):

```bash
python3 deploy/convert_checkpoint.py \
  --checkpoint /path/to/foundationflow_v1.pth \
  --out /path/to/foundationflow_v1.ffweights --overwrite
```

A sample RGB-D pair and intrinsics are available in upstream's
[`assets/demo/`](https://github.com/nvidia-isaac/FoundationFlow/tree/62f8dfbddf5872aba05513385640edcb49d37aca/assets/demo).

### Run the demo CLI

```bash
build-torch/ff_demo \
  --weights /path/to/foundationflow_v1.ffweights \
  --image1 /path/to/image1.png --image2 /path/to/image2.png \
  --depth1 /path/to/depth1.npy --depth2 /path/to/depth2.npy \
  --intrinsics /path/to/intrinsics.txt \
  --depth-scale 2.0 --device cpu --out-dir /tmp/ff_out
```

`ff_demo` writes `flow2d.npy`, `inverse_depth_change.npy`, `flow3d.npy`, and `depth2.npy`.

- `--depth-scale` is **2.0** for indoor/tabletop/room-scale scenes and about **0.19** for
  driving scenes; a wrong scale silently degrades predictions.
- `--intrinsics` is a 3×3 camera matrix: nine whitespace-separated floats (row-major), not
  `fx fy cx cy`.
- Precomputed depth is a float32/float64 `.npy` array in metres or a **16-bit** PNG (8-bit PNGs
  are rejected) scaled by `--depth-png-scale` (default `1000`, millimetres → metres).
- Use `--device cuda` only with a CUDA-enabled build. CPU FP32 inference takes roughly 21–45 s
  per pair on the benchmarked host; `ff_demo` also runs one warmup pass before timed repeats.
- Other flags include `--repeats N`, `--no-fusion`/`--fusion`, `--depth-backend`, `--depth-model`,
  `--depth-device`, `--save-depth-out`, and FoundationStereo stereo flags; see `ff_demo --help`
  and [docs/depth-frontends.md](docs/depth-frontends.md).

### Minimal C++ API

```cpp
#include <foundationflow/api.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>

int main() {
    auto model = foundationflow::FoundationFlow::from_pretrained(
        "/path/to/foundationflow_v1.ffweights", "cuda");  // or "cpu"

    cv::Mat image1 = cv::imread("/path/to/image1.png", cv::IMREAD_COLOR);
    cv::Mat image2 = cv::imread("/path/to/image2.png", cv::IMREAD_COLOR);
    cv::Mat raw1 = cv::imread("/path/to/depth1.png", cv::IMREAD_ANYDEPTH);
    cv::Mat raw2 = cv::imread("/path/to/depth2.png", cv::IMREAD_ANYDEPTH);
    cv::Mat depth1, depth2;
    raw1.convertTo(depth1, CV_32FC1, 1.0 / 1000.0);  // 16-bit PNG mm -> metres
    raw2.convertTo(depth2, CV_32FC1, 1.0 / 1000.0);

    const foundationflow::Intrinsics K{261.3837F, 255.5751F, 319.6177F, 172.3341F};  // fx, fy, cx, cy
    const foundationflow::SceneFlowResult result =
        model->predict(image1, image2, depth1, depth2, K, /*depth_scale=*/2.0F);
    std::cout << result.height << "x" << result.width
              << " flow2d[0]=" << result.flow2d[0] << "\n";
}
```

`SceneFlowResult` contains `flow2d` (`H×W×2`), `inverse_depth_change` (`H×W`), `flow3d`
(`H×W×3`, metres in frame-1 camera), and `depth2` (`H×W`, metres). For file I/O helpers used by
the demos, see [apps/demo_io.hpp](apps/demo_io.hpp).

## Documentation

| Document | Contents |
|---|---|
| [Showcase video (YouTube)](https://www.youtube.com/watch?v=bB128nS1a-U) | 30.0 s per task across six real video sequences; [docs/showcase.md](docs/showcase.md) has provenance and rendering details |
| [docs/benchmarks.md](docs/benchmarks.md) | Parity, latency, memory, speedups, CPU baseline, upstream reference context |
| [docs/depth-frontends.md](docs/depth-frontends.md) | Runtime depth switching (`precomputed`, DA V2, DA V3 metric, FoundationStereo) and ONNX contracts |
| [docs/pipeline-contract.md](docs/pipeline-contract.md) | Inputs, outputs, preprocessing/postprocessing, stage map, frozen runtime boundary |
| [docs/foundationflow-vs-classic-cv.md](docs/foundationflow-vs-classic-cv.md) | FoundationFlow vs classic CV, and engineering benchmarks vs paper Appendix C evaluation |
| [tests/parity/random_weights_parity.py](tests/parity/random_weights_parity.py) | Gated-weight-free upstream parity check used in CI |
| [reference/README.md](reference/README.md) | Offline upstream reference oracle and fixture generation |
| [deploy/README.md](deploy/README.md) | Offline checkpoint conversion (`FFW1` v2 format) |
| [specs/](specs/), [docs/agent-harness.md](docs/agent-harness.md) | Project constitution, dated feature packets, wave plan, and agent-development records |

## Tests and offline reference oracle

With the Torch engine enabled, CTest runs one `UnitTests` target containing 34 GoogleTest
cases; the Torch-free build runs 17 (pre/postprocessing and depth-frontend contracts). The
debug-sanitizers preset enables ASan/UBSan and `-Werror`. CI also runs a gated-weight-free
random-initialization parity check against the pinned upstream implementation.

[reference/generate_reference.py](reference/generate_reference.py) records upstream PyTorch
final outputs, selected stage tensors, and a manifest for the upstream demo pair. Only the
fixture manifest ([tests/fixtures/demo_640_fp32/manifest.json](tests/fixtures/demo_640_fp32/manifest.json))
is tracked in Git; the 30 `.npy` reference arrays are gitignored and regenerated offline from
the pinned upstream checkout and gated checkpoint. Python is used only for offline conversion,
reference generation, and development checks, never at C++ inference time.

## Licensing

This repository is **not affiliated with or endorsed by NVIDIA**. The original C++ port code
is MIT-licensed ([LICENSE](LICENSE)). FoundationFlow itself, its checkpoint weights, and
derivatives such as reference fixtures and model outputs are governed by NVIDIA's
FoundationFlow non-commercial research license
([LICENSES/FoundationFlow-NVIDIA-LICENSE.txt](LICENSES/FoundationFlow-NVIDIA-LICENSE.txt));
the embedded DINOv3 weights are under the DINOv3 license
([LICENSES/DINOv3-LICENSE.md](LICENSES/DINOv3-LICENSE.md)). Ported modules and third-party
components retain their notices in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model
weights, datasets, and generated showcase media are not bundled; review all licenses before
use or redistribution. Use of FoundationFlow code or weights is for non-commercial research
only.
