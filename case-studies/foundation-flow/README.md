# FoundationFlow C++ Inference

C++20 inference port of [FoundationFlow](https://github.com/nvidia-isaac/FoundationFlow)
([paper](https://arxiv.org/abs/2612.02196)) for dense 3D scene flow from two RGB-D frames.
The engine runs the released `foundationflow_v1.pth` model graph with LibTorch on CPU or CUDA,
supports optional runtime depth estimation (ONNX Runtime or native TensorRT 11 engine backends),
and has no Python dependency at inference.

From the lab root, enter this project before running its commands with `cd case-studies/foundation-flow`.

> **License and use restriction:** This project is not affiliated with or endorsed by NVIDIA.
> The original C++ port code is MIT-licensed ([LICENSE](LICENSE)); upstream FoundationFlow
> code, weights, and derivative works are governed by NVIDIA's non-commercial research license
> ([LICENSES/FoundationFlow-NVIDIA-LICENSE.txt](LICENSES/FoundationFlow-NVIDIA-LICENSE.txt)),
> which may extend to derivative works. Use of FoundationFlow code or weights is for
> **non-commercial research only**; review the licenses and third-party notices before use.

[![FoundationFlow in C++: 30 Seconds of Real Scene Flow on 6 Tasks (RTX A6000)](https://img.youtube.com/vi/bB128nS1a-U/hqdefault.jpg)](https://www.youtube.com/watch?v=bB128nS1a-U)

**Showcase:** six 30.0 s task sequences drawn from real source clips (subsampled/concatenated
where noted in [docs/showcase.md](docs/showcase.md); 1,656 source frames, 1,650 C++ CUDA pair
inferences), all outputs finite — [watch the video on
YouTube](https://www.youtube.com/watch?v=bB128nS1a-U).

## Results

| Check | Result |
|---|---|
| CPU FP32 demo pair (640×352, one pair) | `flow2d` MAE **1.97e-6 px** vs NVIDIA's PyTorch reference ([report](evidence/showcase/parity_report.txt)) |
| A6000 CUDA FP32 parity (one showcase pair per domain, resized 640×152 / 640×360 / 512×512) | `flow2d` MAE mean **1.71e-4 px** (median 7.50e-5), EPE2D 2.91e-4 px, all 6 pairs pass ([JSON](evidence/sequence_showcase/parity_long_sequences.json)) |
| A6000 CUDA FP32 latency & memory (same 6 pairs, 5 warmed runs) | C++ **720–979 ms/pair** vs upstream PyTorch FP32 849–1143 ms; geometric-mean **1.17×** speedup; C++ host RSS 1.7 GiB; PyTorch peak allocated 1.9–2.5 GiB ([benchmarks](docs/benchmarks.md)) |
| CPU baseline (KITTI/DROID showcase pairs) | C++ 21.2 / 45.2 s vs PyTorch CPU 19.1 / 42.0 s (0.90–0.93×); CUDA is the practical path |

In the results below, **parity** means agreement with NVIDIA's official PyTorch
implementation on the same inputs; **MAE** is mean absolute error and **EPE** is end-point
error.

Caveats for the results table:

- The C++ engine is **FP32-only** (32-bit floating point) today. Upstream defaults to BF16 (16-bit bfloat16) and supports `torch.compile`
  plus an optional compiled CUDA correlation extension; the C++ port uses the grid-sample
  correlation fallback, and no BF16/TensorRT core tier exists yet.
- The 1.17× comparison is against upstream PyTorch **FP32 using the slower grid-sample
  correlation fallback**, not the optional CUDA correlation kernel. In these benchmarks
  PyTorch BF16 was slower than FP32 on five of six domains, so that BF16 baseline was not used.
- Each domain's latency is a single warmed pair (the first pair of each sequence) at resized showcase resolution
  (640×152, 640×360, or 512×512), not a full-resolution multi-pair average. See
  [docs/benchmarks.md](docs/benchmarks.md) for methodology, memory details, and upstream context.
- CPU is slightly slower than PyTorch CPU (0.90–0.93×) and takes roughly 21–45 s per pair on
  the benchmarked host; CUDA is the practical inference path. `ff_demo` performs one
  unconditional warmup inference before `--repeats` timed runs, so a default `--repeats 1`
  invocation runs `predict()` twice.
- Runtime depth estimators (`da2`, `da3`, `foundationstereo`; ONNX Runtime or native TensorRT
  11 engine backends) are an optional pre-stage; supplying your own metric depth (`precomputed`)
  remains the default path used for reference comparisons.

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
shared pinhole intrinsics, and `depth_scale`. For RGB-only input, an optional runtime depth
pre-stage (ONNX Runtime or native TensorRT 11 engine backends) can estimate depth with Depth
Anything V2, Depth Anything V3 metric, or FoundationStereo before the unchanged RGB-D core; see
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
| [safetensors-io](https://github.com/olibartfast/safetensors-io) | C++20 safetensors reader/writer (`stio::core`, `stio::torch`); fetched at `v0.2.0` by default (local sibling or installed package also accepted) |
| Python 3 + PyTorch/LibTorch + `safetensors` | Offline build/checkpoint-conversion prerequisite only; CPU or CUDA wheel matching the target device |
| ONNX Runtime | Optional, only for runtime depth frontends; needs `include/onnxruntime_cxx_api.h` and `lib/libonnxruntime.so` (or CMake's searched versioned names) |
| TensorRT 11 | Optional, only for the native TensorRT depth backends in external mode; pre-staged TensorRT 11.2.1.2 + CUDA 13.3 root via `FOUNDATIONFLOW_TENSORRT_ROOTDIR` (no download) |

On Ubuntu/Debian, install the system build dependencies with:

```bash
sudo apt-get install -y cmake ninja-build libopencv-dev libgtest-dev python3-venv python3-pip
```

### Build the inference engine

A CPU-only PyTorch/LibTorch wheel produces a CPU engine; for `--device cuda`, install a
CUDA-enabled wheel matching the target driver/CUDA version (the recorded A6000 runs used
PyTorch/LibTorch `2.8.0+cu128`, CUDA 12.8). PyTorch 2.7/2.8 wheels use the C++11 ABI
(`_GLIBCXX_USE_CXX11_ABI=1`), matching modern system OpenCV. Use a virtual environment for the
build-time Python dependency if the system Python is externally managed.

```bash
# CPU build (tested with torch==2.8.0)
python3 -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
TORCH_CMAKE=$(python3 -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "share" / "cmake")')
cmake -S . -B build-torch -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
cmake --build build-torch
ctest --test-dir build-torch --output-on-failure
```

```bash
# CUDA build (tested with torch==2.8.0+cu128; use a separate build directory)
python3 -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
TORCH_CMAKE=$(python3 -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "share" / "cmake")')
cmake -S . -B build-torch-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
cmake --build build-torch-cuda
ctest --test-dir build-torch-cuda --output-on-failure
```

Add `-DFOUNDATIONFLOW_WERROR=ON` to treat warnings as errors (CI and the recorded A6000 builds
use it; omit it if a newer compiler/header combination triggers unrelated strict warnings). If you
have a standalone LibTorch distribution instead of a Python wheel, point `CMAKE_PREFIX_PATH` at
its `share/cmake` directory.

The LibTorch engine reads weights through
[safetensors-io](https://github.com/olibartfast/safetensors-io) (`stio::core` / `stio::torch`).
CMake uses `-DFOUNDATIONFLOW_SAFETENSORS_IO_DIR=/path/to/safetensors-io` when set, otherwise an
installed `safetensors-io` package, otherwise a local sibling `../safetensors-io` checkout, and
finally fetches the pinned `v0.2.0` release with FetchContent. CPU weight tensors are zero-copy
views into the file mapping (copy-on-write); non-CPU devices receive a copy.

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
`-DFOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON` to consume fixed-commit external
DA2/DA3/FoundationStereo C++ libraries through FetchContent; local overrides are available via
`FETCHCONTENT_SOURCE_DIR_{DEPTHANYTHINGV2_INFERENCE,DA3_INFERENCE,FOUNDATIONSTEREO_INFERENCE}`.
To run those external libraries on their native TensorRT 11 engine backends instead of ONNX
Runtime, add `-DFOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON -DFOUNDATIONFLOW_TENSORRT_ROOTDIR=/path/to/TensorRT-11.2.1.2`
and pass `--depth-device tensorrt` (TensorRT is not downloaded by CMake). See
[docs/depth-frontends.md](docs/depth-frontends.md) for provider selection, engine caching, and
model contracts.

For the Torch-free preprocessing/postprocessing scaffold and sanitizer checks:

```bash
cmake --preset default && cmake --build build && ctest --test-dir build --output-on-failure
cmake --preset debug-sanitizers && cmake --build build-san && ctest --test-dir build-san --output-on-failure
```

### Get weights and sample data

The weights are not bundled. Request access on the access-restricted
[`nvidia/FoundationFlow`](https://huggingface.co/nvidia/FoundationFlow) model page, download
`foundationflow_v1.pth`, convert it once offline to a `.safetensors` file with
`deploy/convert_checkpoint.py`, and use upstream's demo assets for a ready-to-run pair
(`assets/demo/depth*.png` are 16-bit millimetres):

The runtime reads the standard [safetensors](https://github.com/huggingface/safetensors) format,
so it does not need to parse the Python `.pth` file. NVIDIA publishes only the `.pth`, hence the
conversion step. See [deploy/README.md](deploy/README.md) for the details.

```bash
python3 -m pip install -U huggingface_hub safetensors
hf auth login
hf download nvidia/FoundationFlow foundationflow_v1.pth --local-dir checkpoints
git clone https://github.com/nvidia-isaac/FoundationFlow
git -C FoundationFlow checkout 62f8dfbddf5872aba05513385640edcb49d37aca
python3 deploy/convert_checkpoint.py \
  --checkpoint checkpoints/foundationflow_v1.pth \
  --out checkpoints/foundationflow_v1.safetensors --overwrite
```

### Run the demo CLI

```bash
D=FoundationFlow/assets/demo
build-torch-cuda/ff_demo \
  --weights checkpoints/foundationflow_v1.safetensors \
  --image1 $D/image1.png --image2 $D/image2.png \
  --depth1 $D/depth1.png --depth2 $D/depth2.png \
  --intrinsics $D/intrinsics.txt \
  --depth-scale 2.0 --device cuda --out-dir out
```

(Use `build-torch/ff_demo --device cpu` with the CPU build; CPU inference takes roughly 21–45 s
per pair on the benchmarked host.) `ff_demo` writes `flow2d.npy`, `inverse_depth_change.npy`,
`flow3d.npy`, and `depth2.npy`.

- `--depth-scale` is **2.0** for indoor/tabletop/room-scale scenes, about **0.19** for driving
  scenes (KITTI), and 2.31 for the Spring showcase; a wrong value silently degrades predictions.
- `--intrinsics` is a 3×3 camera matrix: nine whitespace-separated floats (row-major), not
  `fx fy cx cy`.
- Precomputed depth is a float32/float64 `.npy` array in metres or a **16-bit** PNG (8-bit PNGs
  are rejected) scaled by `--depth-png-scale` (default `1000`, millimetres → metres). Override
  it for other PNG conventions (for example `--depth-png-scale 256` for 256-units-per-metre
  PNGs); the wrong scale loads depths at the wrong distance without error.
- Use `--device cuda` only with a CUDA-enabled build. `ff_demo` runs one unconditional warmup
  pass before `--repeats` timed runs, so a default `--repeats 1` invocation runs `predict()`
  twice.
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
        "/path/to/foundationflow_v1.safetensors", "cuda");  // or "cpu"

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

### Link from CMake

There are no install/export rules yet; add this repository as a subdirectory (or with
`FetchContent`) and link the public alias:

```cmake
cmake_minimum_required(VERSION 3.21)
project(my_app LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)

set(FOUNDATIONFLOW_WITH_TORCH ON CACHE BOOL "" FORCE)
add_subdirectory(/path/to/cpp-inference-lab/case-studies/foundation-flow
                 ${CMAKE_CURRENT_BINARY_DIR}/foundation-flow)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE foundationflow::inference)
```

## Documentation

| Document | Contents |
|---|---|
| [Showcase video (YouTube)](https://www.youtube.com/?v=bB128nS1a-U) | 30.0 s per task across six real video sequences; [docs/showcase.md](docs/showcase.md) has provenance and rendering details |
| [docs/benchmarks.md](docs/benchmarks.md) | Agreement with NVIDIA's outputs, latency, memory, speedups, CPU baseline, upstream reference context |
| [docs/depth-frontends.md](docs/depth-frontends.md) | Optional runtime depth estimation (`da2`, `da3`, `foundationstereo`), ONNX Runtime and native TensorRT 11 engine modes, and model contracts |
| [docs/pipeline-contract.md](docs/pipeline-contract.md) | Inputs, outputs, preprocessing/postprocessing, stage map, runtime boundary |
| [docs/foundationflow-vs-classic-cv.md](docs/foundationflow-vs-classic-cv.md) | FoundationFlow vs classic CV, and engineering benchmarks vs paper Appendix C evaluation |
| [tests/parity/random_weights_parity.py](tests/parity/random_weights_parity.py) | Parity check against NVIDIA's code without needing the restricted checkpoint (CI) |
| [reference/README.md](reference/README.md) | Offline upstream reference oracle and fixture generation |
| [deploy/README.md](deploy/README.md) | Offline checkpoint conversion to `.safetensors` and what the C++ loader checks |
| [specs/](specs/), [docs/methodology.md](docs/methodology.md) | Project design notes and development records |

## Tests and offline reference oracle

With the Torch engine enabled, CTest runs one `UnitTests` target containing 36 GoogleTest
cases; the Torch-free build runs the non-engine subset (pre/postprocessing and depth-frontend
contracts). The debug-sanitizers preset enables ASan/UBSan and `-Werror`. CI also runs a
random-weight parity check against NVIDIA's PyTorch implementation without needing the
restricted checkpoint.

[reference/generate_reference.py](reference/generate_reference.py) records upstream PyTorch
final outputs, selected stage tensors, and a manifest for the upstream demo pair. Only the
fixture manifest ([tests/fixtures/demo_640_fp32/manifest.json](tests/fixtures/demo_640_fp32/manifest.json))
is tracked in Git; the 30 `.npy` reference arrays are gitignored and regenerated offline from
the upstream repository at the recorded commit and the access-restricted checkpoint. Python is used only for offline conversion,
reference generation, and development checks, never at C++ inference time.

## Citation

If you use FoundationFlow in research, cite the upstream paper:
[FoundationFlow: Simple, Direct, and Zero-Shot Scene Flow Estimation](https://arxiv.org/abs/2612.02196)
(arXiv:2612.02196).

## Licensing

This repository is **not affiliated with or endorsed by NVIDIA**. The original C++ port code
is released under the MIT License ([LICENSE](LICENSE)); that license does not override the
upstream FoundationFlow terms, which may extend to derivative works (see the NVIDIA license
text). FoundationFlow itself, its checkpoint weights, and derivatives such as reference
fixtures and model outputs are governed by NVIDIA's FoundationFlow **non-commercial research
license** ([LICENSES/FoundationFlow-NVIDIA-LICENSE.txt](LICENSES/FoundationFlow-NVIDIA-LICENSE.txt));
the embedded DINOv3 weights are under the DINOv3 license
([LICENSES/DINOv3-LICENSE.md](LICENSES/DINOv3-LICENSE.md)). Ported modules
(`src/models/dinov3.cpp`, `src/models/decoder.cpp`) and third-party components retain their
upstream DINOv3 / BSD 3-Clause / MS-RAFT-3D and other notices in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model weights, datasets, and generated
showcase media are not bundled; use of FoundationFlow code or weights is for non-commercial
research only. Review all licenses and, if needed, obtain legal advice before use or
redistribution.
