# Depth Anything 3 C++ Inference

[![C++](https://img.shields.io/badge/language-C++20-blue.svg)](https://en.cppreference.com/w/cpp)
[![CMake](https://img.shields.io/badge/build%20system-CMake-blue.svg)](https://cmake.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

C++20 inference engine and library (`da3::inference`) for **[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)** depth estimation. It builds with one compile-time backend — ONNX Runtime or TensorRT — and uses OpenCV for image/video I/O and visualization.

From the lab root, enter this project before running its commands with `cd case-studies/depth-anything-3`.

[![Monocular depth on street footage — TensorRT 11 on RTX 3060](docs/video-side-by-side.jpg)](https://www.youtube.com/watch?v=7wUFLR9P0p4)

🎬 **Demo video**: [monocular depth on street footage — TensorRT 11 on RTX 3060](https://www.youtube.com/watch?v=7wUFLR9P0p4) (side-by-side RGB vs predicted depth, 195 ms/frame; see [docs/video-inference.md](docs/video-inference.md))

### Useful Links & Guides

- **Upstream**: [Project page](https://depth-anything-3.github.io/) · [GitHub repo](https://github.com/ByteDance-Seed/Depth-Anything-3) · [Paper (arXiv:2511.10647)](https://arxiv.org/abs/2511.10647) · [Hugging Face collection](https://huggingface.co/collections/depth-anything/depth-anything-3) · [Online demo](https://huggingface.co/spaces/depth-anything/depth-anything-3) · [DA3-BENCH](https://huggingface.co/datasets/depth-anything/DA3-BENCH)
- **Repo guides**: [Video inference with TensorRT](docs/video-inference.md) · [TSDF fusion (`a`/`b`/`c`)](docs/fusion.md) · [Colab GPU notebook](docs/colab-inference.ipynb)

---

## Table of Contents

- [Features](#features)
- [Dependencies](#dependencies)
- [Model Setup](#model-setup)
- [Installation](#installation)
- [Building](#building)
- [Usage](#usage)
- [Configuration](#configuration)
- [Technical Details](#technical-details)
- [Parity With the Python Reference](#parity-with-the-python-reference)
- [Any-View Support](#any-view-support)
- [Testing](#testing)
- [Docker](#docker)
- [Continuous Integration](#continuous-integration)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Features

- **Monocular, metric, and multi-view depth estimation** from images, image directories, videos (`--input-video`), or live Intel RealSense capture
- **Compile-time backend selection** (one per binary):
  - **ONNX Runtime** (Linux x64 CPU auto-downloaded; GPU via `DA3_ONNXRUNTIME_ROOT` and `--device cuda|tensorrt`)
  - **TensorRT 11** (NVIDIA GPU on Linux x86_64, auto-downloaded)
- **Python-parity preprocessing**: aspect-ratio-preserving resize with DINOv2 patch-size divisibility (multiples of 14) and ImageNet normalization
- **Native DA3 CLI tasks**: `mono`, `metric`, `multiview`, `pose`, `reconstruction`, and `gaussian`
- **Optional live capture**: Intel RealSense color plus aligned 16-bit depth in-process (no Python) with `-DUSE_REALSENSE=ON`
- **Optional offline TSDF fusion**: modes `a`, `b`, and `c` producing `fused_mesh.ply` with `-DWITH_FUSION=ON` (Open3D) or a dependency-free fallback for mode `a` ([docs/fusion.md](docs/fusion.md))
- **Visualization & raw outputs**: INFERNO depth colormap, optional JET confidence colormap, float32 `.npy` depth dumps, `poses.txt` / `intrinsics.txt`, and ASCII PLY point clouds
- **Library-first CMake integration**: public headers under `include/da3/` exporting `da3::inference`
- **Tests & benchmarks**: Google Test suite (no downloaded model weights required) and Google Benchmark preprocessing benchmarks

---

## Dependencies

### Required (All Backends)

- **C++20 Compiler**: Clang 15+ or GCC 12+
- **CMake**: Version 3.14 or higher (3.18+ for TensorRT `.tar.zst` auto-extraction)
- **OpenCV**: Version 4.x (`core`, `imgproc`, `imgcodecs`, `highgui`, `videoio`)
- **Google Test**: Version 1.12.1 (uses a system install if present, otherwise fetched during configure)
- **Ninja**: Optional, recommended (`sudo apt-get install ninja-build`)

### Backend-Specific Dependencies

#### ONNX Runtime Backend (Default)
- **ONNX Runtime**: Version 1.21.0. On Linux x64, CMake auto-downloads the CPU package (`onnxruntime-linux-x64-1.21.0.tgz`) unless `-DDA3_ONNXRUNTIME_ROOT` (or the `DA3_ONNXRUNTIME_ROOT` / `ONNXRUNTIME_ROOT` environment variable) is provided.
- **GPU execution** (`--device cuda` or `--device tensorrt`): requires supplying a GPU-enabled ONNX Runtime installation via `-DDA3_ONNXRUNTIME_ROOT=/path` (the auto-downloaded archive only includes `CPUExecutionProvider`).
- **Platform**: Tested on Linux x64. Other platforms (such as Windows) require a caller-provided ONNX Runtime install; macOS `.dylib` discovery and MSVC warning flags are not currently configured in `CMakeLists.txt`.

#### TensorRT Backend (Optional)
- **TensorRT**: Version 11.2.1.2 (auto-downloaded during CMake configure, or pre-staged via `TENSORRT_ROOTDIR`; strongly typed — engine precision follows the ONNX graph)
- **CUDA Toolkit**: Version 13.3 must be installed; CMake locates it with `find_package(CUDAToolkit)`
- **Platform**: Linux x86_64 with NVIDIA GPU

#### RealSense Capture (Optional)
- **librealsense2**: Version 2.59.1. CMake uses a system `realsense2` package when present, otherwise builds the pinned tag from source automatically. Building from source requires `libusb-1.0-0-dev` and `libudev-dev`.
- **Enabled by**: `-DUSE_REALSENSE=ON` (default `OFF`). Default builds, Docker, and CI need no RealSense dependency.
- **udev rules**: required once for non-root USB access on Linux (see [Build with RealSense Capture](#build-with-realsense-capture-optional)).

#### Open3D TSDF Fusion (Optional)
- **Open3D**: Located via `find_package(Open3D QUIET)` when `-DWITH_FUSION=ON` (default `OFF`). If Open3D is not found, configure warns and builds without TSDF fusion; `--fusion-mode a` still runs via the dependency-free fallback. See [docs/fusion.md](docs/fusion.md).

---

## Model Setup

1. **Install the Depth Anything 3 Python package** in a virtual environment:
   ```bash
   git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
   pip install xformers "torch>=2" torchvision
   pip install -e ./Depth-Anything-3
   ```

2. **Export a model to ONNX** with `export_onnx.py`:
   ```bash
   # Monocular export (dynamic axes declared; shape-locked to trace res — see note below)
   python export_onnx.py \
       --model-name da3-large-1.1 \
       --output model.onnx \
       --process-res 504

   # Static-shape export (required for TensorRT; recommended for predictable sizing)
   python export_onnx.py \
       --model-name da3-small \
       --output model_fixed.onnx \
       --fixed-size --process-res 504

   # Large (>2 GB) models (Giant, Nested) or any-view pose/multi-view exports:
   # --dynamo writes external weights and avoids legacy tracer limits (aten::mT)
   python export_onnx.py \
       --model-name da3-large-1.1 \
       --output model_pose.onnx \
       --task pose --use-ray-pose --dynamo --process-res 280

   # Export from a local model directory (config.json + model.safetensors)
   python export_onnx.py \
       --model-dir /path/to/local/model \
       --output model.onnx
   ```

   > **Important export constraints**:
   > - **Shape-locked RoPE tables**: Even though default exports declare dynamic spatial axes, upstream 2D RoPE tables specialize to the trace resolution during export, so off-shape inputs fail at runtime. Run inference at the export resolution, or export with `--fixed-size` (required for TensorRT; ignored `--process-res` overrides are automatically avoided because preprocessing uses the static ONNX input shape).
   > - **When `--dynamo` is required**: Always pass `--dynamo` for models whose FP32 weights exceed 2 GB (`DA3-Giant`, `DA3-Nested-Giant-Large`) — the legacy TorchScript exporter hits the 2 GB protobuf limit — and for any-view `--task pose` exports (legacy tracing fails on `aten::mT`). `--dynamo` produces static shapes and external weight files.

3. **Supported model variants** (from [depth-anything/depth-anything-3](https://huggingface.co/collections/depth-anything/depth-anything-3)):

   | Model | Params | License | Notes |
   |-------|--------|---------|-------|
   | `DA3-Small` | ~90M | Apache-2.0 | Fastest |
   | `DA3-Base` | ~190M | Apache-2.0 | Balanced |
   | `DA3-Large` | 350M | CC BY-NC 4.0 | Prefer retrained `da3-large-1.1` |
   | `DA3-Giant` | 1.15B | CC BY-NC 4.0 | Best quality; prefer `da3-giant-1.1` (export with `--dynamo`) |
   | `DA3-Nested-Giant-Large` | ~1.25B | CC BY-NC 4.0 | Any-view metric variant; prefer `da3-nested-giant-large-1.1` (export with `--dynamo`; pass `--already-metric`) |
   | `DA3Mono-Large` | 350M | Apache-2.0 | Monocular-optimized |
   | `DA3Metric-Large` | 350M | Apache-2.0 | Metric depth (real-world scale via `focal * net / 300`) |

   > **License summary**: `DA3-Small`, `DA3-Base`, `DA3Mono-Large`, and `DA3Metric-Large` are **Apache-2.0**. `DA3-Large`, `DA3-Giant`, and `DA3-Nested-Giant-Large` (including `-1.1` checkpoints) are **CC BY-NC 4.0** (non-commercial).

   > **Note on Camera Depth Models (CDM)**: The checkpoints in [depth-anything/camera-depth-models](https://huggingface.co/collections/depth-anything/camera-depth-models) (`d405`, `d435`, `l515`, `kinect`, `zed2i-neural`, `zed2i-quality`, `base`) are a separate **CC BY-NC 4.0** RGB-D (4-channel) model family shipped as `.ckpt`/`.pth` without a DA3 `config.json`. They cannot be exported with `export_onnx.py` or loaded by `inference_app` (`export_onnx.py --model-name d435` exits with an explanation). In `inference_app`, `--camera` is advisory: it prints the corresponding HF identifier and sets the metric-scaling default (`base` implies `--already-metric` unless `--focal` is given).

---

## Installation

### Install Dependencies (Ubuntu)

```bash
sudo apt-get update
sudo apt-get install -y cmake libopencv-dev
# Component-only alternative (avoids the VTK/HIP chain that libopencv-dev pulls):
# sudo apt-get install -y libopencv-core-dev libopencv-imgproc-dev \
#   libopencv-imgcodecs-dev libopencv-highgui-dev libopencv-videoio-dev

# Compiler — any C++20-capable version:
sudo apt-get install -y clang-18
# or: gcc (GCC 12+ is required; Ubuntu 24.04 ships GCC 13)

# Optional (faster builds):
sudo apt-get install -y ninja-build

# Optional (needed when building librealsense from source with -DUSE_REALSENSE=ON):
sudo apt-get install -y libusb-1.0-0-dev libudev-dev

# Optional (formatting & static analysis):
sudo apt-get install -y clang-format-18 clang-tidy-18 cppcheck
```

---

## Building

### Backend Selection

**Important**: Only ONE backend can be enabled per binary. Because `USE_ONNX_RUNTIME` defaults to `ON`, disable it explicitly when enabling TensorRT.

### Build with ONNX Runtime (Default)

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build --parallel
```

With an explicit compiler or custom (e.g., GPU) ONNX Runtime installation:
```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/clang-18 \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++-18 \
  -DDA3_ONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-gpu-1.21.0

cmake --build build --parallel
```

### Build with TensorRT Backend

> **Static shapes required**: The TensorRT backend sets no optimization profile, so export with `--fixed-size` (dynamic-axes ONNX graphs are rejected at engine-build time).

```bash
cmake -S . -B build -G Ninja \
  -DUSE_ONNX_RUNTIME=OFF \
  -DUSE_TENSORRT=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build --parallel
```

### Build with RealSense Capture (Optional)

RealSense support is additive and works with either backend:

```bash
cmake -S . -B build-rs -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_REALSENSE=ON

cmake --build build-rs --parallel
```

CMake looks for a system `realsense2` package first, then builds pinned librealsense `v2.59.1` into `build-rs/_deps` (requires network access on the first configure). A binary built without `-DUSE_REALSENSE=ON` reports that `--input-realsense` requires it.

#### RealSense udev Rules (once, for non-root USB access on Linux)

After configuring `build-rs` (or using a system librealsense install, which usually installs the rules automatically), install the udev rules and replug the camera:

```bash
sudo cp build-rs/_deps/librealsense-src/config/99-realsense-libusb.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger
# replug the camera
```

### Build with Open3D TSDF Fusion (Optional)

TSDF fusion is additive and works with either backend (see [docs/fusion.md](docs/fusion.md) for details):

```bash
cmake -S . -B build-fusion -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DWITH_FUSION=ON

cmake --build build-fusion --parallel
```

### Build Options

| Option | Default | Description |
|--------|---------|-------------|
| `-DUSE_ONNX_RUNTIME=ON/OFF` | `ON` | Enable ONNX Runtime backend |
| `-DUSE_TENSORRT=ON/OFF` | `OFF` | Enable TensorRT backend |
| `-DUSE_REALSENSE=ON/OFF` | `OFF` | Enable Intel RealSense capture (`--input-realsense`) |
| `-DWITH_FUSION=ON/OFF` | `OFF` | Enable Open3D TSDF fusion (`--fusion-mode b\|c`; mode `a` works without Open3D) |
| `-DDA3_BUILD_APPS=ON/OFF` | `ON` top-level, `OFF` subproject | Build `inference_app` |
| `-DDA3_BUILD_TESTS=ON/OFF` | `ON` top-level, `OFF` subproject | Build unit tests |
| `-DDA3_ONNXRUNTIME_ROOT=/path` | empty | Use caller-provided ONNX Runtime (no auto-download); also reads `DA3_ONNXRUNTIME_ROOT` / `ONNXRUNTIME_ROOT` env vars |
| `-DDA3_DOWNLOAD_ONNXRUNTIME=ON/OFF` | `ON` top-level, `OFF` subproject | Auto-download Linux x64 CPU ONNX Runtime when no root is supplied |
| `-DDA3_ORT_VERSION=1.21.0` | `1.21.0` | ONNX Runtime version for auto-download |
| `-DTENSORRT_ROOTDIR=/path` | empty | Use pre-staged TensorRT 11 prefix (also reads `TENSORRT_ROOTDIR` env var) |
| `-DCMAKE_BUILD_TYPE=Release/Debug` | — | Build configuration |
| `-DSANITIZERS=ON/OFF` | `OFF` | Enable AddressSanitizer + UBSan |
| `-DWERROR=ON/OFF` | `OFF` | Treat compiler warnings as errors |
| `-DBENCHMARKS=ON/OFF` | `OFF` | Build Google Benchmark targets |

### C++ Library and FetchContent

Public headers live under `include/da3/` and CMake exports the namespaced target `da3::inference`:

```cpp
#include <da3/depth_anything3_inference.hpp>
#include <da3/processing_utils.hpp>

Config config;
config.device = "cuda"; // cpu, cuda, or tensorrt ONNX Runtime provider
DepthAnything3Inference model("da3metric-large-504.onnx", config);

int orig_h = 0, orig_w = 0, out_h = 0, out_w = 0;
std::vector<float> input = model.preprocess_image(bgr_image, orig_h, orig_w, out_h, out_w);
model.run_inference(input, out_h, out_w);
DepthResult raw = model.postprocess_outputs(out_h, out_w, orig_h, orig_w, true);

// Metric scaling for DA3Metric models: mean scaled focal / 300
const float scale = da3::processing::metric_scale_from_intrinsics(
    intrinsics.fx, intrinsics.fy, bgr_image.cols, bgr_image.rows, out_w, out_h);
cv::Mat metric = da3::processing::metric_depth_map_scaled(raw.depth, scale);
```

Fixed-shape ONNX exports use their exported spatial dimensions during preprocessing; dynamic exports use `process_res` with patch-14 alignment. `metric_depth_map()`, `metric_depth_map_scaled()`, and `metric_scale_from_intrinsics()` expose the DA3Metric scaling API publicly.

When consumed via `FetchContent`, `DA3_BUILD_APPS`, `DA3_BUILD_TESTS`, and `DA3_DOWNLOAD_ONNXRUNTIME` all default to `OFF`, so supply `DA3_ONNXRUNTIME_ROOT` (or set `DA3_DOWNLOAD_ONNXRUNTIME=ON` on Linux x64):

```cmake
include(FetchContent)
FetchContent_Declare(da3_inference
    GIT_REPOSITORY https://github.com/olibartfast/cpp-inference-lab.git
    GIT_TAG main  # replace with an immutable tag or commit SHA for reproducible builds
    SOURCE_SUBDIR case-studies/depth-anything-3
)
set(DA3_ONNXRUNTIME_ROOT "${ONNXRUNTIME_ROOT}" CACHE PATH "" FORCE)
FetchContent_MakeAvailable(da3_inference)
target_link_libraries(your_target PRIVATE da3::inference)
```

---

## Usage

### Single Image Inference

```bash
./build/inference_app /path/to/model.onnx /path/to/image.jpg
```

The depth colormap is saved as **`output_depth.jpg`** in the current directory (or `--output-dir`).

### Native Task Selection (`--task`)

```bash
# Monocular relative depth (default)
./build/inference_app model.onnx image.jpg --task mono

# ONNX Runtime GPU execution (requires GPU ONNX Runtime build)
./build/inference_app model.onnx image.jpg --device cuda

# Metric depth in meters (DA3Metric-Large; Nested already outputs meters: add --already-metric)
./build/inference_app model.onnx image.jpg --task metric --focal 500

# Video input (frames extracted via OpenCV, then the directory path runs)
./build/inference_app model.onnx --input-video clip.mp4 --fps 5 --task multiview

# Camera-depth advisory preset (scalar pixel focal length via --focal)
./build/inference_app model.onnx image.jpg --task metric --camera d435 --focal 600

# Multi-view: pass a directory (sorted *.jpg/*.jpeg/*.png → output_depth_%03d.jpg)
./build/inference_app model.onnx ./views/ --task multiview

# RealSense: capture 3 frames + aligned depth, then run metric depth with device focal
./build-rs/inference_app model.onnx --input-realsense 3 --camera d435 --task metric \
  --capture-dir captures/d435

# Pose: poses.txt (N×12 world-to-camera) + intrinsics.txt (N×4 fx fy cx cy)
./build/inference_app model_pose.onnx ./views/ --task pose --use-ray-pose

# Dense reconstruction → output_cloud.ply (ASCII, x y z r g b)
./build/inference_app model_pose.onnx ./views/ --task reconstruction --ply-stride 2

# 3D Gaussians → output_gaussians.ply (depth-lifted placeholder; full head needs gsplat export)
./build/inference_app model.onnx ./views/ --task gaussian
```

| `--task` | Outputs | Best checkpoints |
|----------|---------|------------------|
| `mono` | `output_depth.jpg` | DA3-SMALL / BASE / LARGE / GIANT |
| `metric` | `output_depth.jpg` + `output_metric.npy` (`_%03d` in multi-frame mode) | DA3METRIC-LARGE |
| `multiview` | `output_depth_%03d.jpg` per frame | DA3-LARGE / GIANT |
| `pose` | `poses.txt` + `intrinsics.txt` | DA3-LARGE / GIANT (not METRIC) |
| `reconstruction` | `output_cloud.ply` | DA3-GIANT; NESTED-GIANT-LARGE for metric |
| `gaussian` | `output_gaussians.ply` (placeholder) | DA3-LARGE / GIANT + Gaussian head |

Notes:
- Per-frame multi-view is a baseline. Spatially consistent N-view depth and model poses require an any-view ONNX graph exported with `python export_onnx.py --task multiview|pose|... --dynamo` (see [Model Setup](#model-setup)).
- Tasks whose head the loaded ONNX graph lacks degrade gracefully with a warning (identity poses, depth-lifted cloud, or placeholder Gaussians) rather than failing silently.

### RealSense Capture

`--input-realsense N` captures `N` color + aligned 16-bit depth frames into a structured directory and then runs the normal inference path (single-image mode for `N = 1`, directory mode for `N > 1`), so all `--task` modes work unchanged:

```bash
./build-rs/inference_app <model.onnx> --input-realsense 3 \
  --camera d435 --task metric --capture-dir captures/d435
```

`<model.onnx>` is your exported model (for a smoke test without downloaded weights, `tests/fixtures/tiny_depth.onnx` loads and runs). Capture happens before the model is opened, so an invalid model path still saves the capture before exiting non-zero.

The capture directory layout is:

```text
captures/d435/
  color/000.png … 002.png    lossless BGR
  depth/000.png … 002.png    16-bit millimetres, aligned to color
  intrinsics.txt             fx fy cx cy per line
  capture.txt                device, size, counts, timestamps
```

- `--focal` is optional with `--input-realsense`: when omitted, the metric focal defaults to `mean(fx, fy)` from the active color stream (an explicit `--focal` always wins). Only the mean focal carries over to task intrinsics (with centered `cx, cy`); exact device intrinsics remain in `<capture-dir>/intrinsics.txt`.
- Use `--rs-size WxH` (default `1280x720`) and `--rs-fps K` (default `30`) to configure the color stream. Depth uses the device default profile at the same rate and is aligned to the color resolution.
- When `--capture-dir` is omitted, captures go to `<output-dir>/realsense_<timestamp>/`.

**Troubleshooting**
- **"No device connected" with the camera plugged in:** both the USB device node (librealsense udev rules) and `/dev/video*` (`video` group or `video4linux` udev rule) must be accessible.
- **"Frame didn't arrive" or incomplete frames:** check `lsusb -t`. D400 cameras require a USB 3 port and USB 3 cable; on USB 2 they may enumerate but fail to stream.

### TSDF Fusion (`--fusion-mode`)

The optional offline fusion stage integrates a run's frames into `<fusion-out>/fused_mesh.ply` without modifying ordinary task outputs (`poses.txt`, `intrinsics.txt`, `output_cloud.ply`). See [docs/fusion.md](docs/fusion.md) for the full contract, pose convention (`w2c` → `c2w`), preprocessing order, and evaluation metrics.

```bash
# Mode a: external capture depth + external poses.txt (works without Open3D via fallback PLY)
./build/inference_app model.onnx captures/d435/color --task metric \
  --fusion-mode a --fusion-out out_fusion

# Mode b / c: Open3D TSDF fusion (requires -DWITH_FUSION=ON and an Open3D install)
./build-fusion/inference_app model_pose.onnx ./views/ --task pose \
  --fusion-mode c --fusion-out out_fusion --conf-thresh 0.5
```

- `a`: external depth (`depth/` sibling directory, with DA3 depth fallback) + external `poses.txt`, no scale alignment. Runs even when `WITH_FUSION=OFF`.
- `b`: DA3 depth + external `poses.txt` with per-frame median scale alignment against external depth (requires `-DWITH_FUSION=ON`).
- `c`: DA3 depth + model-tracked poses from the pose head (requires `-DWITH_FUSION=ON`).

### Common Flags

```bash
# Also save the confidence map as output_conf.jpg
./build/inference_app model.onnx image.jpg --conf

# Custom resolution (must match the dynamic export's trace resolution; ignored for --fixed-size exports)
./build/inference_app model_756.onnx image.jpg --process-res 756

# Keep depth at model output resolution (skip upscale to original image size)
./build/inference_app model.onnx image.jpg --no-upscale
```

### Full Usage

```text
Usage: ./build/inference_app <path_to_model> [<path_to_image|dir>] [options]

Arguments:
  path_to_model   ONNX model (.onnx) or TensorRT engine (.engine / .trt)
  path_to_image   Input image (JPG, PNG, …) or directory of images

Options:
  --task TASK       Native DA3 task: mono, metric, multiview, pose,
                    reconstruction, gaussian (default: mono)
  --camera ID       Camera-depth preset: d405, d435, l515, kinect,
                    zed2i-neural, zed2i-quality, base (default: none)
  --focal PX        Focal length in pixels for metric scaling (default: 500;
                    pose/reconstruction default to 1.2*W unless passed)
  --input-dir DIR   Directory of input images (overrides positional image)
  --output-dir DIR  Directory for output files (default: current directory)
  --already-metric  Depth is already in meters; skip focal*net/300 scaling
  --use-ray-pose    Use ray-based pose estimation for the pose task
  --conf            Also save the confidence map as output_conf.jpg
                    (fusion modes b/c use it for confidence weighting)
  --no-upscale      Keep depth map at model output resolution (no resize)
  --process-res N   Resize the longest side to N before inference (default: 504;
                    ignored for fixed-shape ONNX exports)
  --device NAME     ONNX Runtime provider: cpu, cuda, or tensorrt (default: cpu)
  --dump-raw PATH   Write the raw float32 depth map to PATH as a .npy file
                    (multi-view: PATH is a directory or filename prefix)
  --views-per-batch K
                    Stream views in chunks of K (default: trace N for static
                    batch models, frame-by-frame otherwise)
  --ply-stride S    Subsample PLY outputs every S-th pixel (default: 1)
  --input-video PATH
                    Extract frames via cv::VideoCapture into a temp dir, then
                    run the directory path (pairs with --fps)
  --fps K           Sample K frames/sec from --input-video (default: all)
  --input-realsense N
                    Capture N frames from an Intel RealSense camera, then run
                    the inference path. Requires -DUSE_REALSENSE=ON. Reads exact
                    color intrinsics and aligned depth; auto-fills focal when
                    --focal is absent
  --rs-size WxH     RealSense color size (default: 1280x720)
  --rs-fps K        RealSense frame rate (default: 30)
  --capture-dir DIR Keep captured color/ and depth/ in DIR
                    (default: <output-dir>/realsense_<timestamp>)
  --fusion-mode M   Offline fusion (lowercase):
                    a = external depth + external poses.txt (runs without Open3D
                        and writes a fallback PLY),
                    b = DA3 depth + external poses.txt with median scale
                        alignment (requires -DWITH_FUSION=ON),
                    c = DA3 depth + model-tracked poses (requires -DWITH_FUSION=ON).
                    Writes <fusion-out>/fused_mesh.ply
  --fusion-out DIR  Directory for fused_mesh.ply (default: <output-dir>)
  --conf-thresh T   Fusion: zero depth below confidence T in [0,1] (binary mask).
                    Unset keeps confidence weighting
  --help            Show help and exit
```

`--help` (or `-h`) also prints the task, checkpoint, camera, and license tables.

---

## Configuration

The `Config` struct (`include/da3/depth_anything3_inference.hpp`) controls inference behavior:

```cpp
Config config;
config.process_res = 504;     // Longest-side target resolution (ignored for fixed-shape ONNX)
config.patch_size  = 14;      // DINOv2 patch divisibility requirement
config.device      = "cpu";   // ONNX Runtime provider: cpu, cuda, or tensorrt
config.output_conf = false;   // Also extract confidence map
// ImageNet normalization (same as Python reference):
config.means = {0.485f, 0.456f, 0.406f};
config.stds  = {0.229f, 0.224f, 0.225f};
```

---

## Technical Details

### Preprocessing Pipeline

1. Load BGR image via OpenCV
2. Compute output spatial size:
   - For fixed-shape ONNX models, use the static `[H, W]` from the graph
   - For dynamic exports, scale the longest side to `process_res` and round each dimension to the nearest multiple of `patch_size` (14)
3. Resize to `(out_h, out_w)` with bilinear interpolation
4. Convert BGR → RGB
5. Scale to `[0, 1]` (divide by 255)
6. Arrange in CHW layout
7. Apply ImageNet normalization: `(x − mean) / std`

### Model Input / Output

| Tensor | Shape (mono / any-view) | Description |
|--------|-------------------------|-------------|
| `image` (input) | `[1, 3, H, W]` / `[N, 3, H, W]` | Preprocessed CHW float32 image(s) |
| `depth` (output 0) | `[1, H, W]` / `[N, H, W]` | Depth map (relative or metric) |
| `conf` (output 1, optional) | `[1, H, W]` / `[N, H, W]` | Confidence map |
| `extrinsics` (optional) | `[N, 3, 4]` | World-to-camera poses (any-view pose/recon exports) |
| `intrinsics` (optional) | `[N, 3, 3]` | Camera intrinsic matrices (any-view pose/recon exports) |

Spatial dimensions `H` and `W` must be divisible by 14 (see [Model Setup](#model-setup) for shape-lock details).

### Postprocessing

1. Slice each view's depth tensor into a `cv::Mat` (`CV_32F`)
2. Optionally upscale back to the original image resolution with bilinear interpolation (`--no-upscale` disables this)
3. Colorize depth with `cv::COLORMAP_INFERNO` (and confidence, when requested, with `cv::COLORMAP_JET`)

### Metric Depth

For `DA3Metric-Large`, real-world metric depth in meters is computed from the network output as:

```text
metric_depth = focal * net_output / 300.0
```

where `focal` is the camera focal length in pixels (in C++, `da3::processing::metric_scale_from_intrinsics()` computes the input-resolution-scaled `0.5 * (fx_in + fy_in) / 300.0` factor directly from original-image intrinsics). `DA3-Nested-Giant-Large` already outputs meters and requires `--already-metric` (no scaling).

---

## Parity With the Python Reference

The C++/ONNX path is parity-checked against the upstream Python reference:

- **Python forward call** (`MonocularWrapper` in `export_onnx.py`):
  `model.model(image.unsqueeze(1).float(), None, None, [], False, False, "saddle_balanced")`
- **ONNX graph**: input `image` `[1, 3, H, W]` → outputs `depth` `[1, H, W]` and optional `conf` `[1, H, W]`, exported with **opset 17**.
- **C++ preprocessing** (`Config{process_res = 504, patch_size = 14}`): longest side scaled to `process_res`, `H` and `W` rounded to multiples of 14, and ImageNet normalization (`means = {0.485, 0.456, 0.406}`, `stds = {0.229, 0.224, 0.225}`).

---

## Any-View Support

**Implemented:**
- Any-view ONNX export (`export_onnx.py --task multiview|pose|reconstruction|gaussian --dynamo`) emitting `[N, H, W]` depth/conf plus `[N, 3, 4]` extrinsics and `[N, 3, 3]` intrinsics when present in the checkpoint.
- Static-batch N-view chunked inference (`run_inference_batch`, `postprocess_view`, `get_pose_view`, `--views-per-batch`), directory input, `--input-video` + `--fps` frame extraction, `poses.txt` and `intrinsics.txt`, point-cloud and placeholder Gaussian PLY writers (`--ply-stride`), and optional Open3D TSDF fusion (`--fusion-mode a|b|c`, see [docs/fusion.md](docs/fusion.md)).

**Conditional / remaining:**
- Full 3D Gaussian Splatting head (`gaussian_params` export requires an upstream Gaussian-head checkpoint and `gsplat`; `--task gaussian` currently writes a depth-lifted placeholder PLY).
- Dynamic-`N` / dynamic-resolution any-view ONNX exports (current `--dynamo` graphs are static at the traced `N, H, W`).

**Out of scope (dropped):** glTF export, binary PLY, upstream multi-tensor `.npz` bundles (single-map float32 `.npy` is supported via `--task metric` and `--dump-raw`), long-sequence SLAM, Gradio parity, and DA3-BENCH.

The monocular path remains the default (`--task mono`). For design history and validation evidence, see the [native tasks requirements](specs/2026-10-12-da3-native-tasks/requirements.md), [any-view fusion validation](specs/2026-10-13-da3-anyview-fusion/validation.md), and [deferred revisit validation](specs/2026-10-13-da3-deferred-revisit/validation.md).

---

## Testing

### Unit Tests

Unit tests use Google Test and run without downloaded model weights (using mock backends plus the bundled 216-byte `tests/fixtures/tiny_depth.onnx` fixture):

```bash
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The test suite (`tests/unit/`) covers:
- **Preprocessing & colormaps** (`test_depth_anything3_inference.cpp`): `normalize_image`, `compute_output_size`, `round_to_multiple`, `preprocess_frame`, `apply_depth_colormap`, metric scaling & intrinsics scaling
- **Inference & CLI utilities** (`test_depth_anything3_inference.cpp`): `DepthAnything3Inference` with mock backend, N-view batching & pose extraction, NPY v1 writer, task/camera preset parsing & focal precedence, PLY/Gaussian/pose writers, video frame extraction, fusion preprocessing & evaluation metrics (`abs_rel`, `ate_translation_rmse`, `chamfer_l1`)
- **ONNX Runtime backend** (`test_onnx_backend.cpp`): end-to-end execution against `tiny_depth.onnx`, device validation, error handling
- **Camera capture** (`test_camera_capture.cpp`): intrinsics math, color/depth capture layout, metadata writing, validation errors
- **Fusion pose tracking** (`test_fusion_pose.cpp`): ICP tracker (translation, rotation, composition, outlier/invalid rejection), `ExternalPoseProvider`, and `ModelPoseProvider`

### Benchmarks

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBENCHMARKS=ON
cmake --build build --target benchmarks --parallel
./build/benchmarks
```

### Sanitizers

```bash
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DSANITIZERS=ON
cmake --build build-san --parallel
ctest --test-dir build-san --output-on-failure
```

---

## Docker

### ONNX Runtime (CPU)

```bash
docker build -t da3-onnx .
docker run --rm -v "$(pwd)/data:/data" da3-onnx /data/model.onnx /data/image.jpg --output-dir /data
```

---

## Continuous Integration

GitHub Actions runs the lab workflow [`.github/workflows/model-depth-anything-3.yml`](../../.github/workflows/model-depth-anything-3.yml) when this project changes (plus manual `workflow_dispatch`). Every job is blocking and rolls up into a fail-closed `Quality Gate` status check.

| Job | What it enforces |
|-----|------------------|
| `Format (clang-format)` | `clang-format-18` across the whole C++ tree |
| `Build & Test (clang, gcc)` | Release build with `-DWERROR=ON`, unit tests, benchmark smoke test |
| `Sanitizers (ASan + UBSan)` | Debug build with ASan + UBSan, unit tests |
| `Clang-Tidy` | `clang-analyzer-*` and `bugprone-*` fail; full report uploaded as artifact (`strict_tidy=true` makes all checks blocking) |
| `Cppcheck` | `warning`, `performance`, and `portability` findings fail |
| `Coverage (gcov)` | 80% line coverage on `depth_anything3_inference`, `processing_utils`, `inference_backend`, and `onnx_runtime_backend`, plus 70% diff coverage |
| `Benchmark regression` | Google Benchmark medians vs tracked `benchmarks/data.json` (fails at >150%) |
| `Docker build` | Multi-stage Ubuntu 24.04 image build + `inference_app --help` smoke test |
| `Quality Gate` | Aggregates all jobs above (fails closed on any failure/skip/cancel) |

### Coverage & Analysis Notes

- **Coverage**: `onnx_runtime_backend` is exercised end-to-end with `tests/fixtures/tiny_depth.onnx` (216 bytes). `tensorrt_backend.cpp` is excluded because CI builds without TensorRT; `main.cpp` is included in the visibility report but not gated.
- **Clang-Tidy**: Uses `.clang-tidy` with `clang-analyzer-*` and `bugprone-*` blocking by default (override locally with `TIDY_WARNINGS_AS_ERRORS=<glob>` or `STRICT_TIDY=true`). Both `tensorrt_backend.cpp` and `realsense_source.cpp` are excluded because default CI configures with `USE_TENSORRT=OFF` and `USE_REALSENSE=OFF`.
- **Benchmarks**: Baselines live in the tracked `benchmarks/data.json` (refresh from the `benchmark-results` artifact when performance legitimately changes).

### Local Quality Checks

```bash
# Run format + build + tests + clang-tidy + cppcheck in build-ci/
scripts/ci/run_quality.sh
scripts/ci/run_quality.sh --skip-tests

# Coverage (requires gcovr and diff-cover on PATH)
scripts/ci/run-coverage.sh
```

| Tool | Purpose | How to run |
|------|---------|------------|
| `clang-format-18` | Code formatting | `scripts/ci/check-format.sh --all` (check) or `clang-format-18 -i <files>` (fix) |
| `clang-tidy-18` | Static analysis | `scripts/ci/run-clang-tidy.sh` (requires `build/compile_commands.json` via `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`) |
| `cppcheck` | Flow-based static analysis | `scripts/ci/run-cppcheck.sh` |
| `gcovr` + `diff-cover` | Line & diff coverage | `scripts/ci/run-coverage.sh` |
| Benchmarks (CI format) | Median-of-5 JSON export | `./build/benchmarks --benchmark_min_time=0.2s --benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_out=build/benchmark.json --benchmark_out_format=json && python3 scripts/ci/benchmark-to-json.py build/benchmark.json build/benchmark-action.json` |

---

## License

The original C++ code and documentation in this repository are released under the [MIT License](LICENSE). This does not change the terms of upstream Depth Anything 3 code (Apache-2.0) or pretrained model weights (see the license summary under [Model Setup](#model-setup)); no weights are bundled in this repository.

---

## Acknowledgements

- **Depth Anything 3** model: [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3)
