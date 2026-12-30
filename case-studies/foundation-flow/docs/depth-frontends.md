# Runtime-switchable depth frontends

`ff_demo` and `ff_batch` can select the depth source at **runtime** with
`--depth-backend`; no recompilation is needed to switch between the backends built into the
same binary. The default remains `precomputed`, so the original RGB-D workflow and all existing
inputs are unchanged.

| `--depth-backend` | Depth model | Input | Required files/flags |
|---|---|---|---|
| `precomputed` (default) | caller-supplied depth maps | `--depth1`, `--depth2` (`.npy` metres or 16-bit PNG) | none |
| `da2` | Depth Anything V2 Metric (indoor or outdoor Small) ONNX | RGB pair | `--depth-model` |
| `da3` | Depth Anything V3 `DA3Metric-Large` ONNX | RGB pair | `--depth-model` |
| `foundationstereo` | FoundationStereo ONNX (ViT-L `23-51-11` export) | rectified left/right RGB pair | `--depth-model`, `--right1/--right2`, `--baseline-m` |

`DepthAnythingV2` remains supported both as the original offline Hugging Face prep
(`scripts/showcase_depth_batch.py`) and as a runtime ONNX backend. All three neural backends are
selected by CLI flags or `DepthFrontendConfig`; in the default inline/external ONNX build they
share one ONNX Runtime session path, and in the optional native TensorRT external build
(`FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON`) they delegate to the fetched libraries' native
TensorRT 11 engine backends. Both builds expose the same
`DepthFrontend::estimate_monocular` / `estimate_stereo` API.

```mermaid
flowchart TD
    IN["Pair inputs: image1, image2, intrinsics K<br/>optional right1, right2 + baseline"] --> SEL{"--depth-backend<br/>(runtime, no rebuild)"}

    SEL -->|"precomputed (default)"| LOAD["Load depth1, depth2<br/>.npy metres or 16-bit PNG"]
    SEL -->|"da2"| DA2["Depth Anything V2 Metric ONNX<br/>provider cpu / cuda / tensorrt<br/>pixel_values → predicted_depth"]
    SEL -->|"da3"| DA3["DA3Metric-Large ONNX<br/>provider cpu / cuda / tensorrt<br/>image → raw depth<br/>metric = raw × focal_model / 300"]
    SEL -->|"foundationstereo"| FS["FoundationStereo ONNX<br/>left, right → disp px<br/>depth = fx_model × baseline / disp<br/>stereo-only: rectified pairs + baseline"]

    LOAD --> PAIR["depth1, depth2 in metres<br/>CV_32FC1, same size as frames"]
    DA2 --> PAIR
    DA3 --> PAIR
    FS --> PAIR

    PAIR --> CORE["FoundationFlow::predict<br/>unchanged RGB-D scene-flow core"]
    PAIR -.->|"--save-depth-out DIR"| SAVE["Write depth1.npy / depth2.npy<br/>for inspection or precomputed reuse"]
```

## Build

The runtime backends use ONNX Runtime as an optional dependency; FoundationFlow's LibTorch
scene-flow engine is otherwise unchanged:

```bash
cmake -S . -B build-depth -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON \
  -DFOUNDATIONFLOW_WERROR=ON \
  -DFOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON \
  -DFOUNDATIONFLOW_ONNXRUNTIME_ROOT=/path/to/onnxruntime \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
cmake --build build-depth
ctest --test-dir build-depth --output-on-failure
```

`ONNXRUNTIME_ROOT` (environment) or `-DFOUNDATIONFLOW_ONNXRUNTIME_ROOT` must contain
`include/onnxruntime_cxx_api.h` and the `lib/libonnxruntime.so*` library. The default build
(`FOUNDATIONFLOW_WITH_ONNX_RUNTIME=OFF`) keeps the depth frontend API/tests but reports a clear
runtime error if a neural backend is requested. CPU, CUDA, and TensorRT ONNX Runtime providers
are selectable with `--depth-device cpu|cuda|tensorrt`; the provider must be present in the
installed ONNX Runtime and is reported clearly if unavailable.

### Inline (default) vs external FetchContent mode

The default ONNX Runtime build compiles the validated inline `DepthFrontend` implementation in
`src/depth/depth_frontend.cpp`. It stays the offline/default fallback and requires only the local
ONNX Runtime root above.

The opt-in external mode consumes the reusable depth repositories through fixed-commit
`FetchContent` commits:

```bash
cmake -S . -B build-depth-external -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON \
  -DFOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON \
  -DFOUNDATIONFLOW_ONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build-depth-external
ctest --test-dir build-depth-external --output-on-failure
```

It requires `FOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON` and an explicit
`FOUNDATIONFLOW_ONNXRUNTIME_ROOT` (or `ONNXRUNTIME_ROOT`). The shared ONNX Runtime root is passed
to each subproject, and the external apps, tests, and standalone ONNX Runtime downloads are
disabled. `DepthFrontend` keeps the same public API and behavior while delegating to:

| Backend | Fixed commit | Library target |
|---|---|---|
| `da2` | [`cpp-inference-lab` @ `db01b58`](https://github.com/olibartfast/cpp-inference-lab/tree/db01b58e06b05e9c30c937b0055331eed7eda5ee) | `depthanythingv2::depth_anything_v2` |
| `da3` | [`cpp-inference-lab` @ `d9f8b3f`](https://github.com/olibartfast/cpp-inference-lab/tree/d9f8b3fd4fd15372774f555d25fb86ce8bc257c3) | `da3::inference` |
| `foundationstereo` | [`cpp-inference-lab` @ `fe39e25`](https://github.com/olibartfast/cpp-inference-lab/tree/fe39e25d34285d707126f4e6dc130d5b8a4eac06) | `foundationstereo::foundation_stereo` |

For offline/local testing, override any source with
`FETCHCONTENT_SOURCE_DIR_DA3_INFERENCE`,
`FETCHCONTENT_SOURCE_DIR_DEPTHANYTHINGV2_INFERENCE`, or
`FETCHCONTENT_SOURCE_DIR_FOUNDATIONSTEREO_INFERENCE` pointing at a local clone of the fixed
commit. External mode has the same model contracts, CLI flags, and provider selection as the
inline frontend.

### Native TensorRT external mode (optional)

To execute the fetched depth libraries on their native TensorRT 11 engine backends instead of
ONNX Runtime, combine external mode with `FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON` and a pre-staged
TensorRT root:

```bash
cmake -S . -B build-depth-trt -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_ONNX_RUNTIME=OFF \
  -DFOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON \
  -DFOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON \
  -DFOUNDATIONFLOW_TENSORRT_ROOTDIR=/path/to/TensorRT-11.2.1.2
cmake --build build-depth-trt
ctest --test-dir build-depth-trt --output-on-failure
```

- `FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON` requires
  `FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON`; the parent build does not require ONNX Runtime.
- `FOUNDATIONFLOW_TENSORRT_ROOTDIR` (or `TENSORRT_ROOTDIR` in the environment) must point to a
  pre-staged TensorRT 11 installation containing `include/NvInfer.h`, `lib/libnvinfer.so`, and
  `lib/libnvonnxparser.so`. FoundationFlow never downloads TensorRT during configure.
- The three fetched libraries are configured with their native TensorRT options
  (`DEPTHANYTHINGV2_USE_TENSORRT=ON`, DA3's `USE_TENSORRT=ON`, and
  `FOUNDATIONSTEREO_USE_TENSORRT=ON`) with ONNX Runtime disabled, and `ff_inference_lib`
  propagates their TensorRT/CUDA include, link, and rpath settings.
- `DepthFrontend::create()` validates `device` in this build: it must be `tensorrt` (aliases
  `trt`, `engine`, `tensorrt-engine`, and `tensorrtexecutionprovider` are accepted) or it throws
  `std::invalid_argument`. Because `DepthFrontendConfig::device` defaults to `cpu`, pass
  `--depth-device tensorrt` on the CLI. `depth_frontend_compiled_with_onnx_runtime()` returns
  `false` and `depth_frontend_available_providers()` is empty in this build (even if
  `FOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON` is also enabled for `ff_hybrid_demo`).
- In native TensorRT mode `--depth-model` accepts an `.onnx` model (an engine is built on first
  use and cached next to the model as `<model-stem>.engine`; later paths deserialize the cache) or a
  pre-built `.engine`/`.trt`/`.plan` file. TensorRT 11 networks are strongly typed and execute
  in the ONNX graph's precision; the validated models use pure FP32 graphs (see below), fixed
  spatial ONNX input dimensions, and profile the dynamic batch axis to batch 1. Engine building
  is a one-time cost of seconds (DA V2) to several minutes (FoundationStereo) on an A6000; the
  builder workspace limits are 4 GiB (DA V2), 16 GiB (FoundationStereo), and 1 GiB (DA3's
  existing backend).
- The pinned commits in the table above include the native TensorRT backend options in both
  sibling depth libraries.

## Model contracts

Model weights and exported ONNX files are **not bundled or downloaded by this repository**.
Pass local model paths with `--depth-model`.

### Depth Anything V2 (`da2`)

- Export contract: `Depth-Anything-V2-Metric-{Indoor,Outdoor}-Small` exported with the
  [neuriplo-tasks DA V2 exporter](https://github.com/neuriplo/neuriplo-tasks/tree/main/export/depth_estimation/depth_anything_v2)
  (input `pixel_values` `[1,3,H,W]`, output `predicted_depth` `[1,H,W]`, depth already in
  metres).
- Preprocessing: BGR→RGB, direct resize to the model input (fixed export dimensions, otherwise
  518×518), `[0,1]` + ImageNet normalization; output resized back with cubic interpolation.
  The native TensorRT external build requires fixed spatial input dimensions (the standard
  518×518 export satisfies this).
- Model license: DA V2 Small metric checkpoints are Apache-2.0; weights are not bundled.

### Depth Anything V3 (`da3`)

- Export contract: `DA3Metric-Large` (`depth-anything/DA3METRIC-LARGE`, Apache-2.0) exported
  with the [Depth Anything 3 C++ export tool](https://github.com/olibartfast/cpp-inference-lab/tree/main/case-studies/depth-anything-3)
  as a single-input `image` ONNX graph and raw canonical depth output `depth`; the same
  pre/postprocessing contract is implemented by
  [neuriplo-tasks depth_estimation](https://github.com/neuriplo/neuriplo-tasks/tree/main/include/neuriplo/tasks/depth_estimation).
  This runtime expects the **metric** export, not a relative DA3 checkpoint.
- Preprocessing: BGR→RGB, `[0,1]` + ImageNet normalization. Fixed-shape exports use their
  exported input dimensions; dynamic spatial inputs use longest side `--depth-process-res`
  (default 504), resized with aspect ratio preserved and dimensions rounded to the nearest
  multiple of 14 (ties round up, matching the DA3 C++ implementation). The native TensorRT
  external build requires a fixed-shape export (the existing DA3 backend sets no optimization
  profile).
- Metric scaling: `depth_m = raw * focal_px_at_model_input / 300`, where
  `focal_px_at_model_input = 0.5 * (fx * input_w / frame_w + fy * input_h / frame_h)`. Output is
  resized back to the frame with linear interpolation.
- Nested any-view DA3 variants are not supported by this runtime.

### FoundationStereo (`foundationstereo`)

- Export contract: stereo ONNX from [NVlabs/FoundationStereo](https://github.com/NVlabs/FoundationStereo)
  (`scripts/make_onnx.py`; ViT-L `23-51-11` checkpoint). The upstream README ONNX command is
  `XFORMERS_DISABLED=1 python scripts/make_onnx.py ... --height 448 --width 672 --valid_iters 20`
  (opset 16), with a single fixed-shape forward pass (`test_mode=True`, `hiera=0`).
  `valid_iters` is baked into the graph: upstream `make_onnx.py`'s argparse default is 16 while
  the README example uses 20; the external wrapper exporter in
  `case-studies/foundation-stereo/scripts/export_onnx.py` defaults to 20 and accepts
  `--valid-iters`. The recorded A6000 validation exported with `--valid_iters 16`. Inputs are
  `left` and `right` RGB float32 tensors `[1,3,H,W]` in `[0,255]` with fixed spatial
  dimensions; output `disp` is disparity in pixels at model resolution.
- Preprocessing: matches upstream `scripts/run_demo_tensorrt.py` — direct resize of both
  rectified images to the exported fixed input size, BGR→RGB, float32 `[0,255]`, no ImageNet
  normalization. Depth is computed as `fx_at_model * baseline_m / disparity_px`, with
  non-finite or `disparity_px <= --min-disparity` pixels set to `0`; the depth map is resized
  back to the frame.
- FoundationStereo is **stereo only**: it requires rectified/undistorted left/right images with
  horizontal epipolar lines and a positive stereo baseline. The left image is the reference
  view; do **not** swap left and right. Use `--baseline-m` (KITTI 0.54 m, Spring 0.065 m, DROID
  camera metadata ~0.12 m). It is not applicable to Aria, Panoptic, or arbitrary monocular
  videos. Upstream's `--hiera 1` hierarchical mode and `--scale` demo preprocessing are not
  implemented by this fixed-shape runtime; choose the export/image resolution accordingly.
  In the default ONNX build, `--depth-device tensorrt` selects ONNX Runtime's TensorRT execution
  provider on the ONNX graph. In the native TensorRT external build, FoundationStereo runs on its
  own TensorRT 11 engine: `.onnx` builds and caches `<model-stem>.engine`, or a pre-built
  `.engine`/`.trt`/`.plan` is loaded directly; the engine is FP32 strongly typed with a 16 GiB
  builder workspace and profiles a dynamic batch axis to 1. Because TensorRT 11 has no kernel
  for the FP16 Conv3D recorded by the upstream mixed-precision (`autocast`) ONNX export on the
  A6000, the FoundationStereo ONNX for native TensorRT mode must be exported pure FP32 with
  `case-studies/foundation-stereo/scripts/export_onnx.py --fp32` (the default ONNX Runtime
  export remains the upstream mixed-precision graph).
- Model license: upstream FoundationStereo code/weights are under NVIDIA's license; weights are
  not bundled. A commercial TAO variant exists upstream, but is not included here.

### Native TensorRT engines (external TRT mode)

In the `FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON` build all three models follow the same engine
lifecycle implemented by the fetched libraries:

- At runtime `--depth-model` may be a `.onnx` file or an `.engine`/`.trt`/`.plan` file. For an
  `.onnx` path the library parses the graph, builds a strongly typed FP32 TensorRT 11 engine,
  serializes it next to the model as `<model-stem>.engine`, and reuses that cache on subsequent
  runs (delete the `.engine` file to force a rebuild).
- Model contracts are unchanged: DA V2 `pixel_values` `[1,3,518,518]` → `predicted_depth`
  (metres); DA3 `image` `[1,3,504,504]` → raw depth (metric scaling unchanged); FoundationStereo
  `left`/`right` `[1,3,448,672]` → `disp` px. Pre/postprocessing is identical to the ONNX
  Runtime path. All three graphs must be pure FP32 for the strongly typed builder: the standard
  DA V2 and DA3 exports are FP32; FoundationStereo must be exported with
  `case-studies/foundation-stereo/scripts/export_onnx.py --fp32` instead of the upstream
  mixed-precision (`autocast`) graph.
- `--depth-device` must be `tensorrt`; the TensorRT libraries must be resolvable at runtime
  (the build propagates the TensorRT library directory to rpath; CUDA runtime libraries may need
  `LD_LIBRARY_PATH`).

## CLI examples

Single pair with runtime DA V3 metric depth:

```bash
ff_demo --weights foundationflow_v1.safetensors \
  --image1 frame1.png --image2 frame2.png --intrinsics K.txt --out-dir out \
  --device cuda --depth-backend da3 --depth-device cuda \
  --depth-model /models/da3metric-large-504.onnx \
  --save-depth-out out_depth
```

Runtime DA V2 metric depth:

```bash
ff_demo --weights foundationflow_v1.safetensors \
  --image1 frame1.png --image2 frame2.png --intrinsics K.txt --out-dir out \
  --device cuda --depth-backend da2 --depth-device cuda \
  --depth-model /models/depth-anything-v2-metric-indoor-small.onnx
```

Runtime FoundationStereo depth:

```bash
ff_demo --weights foundationflow_v1.safetensors \
  --image1 left1.png --image2 left2.png --intrinsics K.txt --out-dir out \
  --device cuda --depth-backend foundationstereo --depth-device cuda \
  --depth-model /models/foundationstereo-448x672.onnx \
  --right1 right1.png --right2 right2.png --baseline-m 0.54 --min-disparity 0.5
```

Batch jobs keep the original 7-column TSV format for `precomputed`, `da2`, and `da3`. Neural
backends ignore the `depth1`/`depth2` columns (use `-` as placeholders when writing new job
lists). `foundationstereo` requires two optional trailing columns `right1 right2`; build them
for prepared frame directories with:

```bash
python3 scripts/build_long_jobs.py --inputs-root inputs --out-dir jobs --stereo-columns
ff_batch --weights foundationflow_v1.safetensors --jobs jobs/jobs_kitti.tsv \
  --out-root outputs --device cuda \
  --depth-backend foundationstereo --depth-device cuda \
  --depth-model /models/foundationstereo-448x672.onnx --baseline-m 0.54
```

`--save-depth-out DIR` writes the computed `depth1.npy`/`depth2.npy` maps for inspection or for
a later `precomputed` run. `ff_batch` logs `DEPTH <job> depth_ms <ms>` in addition to the unchanged
`JOB <job> inference_ms <ms>` lines.

## Scope and validation status

The existing 30-second showcase video and its evidence were rendered with the offline Depth
Anything V2 Metric Small Python prep described in `docs/showcase.md`. They have **not** been
re-rendered with the runtime depth backends yet; switching the showcase to DA3 or
FoundationStereo requires model weights and a new bounded GPU run. Until then, the existing
showcase remains an implementation-parity/latency demonstration and does not claim official
FoundationFlow Appendix C accuracy.

Local validation uses:

- `ctest --test-dir build-depth --output-on-failure` — 36 C++ tests including depth backend
  parsing, DA3 input geometry/focal scaling, stereo disparity conversion, and config validation.
- `ctest --test-dir build-external-depth --output-on-failure` — the same unit suite built with
  `FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON`; the fixed-commit FetchContent mode built and passed
  locally against ONNX Runtime 1.28.0 and 1.21.0, and the configured commits resolved to the
  exact SHAs in the table above.
- `tests/parity/depth_runtime_smoke.py` — generates tiny synthetic ONNX models (no network) and
  runs `ff_demo`/`ff_batch` through `da2`, `da3`, and `foundationstereo`, checking the expected
  metric depth scaling and finite scene-flow outputs. Passed for both the inline and external
  builds.
- External-mode real-model local CPU checks (2026-12-29): DA2 Metric Indoor Small matched Python
  ONNX Runtime to max 1.06e-5 m and the inline C++ depth to 0.0 m; DA3Metric-Large matched
  Python to max 1.54e-5 m and the inline C++ depth to max 5.96e-6 m / mean 6.4e-8 m. Evidence:
  `evidence/depth_runtime/external_fetchcontent.log`. FoundationStereo was exercised with the
  synthetic stereo model in the external mode; no real FoundationStereo ONNX was retained
  locally after the temporary cloud A6000 host was closed, so no new real FoundationStereo CPU
  comparison was run for this external-mode record.
- `tests/parity/depth_da2_real_check.py` — optional real Depth Anything V2 metric ONNX check
  comparing C++ runtime depth against Python ONNX Runtime (local CPU run on a real 320x180
  resize: max abs diff 1.36e-5 m; evidence `evidence/depth_runtime/real_models_local.log`).
- `tests/parity/depth_da3_real_check.py` — optional real `DA3Metric-Large` ONNX check comparing
  C++ runtime depth against Python ONNX Runtime preprocessing/scaling (local CPU run on the
  1280x720 demo pair: max abs diff 1.31e-5 m; evidence `evidence/depth_runtime/real_models_local.log`).
- `tests/parity/depth_foundationstereo_real_check.py` — optional real FoundationStereo ONNX
  disparity-to-depth check against a Python ONNX Runtime reference.

Real-model validation (local CPU 2026-12-28 plus temporary cloud A6000 GPU 2026-12-28/29):

- DA V2 Metric Indoor Small ONNX (518x518, exported from the real Hugging Face checkpoint):
  CPU C++ depth matched Python ONNX Runtime to max 1.36e-5 m on a real 320x180 pair; GPU
  `--depth-device cuda` matched CPU Python reference to max 0.0105 m / mean 2.5e-4 m
  (cross-provider CUDA vs CPU, threshold 0.05 m); scene-flow outputs finite.
- DA3Metric-Large ONNX (fixed 504x504): CPU C++ depth matched Python to max 1.31e-5 m on the
  1280x720 demo pair; GPU run matched CPU Python reference to max 0.0020 m / mean 6.3e-5 m;
  scene-flow outputs finite.
- FoundationStereo official ViT-L `23-51-11` checkpoint (`model_best_bp2.pth`, SHA-256
  `60e79b...c5f1`) exported to 448x672 ONNX on the A6000: C++ GPU run produced finite
  `ff_demo` and `ff_batch` outputs and depth maps in range 0.347–1.146 m. Versus CPU ONNX
  Runtime reference: mean abs depth diff 3.0e-4 m, with a localized max outlier of 0.335 m
  at one/few pixels (cross-provider CUDA vs CPU caveat); ONNX-vs-PyTorch disparity mean diff
  0.0043 px, p99 0.018 px, max 2.28 px outlier. The temporary cloud A6000 host was deleted after
  copying evidence; scripts and logs are in `evidence/depth_runtime/real_models_local.log`
  and `evidence/depth_runtime/real_models_gpu/`.

Native TensorRT 11 engine validation (ephemeral Brev RTX A6000, driver 595.91.07, CUDA 13.3,
TensorRT 11.2.1.2; evidence `evidence/depth_runtime/trt_backends/`):

- The fetched DA V2 and FoundationStereo libraries built and passed unit tests with their native
  TensorRT backends and `-Werror`; FoundationFlow's external native-TensorRT build
  (`FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON`) passed 36/36 unit tests and ran `ff_demo` with
  `--depth-device tensorrt` for `da2`, `da3`, and `foundationstereo` with real weights; all
  scene-flow outputs were finite.
- DA V2 Metric Indoor Small (518×518): fresh engine build + frame 1 28.9 s (161 MB cached
  engine), cached-engine inference 0.75–0.79 s; depth parity vs Python ONNX Runtime CPU max
  0.008428 m / mean 0.0003516 m on frame 1 and max 0.00694 m / mean 0.000317 m on frame 2;
  repeat difference 0.0.
- FoundationStereo FP32 (448×672): fresh engine build 8m35s and 12.9 GiB max RSS (2.27 GB
  engine), cached inference 4.9–5.7 s; parity vs Python ONNX Runtime CPU max 0.0101 m / mean
  3.05e-5 m with 0 non-zero mismatch pixels; repeat difference 0.0. The upstream
  mixed-precision (`autocast`) ONNX contains an FP16 Conv3D that TensorRT 11 strongly typed
  could not instantiate on the A6000; native TensorRT mode requires the pure-FP32 export
  (`case-studies/foundation-stereo/scripts/export_onnx.py --fp32`).
- DA3Metric-Large (fixed 504×504, existing DA3 TensorRT backend): fresh engine build + 2-frame
  run in 1m05s (1.47 GB engine), depth estimate 116 ms, parity max 0.0063 m / mean 1.1e-4 m.
  The old local DA3 ONNX contained a stale conditional `Squeeze` (`If`) node rejected by the
  TensorRT parser; a shape-specialized equivalent (dead branch replaced by `Identity`, output
  shape normalized to `[1,504,504]`) was used. No DA3 C++ change was required.
- The native TensorRT build rejects `--depth-device cpu` with a clear error; `--depth-device
  tensorrt` is required. The ephemeral Brev instance was deleted after copying evidence and
  `brev ls` is empty. The external FetchContent pins now reference the native-TensorRT sibling
  commits (`db01b58` / `fe39e25`).
