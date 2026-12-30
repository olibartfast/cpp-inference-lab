# Plan — Native TensorRT Backends for Fetched Depth Model Libraries

Spec: `specs/2026-12-29-tensorrt-depth-backends/requirements.md`

Status: **complete — verified 2026-12-29.** All steps completed; the bounded Brev A6000 run
built real DA V2, FoundationStereo, and DA3 TensorRT engines, matched Python ONNX Runtime
references within the recorded tolerances, copied evidence to
`evidence/depth_runtime/trt_backends/`, and deleted the instance. With user authorization the
sibling libraries were committed and pushed (`db01b58`, `fe39e25`), FoundationFlow FetchContent
pins were refreshed, and the external FetchContent configure was re-verified locally.

## Steps

1. **Scope and inventory**
   - confirm each fetched depth repository's backend gap (DA3 has TensorRT 11; DA V2 and
     FoundationStereo have ONNX Runtime only);
   - record local model/asset availability and the Brev provisioning runbook (TensorRT
     11.2.1.2, CUDA 13.3) from the proven DA3 gate and prior depth validation scripts.
2. **DA V2 TensorRT backend (`depth-anything-v2-cpp-inference`)**
   - `DEPTHANYTHINGV2_USE_TENSORRT` CMake option with TensorRT 11 pin, pre-staged root, and
     auto-download fallback matching DA3; reject ONNX Runtime + TensorRT together;
   - engine build/cache/load, CUDA buffers/stream, dynamic-batch profile, FP32 outputs;
   - `compiled_with_tensorrt()`, tests, CLI help, README.
3. **FoundationStereo TensorRT backend (`foundation-stereo-cpp-inference`)**
   - same CMake option/engine plumbing (`FOUNDATIONSTEREO_USE_TENSORRT`) with `left`/`right`
     inputs and `disp` output;
   - tests, CLI help, README.
4. **FoundationFlow integration**
   - `FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON` in `cmake/Dependencies.cmake` for external mode
     with pre-staged `FOUNDATIONFLOW_TENSORRT_ROOTDIR`; pass backend options to the three
     fetched libraries; TRT rpath/link propagation;
   - `DepthFrontend` device validation for the native TRT external build; docs/notices;
     refresh FetchContent pins after sibling commits.
5. **Local checks**
   - helper/ORT builds and unit tests for both sibling repos (`-Werror`);
   - TRT-mode static-library compile against staged TensorRT 11 headers;
   - FoundationFlow scaffold/harness/unit tests plus external TRT configure/build with CPU
     LibTorch and staged headers.
6. **Ephemeral Brev GPU validation**
   - provision one A6000 instance with CUDA 13.3 + TensorRT 11.2.1.2;
   - build DA V2/FoundationStereo TRT apps and run real models (DA2 real ONNX, FS official
     checkout/checkpoint export, DA3 existing backend compile check);
   - run parity checks against the Python ORT reference; capture logs, parity JSON, timings,
     peak memory, model hashes, environment metadata;
   - copy artifacts into `evidence/depth_runtime/trt_backends/` and delete the instance
     immediately; verify `brev ls`.
7. **Parent gate**
   - audit every edited repo diff (`git status`, `git diff --stat`), verify claims, update
     `validation.md`, `specs/waves/current.md`, `specs/roadmap.md`, and packet status.

## Risks / blockers

- TensorRT 11.2.1.2 tarball and CUDA 13.3 toolkit must be downloadable on the ephemeral host.
- FoundationStereo ONNX is not retained locally; it must be re-exported from the official
  `23-51-11` checkpoint on the GPU instance (download + PyTorch export time).
- FoundationStereo's ViT-L graph is heavy; TRT engine build may take minutes and >10 GB VRAM;
  A6000 48 GB is the safe target.
- Sibling repository pushes required explicit user authorization (granted 2026-12-29); their
  commits are now pushed and the pins are refreshed.
