# Requirements — Native TensorRT Backends for Fetched Depth Model Libraries

Spec: `specs/2026-12-29-tensorrt-depth-backends/requirements.md` · Date: 2026-12-29
Roadmap: Wave 1 (depth frontend hardening) · Branch: `main` (inline coordinator) ·
**Status: complete (verified 2026-12-29; see `validation.md`)**

## Methodology

- **Primary:** Demonstration-Driven Development — build real TensorRT engines from the pinned
  depth models and compare outputs against the Python ONNX Runtime reference with recorded
  tolerances, on an ephemeral Brev GPU.
- **Supporting:** TDD for the testable helpers/config validation in the fetched libraries;
  lightweight SDD through this packet and `validation.md`. See `docs/methodology.md`.

## Goal

The runtime depth frontends consume three fetched depth-model libraries
(`depthanythingv2_inference`, `da3_inference`, `foundationstereo_inference`). DA3 already ships
a native TensorRT 11 engine backend; the DA V2 and FoundationStereo libraries and the
FoundationFlow external FetchContent integration only expose ONNX Runtime providers (including
ONNX Runtime's TensorRT execution provider, never validated on GPU). Implement native TensorRT
engine backends for the fetched depth models where missing and wire them through FoundationFlow.

## In scope

- [R-1] **DA V2 TensorRT backend:** add a compile-time native TensorRT 11 backend to
  `olibartfast/depth-anything-v2-cpp-inference` (`DEPTHANYTHINGV2_USE_TENSORRT`), mirroring DA3's
  proven TensorRT backend: `.onnx` → build and cache `.engine` (or load `.engine`/`.trt`),
  FP32 strongly typed, fixed spatial shape, dynamic batch axis profiled to 1, clear errors,
  existing preprocessing/postprocessing untouched, unit tests and README updated.
- [R-2] **FoundationStereo TensorRT backend:** add the same compile-time native TensorRT 11
  backend to `olibartfast/foundation-stereo-cpp-inference`
  (`FOUNDATIONSTEREO_USE_TENSORRT`) with two input bindings (`left`, `right`) and one output
  (`disp`), preserving the existing stereopsis preprocessing and disparity→depth conversion.
- [R-3] **DA3 reference backend:** verify the existing `da3_inference` TensorRT 11 backend covers
  the fixed-shape metric model contract; no code change expected unless a defect is found.
- [R-4] **FoundationFlow integration:** add an explicit external-mode build option
  (`FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON`) that configures the fetched depth libraries with
  their native TensorRT backends, requires a pre-staged TensorRT root (no download), propagates
  TRT/CUDA link/rpath, validates the requested `--depth-device` for the compiled backend, and
  keeps the default ORT inline/external paths unchanged. Document the option, engine caching,
  and model requirements; refresh pinned FetchContent SHAs after sibling commits land.
- [R-5] **GPU validation and evidence:** one bounded ephemeral NVIDIA Brev run builds real
  TensorRT engines for the fetched depth models and checks parity against the Python ONNX
  Runtime reference using the existing `tests/parity/depth_*_real_check.py` contracts; copy
  logs, parity JSON, timings, peak memory, model hashes, and environment metadata into
  `evidence/`, then close the instance immediately (even on failure).
- [R-6] **Parent wave gate:** harness check, local build/unit/format checks, scope audit of
  every edited repo, packet `validation.md` updated, and wave plan updated only after the gate.

## Out of scope

- Core FoundationFlow scene-flow runtime changes (LibTorch baseline stays selected).
- BF16/FP16 precision tiers and accuracy benchmarking; FP32 parity only.
- Bundling or downloading model weights/engines into Git.
- Re-rendering the existing 30-second showcase with runtime depth models.
- Replacing ONNX Runtime's TensorRT execution provider in the inline frontend.

## Acceptance criteria

- Both fetched libraries build with `-Werror` in ONNX Runtime mode and TensorRT mode; local
  TensorRT-mode static-library compile succeeds against staged TensorRT headers; unit tests
  pass in the ONNX Runtime and helper-only configurations.
- Real-model TensorRT engine build, cached-engine reuse, and inference succeed for DA V2 and
  FoundationStereo (and the existing DA3 backend) on an ephemeral GPU; depth outputs match the
  Python ONNX Runtime reference within recorded tolerances, or any excess is recorded as an
  explicit limitation rather than hidden.
- FoundationFlow external TRT configuration compiles and runs `ff_demo`/unit tests on the
  integrated tree; default ORT builds and all existing tests are unchanged.
- Evidence copied locally; Brev instance deleted and `brev ls` empty; `validation.md` records
  commands, results, limits, and the ephemeral nature of the GPU run.
