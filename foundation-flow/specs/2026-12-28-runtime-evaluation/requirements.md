# Requirements — Runtime Evaluation and Scaffold

Spec: `specs/2026-12-28-runtime-evaluation/requirements.md` · Date: 2026-12-28
Roadmap: initial evaluation · Branch: `main` (inline maintainer) · **Status: complete (closed 2026-12-29;
see `validation.md` checks 1-8)**

## Methodology

- **Primary:** Demonstration-Driven Development against official upstream PyTorch outputs.
- **Supporting:** TDD for specifiable C++ pre/post-processing and contracts; lightweight SDD
  through this packet and `validation.md`. See `docs/methodology.md`.

## Goal

Produce a buildable C++ foundation and enough official upstream reference evidence to decide the
inference runtime/export boundary before any parallel writer work begins.

## In scope

- [R-1] **Project constitution and contract:** `specs/{mission,tech-stack,roadmap}.md` and
  `docs/pipeline-contract.md` record upstream inputs, outputs, preprocessing, postprocessing,
  graph boundaries under consideration, and unresolved runtime decisions.
- [R-2] **Build scaffold:** C++20 CMake project with presets, warnings, sanitizer option,
  OpenCV and GoogleTest integration, static library target, and CTest unit tests.
- [R-3] **Core preprocessing parity:** replicate padding to a multiple of 16, BGR→RGB swap,
  ImageNet normalization, NCHW float layout, depth scaling into model units, preserving
  missing depth values, and cropping helpers.
- [R-4] **Core postprocessing parity:** projective-flow backprojection with the 10× depth-ratio
  clamp and `SceneFlowResult` decoding (`flow2d`, `inverse_depth_change`, `flow3d`, `depth2`)
  matching upstream scaling and crop behavior.
- [R-5] **Offline reference oracle:** script under `reference/` that runs official upstream
  FoundationFlow on an RGB-D pair, saves final outputs and selected stage tensors plus a
  manifest with commit/checkpoint hashes and shapes. Python is offline only.
- **Runtime/export evaluation:** compare a LibTorch C++ baseline with an ONNX
  Runtime/TensorRT hybrid (exported neural subgraphs + C++/CUDA loops and solvers) on the same
  demo-pair reference output; record latency and memory from a single bounded run. Any cloud GPU
  instance is closed immediately after the run and evidence copied locally.
- [R-7] **Final verification:** record exact build/test commands, evidence, runtime decision,
  assumptions, unresolved blockers, and update the project task plan.

## Out of scope

- Full recurrent decoder/kernel implementation (next phase, after the runtime gate).
- Producing real GPU parity numbers without the access-restricted checkpoint and a PyTorch/CUDA or cloud GPU
  environment.
- Training, dataset generation, or benchmark-suite accuracy evaluation.

## Acceptance criteria

- `cmake --preset default && cmake --build build && ctest --test-dir build --output-on-failure`
  passes locally for the scaffold and core tests.
- Unit tests pin replicate padding, normalization order, depth scaling, missing-depth
  preservation, backprojection scale, 10× clamp, crop-then-decode semantics, and invalid-input
  errors.
- Reference oracle script compiles under `python3 -m py_compile`; its real run is recorded as
  passed only when executed with upstream PyTorch and the checkpoint.
- `docs/pipeline-contract.md` clearly separates frozen upstream behavior from the frozen
  runtime/graph-boundary decision (LibTorch C++ baseline; ONNX Runtime hybrid compared and
  not selected).
- `validation.md` records actual commands/results, including the bounded ONNX Runtime hybrid
  comparison, and explicitly lists remaining limitations.
