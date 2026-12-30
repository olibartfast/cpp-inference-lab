# Roadmap — FoundationFlow C++ Inference

Status values: `idea` · `planned` · `in progress` · `done` · `blocked` · `deferred`

## Phase 1 — Runtime evaluation, scaffold, and reference oracle
- **Status:** done (gate closed 2026-12-29)
- **Owner:** maintainer (inline)
- **Outcome:** project constitution, pipeline contract, CMake scaffold, C++ preprocessing and
  postprocessing with unit tests, offline upstream reference oracle, and a recorded runtime
  decision from one complete FP32 reference-vs-chosen-runtime comparison.
- **Spec:** `specs/2026-12-28-runtime-evaluation/`
- **Gate:** PASS — clean local build/unit/sanitizer checks; real upstream demo-pair reference
  fixture (`tests/fixtures/demo_640_fp32`, CPU FP32); runtime decision recorded in
  `docs/pipeline-contract.md` §5 and `specs/tech-stack.md`; C++ LibTorch parity and
  latency/memory comparison evidence recorded; all temporary cloud instances deleted.
- **Decision:** LibTorch C++ baseline selected as core runtime after a bounded ONNX Runtime
  hybrid prototype (exported encoder/update/mask subgraphs + C++/CUDA loops) was compared on
  the demo pair: hybrid 3829 ms vs baseline 927 ms, host RSS 3019 vs 1720 MiB, GPU peak 6842
  vs 4194 MiB, both matching the reference fixture; full-model ONNX export remains blocked by
  `aten::linalg_solve_ex`. Evidence: `evidence/runtime_comparison/onnx_export_feasibility.log`,
  `evidence/runtime_comparison/hybrid_comparison/`, validation record. Optional ONNX Runtime depth
  pre-stage remains separate and unchanged.
- **Evidence:** `specs/2026-12-28-runtime-evaluation/validation.md`, `evidence/showcase/`,
  `evidence/sequence_showcase/`, `docs/benchmarks.md`.

## Phase 2 — Parallel implementation packages (after initial evaluation)
- **Status:** planned (re-scoped after the LibTorch runtime decision)
- **Outcome:** with the LibTorch C++ core selected, the recurrent engine, decoder, solver/fusion
  port, and `ff_demo`/`ff_batch` CLIs already exist; the original ONNX/TensorRT
  export/native-kernel split is deferred/superseded. Remaining verification,
  optional depth/runtime hardening, and any new implementation packages require a new dated
  packet to define scope before parallel writers launch.
- **Spec:** remaining planned tasks in the project task plan are pending re-scoping; do
  not launch them as originally drafted.
- **Gate:** integration audit of all changes, build/unit/export checks, protected reference
  fixtures, no weakened tolerances.

## Phase 3 — Integrated verification, performance, and cloud GPU validation
- **Status:** planned (partially anticipated by initial LibTorch evidence; formal
  independent verification pass awaits a new plan)
- **Outcome:** independent checks verify stage-wise and end-to-end agreement on the integrated tree;
  one bounded temporary cloud GPU run records latency and peak memory; evidence copied locally
  and the instance is closed.
- **Spec:** verification tasks in the project task plan and the active feature packet.
- **Gate:** the maintainer reruns authoritative checks, reviews evidence, and cleans up temporary workspaces.

## Deferred / revisit

- **BF16 runtime tier:** add after FP32 parity, against a BF16 PyTorch reference with separate
  tolerances.
- **ONNX Runtime/TensorRT core hybrid and TensorRT optimization:** ONNX Runtime hybrid
  prototype was benchmarked and was 4.13× slower/heavier than LibTorch C++; TensorRT provider libraries were not installed, so TensorRT optimization remains
  deferred. Revisit only with a new dated plan and bounded temporary cloud GPU engine-build
  runbook. Native TensorRT 11 engines for the optional depth pre-stage are implemented in the
  fetched depth libraries under `specs/2026-12-29-tensorrt-depth-backends/`; the core
  scene-flow runtime remains LibTorch C++.
- **Statistical benchmark accuracy (EDD):** add only if work moves beyond port parity to
  evaluating or changing accuracy across KITTI, Spring, ADT-Flow, Dynamic Replica, Panoptic
  Studio, or DROID-Flow.
- **Depth estimation/capture front end:** out of scope until the core RGB-D scene-flow engine
  passes parity.
