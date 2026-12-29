# Roadmap — FoundationFlow C++ Inference

Status values: `idea` · `planned` · `in progress` · `done` · `blocked` · `deferred`

## Wave 0 — Runtime/export spike, scaffold, and reference oracle
- **Status:** done (gate closed 2026-12-29)
- **Owner:** coordinator (inline)
- **Outcome:** project constitution, pipeline contract, CMake scaffold, C++ preprocessing and
  postprocessing with unit tests, offline upstream reference oracle, and a recorded runtime
  decision from one complete FP32 reference-vs-chosen-runtime comparison.
- **Spec:** `specs/2026-12-28-runtime-spike/`
- **Gate:** PASS — clean local build/unit/sanitizer checks; real upstream demo-pair reference
  fixture (`tests/fixtures/demo_640_fp32`, CPU FP32); runtime decision recorded in
  `docs/pipeline-contract.md` §5 and `specs/tech-stack.md`; C++ LibTorch parity and
  latency/memory comparison evidence recorded; all ephemeral Brev instances deleted
  (`brev ls` empty).
- **Decision:** LibTorch C++ baseline selected as core runtime after a bounded ONNX Runtime
  hybrid prototype (exported encoder/update/mask subgraphs + C++/CUDA loops) was compared on
  the demo pair: hybrid 3829 ms vs baseline 927 ms, host RSS 3019 vs 1720 MiB, GPU peak 6842
  vs 4194 MiB, both matching the golden fixture; full-model ONNX export remains blocked by
  `aten::linalg_solve_ex`. Evidence: `evidence/wave0/onnx_export_feasibility.log`,
  `evidence/wave0/hybrid_comparison/`, V-8 in validation.md. Optional ONNX Runtime depth
  pre-stage remains separate and unchanged.
- **Evidence:** `specs/2026-12-28-runtime-spike/validation.md`, `evidence/showcase/`,
  `evidence/sequence_showcase/`, `docs/benchmarks.md`.

## Wave 1 — Parallel implementation packages (after Wave 0 gate)
- **Status:** planned (re-scoped after the Wave 0 LibTorch decision)
- **Outcome:** with the LibTorch C++ core selected, the recurrent engine, decoder, solver/fusion
  port, and `ff_demo`/`ff_batch` CLIs already exist inline; the Wave 0-era ONNX/TensorRT
  export/native-kernel worker split (T1/T2) is deferred/superseded. Remaining verification,
  optional depth/runtime hardening, and any new implementation packages require a new dated
  packet to define scope before worktree writers launch.
- **Spec:** Wave 1 tasks T1-T4 in `specs/waves/current.md` remain pending for re-scoping; do
  not launch them as originally drafted.
- **Gate:** parent audit of all worktree diffs, integrated build/unit/export checks, protected
  verifier fixtures, no weakened tolerances.

## Wave 2 — Integrated parity, performance, and GPU validation
- **Status:** planned (partially anticipated by inline Wave 0 LibTorch evidence; formal
  worktree verifier pass awaits a new packet)
- **Outcome:** fresh verifier checks stage-wise and end-to-end parity on the integrated tree;
  one bounded ephemeral Brev GPU run records latency and peak memory; evidence copied locally
  and instance closed.
- **Spec:** Wave 2 task T5 in `specs/waves/current.md` and the active feature packet.
- **Gate:** parent reruns authoritative checks, reviews evidence, and cleans up worktrees.

## Deferred / revisit

- **BF16 runtime tier:** add after FP32 parity, against a BF16 PyTorch reference with separate
  tolerances.
- **ONNX Runtime/TensorRT core hybrid and TensorRT optimization:** ONNX Runtime hybrid
  prototype was benchmarked and was 4.13× slower/heavier than LibTorch C++ (see validation
  V-8); TensorRT provider libraries were not installed, so TensorRT optimization remains
  deferred. Revisit only with a new dated packet and bounded ephemeral GPU engine-build
  runbook.
- **Statistical benchmark accuracy (EDD):** add only if work moves beyond port parity to
  evaluating or changing accuracy across KITTI, Spring, ADT-Flow, Dynamic Replica, Panoptic
  Studio, or DROID-Flow.
- **Depth estimation/capture front end:** out of scope until the core RGB-D scene-flow engine
  passes parity.
