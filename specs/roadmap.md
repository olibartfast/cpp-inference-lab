# Roadmap — FoundationFlow C++ Inference

Status values: `idea` · `planned` · `in progress` · `done` · `blocked` · `deferred`

## Wave 0 — Runtime/export spike, scaffold, and reference oracle
- **Status:** in progress
- **Owner:** coordinator (inline)
- **Outcome:** project constitution, pipeline contract, CMake scaffold, C++ preprocessing and
  postprocessing with unit tests, offline upstream reference oracle, and a recorded runtime
  decision from one complete FP32 reference/vs chosen runtime comparison.
- **Spec:** `specs/2026-12-28-runtime-spike/`
- **Gate:** clean build and unit tests locally; real upstream demo-pair reference run and
  runtime comparison evidence recorded; any Brev instance closed immediately.
- **Note:** the real checkpoint and PyTorch/CUDA environment are prerequisites for the GPU
  part of this gate and are not yet available in the local workspace.

## Wave 1 — Parallel implementation packages (after Wave 0 gate)
- **Status:** planned
- **Outcome:** offline graph exporter/parity checks (`deploy/**`, `tests/export/**`), native
  kernels and backend runner (`include/foundationflow/{kernels,backends}/**`,
  `src/{kernels,backends}/**`, focused unit tests), independent verifier fixtures/tests
  (`reference/**`, `tests/parity/**`, `tests/fixtures/**`, `evidence/**`), and the coordinator's
  core decoder/orchestration plus `ff_demo` CLI that produces the public `SceneFlowResult`.
- **Spec:** Wave 1 tasks T1-T4 in `specs/waves/current.md`; a dated packet will be added when
  the Wave 0 contract is frozen.
- **Gate:** parent audit of all worktree diffs, integrated build/unit/export checks, protected
  verifier fixtures, no weakened tolerances.

## Wave 2 — Integrated parity, performance, and GPU validation
- **Status:** planned
- **Outcome:** fresh verifier checks stage-wise and end-to-end parity on the integrated tree;
  one bounded ephemeral Brev GPU run records latency and peak memory; evidence copied locally
  and instance closed.
- **Spec:** Wave 2 task T5 in `specs/waves/current.md` and the active feature packet.
- **Gate:** parent reruns authoritative checks, reviews evidence, and cleans up worktrees.

## Deferred / revisit

- **BF16 runtime tier:** add after FP32 parity, against a BF16 PyTorch reference with separate
  tolerances.
- **TensorRT optimization:** only if the Wave 0 runtime decision selects it or the hybrid path
  proves viable; engine builds must be bounded on ephemeral GPU instances.
- **Statistical benchmark accuracy (EDD):** add only if work moves beyond port parity to
  evaluating or changing accuracy across KITTI, Spring, ADT-Flow, Dynamic Replica, Panoptic
  Studio, or DROID-Flow.
- **Depth estimation/capture front end:** out of scope until the core RGB-D scene-flow engine
  passes parity.
