# Roadmap — CoWTracker2 C++ Inference

Status values: `idea` · `planned` · `in progress` · `done` · `blocked` · `deferred`

## Phase 0 — Track the case study and pin the upstream snapshot

- **Status:** done (2026-12-31)
- **Outcome:** registered CoWTracker2 case study, pinned repository/model/checkpoint revisions, recorded contract snapshot, license boundary and explicit unknowns, and added an honest tracking-only status in the root catalog and registry.
- **Evidence:** [scoping validation](2026-12-31-scoping/validation.md), [sources](2026-12-31-scoping/sources.md), `registry.yaml`, root `README.md`.
- **Gate:** PASS — registry and catalog checks pass; no implementation, parity, accuracy or performance claim was made.

## Phase 1 — License boundary and bounded first slice

- **Status:** planned
- **Outcome:** record whether the FAIR Noncommercial Research License permits the intended lab/research use, choose one bounded short-clip sparse-tracking slice (fixed frame count/resolution and a small query set), and freeze an independent upstream reference fixture with input hashes, model-input tensors and raw `tracks` / `vis` / `conf` / `motion` outputs.
- **Spec:** create a new dated packet with requirements, plan and validation before starting.
- **Gate:** maintainer accepts the license boundary, first slice, reference fixture, predeclared tolerances and asset plan.

## Phase 2 — Prove an export and runtime boundary

- **Status:** planned (blocked by Phase 1)
- **Outcome:** determine how the VGGT-Omega aggregator, DPT/ResNet feature heads and point-time refiner can execute natively (for example ONNX/TensorRT subgraphs, LibTorch C++ or custom kernels), recording dynamic-shape, `grid_sample`, attention and memory limits.
- **Gate:** a bounded spike shows the selected slice is technically feasible on the declared GPU/memory budget, or records why it is blocked/deferred.

## Phase 3 — C++ preprocessing, model execution and parity

- **Status:** planned (blocked by Phase 2)
- **Outcome:** native C++ inference path with model-free resize/coordinate/support-point tests and stage-wise parity against the pinned upstream reference.
- **Gate:** declared numerical and task-output tolerances pass on the frozen fixture; no tolerance weakening without independent reference justification.

## Phase 4 — Runtime measurements and quality checks

- **Status:** planned (blocked by Phase 3)
- **Outcome:** warmed/cold timing, GPU memory and, if in scope, TAP-Vid/motion-state quality on stated hardware, clip length, point count and precision, separated from correctness claims.
- **Gate:** reproducibility commands and evidence recorded.

## Phase 5 — Integration candidate

- **Status:** planned (blocked by Phase 4 and license review)
- **Outcome:** smallest platform-facing contract and runtime assets if the license and evidence justify a candidate; product code belongs in `neuriplo-tasks`.
- **Gate:** lab validation evidence and license decision reviewed; no automatic promotion.

## Deferred / revisit

- Long-video windowing, masked grids, arbitrary point counts, quantization, CPU backend selection, downstream 3D lifting/camera bundle adjustment and product integration are out of scope until a later packet selects them.
