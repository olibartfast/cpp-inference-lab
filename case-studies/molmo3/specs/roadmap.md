# Roadmap — Molmo3 C++ Inference

Status values: `idea` · `planned` · `in progress` · `done` · `blocked` · `deferred`

## Phase 0 — Track the case study and pin the upstream snapshot

- **Status:** done (2026-12-31)
- **Outcome:** registered Molmo3 case study, pinned upstream revisions, a contract snapshot with explicit unknowns, and an honest tracking-only status in the root catalog and registry.
- **Evidence:** [scoping validation](2026-12-31-scoping/validation.md), [sources](2026-12-31-scoping/sources.md), `registry.yaml`, root `README.md`.
- **Gate:** PASS — registry and catalog checks pass; no implementation, parity, accuracy or performance claim was made.

## Phase 1 — Select one bounded slice and reference oracle

- **Status:** planned
- **Outcome:** choose one checkpoint (4B or 8B) and one task slice, define its exact input/output contract and freeze a reproducible upstream fixture (input hashes, tokenizer/processor tensors, generated tokens and raw grounding outputs where applicable).
- **Spec:** create a new dated packet with requirements, plan and validation before starting.
- **Gate:** maintainer selects the slice and accepts its scope, reference fixture, predeclared tolerances and asset/license plan.

## Phase 2 — Prove an export and runtime boundary

- **Status:** planned (blocked by Phase 1)
- **Outcome:** determine how the selected slice's vision tower/connector, language model and grounding/mask heads can be represented and executed (for example ONNX/TensorRT subgraphs, LibTorch C++ or custom kernels), recording export failures and unsupported operations.
- **Gate:** a bounded spike shows the selected slice is technically feasible on the declared hardware and memory budget, or records why it is blocked/deferred.

## Phase 3 — C++ preprocessing, model execution and parity

- **Status:** planned (blocked by Phase 2)
- **Outcome:** native C++ inference path with model-free preprocessing/postprocessing tests and stage-wise parity against the pinned upstream reference.
- **Gate:** declared numerical and task-output tolerances pass on the frozen fixture; no tolerance weakening without independent reference justification.

## Phase 4 — Runtime measurements and quality checks

- **Status:** planned (blocked by Phase 3)
- **Outcome:** warmed/cold timing, memory and, if in scope, task-quality measurements on stated hardware, shapes and precision, separated from correctness claims.
- **Gate:** reproducibility commands and evidence recorded.

## Phase 5 — Integration candidate

- **Status:** planned (blocked by Phase 4)
- **Outcome:** smallest platform-facing contract and runtime assets if a candidate is justified; product code belongs in `neuriplo-tasks`.
- **Gate:** lab validation evidence reviewed; no automatic promotion.

## Deferred / revisit

- 8B checkpoint, video and multi-image paths, full chat generation, all grounding types, quantization, GPU backend selection and product integration are out of scope until a Phase 1 packet selects them.
