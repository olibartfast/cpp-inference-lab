# Roadmap — Perception Models C++ Inference

Status values: `idea` · `planned` · `in progress` · `done` · `blocked` · `deferred`

## Phase 0 — Track the case study and pin the upstream snapshot

- **Status:** done (2026-12-31)
- **Outcome:** registered Perception Models case study, pinned the umbrella repository and representative checkpoints, recorded the umbrella/subfamily contract snapshot, license boundary and explicit unknowns, and added an honest tracking-only status in the root catalog and registry.
- **Evidence:** [scoping validation](2026-12-31-scoping/validation.md), [sources](2026-12-31-scoping/sources.md), `registry.yaml`, root `README.md`.
- **Gate:** PASS — registry and catalog checks pass; no implementation, parity, accuracy or performance claim was made.

## Phase 1 — Select one subfamily, license boundary and bounded slice

- **Status:** planned
- **Outcome:** choose one subfamily (PE core image/text embedding, PE spatial vision-only features, PE lang, PE audio-visual/A-Frame or PLM), resolve its code/checkpoint license terms, and freeze an independent upstream reference fixture with input/tokenizer hashes, preprocessed tensors and representative outputs.
- **Spec:** create a new dated packet with requirements, plan and validation before starting.
- **Gate:** maintainer accepts the subfamily, license boundary, first slice, reference fixture, predeclared tolerances and asset plan.

## Phase 2 — Prove an export and runtime boundary

- **Status:** planned (blocked by Phase 1)
- **Outcome:** determine how the selected slice's vision tower, text/tokenizer tower or decoder (and any pooling/projection) can execute natively, recording dynamic-shape, RoPE2D, attention-pool, tokenizer and export limits.
- **Gate:** a bounded spike shows the selected slice is technically feasible on the declared hardware/memory budget, or records why it is blocked/deferred.

## Phase 3 — C++ preprocessing, model execution and parity

- **Status:** planned (blocked by Phase 2)
- **Outcome:** native C++ inference path with model-free preprocessing/tokenizer tests and stage-wise parity against the pinned upstream reference.
- **Gate:** declared numerical and task-output tolerances pass on the frozen fixture; no tolerance weakening without independent reference justification.

## Phase 4 — Runtime measurements and quality checks

- **Status:** planned (blocked by Phase 3)
- **Outcome:** warmed/cold timing, memory and, if in scope, benchmark quality on stated hardware, input size, precision and method, separated from correctness claims.
- **Gate:** reproducibility commands and evidence recorded.

## Phase 5 — Integration candidate

- **Status:** planned (blocked by Phase 4 and license review)
- **Outcome:** smallest platform-facing contract and runtime assets if the license and evidence justify a candidate; product code belongs in `neuriplo-tasks`.
- **Gate:** lab validation evidence and license decision reviewed; no automatic promotion.

## Deferred / revisit

- Whole-umbrella support, audio-visual/A-Frame, PLM generation, 8B decoders, video decoding, quantization, CPU/GPU backend selection and product integration are out of scope until a later packet selects them.
