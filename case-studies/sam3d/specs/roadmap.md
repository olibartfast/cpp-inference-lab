# Roadmap — SAM 3D C++ Inference

Status values: `idea` · `planned` · `in progress` · `done` · `blocked` · `deferred`

## Phase 0 — Track the case study and pin the upstream snapshot

- **Status:** done (2027-01-02)
- **Outcome:** registered the SAM 3D case study covering SAM 3D Objects and SAM 3D Body, pinned both code repositories, all three gated checkpoint repositories and the MHR dependency, recorded the contract snapshot, license/access boundary and explicit unknowns, and added an honest tracking-only status in the root catalog and registry.
- **Evidence:** [scoping validation](2027-01-02-scoping/validation.md), [sources](2027-01-02-scoping/sources.md), `registry.yaml`, root `README.md`.
- **Gate:** PASS — registry and catalog checks pass; no implementation, parity, accuracy or performance claim was made.

## Phase 1 — License/access boundary and bounded first slice

- **Status:** planned
- **Outcome:** record whether the SAM License and gated checkpoint terms permit the intended lab/research use, choose one subfamily (SAM 3D Objects or SAM 3D Body) and one bounded slice (for example one masked object with fixed image/mask/seed, or one person crop with explicit box and camera intrinsics), and freeze an independent upstream reference fixture with input hashes, model-input tensors and raw output artifacts (mesh/Gaussian splat or MHR vertices/keypoints/parameters).
- **Spec:** create a new dated packet with requirements, plan and validation before starting.
- **Gate:** maintainer accepts the license/access boundary, subfamily, first slice, reference fixture, predeclared tolerances and asset plan.

## Phase 2 — Prove an export and runtime boundary

- **Status:** planned (blocked by Phase 1)
- **Outcome:** determine how the selected pipeline can execute natively (for example ONNX/TensorRT subgraphs, LibTorch C++ or custom kernels), recording dynamic-shape, sparse/diffusion ops, 3D decoding/skinning and memory limits.
- **Gate:** a bounded spike shows the selected slice is technically feasible on the declared GPU/memory budget, or records why it is blocked/deferred.

## Phase 3 — C++ preprocessing, model execution and parity

- **Status:** planned (blocked by Phase 2)
- **Outcome:** native C++ inference path with model-free preprocessing/geometry tests (mask merge/crop/pad/resize, box affine, camera intrinsics, MHR70 mapping) and stage-wise parity against the pinned upstream reference.
- **Gate:** declared numerical and task-output tolerances pass on the frozen fixture; no tolerance weakening without independent reference justification.

## Phase 4 — Runtime measurements and quality checks

- **Status:** planned (blocked by Phase 3)
- **Outcome:** warmed/cold timing, GPU memory and, if in scope, object or human reconstruction quality on stated hardware, input shape, precision and method, separated from correctness claims.
- **Gate:** reproducibility commands and evidence recorded.

## Phase 5 — Integration candidate

- **Status:** planned (blocked by Phase 4 and license review)
- **Outcome:** smallest platform-facing contract and runtime assets if the license and evidence justify a candidate; product code belongs in `neuriplo-tasks`.
- **Gate:** lab validation evidence and license decision reviewed; no automatic promotion.

## Deferred / revisit

- Both subfamilies in one slice, multi-object scene composition, texture baking, mesh postprocessing, layout post-optimization, prompt/hand-refinement loops, training, quantization, CPU backend selection and product integration are out of scope until a later packet selects them.
