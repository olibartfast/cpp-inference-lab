# Roadmap — DepthFusion C++ Inference

Status values: `idea` · `planned` · `in progress` · `done` · `blocked` · `deferred`

## Phase 0 — Track the case study and pin the upstream snapshot

- **Status:** done (2027-01-02)
- **Outcome:** registered the DepthFusion case study, pinned the upstream repository commit, paper and three Google Drive checkpoint links, recorded the Light/Base/Large configs and nuScenes LiDAR-camera/depth-map contract, documented the CUDA/spconv/TensorRT boundary and explicit unknowns, and added an honest tracking-only status in the root catalog and registry.
- **Evidence:** [scoping validation](2027-01-02-scoping/validation.md), [sources](2027-01-02-scoping/sources.md), `registry.yaml`, root `README.md`.
- **Gate:** PASS — registry and catalog checks pass; no implementation, parity, accuracy or performance claim was made.

## Phase 1 — Asset terms, variant and bounded first slice

- **Status:** planned
- **Outcome:** record whether checkpoint and nuScenes dataset terms permit the intended lab/research use, choose one variant (for example DepthFusion-Light) and one bounded nuScenes frame, and freeze an independent upstream reference fixture with hashes for images, LiDAR points, calibration, generated `gt_depth`, and raw outputs (preprocessed tensors, BEV features, raw head fields, decoded boxes/scores/labels). Resolve or patch the hard-coded absolute paths and broken README config/command paths without changing model semantics.
- **Spec:** create a new dated packet with requirements, plan and validation before starting.
- **Gate:** maintainer accepts the asset terms, variant, first slice, reference fixture, predeclared tolerances and fixture/asset plan.

## Phase 2 — Prove an export and runtime boundary

- **Status:** planned (blocked by Phase 1)
- **Outcome:** reproduce one upstream PyTorch/CUDA inference run on the pinned fixture, then determine how the selected slice can execute natively or be split, covering spconv voxelization and sparse convolution, the LiDAR-depth projection and `bev_pool_v2` CUDA extension, multi-view geometry, deformable attention and the hard-coded CUDA/180×180 head blocks. Record dynamic-shape, memory and precision constraints. Treat the legacy `convert_bevdet_to_TRT.py` path as unproven.
- **Gate:** a bounded spike shows the selected slice is technically feasible on the declared GPU/memory/runtime budget, or records why it is blocked/deferred.

## Phase 3 — C++ preprocessing, model execution and parity

- **Status:** planned (blocked by Phase 2)
- **Outcome:** native C++ preprocessing and inference path with model-free tests (image resize/crop/normalize, LiDAR multi-sweep/time-dimension handling, calibration transforms, pixel depth-map projection, voxelization and box decoding) and stage-wise parity against the pinned upstream reference.
- **Gate:** declared numerical and task-output tolerances pass on the frozen fixture; no tolerance weakening without independent reference justification.

## Phase 4 — Runtime measurements and quality checks

- **Status:** planned (blocked by Phase 3)
- **Outcome:** warmed/cold inference timing, GPU memory and, if in scope, nuScenes evaluation metrics on stated hardware, input shape, precision and method, separated from correctness claims. Report engine/graph build or model load separately.
- **Gate:** reproducibility commands and evidence recorded.

## Phase 5 — Integration candidate

- **Status:** planned (blocked by Phase 4 and terms review)
- **Outcome:** smallest platform-facing contract and runtime assets if the terms and evidence justify a candidate; product code belongs in `neuriplo-tasks`.
- **Gate:** lab validation evidence and asset/terms decision reviewed; no automatic promotion.

## Deferred / revisit

- Multiple variants in one slice, training, quantization, CPU-only execution, nuScenes-C corruption paths, visualization tooling, checkpoint redistribution and product integration are out of scope until a later packet selects them.
