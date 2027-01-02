# Roadmap — BEVFusion C++ Inference

Status values: `idea` · `planned` · `in progress` · `done` · `blocked` · `deferred`

## Phase 0 — Track the case study and pin the upstream snapshot

- **Status:** done (2027-01-02)
- **Outcome:** registered the BEVFusion case study, pinned the archived upstream commit, paper, Dropbox checkpoint links and external NVIDIA CUDA-BEVFusion reference, recorded the nuScenes detection/segmentation variants and LiDAR-camera/map preprocessing contract, documented the custom CUDA/spconv/export boundary and explicit unknowns, and added an honest tracking-only status in the root catalog and registry.
- **Evidence:** [scoping validation](2027-01-02-scoping/validation.md), [sources](2027-01-02-scoping/sources.md), `registry.yaml`, root `README.md`.
- **Gate:** PASS — registry and catalog checks pass; no implementation, parity, accuracy or performance claim was made.

## Phase 1 — Asset terms, task/variant and bounded first slice

- **Status:** planned
- **Outcome:** record whether checkpoint and nuScenes/map-extension terms permit the intended lab/research use, choose one task (detection or BEV segmentation) and one variant/config (for example fusion detection `swint_v0p075/convfuser.yaml` or a lighter baseline), and freeze an independent upstream reference fixture with hashes for camera images, LiDAR points, calibration, generated `depths`/LiDAR depth maps, map masks (if segmentation) and raw outputs (preprocessed tensors, BEV features, head outputs/decoded boxes or masks). Establish a reproducible environment for the archived dependency pins or record a migration plan, and clarify the `DepthLSSTransform` channel-count mismatch by running the pinned upstream path.
- **Spec:** create a new dated packet with requirements, plan and validation before starting.
- **Gate:** maintainer accepts the asset terms, task/variant, first slice, reference fixture, predeclared tolerances and fixture/asset plan.

## Phase 2 — Prove an export and runtime boundary

- **Status:** planned (blocked by Phase 1)
- **Outcome:** reproduce one upstream PyTorch/CUDA inference run on the pinned fixture, then determine how the selected slice can execute natively or be split, covering vendored spconv, custom CUDA voxelization/scatter, BEV pooling CUDA kernels, multi-view geometry, LiDAR depth projection, ConvFuser and the detection/segmentation heads. Evaluate whether the external NVIDIA CUDA-BEVFusion repository is a viable implementation reference or whether an in-lab path is needed. Treat `tools/export.py` as unproven until corrected and validated.
- **Gate:** a bounded spike shows the selected slice is technically feasible on the declared GPU/memory/runtime budget, or records why it is blocked/deferred.

## Phase 3 — C++ preprocessing, model execution and parity

- **Status:** planned (blocked by Phase 2)
- **Outcome:** native C++ preprocessing and inference path with model-free tests (image PIL resize/crop/normalize and `img_aug_matrix`, LiDAR 32-beam reduction/multi-sweep/time-dimension handling, calibration transforms, LiDAR depth-map projection, voxelization, BEV pooling and box/mask decoding) and stage-wise parity against the pinned upstream reference.
- **Gate:** declared numerical and task-output tolerances pass on the frozen fixture; no tolerance weakening without independent reference justification.

## Phase 4 — Runtime measurements and quality checks

- **Status:** planned (blocked by Phase 3)
- **Outcome:** warmed/cold inference timing, GPU memory and, if in scope, nuScenes detection mAP/NDS or BEV map IoU on stated hardware, input shape, precision and method, separated from correctness claims. Report engine/graph build or model load separately.
- **Gate:** reproducibility commands and evidence recorded.

## Phase 5 — Integration candidate

- **Status:** planned (blocked by Phase 4 and terms review)
- **Outcome:** smallest platform-facing contract and runtime assets if the terms and evidence justify a candidate; product code belongs in `neuriplo-tasks`.
- **Gate:** lab validation evidence and asset/terms decision reviewed; no automatic promotion.

## Deferred / revisit

- Both detection and segmentation in one slice, multiple variants, training, quantization (including INT8 deployment plans), camera+radar paths, Waymo/Argoverse configs, NVIDIA DeepStream/MMDetection3D integration, checkpoint redistribution and product integration are out of scope until a later packet selects them.
