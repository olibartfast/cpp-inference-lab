# AGENTS.md — DepthFusion C++ Inference

## Current phase

Tracking and contract scoping only (opened 2027-01-02). No variant (Light/Base/Large), runtime, export format, checkpoint download, dataset fixture, first inference slice, precision or hardware target has been selected. Do not present DepthFusion as implemented or validated.

## Read first

1. Root `AGENTS.md` and `README.md`.
2. This project's `README.md`.
3. `specs/roadmap.md` and the active dated packet under `specs/`.

## Working rules

- **Asset terms first:** upstream code is Apache-2.0 (Open-MMLab copyright header), but checkpoint weights come from Google Drive links without separate terms in the repository, and nuScenes data has its own terms. Do not download or redistribute checkpoints or data without confirming intended use.
- Pin repository, checkpoint, dependency and configuration revisions when adding facts. Keep observed source facts separate from unknowns and unrun checks.
- Record upstream claims as upstream context only. Do not imply a local parity, accuracy, latency or memory result without a command and recorded environment. Upstream README latency/FPS numbers lack hardware, batch and precision details.
- Keep model checkpoints, nuScenes data, exported graphs, generated engines and experiment outputs out of Git.
- Keep model-specific runtime and export choices local. Do not assume a common backend, graph split, variant order or C++ architecture across case studies.
- Respect the known upstream constraints: CUDA-oriented voxelizer and `.cuda()` calls in the depth-fusion head, custom CUDA `bev_pool_v2` extension, spconv sparse ops, hard-coded absolute data paths and a legacy BEVDet TensorRT script that does not define a `DepthFusionTRT` path. Do not copy these paths blindly into a C++ contract.
- Before implementation, write or update a dated requirements/plan/validation packet that selects one variant and one bounded inference slice, reference fixture, tolerances, commands and target environment.
- `CMakeLists.txt` is currently only a configure scaffold. Update it with real targets, tests and build documentation when implementation starts.

## Current checks

From the lab root after changing the tracking entry or evidence links:

```bash
python3 scripts/check_registry.py
python3 -m unittest discover -s tests -v
```

The model-local CI workflow only configures the empty CMake scaffold today.
