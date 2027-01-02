# Plan — DepthFusion case-study scoping

1. Create the self-contained tracking entry under `case-studies/depthfusion/` with README, AGENTS guidance, empty CMake scaffold, roadmap and dated packet. (Phase 0, done)
2. Pin the upstream repository commit, paper and three Google Drive checkpoint links; inspect the Light/Base/Large configs, nuScenes pipeline, model/head code, Docker environment, license and deployment scripts; separate recorded source facts from unknowns. (Phase 0, done)
3. Register the case study in `registry.yaml`, the root catalog and the evidence roadmap, and add a path-filtered model CI workflow for the scaffold. (Phase 0, done)
4. Run the documentation, registry and scaffold checks below and record only what executed. (Phase 0)
5. Stop before checkpoint/data downloads, implementation, runtime/variant selection or export attempts. Start Phase 1 with a new dated packet that resolves checkpoint and nuScenes terms, names one variant and bounded slice, an independent upstream fixture (including generated LiDAR depth maps), tolerances and the target GPU/runtime environment.

## Future gates (not authorized by this packet)

- **Phase 1:** asset/terms decision + selected variant and bounded nuScenes slice + frozen reference fixture and hashes + hard-coded path remediation plan.
- **Phase 2:** upstream PyTorch/CUDA reference run and export/runtime boundary spike covering spconv voxelization/convolution, LiDAR-depth projection and `bev_pool_v2`, multi-view geometry, deformable attention and the custom head; recorded success or blocking failure.
- **Phase 3:** model-free C++ preprocessing/projection/voxelization/decoder tests and upstream parity within predeclared tolerances.
- **Phase 4:** separate runtime/memory/quality measurements on stated hardware and precision.
- **Phase 5:** integration candidate review with asset/terms clearance; product code stays in `neuriplo-tasks`.

## Checks

Run from the repository root:

```bash
python3 scripts/check_registry.py
python3 -m unittest discover -s tests -v
```

Run the scaffold configure/build from the model directory (out-of-tree build path under `/tmp` locally; CI uses `build/`):

```bash
cd case-studies/depthfusion
cmake -S . -B /tmp/depthfusion-scaffold -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/depthfusion-scaffold
```

No checkpoint, dataset, export, parity, accuracy or benchmark command exists in this phase.
