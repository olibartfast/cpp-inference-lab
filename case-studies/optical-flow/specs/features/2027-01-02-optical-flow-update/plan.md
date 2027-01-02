# Optical Flow case-study update plan

1. Rename `case-studies/raft-optical-flow/` to `case-studies/optical-flow/` and rename the model workflow.
2. Replace the upstream source files with tracked files from `olibartfast/optical-flow-estimation`
   `main` at `4c5ccdd6526fc2e3749dd3b33630fc4d7431a87f`; keep lab specs and rewrite the lab README.
3. Remove obsolete upstream Python export/plotting files and old model-specific docs.
4. Reapply the lab CMake `Torch_DIR`/`CMAKE_PREFIX_PATH` configurability patch to the updated build.
5. Update `registry.yaml`, root README, `specs/roadmap.md` and the CI workflow references.
6. Build the updated CPU application, verify `--list`, run lab registry/tests and whitespace checks.
7. Keep correctness/performance evidence explicitly pending; link this packet from the case study.
