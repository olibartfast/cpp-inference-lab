# Optical Flow case-study migration validation

## Migration provenance (initial import)

- Source repository: `olibartfast/optical-flow-estimation`
- Imported branch and source revision: `refs/remotes/origin/master` at
  `36d3fafacf3528c07ccad6a299c1f1d8e441ace6`
- Import: unsquashed Git subtree at `case-studies/optical-flow/`

## Checks run

| Check | Command | Result |
| --- | --- | --- |
| CPU configure | `cmake -S . -B /tmp/optical-flow-migration-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_DISABLE_FIND_PACKAGE_CUDA=TRUE -DCMAKE_PREFIX_PATH=/home/oli/repos/meta-quest3-lab/build/rfdetr-export-venv/lib/python3.11/site-packages/torch/share/cmake` from `case-studies/optical-flow/` | PASS; CMake selected LibTorch 2.10.0+cpu and OpenCV 4.10.0 and reported CPU-only mode |
| CPU build | `cmake --build /tmp/optical-flow-migration-build --parallel 2` | PASS; initial project executable linked successfully |
| Lab registry | `python3 scripts/check_registry.py` from repository root | PASS; all 9 model entries and evidence links passed |
| Lab tests | `python3 -m unittest discover -s tests -v` from repository root | PASS; 8/8 tests passed |
| Whitespace/error check | `git diff --check` from repository root | PASS |

## Validation scope

This record covers the initial import at revision `36d3faf`. The later upstream port and rename are validated in the [optical-flow-update packet](../2027-01-02-optical-flow-update/validation.md).

The build used GCC 15.2 and the available Python Torch 2.10.0+cpu CMake package. CMake reported
that `kineto_LIBRARY` was unavailable, which did not block configuration or linking.

This project has no automated test target and the checkout has no pinned TorchScript model/input
pair for comparison. Numerical parity, task accuracy, GPU execution, and performance remain
unverified. Hosted GitHub Actions have not run for this branch. The checked-in `output_flow_trt.jpg`
is retained as a historical sample asset and is not treated as validation evidence.
