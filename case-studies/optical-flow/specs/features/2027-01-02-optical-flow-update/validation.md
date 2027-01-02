# Optical Flow case-study update validation

## Provenance

- Source repository: `olibartfast/optical-flow-estimation`
- Updated source commit: `4c5ccdd6526fc2e3749dd3b33630fc4d7431a87f` (`main`)
- Previous lab import: `36d3fafacf3528c07ccad6a299c1f1d8e441ace6` (`master`)

## Checks run

| Check | Command | Result |
| --- | --- | --- |
| CPU configure | `cmake -S . -B /tmp/optical-flow-case-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_DISABLE_FIND_PACKAGE_CUDA=TRUE -DCMAKE_PREFIX_PATH=/home/oli/repos/meta-quest3-lab/build/rfdetr-export-venv/lib/python3.11/site-packages/torch/share/cmake` from `case-studies/optical-flow/` | PASS; configured with LibTorch and OpenCV in CPU-only mode |
| CPU build | `cmake --build /tmp/optical-flow-case-build --parallel 2` | PASS; built and linked `optical-flow-benchmark` |
| Algorithm list | `/tmp/optical-flow-case-build/optical-flow-benchmark --list` | PASS; lists `optical-flow`, classical dense/sparse algorithms and DIS presets |
| Lab registry | `python3 scripts/check_registry.py` from repository root | PASS; all registry entries, specs and evidence links resolve |
| Lab tests | `python3 -m unittest discover -s tests -v` from repository root | PASS |
| Whitespace/error check | `git diff --check` from repository root | PASS |

## Validation scope

This is a build and interface smoke check on the updated lab revision only. No TorchScript model or
image pair is pinned, so numerical parity, model accuracy, TensorRT execution and latency/performance
remain unverified. Hosted GitHub Actions have not run for this update.
