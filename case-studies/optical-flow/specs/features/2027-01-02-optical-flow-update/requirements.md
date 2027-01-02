# Optical Flow case-study update requirements

## Scope

Synchronize the lab case study with upstream `olibartfast/optical-flow-estimation` main revision
`4c5ccdd6526fc2e3749dd3b33630fc4d7431a87f`, which merged the strategy/factory refactoring and
renamed RAFT terminology to Optical Flow. Rename the lab case study from `raft-optical-flow` to
`optical-flow` while keeping lab-specific build guidance, historical migration records, and pending
correctness/performance status.

## Requirements

| ID | Requirement | Evidence |
| --- | --- | --- |
| R-1 | Rename case study, registry entry, catalog row, roadmap row and CI workflow to Optical Flow | Registry, README, workflow, roadmap |
| R-2 | Port upstream revision `4c5ccdd` including strategy classes, updated CLI and project docs; remove obsolete Python export/plot files | Case-study source tree |
| R-3 | Retain the lab CMake fix allowing caller-provided `Torch_DIR`/`CMAKE_PREFIX_PATH` while preserving the `$HOME/libtorch` fallback | `CMakeLists.txt` and configure check |
| R-4 | Document the updated executable (`optical-flow-benchmark`) and algorithm name (`optical-flow`) | Case-study README and `--list` output |
| R-5 | Keep correctness, parity, task accuracy and performance as unrecorded; retain the separate experimental TensorRT path without claiming validation | Registry and update validation |

## Provenance and contract

- Source repository: `olibartfast/optical-flow-estimation`
- Updated source revision: `4c5ccdd6526fc2e3749dd3b33630fc4d7431a87f` (`main`)
- Previous migration revision: `36d3fafacf3528c07ccad6a299c1f1d8e441ace6` (`master`)
- The application builds `optical-flow-benchmark` with modes `video`, `image` and `benchmark`.
- Available algorithms are `optical-flow`, `farneback`, `dis-ultrafast`, `dis-fast`, `dis-medium`,
  `lucas-kanade`/`lk`, plus `farneback-cuda` when OpenCV exposes `cudaoptflow`.
- The optical-flow model strategy loads a TorchScript model through LibTorch. The source project
  still provides no pinned model/input pair, parity fixture, automated test suite or performance
  measurement.

## Out of scope

No model weights, exported TorchScript module, numerical parity result, task accuracy result or
runtime benchmark is added by this update. The TensorRT path remains separately unvalidated.
