# RF-DETR case-study migration requirements

## Scope

Place the RF-DETR C++ inference project under `case-studies/rf-detr/` while preserving its
source history, build contract, tests, fixtures, and historical validation records. The project
must be discoverable through the lab catalog and usable from its own directory within the
monorepo.

## Requirements

| ID | Requirement | Evidence |
| --- | --- | --- |
| R-1 | Preserve unsquashed Git history through the latest source `develop` commit | Git subtree commit and source SHA |
| R-2 | Keep model-specific CMake and test behavior local to the case study | Existing project files and README |
| R-3 | Update active repository guidance and operational clone instructions for the monorepo | `AGENTS.md`, `README.md`, rented GPU runbook |
| R-4 | Do not copy ignored model checkpoints, generated engines, outputs, or build trees | Git tree and status |
| R-5 | Record provenance and current migration validation separately from historical project evidence | This feature packet |

## Provenance and contract

- Source repository: `https://github.com/olibartfast/rf-detr-cpp-inference`
- Imported branch: `develop`
- Imported source commit: `7ff882bf4fc9e1bc5f67c5656e97614069cd91f8`
- Method: unsquashed Git subtree import at `case-studies/rf-detr/`
- Project contract remains the source project's RF-DETR C++20 inference implementation with
  ONNX Runtime, TensorRT, ExecuTorch, and LiteRT backend options.
- Model weights, exported model files, outputs, and generated build directories are excluded.

## Out of scope

No inference behavior, model contract, dependency versions, fixtures, or historical validation
claims are changed by the migration. Historical evidence remains scoped to its original commit,
hardware, runtime, and inputs.
