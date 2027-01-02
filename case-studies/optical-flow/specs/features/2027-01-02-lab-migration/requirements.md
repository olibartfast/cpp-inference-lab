# Optical Flow case-study migration requirements

## Scope

Place the optical-flow C++ project under `case-studies/optical-flow/`, retain its
source history and existing assets, and make its current CPU build discoverable and usable from
the lab. Keep correctness, task accuracy, and performance claims pending until a reproducible
reference comparison exists.

## Requirements

| ID | Requirement | Evidence |
| --- | --- | --- |
| R-1 | Preserve unsquashed source history from the selected upstream repository revision | Git subtree commit and source SHA |
| R-2 | Provide conventional `README.md` and accurate local build guidance | Case-study README and CMake configuration |
| R-3 | Allow caller-provided Torch CMake package paths while retaining the former home-directory fallback | `CMakeLists.txt` and configure check |
| R-4 | Do not claim model parity or performance without a pinned model and input pair | This packet and lab registry |
| R-5 | Preserve existing tracked source and sample assets | Git tree inspection |

## Provenance and contract

- Source repository: `olibartfast/optical-flow-estimation`
- Imported branch: `refs/remotes/origin/master`
- Imported source commit: `36d3fafacf3528c07ccad6a299c1f1d8e441ace6`
- Method: unsquashed Git subtree import (initial path was `case-studies/raft-optical-flow/`, later renamed to `case-studies/optical-flow/`)
- The C++ application loads TorchScript through LibTorch, reads either a video or two images,
  computes a dense flow prediction, and renders a colorized flow image or video.
- The upstream documentation names LibTorch 2.5.1. The source does not pin the compiler, complete
  runtime environment, model export revision, or a reference fixture.

## Out of scope

The migration does not add model weights, an exported TorchScript module, new tests, or any parity,
task accuracy, or latency result. The experimental TensorRT source is retained without claiming it
builds or runs in this environment.
