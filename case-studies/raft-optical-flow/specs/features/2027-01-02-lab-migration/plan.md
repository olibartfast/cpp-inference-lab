# RAFT Optical Flow case-study migration plan

1. Import the selected source branch with unsquashed history under `case-studies/raft-optical-flow/`.
2. Rename the upstream mixed-case README to the conventional `README.md` and describe the actual
   application scope and current evidence gaps.
3. Make the Torch CMake package path configurable, keeping the prior `$HOME/libtorch` fallback.
4. Add migration provenance and build validation here, then register the case study with pending
   correctness and performance status.
5. Configure and build the CPU application with the available LibTorch and OpenCV installation.
6. Confirm the lab catalog evidence links resolve. Do not claim parity or runtime performance.
