# RF-DETR case-study migration plan

1. Import the source `develop` branch with unsquashed history under `case-studies/rf-detr/`.
2. Keep the case study's CMake project independent and run its commands from that directory.
3. Replace active standalone-repository guidance with the lab branch, CI, and repository workflow.
4. Point the GPU runbook at a fresh lab checkout and the nested case-study directory.
5. Add the case study to the lab catalog, evidence roadmap, and root CI dispatch.
6. Run registry checks, lab tests, and an available default CPU build with unit tests.
7. Record exact commands and results in `validation.md`; leave GPU/alternate backend checks pending
   unless they are actually run.
