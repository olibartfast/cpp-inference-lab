# RF-DETR case-study migration validation

## Migration provenance

- Source repository: `olibartfast/rf-detr-cpp-inference`
- Imported branch and source revision: `develop` at
  `7ff882bf4fc9e1bc5f67c5656e97614069cd91f8`
- Import: unsquashed Git subtree at `case-studies/rf-detr/`
- Parent lab baseline: `origin/main` at `315e601`

## Checks run

| Check | Command | Result |
| --- | --- | --- |
| ONNX Runtime CPU configuration with OpenCV media I/O | `cmake -S . -B build-migration -G Ninja -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOTDIR=/home/oli/repos/rfdetr_inference/build-prof/_deps/onnxruntime-linux-x64-1.28.0 -DUSE_OPENCV=ON` from `case-studies/rf-detr/` | PASS; CMake generated Ninja files |
| Build | `cmake --build build-migration --parallel 4` | PASS; all 34 build steps completed, including app and test binaries |
| Unit tests | `ctest --test-dir build-migration --output-on-failure -R UnitTests` | PASS; 1/1 CTest target passed (123 GoogleTest cases) |
| Version sync | `./scripts/check_version_sync.sh` from `case-studies/rf-detr/` | PASS; all version and dependency pins agree |
| Dockerfile shared blocks | `./scripts/check_dockerfile_parity.sh` from `case-studies/rf-detr/` | PASS; five shared blocks agree across four backend Dockerfiles |

The build reused the ONNX Runtime package from the sibling source checkout and fetched the
project's GoogleTest dependency during configure. CMake emitted upstream GoogleTest minimum-version
deprecation warnings. These checks cover one ONNX Runtime CPU build configuration with OpenCV media
I/O. Integration tests, alternate backends, GPU execution, the lab registry check, and root CI
remain pending integration checks.

## Scope limits

No model weights or exported models were copied. The unit test result does not establish model
parity, dataset accuracy, or runtime performance on the migrated branch.
