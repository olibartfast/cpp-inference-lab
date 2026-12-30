# C++ Inference Lab

The lab tests whether upstream computer vision models can run as C++ inference implementations under practical runtime and hardware constraints, and whether the evidence supports proposing a task for [Neuriplo](https://github.com/neuriplo/neuriplo-tasks).

```text
Upstream model → C++ inference contract → implementation → reference checks → runtime measurements → integration candidate
```

Each result applies to its stated commit and environment. Parity, dataset accuracy and performance answer different questions.

| Model | Evidence and open question |
| --- | --- |
| [Depth Anything 3](depth-anything-3/) | [GPU gate requirements](depth-anything-3/specs/2026-10-11-da3-gpu-gate/requirements.md) and [validation](depth-anything-3/specs/2026-10-11-da3-gpu-gate/validation.md) record CPU/RTX 3060 checks and TensorRT validation. [Upstream alignment](depth-anything-3/specs/2026-10-11-da3-upstream-alignment/validation.md) records port checks. The local [ONNX exporter](depth-anything-3/export_onnx.py) produces the graph consumed by Neuriplo's [DA3 recipe](https://github.com/neuriplo/neuriplo-tasks/tree/main/export/depth_estimation/depth_anything_3). That recipe integrates relative/metric depth; nested-view and camera-depth paths are outside its scope. |
| [Depth Anything V2](depth-anything-v2/) | [Backend spec](foundation-flow/specs/2026-12-29-tensorrt-depth-backends/requirements.md) and [validation](foundation-flow/specs/2026-12-29-tensorrt-depth-backends/validation.md) record one-image A6000 TensorRT vs Python ONNX Runtime depth with max error 0.008428 m and mean 0.0003516 m ([JSON](foundation-flow/evidence/depth_runtime/trt_backends/trt_da2/da2_check1.json)). Broader upstream PyTorch parity remains open. |
| [EdgeCrafter](edgecrafter/) | [README](edgecrafter/README.md) specifies three output tasks and backend paths. [Local instructions](edgecrafter/AGENTS.md) record there are no automated tests. |
| [FoundationFlow](foundation-flow/) | [Runtime evaluation requirements](foundation-flow/specs/2026-12-28-runtime-evaluation/requirements.md) and [validation](foundation-flow/specs/2026-12-28-runtime-evaluation/validation.md) record CPU FP32 flow2d MAE `1.97e-6 px` and A6000 six-pair FP32 parity MAE `1.71e-4 px`. On one demo pair (Dec 2026), LibTorch C++ measured 927 ms and the ONNX Runtime hybrid 3,829 ms. Later [showcase parity evidence](foundation-flow/evidence/showcase/parity_report.txt) has a separate scope. |
| [FoundationPose](foundation-pose/) | [Demo parity requirements](foundation-pose/specs/2026-12-25-demo-parity/requirements.md) and [validation](foundation-pose/specs/2026-12-25-demo-parity/validation.md) record 24/24 unit tests, 3/3 integration checks and export parity. Its Jetson Orin Nano TensorRT test records 9.2 FPS tracking at two refinement iterations. The full 240-hypothesis registration profile remains untested. |
| [FoundationStereo](foundation-stereo/) | [Backend spec](foundation-flow/specs/2026-12-29-tensorrt-depth-backends/requirements.md) and [validation](foundation-flow/specs/2026-12-29-tensorrt-depth-backends/validation.md) record one-pair A6000 TensorRT vs Python ONNX Runtime depth with max error 0.01006 m and mean 0.0000305 m ([JSON](foundation-flow/evidence/depth_runtime/trt_backends/trt_fs/fs_check.json)). Broader upstream PyTorch disparity parity remains open. |
| [Video classification](video-classification/) | [Model validation requirements](video-classification/specs/2026-11-12-model-validation/requirements.md) and [validation](video-classification/specs/2026-11-12-model-validation/validation.md) record one-clip processor/logit parity and native smoke. Raw artifacts are ignored/local. HMDB accuracy and complete artifact provenance remain open. |

Each project has its own build and runtime. Follow its README and `AGENTS.md`, if present. For a meaningful contract or experiment change, use the [feature packet template](specs/templates/feature-packet/) and the [apply-spec-driven-development](https://github.com/olibartfast/skills/tree/master/apply-spec-driven-development) and [port-model-to-cpp](https://github.com/olibartfast/skills/tree/master/port-model-to-cpp) skills. Small changes can use the project's existing tests and evidence records.

Run `python3 scripts/check_registry.py` to validate registry structure and local evidence links. Root CI runs the registry check and each model's configured checks in its directory. See the [registry](registry.yaml), [shared workflows](workflows/), and [roadmap of concrete evidence gaps](specs/roadmap.md). The registry documents evidence, it does not assert freshness.

A verified model can become an integration candidate. Product code belongs in `neuriplo-tasks`, which should consume the verified inference interface and runtime assets without depending on this lab's build or evaluation tooling.
