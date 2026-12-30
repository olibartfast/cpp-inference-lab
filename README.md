# C++ Inference Lab

This lab tests whether upstream computer vision models can run as C++ inference implementations under practical runtime and hardware constraints. Its evidence can support a proposal for a task in [Neuriplo](https://github.com/neuriplo/neuriplo-tasks).

```text
Upstream model → C++ inference contract → implementation → reference checks → runtime measurements → integration candidate
```

Each result applies to its stated commit and environment. Parity, dataset accuracy and performance answer different questions.

| Model | Task | Runtime | Validation | Evidence |
| --- | --- | --- | --- | --- |
| [Depth Anything 3](case-studies/depth-anything-3/) | Monocular and multi-view depth, reconstruction | ONNX Runtime or TensorRT | CPU and RTX 3060 checks recorded. Neuriplo integration covers relative and metric depth. | [GPU gate](case-studies/depth-anything-3/specs/2026-10-11-da3-gpu-gate/validation.md), [upstream alignment](case-studies/depth-anything-3/specs/2026-10-11-da3-upstream-alignment/validation.md), [integration record](specs/integrations/depth-anything-3.md) |
| [Depth Anything V2](case-studies/depth-anything-v2/) | Monocular metric depth | ONNX Runtime or TensorRT | One-image backend comparison recorded. Broader upstream PyTorch parity remains open. | [backend validation](case-studies/foundation-flow/specs/2026-12-29-tensorrt-depth-backends/validation.md), [comparison JSON](case-studies/foundation-flow/evidence/depth_runtime/trt_backends/trt_da2/da2_check1.json) |
| [EdgeCrafter](case-studies/edgecrafter/) | Detection, instance segmentation, human pose | ONNX Runtime or TensorRT | Automated tests are absent. Validation is pending. | [project README](case-studies/edgecrafter/README.md), [local instructions](case-studies/edgecrafter/AGENTS.md) |
| [FoundationFlow](case-studies/foundation-flow/) | 3D scene flow from RGB-D frames | LibTorch C++, optional ONNX Runtime or TensorRT depth frontends | Runtime and parity results are recorded with their input and hardware scope. | [runtime validation](case-studies/foundation-flow/specs/2026-12-28-runtime-evaluation/validation.md), [evidence roadmap](specs/roadmap.md) |
| [FoundationPose](case-studies/foundation-pose/) | 6DoF object pose and tracking | ONNX Runtime or TensorRT | Demo parity and a bounded tracking measurement are recorded. Full registration profiling remains open. | [demo parity validation](case-studies/foundation-pose/specs/2026-12-25-demo-parity/validation.md), [evidence roadmap](specs/roadmap.md) |
| [FoundationStereo](case-studies/foundation-stereo/) | Stereo disparity and depth estimation | ONNX Runtime or TensorRT | One-pair backend comparison recorded. Broader upstream PyTorch parity remains open. | [backend validation](case-studies/foundation-flow/specs/2026-12-29-tensorrt-depth-backends/validation.md), [comparison JSON](case-studies/foundation-flow/evidence/depth_runtime/trt_backends/trt_fs/fs_check.json) |
| [Video classification](case-studies/video-classification/) | Action classification from clips | ONNX Runtime CPU | One-clip processor and logit parity recorded. Dataset accuracy remains open. | [model validation](case-studies/video-classification/specs/2026-11-12-model-validation/validation.md), [evidence roadmap](specs/roadmap.md) |

Each case study has its own build and runtime. Follow its README and `AGENTS.md`, if present. See [Contributing](CONTRIBUTING.md) for shared workflow and case-study organization. For meaningful contract changes or multi-step experiments, use the [feature packet template](specs/templates/feature-packet/) and the [apply-spec-driven-development](https://github.com/olibartfast/skills/tree/master/apply-spec-driven-development) and [port-model-to-cpp](https://github.com/olibartfast/skills/tree/master/port-model-to-cpp) skills.

Run `python3 scripts/check_registry.py` to validate the catalog and its local evidence links. Root CI runs that check and each case study's configured checks in its directory. See the [registry](registry.yaml), [shared workflows](workflows/), and [roadmap of concrete evidence gaps](specs/roadmap.md). The registry documents evidence and does not assert freshness.

A verified model can become an integration candidate. Product code belongs in `neuriplo-tasks`, which should consume the verified inference interface and runtime assets without depending on this lab's build or evaluation tooling.
