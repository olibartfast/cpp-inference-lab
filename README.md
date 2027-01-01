# C++ Inference Lab

This lab tests whether upstream computer vision models can run as C++ inference implementations under practical runtime and hardware constraints. Its evidence can support a proposal for a task in [Neuriplo](https://github.com/neuriplo/neuriplo-tasks).

```mermaid
flowchart TD
    accTitle: C++ inference lab lifecycle
    accDescr: Six stages from an upstream model to an integration candidate, with recorded evidence and rework loops.

    U["<b>1 · Upstream model</b><br/>Pin revision, export/checkpoint and license<br/>Trace the upstream inference call path"]
    C["<b>2 · C++ inference contract</b><br/>Inputs/outputs, shapes, dtypes, units<br/>Pre/postprocessing, precision, dynamic axes<br/>Record unknowns explicitly"]
    I["<b>3 · Implementation</b><br/>Smallest end-to-end C++ slice in model style<br/>Deterministic preprocessing/postprocessing tests"]
    R["<b>4 · Reference checks</b><br/>Same tensors; tolerance declared before comparison<br/>Stage errors and task-relevant outputs<br/>Parity is not dataset accuracy"]
    M["<b>5 · Runtime measurements</b><br/>Hardware, runtime, precision and input shape<br/>Warm-up, repeats and statistic<br/>Cold setup separate from warmed inference"]
    A["<b>6 · Integration candidate</b><br/>Smallest platform-facing contract and runtime assets<br/>Product integration in <code>neuriplo-tasks</code><br/>No lab build or evaluation dependencies"]

    U --> C --> I --> R
    R -- "Pass: record validation" --> M
    R -. "Mismatch: isolate earliest stage" .-> I
    R -. "Contract incomplete" .-> C
    M --> A
    M -. "Constraint or evidence gap" .-> C
    A -. "Not ready to promote" .-> M

    classDef stage fill:#eef6ff,stroke:#2f6f9f,color:#102a43;
    class U,C,I,R,M,A stage;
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
| [Perception Models](case-studies/perception-models/) | Image/video/audio perception encoders (PE) and perception language models (PLM) | Not selected (upstream PyTorch reference) | Tracking only. Subfamily, license boundary and contract unknowns are recorded; C++ implementation, correctness and performance checks are pending. | [case-study README](case-studies/perception-models/README.md), [scoping validation](case-studies/perception-models/specs/2026-12-31-scoping/validation.md), [roadmap](case-studies/perception-models/specs/roadmap.md) |
| [SceneAnything](case-studies/scene-anything/) | Editable 3D mesh scene reconstruction from a single video | Not selected (upstream agentic Blender pipeline) | Tracking only. Paper, project page and available scene assets are pinned; unreleased harness/code, license and contract unknowns are recorded. C++ implementation, correctness and performance checks are pending. | [case-study README](case-studies/scene-anything/README.md), [scoping validation](case-studies/scene-anything/specs/2026-12-31-scoping/validation.md), [roadmap](case-studies/scene-anything/specs/roadmap.md) |
| [Video classification](case-studies/video-classification/) | Action classification from clips | ONNX Runtime CPU | One-clip processor and logit parity recorded. Dataset accuracy remains open. | [model validation](case-studies/video-classification/specs/2026-11-12-model-validation/validation.md), [evidence roadmap](specs/roadmap.md) |

Each case study has its own build and runtime. Follow its README and `AGENTS.md`, if present. See [Contributing](CONTRIBUTING.md) for shared workflow and case-study organization. For meaningful contract changes or multi-step experiments, use the [feature packet template](specs/templates/feature-packet/) and the [apply-spec-driven-development](https://github.com/olibartfast/skills/tree/master/apply-spec-driven-development) and [port-model-to-cpp](https://github.com/olibartfast/skills/tree/master/port-model-to-cpp) skills.

Run `python3 scripts/check_registry.py` to validate the catalog and its local evidence links. Root CI runs that check and each case study's configured checks in its directory. See the [registry](registry.yaml), [shared workflows](workflows/), and [roadmap of concrete evidence gaps](specs/roadmap.md). The registry documents evidence and does not assert freshness.

A verified model can become an integration candidate. Product code belongs in `neuriplo-tasks`, which should consume the verified inference interface and runtime assets without depending on this lab's build or evaluation tooling.
