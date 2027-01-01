# Evidence gaps

The [registry](../registry.yaml) links to recorded results and keeps the open validation questions visible. Existing records remain scoped to their listed inputs, revisions, runtimes and hardware.

| Case study | Next useful check |
| --- | --- |
| [Depth Anything V2](../case-studies/depth-anything-v2/) | Compare C++ preprocessing, graph outputs and final depth to the pinned upstream PyTorch path across more than one input and target shape. The recorded ONNX Runtime and TensorRT comparison is backend parity. |
| [EdgeCrafter](../case-studies/edgecrafter/) | Add model-free coverage for preprocessing and each output decoder, then compare each task's C++ result to the upstream export on a pinned image. |
| [FoundationFlow](../case-studies/foundation-flow/) | Independently verify the LibTorch pipeline stage by stage and end to end against the upstream reference, as planned in [Phase 3](../case-studies/foundation-flow/specs/roadmap.md). |
| [FoundationPose](../case-studies/foundation-pose/) | Measure the full 240-hypothesis registration profile on target hardware. The recorded 9.2 FPS result covers tracking at two refinement iterations. |
| [FoundationStereo](../case-studies/foundation-stereo/) | Compare C++ disparity and depth to the pinned upstream PyTorch path on more than one stereo pair. Record camera calibration and units with each pair. |
| [Perception Models](../case-studies/perception-models/) | Select one PE or PLM subfamily, resolve its code/checkpoint license boundary, then freeze a bounded reference fixture and prove an export/runtime boundary before C++ implementation. |
| [SceneAnything](../case-studies/scene-anything/) | Wait for the official harness/code release and license terms (or select one bounded component), pin a reference artifact, then prove an export/runtime boundary before C++ implementation. |
| [Video classification](../case-studies/video-classification/) | Keep parity scoped to the recorded one-clip check. Evaluate HMDB accuracy and complete artifact provenance before candidate admission. |

Depth Anything 3's recorded integration scope and source revision are in the [integration record](integrations/depth-anything-3.md). Its broader nested-view and camera-depth paths remain outside that recipe.
