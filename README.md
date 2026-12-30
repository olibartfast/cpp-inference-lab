# C++ Inference Lab

Experiments that evaluate computer vision models for possible integration into [neuriplo-tasks](https://github.com/neuriplo/neuriplo-tasks).

Each model has its own directory, README, dependencies, tests, and CMake build. Start in the model directory and follow its README. There is no root build because models have different runtime and hardware requirements.

| Area | Model |
| --- | --- |
| Depth estimation | [Depth Anything V2](depth-estimation/depth-anything-v2/), [Depth Anything 3](depth-estimation/depth-anything-3/), [FoundationStereo](depth-estimation/foundation-stereo/) |
| Scene flow | [FoundationFlow](scene-flow/foundation-flow/) |
| Pose estimation | [FoundationPose](pose-estimation/foundation-pose/) |
| Video understanding | [Video classification](video-understanding/video-classification/) |

The lab is where model exports, standalone C++ inference, upstream parity, and runtime constraints are investigated. Reusable task implementations intended for the Neuriplo platform belong in `neuriplo-tasks`.

Each imported project retains its Git history under its directory. Model weights and runtime downloads follow each project's instructions.

The imported projects contain their own `.github/workflows` directories. GitHub Actions only discovers workflows at the repository root, so those nested workflows do not run automatically in this monorepo. CI integration is a separate follow-up.

FoundationFlow's CMake configuration still fetches Depth Anything V2, Depth Anything 3, and FoundationStereo from their original GitHub repositories at pinned revisions. This monorepo import does not change those dependency URLs.
| Dense prediction | [EdgeCrafter](dense-prediction/edgecrafter/) |
