# C++ Inference Lab

Experiments that evaluate computer vision models for possible integration into [neuriplo-tasks](https://github.com/neuriplo/neuriplo-tasks).

Each model has its own directory, README, dependencies, tests, and CMake build. Start in the model directory and follow its README. There is no root build because models have different runtime and hardware requirements.

| Project | Task |
| --- | --- |
| [Depth Anything 3](depth-anything-3/) | Monocular and multi-view depth estimation |
| [Depth Anything V2](depth-anything-v2/) | Monocular metric depth estimation |
| [EdgeCrafter](edgecrafter/) | Object detection, instance segmentation and human pose estimation |
| [FoundationFlow](foundation-flow/) | 3D scene flow from RGB-D frames |
| [FoundationPose](foundation-pose/) | 6DoF object pose estimation and tracking |
| [FoundationStereo](foundation-stereo/) | Stereo disparity and depth estimation |
| [Video classification](video-classification/) | Action classification from video clips |

The lab is where model exports, standalone C++ inference, upstream parity, and runtime constraints are investigated. Reusable task implementations intended for the Neuriplo platform belong in `neuriplo-tasks`.

Each imported project retains its Git history under its directory. Model weights and runtime downloads follow each project's instructions.

The imported projects contain their own `.github/workflows` directories. GitHub Actions only discovers workflows at the repository root, so those nested workflows do not run automatically in this monorepo. CI integration is a separate follow-up.

FoundationFlow's CMake configuration still fetches Depth Anything V2, Depth Anything 3, and FoundationStereo from their original GitHub repositories at pinned revisions. This monorepo import does not change those dependency URLs.
