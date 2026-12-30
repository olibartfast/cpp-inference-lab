#pragma once

#include <vector>

namespace foundationflow {

struct Intrinsics {
    float fx{};
    float fy{};
    float cx{};
    float cy{};
};

// Dense scene flow from frame 1 to frame 2 at every pixel of frame 1.
// Layouts are row-major: flow2d is H*W*2, flow3d is H*W*3, the others are H*W.
struct SceneFlowResult {
    int height{};
    int width{};
    std::vector<float> flow2d;               // (du, dv) in pixels.
    std::vector<float> inverse_depth_change; // change of inverse depth in 1/metre.
    std::vector<float> flow3d;               // 3D motion in metres in the frame-1 camera.
    std::vector<float> depth2;               // frame-2 depth of each frame-1 pixel in metres.
};

} // namespace foundationflow
