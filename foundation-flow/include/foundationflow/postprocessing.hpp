#pragma once

#include <cstddef>
#include <foundationflow/config.hpp>
#include <foundationflow/types.hpp>
#include <span>
#include <vector>

namespace foundationflow {

// Backprojection of a cropped projective flow map (du, dv, d(1/Z)) with frame-1 depth.
// Values stay in the units of depth1 (model depth units, not metres).
struct BackprojectedFlow {
    std::vector<float> flow3d;         // H*W*3 in the frame-1 camera frame.
    std::vector<float> inverse_depth2; // H*W predicted inverse depth at frame 2.
};

/**
 * Match upstream backproject_projective_flow:
 *   inv_depth2 = max(1/depth1 + d(1/Z), (1/depth1) / max_depth_ratio)
 *   depth2     = 1 / inv_depth2
 *   xyz0       = depth1 * ((x - cx)/fx, (y - cy)/fy, 1)
 *   xyz1       = depth2 * ((x + du - cx)/fx, (y + dv - cy)/fy, 1)
 *   flow3d     = xyz1 - xyz0
 *
 * @param flow  H*W*3 projective flow (du, dv, d(1/Z)).
 * @param depth1 H*W frame-1 depth in model units.
 * @throws std::invalid_argument on inconsistent sizes, non-positive dimensions, non-finite
 *         or non-positive ratio, or non-finite/zero focal lengths.
 */
BackprojectedFlow backproject_projective_flow(std::span<const float> flow, std::span<const float> depth1, int height,
                                              int width, const Intrinsics &intrinsics,
                                              float max_depth_ratio = kMaxDepthRatio);

/**
 * Decode padded model output into the public metric result.
 * Crops to (height, width), backprojects with the cropped frame-1 depth, and applies the
 * upstream output scaling:
 *   inverse_depth_change = d(1/Z) * depth_scale                  (1/metre)
 *   flow3d               = backprojected_flow3d / depth_scale    (metres)
 *   depth2               = (1 / inverse_depth2) / depth_scale    (metres)
 *
 * @param padded_flow  padded_height*padded_width*3 projective model output.
 * @param padded_depth1 padded_height*padded_width frame-1 depth in model units.
 * @throws std::invalid_argument on inconsistent sizes/dimensions or non-positive settings.
 */
SceneFlowResult decode_scene_flow(std::span<const float> padded_flow, int padded_height, int padded_width,
                                  std::span<const float> padded_depth1, int height, int width,
                                  const Intrinsics &intrinsics, float depth_scale = kDefaultDepthScale,
                                  float max_depth_ratio = kMaxDepthRatio);

} // namespace foundationflow
