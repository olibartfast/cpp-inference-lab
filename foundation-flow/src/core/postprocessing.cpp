#include <cmath>
#include <cstddef>
#include <foundationflow/postprocessing.hpp>
#include <foundationflow/preprocessing.hpp>
#include <stdexcept>
#include <string>

namespace foundationflow {
namespace {

void require_finite(float value, const char *name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite");
    }
}

void validate_decode_args(int padded_height, int padded_width, int height, int width, std::size_t flow_size,
                          std::size_t depth_size, const Intrinsics &intrinsics, float depth_scale,
                          float max_depth_ratio) {
    if (padded_height <= 0 || padded_width <= 0 || height <= 0 || width <= 0 || height > padded_height ||
        width > padded_width) {
        throw std::invalid_argument("invalid padded or target dimensions for decode_scene_flow");
    }
    const auto padded_pixels = static_cast<std::size_t>(padded_height) * static_cast<std::size_t>(padded_width);
    if (flow_size != padded_pixels * 3U) {
        throw std::invalid_argument("padded_flow size does not match padded_height * padded_width * 3");
    }
    if (depth_size != padded_pixels) {
        throw std::invalid_argument("padded_depth1 size does not match padded_height * padded_width");
    }
    if (!std::isfinite(depth_scale) || depth_scale <= 0.0F) {
        throw std::invalid_argument("depth_scale must be finite and positive");
    }
    if (!std::isfinite(max_depth_ratio) || max_depth_ratio <= 0.0F) {
        throw std::invalid_argument("max_depth_ratio must be finite and positive");
    }
    require_finite(intrinsics.cx, "intrinsics.cx");
    require_finite(intrinsics.cy, "intrinsics.cy");
    require_finite(intrinsics.fx, "intrinsics.fx");
    require_finite(intrinsics.fy, "intrinsics.fy");
    if (intrinsics.fx == 0.0F || intrinsics.fy == 0.0F) {
        throw std::invalid_argument("intrinsics.fx and intrinsics.fy must be non-zero");
    }
}

} // namespace

BackprojectedFlow backproject_projective_flow(std::span<const float> flow, std::span<const float> depth1, int height,
                                              int width, const Intrinsics &intrinsics, float max_depth_ratio) {
    if (height <= 0 || width <= 0) {
        throw std::invalid_argument("height and width must be positive");
    }
    const auto pixels = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    if (flow.size() != pixels * 3U) {
        throw std::invalid_argument("flow size does not match height * width * 3");
    }
    if (depth1.size() != pixels) {
        throw std::invalid_argument("depth1 size does not match height * width");
    }
    if (!std::isfinite(max_depth_ratio) || max_depth_ratio <= 0.0F) {
        throw std::invalid_argument("max_depth_ratio must be finite and positive");
    }
    require_finite(intrinsics.cx, "intrinsics.cx");
    require_finite(intrinsics.cy, "intrinsics.cy");
    require_finite(intrinsics.fx, "intrinsics.fx");
    require_finite(intrinsics.fy, "intrinsics.fy");
    if (intrinsics.fx == 0.0F || intrinsics.fy == 0.0F) {
        throw std::invalid_argument("intrinsics.fx and intrinsics.fy must be non-zero");
    }

    BackprojectedFlow out;
    out.flow3d.resize(pixels * 3U);
    out.inverse_depth2.resize(pixels);

    for (int y = 0; y < height; ++y) {
        const float yf = static_cast<float>(y);
        for (int x = 0; x < width; ++x) {
            const float xf = static_cast<float>(x);
            const auto index =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
            const float du = flow[index * 3U];
            const float dv = flow[index * 3U + 1U];
            const float d_inverse_depth = flow[index * 3U + 2U];
            const float z1 = depth1[index];

            const float inverse_depth1 = 1.0F / z1;
            float inverse_depth2 = inverse_depth1 + d_inverse_depth;
            const float min_inverse_depth2 = inverse_depth1 / max_depth_ratio;
            if (inverse_depth2 < min_inverse_depth2) {
                inverse_depth2 = min_inverse_depth2;
            }
            const float z2 = 1.0F / inverse_depth2;

            const float x1 = xf + du;
            const float y1 = yf + dv;
            const float xyz0_x = z1 * (xf - intrinsics.cx) / intrinsics.fx;
            const float xyz0_y = z1 * (yf - intrinsics.cy) / intrinsics.fy;
            const float xyz1_x = z2 * (x1 - intrinsics.cx) / intrinsics.fx;
            const float xyz1_y = z2 * (y1 - intrinsics.cy) / intrinsics.fy;

            out.flow3d[index * 3U] = xyz1_x - xyz0_x;
            out.flow3d[index * 3U + 1U] = xyz1_y - xyz0_y;
            out.flow3d[index * 3U + 2U] = z2 - z1;
            out.inverse_depth2[index] = inverse_depth2;
        }
    }
    return out;
}

SceneFlowResult decode_scene_flow(std::span<const float> padded_flow, int padded_height, int padded_width,
                                  std::span<const float> padded_depth1, int height, int width,
                                  const Intrinsics &intrinsics, float depth_scale, float max_depth_ratio) {
    validate_decode_args(padded_height, padded_width, height, width, padded_flow.size(), padded_depth1.size(),
                         intrinsics, depth_scale, max_depth_ratio);

    const std::vector<float> flow = crop_projective_flow(std::vector<float>(padded_flow.begin(), padded_flow.end()),
                                                         padded_height, padded_width, height, width);
    const std::vector<float> depth = crop_depth(std::vector<float>(padded_depth1.begin(), padded_depth1.end()),
                                                padded_height, padded_width, height, width);
    const BackprojectedFlow backprojected =
        backproject_projective_flow(flow, depth, height, width, intrinsics, max_depth_ratio);

    const auto pixels = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    SceneFlowResult result;
    result.height = height;
    result.width = width;
    result.flow2d.resize(pixels * 2U);
    result.inverse_depth_change.resize(pixels);
    result.flow3d.resize(pixels * 3U);
    result.depth2.resize(pixels);

    for (std::size_t index = 0; index < pixels; ++index) {
        result.flow2d[index * 2U] = flow[index * 3U];
        result.flow2d[index * 2U + 1U] = flow[index * 3U + 1U];
        result.inverse_depth_change[index] = flow[index * 3U + 2U] * depth_scale;
        for (std::size_t component = 0; component < 3U; ++component) {
            result.flow3d[index * 3U + component] = backprojected.flow3d[index * 3U + component] / depth_scale;
        }
        result.depth2[index] = (1.0F / backprojected.inverse_depth2[index]) / depth_scale;
    }
    return result;
}

} // namespace foundationflow
