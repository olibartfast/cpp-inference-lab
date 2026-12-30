#include <cmath>
#include <foundationflow/postprocessing.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using foundationflow::BackprojectedFlow;
using foundationflow::Intrinsics;
using foundationflow::SceneFlowResult;

std::size_t pixel_index(int y, int x, int width) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
}

} // namespace

TEST(Postprocessing, ZeroFlowBackprojectsToZeroMotion) {
    constexpr int height = 4;
    constexpr int width = 5;
    const std::vector<float> flow(static_cast<std::size_t>(height * width * 3), 0.0F);
    const std::vector<float> depth(static_cast<std::size_t>(height * width), 2.0F);
    const Intrinsics intrinsics{100.0F, 120.0F, 2.0F, 1.5F};

    const BackprojectedFlow result =
        foundationflow::backproject_projective_flow(flow, depth, height, width, intrinsics);

    ASSERT_EQ(result.flow3d.size(), flow.size());
    ASSERT_EQ(result.inverse_depth2.size(), depth.size());
    for (std::size_t index = 0; index < depth.size(); ++index) {
        EXPECT_FLOAT_EQ(result.inverse_depth2[index], 0.5F);
        EXPECT_FLOAT_EQ(result.flow3d[index * 3U], 0.0F);
        EXPECT_FLOAT_EQ(result.flow3d[index * 3U + 1U], 0.0F);
        EXPECT_FLOAT_EQ(result.flow3d[index * 3U + 2U], 0.0F);
    }
}

TEST(Postprocessing, BackprojectsTranslationAlongOpticalAxis) {
    constexpr int height = 2;
    constexpr int width = 3;
    std::vector<float> flow(static_cast<std::size_t>(height * width * 3), 0.0F);
    std::vector<float> depth(static_cast<std::size_t>(height * width), 2.0F);

    // At pixel (0, 0): inv_z1 = 0.5, inv_z2 = 1.0 -> z2 = 1.0, so dz = -1.0.
    flow[2] = 0.5F;
    const Intrinsics intrinsics{100.0F, 200.0F, 1.0F, 0.5F};
    const BackprojectedFlow result =
        foundationflow::backproject_projective_flow(flow, depth, height, width, intrinsics);

    EXPECT_FLOAT_EQ(result.inverse_depth2[0], 1.0F);
    EXPECT_NEAR(result.flow3d[0], 0.01F, 1e-6F);
    EXPECT_NEAR(result.flow3d[1], 0.0025F, 1e-6F);
    EXPECT_FLOAT_EQ(result.flow3d[2], -1.0F);

    // Untouched pixel (1, 2) has zero update.
    const auto index = pixel_index(1, 2, width);
    EXPECT_FLOAT_EQ(result.inverse_depth2[index], 0.5F);
    EXPECT_FLOAT_EQ(result.flow3d[index * 3U], 0.0F);
    EXPECT_FLOAT_EQ(result.flow3d[index * 3U + 2U], 0.0F);
}

TEST(Postprocessing, ClampsFrame2DepthToTenTimesFrame1Depth) {
    const std::vector<float> flow{0.5F, -0.25F, -5.0F};
    const std::vector<float> depth{1.0F};
    const Intrinsics intrinsics{10.0F, 20.0F, 1.0F, 0.5F};

    const BackprojectedFlow result = foundationflow::backproject_projective_flow(flow, depth, 1, 1, intrinsics);

    EXPECT_FLOAT_EQ(result.inverse_depth2[0], 0.1F);
    EXPECT_NEAR(result.flow3d[2], 9.0F, 1e-6F);
    EXPECT_NEAR(result.flow3d[0], (10.0F * (0.5F + 0.0F - 1.0F) / 10.0F) - (1.0F * (0.0F - 1.0F) / 10.0F), 1e-6F);
}

TEST(Postprocessing, DecodeCropsAndAppliesMetricScaling) {
    constexpr int padded_height = 4;
    constexpr int padded_width = 6;
    constexpr int height = 2;
    constexpr int width = 3;
    constexpr float depth_scale = 2.0F;

    // Fill the whole padded buffer, then overwrite the valid region with known values.
    // Padded values must not affect the cropped result.
    std::vector<float> padded_flow(static_cast<std::size_t>(padded_height * padded_width * 3), 999.0F);
    std::vector<float> padded_depth(static_cast<std::size_t>(padded_height * padded_width), 100.0F);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto index = pixel_index(y, x, padded_width);
            padded_depth[index] = 2.0F; // model units; 1.0 metre at depth_scale=2
            padded_flow[index * 3U] = 0.0F;
            padded_flow[index * 3U + 1U] = 0.0F;
            padded_flow[index * 3U + 2U] = 0.0F;
        }
    }
    const auto changed = pixel_index(1, 2, padded_width);
    padded_flow[changed * 3U] = 0.5F;
    padded_flow[changed * 3U + 1U] = -0.25F;
    padded_flow[changed * 3U + 2U] = 0.2F; // inv_z2 = 0.5 + 0.2 = 0.7

    const Intrinsics intrinsics{10.0F, 20.0F, 1.0F, 0.5F};
    const SceneFlowResult result = foundationflow::decode_scene_flow(
        padded_flow, padded_height, padded_width, padded_depth, height, width, intrinsics, depth_scale);

    ASSERT_EQ(result.height, height);
    ASSERT_EQ(result.width, width);
    ASSERT_EQ(result.flow2d.size(), static_cast<std::size_t>(height * width * 2));
    ASSERT_EQ(result.inverse_depth_change.size(), static_cast<std::size_t>(height * width));
    ASSERT_EQ(result.flow3d.size(), static_cast<std::size_t>(height * width * 3));
    ASSERT_EQ(result.depth2.size(), static_cast<std::size_t>(height * width));

    const auto out_changed = pixel_index(1, 2, width);
    EXPECT_FLOAT_EQ(result.flow2d[out_changed * 2U], 0.5F);
    EXPECT_FLOAT_EQ(result.flow2d[out_changed * 2U + 1U], -0.25F);
    EXPECT_NEAR(result.inverse_depth_change[out_changed], 0.4F, 1e-6F);
    EXPECT_NEAR(result.depth2[out_changed], (1.0F / 0.7F) / depth_scale, 1e-6F);

    // Unchanged pixel (0, 0): model depth 2.0 -> 1.0 metre; inverse depth unchanged.
    EXPECT_FLOAT_EQ(result.flow2d[0], 0.0F);
    EXPECT_FLOAT_EQ(result.inverse_depth_change[0], 0.0F);
    EXPECT_FLOAT_EQ(result.depth2[0], 1.0F);
    EXPECT_FLOAT_EQ(result.flow3d[0], 0.0F);

    const float z2 = 1.0F / 0.7F;
    const float expected_dx = ((z2 * (2.0F + 0.5F - 1.0F) / 10.0F) - (2.0F * (2.0F - 1.0F) / 10.0F)) / depth_scale;
    const float expected_dy = ((z2 * (1.0F - 0.25F - 0.5F) / 20.0F) - (2.0F * (1.0F - 0.5F) / 20.0F)) / depth_scale;
    const float expected_dz = (z2 - 2.0F) / depth_scale;
    EXPECT_NEAR(result.flow3d[out_changed * 3U], expected_dx, 1e-6F);
    EXPECT_NEAR(result.flow3d[out_changed * 3U + 1U], expected_dy, 1e-6F);
    EXPECT_NEAR(result.flow3d[out_changed * 3U + 2U], expected_dz, 1e-6F);
}

TEST(Postprocessing, RejectsInvalidArguments) {
    const std::vector<float> flow(static_cast<std::size_t>(4 * 5 * 3), 0.0F);
    const std::vector<float> depth(static_cast<std::size_t>(4 * 5), 1.0F);
    const Intrinsics good{100.0F, 100.0F, 2.0F, 1.0F};

    EXPECT_THROW(foundationflow::backproject_projective_flow(std::vector<float>(3, 0.0F), depth, 4, 5, good),
                 std::invalid_argument);
    EXPECT_THROW(foundationflow::backproject_projective_flow(flow, depth, 4, 5, Intrinsics{0.0F, 100.0F, 1.0F, 1.0F}),
                 std::invalid_argument);
    EXPECT_THROW(foundationflow::backproject_projective_flow(flow, depth, 4, 5, good, 0.0F), std::invalid_argument);

    EXPECT_THROW(foundationflow::decode_scene_flow(flow, 4, 5, depth, 5, 5, good), std::invalid_argument);
    EXPECT_THROW(foundationflow::decode_scene_flow(flow, 4, 5, depth, 4, 5, good, 0.0F), std::invalid_argument);
    EXPECT_THROW(foundationflow::decode_scene_flow(flow, 4, 5, depth, 4, 5, good, 2.0F, -1.0F), std::invalid_argument);
    EXPECT_THROW(foundationflow::decode_scene_flow(flow, 4, 5, depth, 4, 5, Intrinsics{100.0F, 100.0F, 1.0F, 1.0F},
                                                   std::numeric_limits<float>::quiet_NaN()),
                 std::invalid_argument);
}
