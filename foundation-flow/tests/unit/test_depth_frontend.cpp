#include <cmath>
#include <filesystem>
#include <foundationflow/depth_frontend.hpp>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <string>

namespace {

TEST(DepthBackend, ParsesAliases) {
    EXPECT_EQ(foundationflow::parse_depth_backend("precomputed"), foundationflow::DepthBackend::Precomputed);
    EXPECT_EQ(foundationflow::parse_depth_backend("none"), foundationflow::DepthBackend::Precomputed);
    EXPECT_EQ(foundationflow::parse_depth_backend("DA2"), foundationflow::DepthBackend::DepthAnythingV2);
    EXPECT_EQ(foundationflow::parse_depth_backend("depth-anything-v2"), foundationflow::DepthBackend::DepthAnythingV2);
    EXPECT_EQ(foundationflow::parse_depth_backend("depth_anything_v3"), foundationflow::DepthBackend::DepthAnythingV3);
    EXPECT_EQ(foundationflow::parse_depth_backend("DA3-metric"), foundationflow::DepthBackend::DepthAnythingV3);
    EXPECT_EQ(foundationflow::parse_depth_backend("FoundationStereo"), foundationflow::DepthBackend::FoundationStereo);
    EXPECT_EQ(foundationflow::parse_depth_backend("fs"), foundationflow::DepthBackend::FoundationStereo);
    EXPECT_STREQ(foundationflow::depth_backend_name(foundationflow::DepthBackend::DepthAnythingV2), "da2");
    EXPECT_STREQ(foundationflow::depth_backend_name(foundationflow::DepthBackend::DepthAnythingV3), "da3");
    EXPECT_STREQ(foundationflow::depth_backend_name(foundationflow::DepthBackend::FoundationStereo),
                 "foundationstereo");
    EXPECT_THROW(foundationflow::parse_depth_backend("unknown"), std::invalid_argument);
    EXPECT_THROW(foundationflow::parse_depth_backend(""), std::invalid_argument);
}

TEST(DepthBackend, CapabilityPredicates) {
    EXPECT_FALSE(foundationflow::depth_backend_requires_model(foundationflow::DepthBackend::Precomputed));
    EXPECT_TRUE(foundationflow::depth_backend_requires_model(foundationflow::DepthBackend::DepthAnythingV2));
    EXPECT_TRUE(foundationflow::depth_backend_requires_model(foundationflow::DepthBackend::DepthAnythingV3));
    EXPECT_TRUE(foundationflow::depth_backend_requires_model(foundationflow::DepthBackend::FoundationStereo));
    EXPECT_FALSE(foundationflow::depth_backend_requires_stereo(foundationflow::DepthBackend::Precomputed));
    EXPECT_FALSE(foundationflow::depth_backend_requires_stereo(foundationflow::DepthBackend::DepthAnythingV2));
    EXPECT_FALSE(foundationflow::depth_backend_requires_stereo(foundationflow::DepthBackend::DepthAnythingV3));
    EXPECT_TRUE(foundationflow::depth_backend_requires_stereo(foundationflow::DepthBackend::FoundationStereo));
}

TEST(DepthBackend, RoundToMultipleMatchesDepthAnything3Geometry) {
    EXPECT_EQ(foundationflow::depth_round_to_multiple(120, 14), 126);
    EXPECT_EQ(foundationflow::depth_round_to_multiple(112, 14), 112);
    EXPECT_EQ(foundationflow::depth_round_to_multiple(119, 14), 126); // tie goes to upper, matching DA3 C++
    EXPECT_EQ(foundationflow::depth_round_to_multiple(7, 14), 14);
    EXPECT_EQ(foundationflow::depth_round_to_multiple(5, 0), 5);

    const auto kitti = foundationflow::compute_depth_anything3_input_size(152, 640, 504);
    EXPECT_EQ(kitti.first, 126);
    EXPECT_EQ(kitti.second, 504);

    const auto square = foundationflow::compute_depth_anything3_input_size(512, 512, 504);
    EXPECT_EQ(square.first, 504);
    EXPECT_EQ(square.second, 504);

    const auto tiny = foundationflow::compute_depth_anything3_input_size(1, 1, 504);
    EXPECT_EQ(tiny.first, 504);
    EXPECT_EQ(tiny.second, 504);
    const auto strip = foundationflow::compute_depth_anything3_input_size(2, 1000, 504);
    EXPECT_EQ(strip.first, 14);
    EXPECT_EQ(strip.second, 504);

    const auto invalid = foundationflow::compute_depth_anything3_input_size(0, 640, 504);
    EXPECT_EQ(invalid.first, 0);
    EXPECT_EQ(invalid.second, 0);
}

TEST(DepthBackend, DepthAnything3MetricFocalScaling) {
    const foundationflow::Intrinsics intrinsics{371.806866F, 371.775357F, 314.104631F, 47.843417F};
    const float scale = foundationflow::compute_depth_anything3_metric_scale(intrinsics, 640, 152, 504, 126);
    const float fx_model = 371.806866F * 504.0F / 640.0F;
    const float fy_model = 371.775357F * 126.0F / 152.0F;
    const float expected = 0.5F * (fx_model + fy_model) / 300.0F;
    EXPECT_NEAR(scale, expected, 1.0e-6F);
    EXPECT_GT(scale, 0.0F);

    EXPECT_THROW(foundationflow::compute_depth_anything3_metric_scale(intrinsics, 0, 152, 504, 126),
                 std::invalid_argument);
    foundationflow::Intrinsics bad = intrinsics;
    bad.fx = 0.0F;
    EXPECT_THROW(foundationflow::compute_depth_anything3_metric_scale(bad, 640, 152, 504, 126), std::invalid_argument);
}

TEST(DepthBackend, StereoDisparityToMetricDepth) {
    cv::Mat disparity(2, 3, CV_32FC1);
    disparity.at<float>(0, 0) = 1.0F;
    disparity.at<float>(0, 1) = 2.0F;
    disparity.at<float>(0, 2) = 0.5F;
    disparity.at<float>(1, 0) = 0.0F;
    disparity.at<float>(1, 1) = -1.0F;
    disparity.at<float>(1, 2) = std::numeric_limits<float>::quiet_NaN();
    const cv::Mat depth = foundationflow::depth_from_stereo_disparity(disparity, 500.0F, 0.12F, 0.5F);
    ASSERT_EQ(depth.type(), CV_32FC1);
    EXPECT_FLOAT_EQ(depth.at<float>(0, 0), 60.0F);
    EXPECT_FLOAT_EQ(depth.at<float>(0, 1), 30.0F);
    EXPECT_FLOAT_EQ(depth.at<float>(0, 2), 0.0F);
    EXPECT_FLOAT_EQ(depth.at<float>(1, 0), 0.0F);
    EXPECT_FLOAT_EQ(depth.at<float>(1, 1), 0.0F);
    EXPECT_FLOAT_EQ(depth.at<float>(1, 2), 0.0F);

    EXPECT_THROW(foundationflow::depth_from_stereo_disparity(cv::Mat(), 500.0F, 0.12F), std::invalid_argument);
    EXPECT_THROW(foundationflow::depth_from_stereo_disparity(disparity, 0.0F, 0.12F), std::invalid_argument);
    EXPECT_THROW(foundationflow::depth_from_stereo_disparity(disparity, 500.0F, 0.0F), std::invalid_argument);
}

TEST(DepthBackend, ConfigValidationAndCompiledRuntimeProbe) {
    foundationflow::DepthFrontendConfig config;
    config.backend = foundationflow::DepthBackend::Precomputed;
    EXPECT_THROW(foundationflow::DepthFrontend::create(config), std::invalid_argument);

    config.backend = foundationflow::DepthBackend::DepthAnythingV3;
    config.model_path = "/tmp/definitely-not-a-real-depth-model.onnx";
    EXPECT_THROW(foundationflow::DepthFrontend::create(config), std::invalid_argument);

    const std::filesystem::path temp_model =
        std::filesystem::temp_directory_path() / "foundationflow_depth_config_test.onnx";
    {
        std::ofstream out(temp_model, std::ios::binary);
        out << "not a real onnx model";
    }
    config.model_path = temp_model.string();
    if (!foundationflow::depth_frontend_compiled_with_onnx_runtime()) {
        // The external native-TensorRT build validates --depth-device before loading the model,
        // so select tensorrt explicitly to exercise the invalid-model error path there.
        config.device = "tensorrt";
        EXPECT_THROW(foundationflow::DepthFrontend::create(config), std::runtime_error);
        EXPECT_TRUE(foundationflow::depth_frontend_available_providers().empty());
    } else {
        EXPECT_THROW(foundationflow::DepthFrontend::create(config), std::runtime_error);
        EXPECT_FALSE(foundationflow::depth_frontend_available_providers().empty());
    }
    config.backend = foundationflow::DepthBackend::FoundationStereo;
    config.baseline_m = 0.0F;
    EXPECT_THROW(foundationflow::DepthFrontend::create(config), std::invalid_argument);
    std::filesystem::remove(temp_model);
}

} // namespace
