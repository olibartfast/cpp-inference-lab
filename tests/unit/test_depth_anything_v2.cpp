#include <cmath>
#include <depthanythingv2/depth_anything_v2.hpp>
#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <stdexcept>

TEST(MakeImageTensor, DirectResizeAndNorm) {
    cv::Mat bgr(2, 2, CV_8UC3);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            bgr.at<cv::Vec3b>(y, x) = cv::Vec3b{10, 20, 30};
        }
    }
    const std::vector<float> tensor = depthanythingv2::make_image_tensor(bgr, 2, 2);
    ASSERT_EQ(tensor.size(), 12U);
    const float r = 30.0F / 255.0F;
    const float g = 20.0F / 255.0F;
    const float b = 10.0F / 255.0F;
    EXPECT_NEAR(tensor[0], (r - 0.485F) / 0.229F, 1e-5F);
    EXPECT_NEAR(tensor[4], (g - 0.456F) / 0.224F, 1e-5F);
    EXPECT_NEAR(tensor[8], (b - 0.406F) / 0.225F, 1e-5F);
}

TEST(MakeImageTensor, RejectsBadInput) {
    EXPECT_THROW(
        {
            const auto t = depthanythingv2::make_image_tensor(cv::Mat(), 518, 518);
            (void)t;
        },
        std::invalid_argument);
    cv::Mat bgr(2, 2, CV_8UC3, cv::Scalar(1, 2, 3));
    EXPECT_THROW(
        {
            const auto t = depthanythingv2::make_image_tensor(bgr, 0, 518);
            (void)t;
        },
        std::invalid_argument);
}

TEST(ResizeDepth, CubicResizeAndSanitize) {
    cv::Mat raw(1, 3, CV_32FC1);
    raw.at<float>(0, 0) = 2.5F;
    raw.at<float>(0, 1) = 0.0F;
    raw.at<float>(0, 2) = NAN;
    const cv::Mat depth = depthanythingv2::resize_depth_to_frame(raw, 6, 2);
    ASSERT_EQ(depth.type(), CV_32FC1);
    EXPECT_EQ(depth.cols, 6);
    EXPECT_EQ(depth.rows, 2);
    EXPECT_TRUE(cv::checkRange(depth));
    for (int y = 0; y < depth.rows; ++y) {
        const float *row = depth.ptr<float>(y);
        for (int x = 0; x < depth.cols; ++x) {
            EXPECT_GE(row[x], 0.0F);
            EXPECT_TRUE(std::isfinite(row[x]));
        }
    }
}

TEST(Create, RejectsInvalidConfig) {
    depthanythingv2::Config config;
    config.process_res = 4;
    EXPECT_THROW(depthanythingv2::DepthAnythingV2::create("/tmp/does-not-exist.onnx", config), std::invalid_argument);
    config.process_res = 518;
    config.device = "bogus";
    EXPECT_THROW(depthanythingv2::DepthAnythingV2::create("/tmp/does-not-exist.onnx", config), std::invalid_argument);
    config.device = "cpu";
    EXPECT_THROW(depthanythingv2::DepthAnythingV2::create("/tmp/does-not-exist.onnx", config), std::invalid_argument);
}

TEST(Runtime, ReportsCompiledBackend) {
#ifdef DEPTHANYTHINGV2_WITH_ONNX_RUNTIME
    EXPECT_TRUE(depthanythingv2::compiled_with_onnx_runtime());
    EXPECT_FALSE(depthanythingv2::compiled_with_tensorrt());
#elif defined(DEPTHANYTHINGV2_WITH_TENSORRT)
    EXPECT_FALSE(depthanythingv2::compiled_with_onnx_runtime());
    EXPECT_TRUE(depthanythingv2::compiled_with_tensorrt());
#else
    EXPECT_FALSE(depthanythingv2::compiled_with_onnx_runtime());
    EXPECT_FALSE(depthanythingv2::compiled_with_tensorrt());
#endif
}
