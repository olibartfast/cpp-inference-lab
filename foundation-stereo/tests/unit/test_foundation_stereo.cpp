#include <cmath>
#include <filesystem>
#include <foundationstereo/foundation_stereo.hpp>
#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <stdexcept>

TEST(DepthFromDisparity, ConvertsAndMasks) {
    cv::Mat disp(1, 4, CV_32FC1);
    disp.at<float>(0, 0) = 10.0F;
    disp.at<float>(0, 1) = 0.25F;
    disp.at<float>(0, 2) = 0.5F;
    disp.at<float>(0, 3) = NAN;
    const cv::Mat depth = foundationstereo::depth_from_disparity(disp, 100.0F, 0.12F, 0.5F);
    ASSERT_EQ(depth.type(), CV_32FC1);
    ASSERT_EQ(depth.cols, 4);
    EXPECT_NEAR(depth.at<float>(0, 0), 1.2F, 1e-6F);
    EXPECT_FLOAT_EQ(depth.at<float>(0, 1), 0.0F);
    EXPECT_FLOAT_EQ(depth.at<float>(0, 2), 0.0F);
    EXPECT_FLOAT_EQ(depth.at<float>(0, 3), 0.0F);
}

TEST(DepthFromDisparity, ValidatesArguments) {
    const cv::Mat disp(2, 2, CV_32FC1, cv::Scalar(1.0F));
    EXPECT_THROW(
        {
            const cv::Mat d = foundationstereo::depth_from_disparity(cv::Mat(), 100.0F, 0.1F);
            (void)d;
        },
        std::invalid_argument);
    EXPECT_THROW(
        {
            const cv::Mat d = foundationstereo::depth_from_disparity(disp, 0.0F, 0.1F);
            (void)d;
        },
        std::invalid_argument);
    EXPECT_THROW(
        {
            const cv::Mat d = foundationstereo::depth_from_disparity(disp, 100.0F, 0.0F);
            (void)d;
        },
        std::invalid_argument);
    EXPECT_THROW(
        {
            const cv::Mat d = foundationstereo::depth_from_disparity(disp, 100.0F, 0.1F, -1.0F);
            (void)d;
        },
        std::invalid_argument);
}

TEST(MakeImageTensor, LayoutAndValues) {
    cv::Mat bgr(2, 2, CV_8UC3);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            bgr.at<cv::Vec3b>(y, x) = cv::Vec3b{10, 20, 30};
        }
    }
    const std::vector<float> tensor = foundationstereo::make_image_tensor(bgr, 2, 2);
    ASSERT_EQ(tensor.size(), 12U);
    // BGR 10,20,30 -> RGB 30,20,10 in CHW order.
    EXPECT_FLOAT_EQ(tensor[0], 30.0F);
    EXPECT_FLOAT_EQ(tensor[4], 20.0F);
    EXPECT_FLOAT_EQ(tensor[8], 10.0F);
}

TEST(Create, RejectsInvalidConfigBeforeLoading) {
    foundationstereo::Config config;
    config.baseline_m = 0.0F;
    EXPECT_THROW(foundationstereo::FoundationStereo::create("/tmp/does-not-exist.onnx", config), std::invalid_argument);
    config.baseline_m = 0.12F;
    config.min_disparity = -1.0F;
    EXPECT_THROW(foundationstereo::FoundationStereo::create("/tmp/does-not-exist.onnx", config), std::invalid_argument);
    config.min_disparity = 0.5F;
    config.device = "bogus";
    EXPECT_THROW(foundationstereo::FoundationStereo::create("/tmp/does-not-exist.onnx", config), std::invalid_argument);
    config.device = "cpu";
    EXPECT_THROW(foundationstereo::FoundationStereo::create("/tmp/does-not-exist.onnx", config), std::invalid_argument);
}

TEST(Runtime, ReportsCompiledBackend) {
#ifdef FOUNDATIONSTEREO_WITH_ONNX_RUNTIME
    EXPECT_TRUE(foundationstereo::compiled_with_onnx_runtime());
    EXPECT_FALSE(foundationstereo::compiled_with_tensorrt());
#elif defined(FOUNDATIONSTEREO_WITH_TENSORRT)
    EXPECT_FALSE(foundationstereo::compiled_with_onnx_runtime());
    EXPECT_TRUE(foundationstereo::compiled_with_tensorrt());
#else
    EXPECT_FALSE(foundationstereo::compiled_with_onnx_runtime());
    EXPECT_FALSE(foundationstereo::compiled_with_tensorrt());
#endif
}
