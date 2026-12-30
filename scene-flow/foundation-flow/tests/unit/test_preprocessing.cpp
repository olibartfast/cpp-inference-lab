#include <array>
#include <cmath>
#include <foundationflow/preprocessing.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <opencv2/core.hpp>
#include <stdexcept>

namespace {

using foundationflow::PreparedInputs;

cv::Mat make_bgr(int height, int width) {
    cv::Mat image(height, width, CV_8UC3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            image.at<cv::Vec3b>(y, x) =
                cv::Vec3b(static_cast<unsigned char>((x * 3 + y) % 256), static_cast<unsigned char>((y * 5 + 7) % 256),
                          static_cast<unsigned char>((x + y * 11 + 13) % 256));
        }
    }
    return image;
}

cv::Mat make_depth_f32(int height, int width, float base) {
    cv::Mat depth(height, width, CV_32FC1);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            depth.at<float>(y, x) = base + static_cast<float>(y * width + x);
        }
    }
    return depth;
}

std::size_t pixel_index(int y, int x, int width) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
}

} // namespace

TEST(Preprocessing, PadsToMultipleOf16WithReplicatePadding) {
    constexpr int height = 17;
    constexpr int width = 19;
    const cv::Mat image1 = make_bgr(height, width);
    const cv::Mat image2 = make_bgr(height, width);
    const cv::Mat depth1 = make_depth_f32(height, width, 0.25F);
    const cv::Mat depth2 = make_depth_f32(height, width, 1.5F);

    const PreparedInputs prepared = foundationflow::prepare_images_and_depths(image1, image2, depth1, depth2);

    ASSERT_EQ(prepared.original_height, 17);
    ASSERT_EQ(prepared.original_width, 19);
    ASSERT_EQ(prepared.pad_h, 15);
    ASSERT_EQ(prepared.pad_w, 13);
    ASSERT_EQ(prepared.padded_height, 32);
    ASSERT_EQ(prepared.padded_width, 32);
    ASSERT_EQ(prepared.image1.size(), static_cast<std::size_t>(3 * 32 * 32));
    ASSERT_EQ(prepared.image2.size(), static_cast<std::size_t>(3 * 32 * 32));
    ASSERT_EQ(prepared.depth1.size(), static_cast<std::size_t>(32 * 32));
    ASSERT_EQ(prepared.depth2.size(), static_cast<std::size_t>(32 * 32));

    const cv::Vec3b last = image1.at<cv::Vec3b>(height - 1, width - 1);
    const std::size_t plane = 32U * 32U;
    const std::size_t bottom_right = pixel_index(31, 31, 32);
    EXPECT_FLOAT_EQ(prepared.image1[bottom_right], (static_cast<float>(last[2]) / 255.0F - 0.485F) / 0.229F);
    EXPECT_FLOAT_EQ(prepared.image1[plane + bottom_right], (static_cast<float>(last[1]) / 255.0F - 0.456F) / 0.224F);
    EXPECT_FLOAT_EQ(prepared.image1[2U * plane + bottom_right],
                    (static_cast<float>(last[0]) / 255.0F - 0.406F) / 0.225F);

    // A pixel in the right padding replicates the last valid column.
    const cv::Vec3b edge = image1.at<cv::Vec3b>(4, width - 1);
    const std::size_t padded = pixel_index(4, 25, 32);
    EXPECT_FLOAT_EQ(prepared.image1[padded], (static_cast<float>(edge[2]) / 255.0F - 0.485F) / 0.229F);

    // Depth is scaled into model units and padded by replication.
    const float last_depth = depth1.at<float>(height - 1, width - 1);
    EXPECT_FLOAT_EQ(prepared.depth1[pixel_index(16, 18, 32)], last_depth * 2.0F);
    EXPECT_FLOAT_EQ(prepared.depth1[bottom_right], last_depth * 2.0F);
    EXPECT_FLOAT_EQ(prepared.depth1[pixel_index(20, 3, 32)], depth1.at<float>(16, 3) * 2.0F);
    EXPECT_FLOAT_EQ(prepared.depth2[pixel_index(0, 18, 32)], depth2.at<float>(0, 18) * 2.0F);
}

TEST(Preprocessing, NormalizesBgrToRgbImageNetOrderAndLayout) {
    const cv::Mat image(16, 16, CV_8UC3, cv::Scalar(10, 20, 30)); // B=10, G=20, R=30
    const cv::Mat depth(16, 16, CV_32FC1, cv::Scalar(1.0F));

    const PreparedInputs prepared = foundationflow::prepare_images_and_depths(image, image, depth, depth);
    ASSERT_EQ(prepared.pad_h, 0);
    ASSERT_EQ(prepared.pad_w, 0);
    ASSERT_EQ(prepared.image1.size(), static_cast<std::size_t>(3 * 16 * 16));

    const float expected_r = (30.0F / 255.0F - 0.485F) / 0.229F;
    const float expected_g = (20.0F / 255.0F - 0.456F) / 0.224F;
    const float expected_b = (10.0F / 255.0F - 0.406F) / 0.225F;
    constexpr std::size_t plane = 16U * 16U;
    for (std::size_t index = 0; index < plane; ++index) {
        EXPECT_FLOAT_EQ(prepared.image1[index], expected_r);
        EXPECT_FLOAT_EQ(prepared.image1[plane + index], expected_g);
        EXPECT_FLOAT_EQ(prepared.image1[2U * plane + index], expected_b);
    }
}

TEST(Preprocessing, ScalesDepthAndPreservesMissingValues) {
    cv::Mat depth1(16, 16, CV_32FC1, cv::Scalar(2.0F));
    depth1.at<float>(0, 0) = 0.0F;
    depth1.at<float>(0, 1) = -1.25F;
    depth1.at<float>(0, 2) = std::numeric_limits<float>::quiet_NaN();
    depth1.at<float>(0, 3) = std::numeric_limits<float>::infinity();
    const cv::Mat depth2(16, 16, CV_32FC1, cv::Scalar(0.0F));
    const cv::Mat image(16, 16, CV_8UC3, cv::Scalar(0, 0, 0));

    const PreparedInputs prepared = foundationflow::prepare_images_and_depths(image, image, depth1, depth2, 0.19F, 16);

    EXPECT_FLOAT_EQ(prepared.depth1[pixel_index(0, 0, 16)], 0.0F);
    EXPECT_FLOAT_EQ(prepared.depth1[pixel_index(0, 1, 16)], -1.25F * 0.19F);
    EXPECT_TRUE(std::isnan(prepared.depth1[pixel_index(0, 2, 16)]));
    EXPECT_TRUE(std::isinf(prepared.depth1[pixel_index(0, 3, 16)]));
    EXPECT_FLOAT_EQ(prepared.depth1[pixel_index(1, 0, 16)], 2.0F * 0.19F);
    EXPECT_FLOAT_EQ(prepared.depth2[pixel_index(5, 5, 16)], 0.0F);
}

TEST(Preprocessing, SupportsFloat64Depth) {
    const cv::Mat image(16, 16, CV_8UC3, cv::Scalar(1, 2, 3));
    const cv::Mat depth1(16, 16, CV_64FC1, cv::Scalar(3.5));
    const cv::Mat depth2(16, 16, CV_64FC1, cv::Scalar(4.5));

    const PreparedInputs prepared = foundationflow::prepare_images_and_depths(image, image, depth1, depth2);
    EXPECT_FLOAT_EQ(prepared.depth1[0], 7.0F);
    EXPECT_FLOAT_EQ(prepared.depth2[0], 9.0F);
}

TEST(Preprocessing, RejectsInvalidInputs) {
    const cv::Mat image = make_bgr(16, 16);
    const cv::Mat depth = make_depth_f32(16, 16, 1.0F);
    const cv::Mat wrong_type(16, 16, CV_8UC1, cv::Scalar(0));
    const cv::Mat wrong_size = make_bgr(8, 16);
    const cv::Mat wrong_depth_type(16, 16, CV_16UC1, cv::Scalar(1));

    EXPECT_THROW(foundationflow::prepare_images_and_depths(cv::Mat(), image, depth, depth), std::invalid_argument);
    EXPECT_THROW(foundationflow::prepare_images_and_depths(wrong_type, wrong_type, depth, depth),
                 std::invalid_argument);
    EXPECT_THROW(foundationflow::prepare_images_and_depths(image, wrong_size, depth, depth), std::invalid_argument);
    EXPECT_THROW(foundationflow::prepare_images_and_depths(image, image, wrong_size, depth), std::invalid_argument);
    EXPECT_THROW(foundationflow::prepare_images_and_depths(image, image, wrong_depth_type, depth),
                 std::invalid_argument);
    EXPECT_THROW(foundationflow::prepare_images_and_depths(image, image, depth, depth, 0.0F), std::invalid_argument);
    EXPECT_THROW(foundationflow::prepare_images_and_depths(image, image, depth, depth, 2.0F, 0), std::invalid_argument);
}

TEST(Preprocessing, CropsProjectiveFlowAndDepthWithoutScaling) {
    constexpr int padded_height = 16;
    constexpr int padded_width = 16;
    constexpr int height = 10;
    constexpr int width = 9;
    std::vector<float> flow(static_cast<std::size_t>(padded_height * padded_width * 3));
    std::vector<float> depth(static_cast<std::size_t>(padded_height * padded_width));
    for (int y = 0; y < padded_height; ++y) {
        for (int x = 0; x < padded_width; ++x) {
            const auto index = pixel_index(y, x, padded_width);
            flow[index * 3U] = static_cast<float>(y * 1000 + x * 10 + 1);
            flow[index * 3U + 1U] = static_cast<float>(y * 1000 + x * 10 + 2);
            flow[index * 3U + 2U] = static_cast<float>(y * 1000 + x * 10 + 3);
            depth[index] = static_cast<float>(y * 100 + x);
        }
    }

    const std::vector<float> cropped_flow =
        foundationflow::crop_projective_flow(flow, padded_height, padded_width, height, width);
    const std::vector<float> cropped_depth =
        foundationflow::crop_depth(depth, padded_height, padded_width, height, width);
    ASSERT_EQ(cropped_flow.size(), static_cast<std::size_t>(height * width * 3));
    ASSERT_EQ(cropped_depth.size(), static_cast<std::size_t>(height * width));
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto dst = pixel_index(y, x, width);
            const auto src = pixel_index(y, x, padded_width);
            EXPECT_FLOAT_EQ(cropped_flow[dst * 3U], flow[src * 3U]);
            EXPECT_FLOAT_EQ(cropped_flow[dst * 3U + 1U], flow[src * 3U + 1U]);
            EXPECT_FLOAT_EQ(cropped_flow[dst * 3U + 2U], flow[src * 3U + 2U]);
            EXPECT_FLOAT_EQ(cropped_depth[dst], depth[src]);
        }
    }

    EXPECT_THROW(foundationflow::crop_projective_flow(flow, 16, 16, 17, 9), std::invalid_argument);
    EXPECT_THROW(foundationflow::crop_projective_flow(std::vector<float>(flow.size() - 1U), 16, 16, 10, 9),
                 std::invalid_argument);
    EXPECT_THROW(foundationflow::crop_depth(std::vector<float>(depth.size() - 1U), 16, 16, 10, 9),
                 std::invalid_argument);
}
