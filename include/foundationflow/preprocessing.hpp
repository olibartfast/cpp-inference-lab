#pragma once

#include <foundationflow/config.hpp>
#include <opencv2/core.hpp>
#include <vector>

namespace foundationflow {

// Padded, normalized model inputs for one RGB-D pair.
// Image buffers are NCHW float32 (1, 3, padded_height, padded_width), RGB order and
// ImageNet-normalized. Depth buffers hold padded_height * padded_width float32 values in
// model depth units; the engine reshapes them to (1, padded_height, padded_width). Missing
// depth values (zero, negative, non-finite) are preserved.
struct PreparedInputs {
    int original_height{};
    int original_width{};
    int padded_height{};
    int padded_width{};
    int pad_w{};
    int pad_h{};
    std::vector<float> image1;
    std::vector<float> image2;
    std::vector<float> depth1;
    std::vector<float> depth2;
};

/**
 * Match upstream prepare_images_and_depths:
 *   1. pad the bottom/right to a multiple of @p coarsest_scale with replicate padding;
 *   2. convert BGR images to RGB, divide by 255, and apply ImageNet mean/std normalization;
 *   3. multiply depth (metres) by @p depth_scale into model units.
 *
 * @param bgr_image1, bgr_image2 CV_8UC3 OpenCV BGR images of the same non-empty size.
 * @param depth1_meters, depth2_meters single-channel CV_32F or CV_64F depth in metres,
 *        matching the image size.
 * @throws std::invalid_argument on unsupported types, mismatched sizes, or non-positive
 *         scale settings.
 */
PreparedInputs prepare_images_and_depths(const cv::Mat &bgr_image1, const cv::Mat &bgr_image2,
                                         const cv::Mat &depth1_meters, const cv::Mat &depth2_meters,
                                         float depth_scale = kDefaultDepthScale, int coarsest_scale = kCoarsestScale);

/**
 * Crop a padded projective-flow map (H*W*3: du, dv, d(1/Z)) to its original size.
 * @throws std::invalid_argument on inconsistent dimensions or buffer size.
 */
std::vector<float> crop_projective_flow(const std::vector<float> &padded_flow, int padded_height, int padded_width,
                                        int height, int width);

/**
 * Crop a padded single-channel map to its original size.
 * @throws std::invalid_argument on inconsistent dimensions or buffer size.
 */
std::vector<float> crop_depth(const std::vector<float> &padded_depth, int padded_height, int padded_width, int height,
                              int width);

} // namespace foundationflow
