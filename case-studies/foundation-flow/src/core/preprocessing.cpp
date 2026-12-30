#include <array>
#include <cmath>
#include <cstddef>
#include <foundationflow/preprocessing.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>

namespace foundationflow {
namespace {

constexpr std::array<float, 3> kImageMean{0.485F, 0.456F, 0.406F};
constexpr std::array<float, 3> kImageStd{0.229F, 0.224F, 0.225F};

std::string shape_text(const cv::Mat &mat) {
    return "(" + std::to_string(mat.rows) + "x" + std::to_string(mat.cols) + ", type=" + std::to_string(mat.type()) +
           ")";
}

void require_bgr_image(const cv::Mat &image, const char *name) {
    if (image.empty() || image.type() != CV_8UC3) {
        throw std::invalid_argument(std::string(name) + " must be a non-empty CV_8UC3 BGR image, got " +
                                    shape_text(image));
    }
}

void require_depth(const cv::Mat &depth, const char *name) {
    if (depth.empty() || depth.channels() != 1 || (depth.depth() != CV_32F && depth.depth() != CV_64F)) {
        throw std::invalid_argument(
            std::string(name) + " must be a non-empty single-channel CV_32F or CV_64F image, got " + shape_text(depth));
    }
}

cv::Mat pad_replicate(const cv::Mat &source, int pad_w, int pad_h) {
    if (pad_w == 0 && pad_h == 0) {
        return source.clone();
    }
    cv::Mat padded;
    cv::copyMakeBorder(source, padded, 0, pad_h, 0, pad_w, cv::BORDER_REPLICATE);
    return padded;
}

void normalize_bgr_to_nchw(const cv::Mat &bgr, std::vector<float> &out) {
    const auto rows = static_cast<std::size_t>(bgr.rows);
    const auto cols = static_cast<std::size_t>(bgr.cols);
    const std::size_t plane = rows * cols;
    out.assign(plane * 3U, 0.0F);

    for (int y = 0; y < bgr.rows; ++y) {
        const auto *row = bgr.ptr<cv::Vec3b>(y);
        for (int x = 0; x < bgr.cols; ++x) {
            const cv::Vec3b &pixel = row[x];
            const std::size_t index = static_cast<std::size_t>(y) * cols + static_cast<std::size_t>(x);
            // OpenCV stores BGR; normalize in RGB order like upstream normalize_image.
            const std::array<float, 3> rgb{static_cast<float>(pixel[2]), static_cast<float>(pixel[1]),
                                           static_cast<float>(pixel[0])};
            for (std::size_t channel = 0; channel < 3U; ++channel) {
                const float unit = rgb[channel] / 255.0F;
                out[channel * plane + index] = (unit - kImageMean[channel]) / kImageStd[channel];
            }
        }
    }
}

void scale_depth(const cv::Mat &depth_padded, float depth_scale, std::vector<float> &out) {
    cv::Mat depth_f32;
    if (depth_padded.depth() == CV_32F) {
        depth_f32 = depth_padded.isContinuous() ? depth_padded : depth_padded.clone();
    } else {
        depth_padded.convertTo(depth_f32, CV_32F);
    }
    const auto rows = static_cast<std::size_t>(depth_f32.rows);
    const auto cols = static_cast<std::size_t>(depth_f32.cols);
    out.resize(rows * cols);
    for (int y = 0; y < depth_f32.rows; ++y) {
        const auto *row = depth_f32.ptr<float>(y);
        for (int x = 0; x < depth_f32.cols; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * cols + static_cast<std::size_t>(x);
            out[index] = row[x] * depth_scale;
        }
    }
}

} // namespace

PreparedInputs prepare_images_and_depths(const cv::Mat &bgr_image1, const cv::Mat &bgr_image2,
                                         const cv::Mat &depth1_meters, const cv::Mat &depth2_meters, float depth_scale,
                                         int coarsest_scale) {
    require_bgr_image(bgr_image1, "bgr_image1");
    require_bgr_image(bgr_image2, "bgr_image2");
    require_depth(depth1_meters, "depth1_meters");
    require_depth(depth2_meters, "depth2_meters");
    if (bgr_image1.size() != bgr_image2.size()) {
        throw std::invalid_argument("image1 and image2 must have the same size");
    }
    if (depth1_meters.size() != bgr_image1.size() || depth2_meters.size() != bgr_image1.size()) {
        throw std::invalid_argument("depth maps must have the same size as the images");
    }
    if (coarsest_scale <= 0) {
        throw std::invalid_argument("coarsest_scale must be positive");
    }
    if (!std::isfinite(depth_scale) || depth_scale <= 0.0F) {
        throw std::invalid_argument("depth_scale must be finite and positive");
    }

    const int height = bgr_image1.rows;
    const int width = bgr_image1.cols;
    const int pad_h = (coarsest_scale - (height % coarsest_scale)) % coarsest_scale;
    const int pad_w = (coarsest_scale - (width % coarsest_scale)) % coarsest_scale;

    const cv::Mat padded_image1 = pad_replicate(bgr_image1, pad_w, pad_h);
    const cv::Mat padded_image2 = pad_replicate(bgr_image2, pad_w, pad_h);
    const cv::Mat padded_depth1 = pad_replicate(depth1_meters, pad_w, pad_h);
    const cv::Mat padded_depth2 = pad_replicate(depth2_meters, pad_w, pad_h);

    PreparedInputs out;
    out.original_height = height;
    out.original_width = width;
    out.pad_w = pad_w;
    out.pad_h = pad_h;
    out.padded_height = padded_image1.rows;
    out.padded_width = padded_image1.cols;

    normalize_bgr_to_nchw(padded_image1, out.image1);
    normalize_bgr_to_nchw(padded_image2, out.image2);
    scale_depth(padded_depth1, depth_scale, out.depth1);
    scale_depth(padded_depth2, depth_scale, out.depth2);
    return out;
}

std::vector<float> crop_projective_flow(const std::vector<float> &padded_flow, int padded_height, int padded_width,
                                        int height, int width) {
    if (padded_height <= 0 || padded_width <= 0 || height <= 0 || width <= 0 || height > padded_height ||
        width > padded_width) {
        throw std::invalid_argument("invalid padded or target dimensions for crop_projective_flow");
    }
    const auto expected = static_cast<std::size_t>(padded_height) * static_cast<std::size_t>(padded_width) * 3U;
    if (padded_flow.size() != expected) {
        throw std::invalid_argument("padded_flow size does not match padded_height * padded_width * 3");
    }

    const auto pw = static_cast<std::size_t>(padded_width);
    const auto w = static_cast<std::size_t>(width);
    std::vector<float> out(static_cast<std::size_t>(height) * w * 3U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t src = (static_cast<std::size_t>(y) * pw + static_cast<std::size_t>(x)) * 3U;
            const std::size_t dst = (static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)) * 3U;
            out[dst] = padded_flow[src];
            out[dst + 1U] = padded_flow[src + 1U];
            out[dst + 2U] = padded_flow[src + 2U];
        }
    }
    return out;
}

std::vector<float> crop_depth(const std::vector<float> &padded_depth, int padded_height, int padded_width, int height,
                              int width) {
    if (padded_height <= 0 || padded_width <= 0 || height <= 0 || width <= 0 || height > padded_height ||
        width > padded_width) {
        throw std::invalid_argument("invalid padded or target dimensions for crop_depth");
    }
    const auto expected = static_cast<std::size_t>(padded_height) * static_cast<std::size_t>(padded_width);
    if (padded_depth.size() != expected) {
        throw std::invalid_argument("padded_depth size does not match padded_height * padded_width");
    }

    const auto pw = static_cast<std::size_t>(padded_width);
    const auto w = static_cast<std::size_t>(width);
    std::vector<float> out(static_cast<std::size_t>(height) * w);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t src = static_cast<std::size_t>(y) * pw + static_cast<std::size_t>(x);
            const std::size_t dst = static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x);
            out[dst] = padded_depth[src];
        }
    }
    return out;
}

} // namespace foundationflow
