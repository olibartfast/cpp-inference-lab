#pragma once

#include "demo_io.hpp"

#include <filesystem>
#include <foundationflow/depth_frontend.hpp>
#include <foundationflow/types.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
#include <string>
#include <utility>

namespace ff_depth_cli {

struct Options {
    std::string backend_name{"precomputed"};
    std::string model_path;
    std::string device;
    int process_res{0};
    float baseline_m{0.0F};
    float min_disparity{0.5F};
    std::string right1;
    std::string right2;
    std::string save_depth_out;
};

inline std::string help_text() {
    return "[--depth-backend precomputed|da2|da3|foundationstereo] [--depth-model ONNX] "
           "[--depth-device cpu|cuda|tensorrt] [--depth-process-res N] "
           "[--right1 IMG --right2 IMG --baseline-m M [--min-disparity P]] [--save-depth-out DIR]";
}

/// Consume one depth-related CLI flag. Returns false if the flag is not a depth option.
inline bool consume_option(const std::string &flag, int &index, int argc, char **argv, Options &options) {
    auto value = [&]() -> std::string {
        if (index + 1 >= argc) {
            throw std::runtime_error("missing value for " + flag);
        }
        return argv[++index];
    };
    if (flag == "--depth-backend") {
        options.backend_name = value();
        return true;
    }
    if (flag == "--depth-model") {
        options.model_path = value();
        return true;
    }
    if (flag == "--depth-device") {
        options.device = value();
        return true;
    }
    if (flag == "--depth-process-res") {
        options.process_res = std::stoi(value());
        if (options.process_res <= 0) {
            throw std::runtime_error("--depth-process-res must be positive");
        }
        return true;
    }
    if (flag == "--right1") {
        options.right1 = value();
        return true;
    }
    if (flag == "--right2") {
        options.right2 = value();
        return true;
    }
    if (flag == "--baseline-m") {
        options.baseline_m = std::stof(value());
        return true;
    }
    if (flag == "--min-disparity") {
        options.min_disparity = std::stof(value());
        return true;
    }
    if (flag == "--save-depth-out") {
        options.save_depth_out = value();
        return true;
    }
    return false;
}

inline foundationflow::DepthFrontendConfig make_config(const Options &options, foundationflow::DepthBackend backend,
                                                       const std::string &fallback_device) {
    foundationflow::DepthFrontendConfig config;
    config.backend = backend;
    config.model_path = options.model_path;
    config.device = options.device.empty() ? fallback_device : options.device;
    config.process_res = options.process_res;
    config.baseline_m = options.baseline_m;
    config.min_disparity = options.min_disparity;
    return config;
}

inline std::pair<cv::Mat, cv::Mat> estimate_pair(const foundationflow::DepthFrontend &frontend, const cv::Mat &image1,
                                                 const cv::Mat &image2, const foundationflow::Intrinsics &intrinsics,
                                                 const std::string &right1_path, const std::string &right2_path) {
    if (frontend.backend() == foundationflow::DepthBackend::FoundationStereo) {
        if (right1_path.empty() || right2_path.empty()) {
            throw std::runtime_error("FoundationStereo requires --right1 and --right2 (or right1/right2 TSV columns)");
        }
        const cv::Mat right1 = cv::imread(right1_path, cv::IMREAD_COLOR);
        const cv::Mat right2 = cv::imread(right2_path, cv::IMREAD_COLOR);
        if (right1.empty() || right2.empty()) {
            throw std::runtime_error("failed to read right stereo image(s) for FoundationStereo");
        }
        return {frontend.estimate_stereo(image1, right1, intrinsics),
                frontend.estimate_stereo(image2, right2, intrinsics)};
    }
    return {frontend.estimate_monocular(image1, intrinsics), frontend.estimate_monocular(image2, intrinsics)};
}

inline void save_depth_pair(const std::string &out_dir, const cv::Mat &depth1, const cv::Mat &depth2) {
    if (out_dir.empty()) {
        return;
    }
    ff_demo_io::ensure_output_dir(out_dir);
    const cv::Mat depth1_f32 = depth1.isContinuous() && depth1.type() == CV_32FC1 ? depth1 : depth1.clone();
    const cv::Mat depth2_f32 = depth2.isContinuous() && depth2.type() == CV_32FC1 ? depth2 : depth2.clone();
    ff_demo_io::write_npy((std::filesystem::path(out_dir) / "depth1.npy").string(), depth1_f32.ptr<float>(0),
                          {depth1_f32.rows, depth1_f32.cols});
    ff_demo_io::write_npy((std::filesystem::path(out_dir) / "depth2.npy").string(), depth2_f32.ptr<float>(0),
                          {depth2_f32.rows, depth2_f32.cols});
}

} // namespace ff_depth_cli
