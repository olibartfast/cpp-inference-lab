#include "demo_io.hpp"

#include <algorithm>
#include <chrono>
#include <foundationflow/api.hpp>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Args {
    std::string weights;
    std::string image1;
    std::string image2;
    std::string depth1;
    std::string depth2;
    std::string intrinsics;
    std::string out_dir;
    std::string device{"cpu"};
    int repeats{1};
    double depth_png_scale{1000.0};
    float depth_scale{foundationflow::kDefaultDepthScale};
    std::optional<bool> camera_motion_fusion;
};

bool parse_args(int argc, char **argv, Args &args) {
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for " + flag);
            }
            return argv[++i];
        };
        if (flag == "--weights") {
            args.weights = value();
        } else if (flag == "--image1") {
            args.image1 = value();
        } else if (flag == "--image2") {
            args.image2 = value();
        } else if (flag == "--depth1") {
            args.depth1 = value();
        } else if (flag == "--depth2") {
            args.depth2 = value();
        } else if (flag == "--intrinsics") {
            args.intrinsics = value();
        } else if (flag == "--out-dir") {
            args.out_dir = value();
        } else if (flag == "--device") {
            args.device = value();
        } else if (flag == "--repeats") {
            args.repeats = std::stoi(value());
            if (args.repeats <= 0) {
                throw std::runtime_error("--repeats must be positive");
            }
        } else if (flag == "--depth-png-scale") {
            args.depth_png_scale = std::stod(value());
        } else if (flag == "--depth-scale") {
            args.depth_scale = std::stof(value());
        } else if (flag == "--no-fusion") {
            args.camera_motion_fusion = false;
        } else if (flag == "--fusion") {
            args.camera_motion_fusion = true;
        } else if (flag == "--help" || flag == "-h") {
            std::cout << "Usage: ff_demo --weights FILE --image1 IMG --image2 IMG --depth1 DEPTH --depth2 DEPTH "
                         "--intrinsics K.txt --out-dir DIR [--device cpu|cuda] [--repeats N] "
                         "[--depth-scale 2.0] [--no-fusion|--fusion]\n";
            return false;
        } else {
            throw std::runtime_error("unknown argument: " + flag);
        }
    }
    if (args.weights.empty() || args.image1.empty() || args.image2.empty() || args.depth1.empty() ||
        args.depth2.empty() || args.intrinsics.empty() || args.out_dir.empty()) {
        throw std::runtime_error("missing required arguments; use --help");
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    try {
        Args args;
        if (!parse_args(argc, argv, args)) {
            return 0;
        }
        const cv::Mat image1 = cv::imread(args.image1, cv::IMREAD_COLOR);
        const cv::Mat image2 = cv::imread(args.image2, cv::IMREAD_COLOR);
        if (image1.empty() || image2.empty()) {
            throw std::runtime_error("failed to read input images");
        }
        const cv::Mat depth1 = ff_demo_io::load_depth(args.depth1, args.depth_png_scale);
        const cv::Mat depth2 = ff_demo_io::load_depth(args.depth2, args.depth_png_scale);
        const foundationflow::Intrinsics intrinsics = ff_demo_io::load_intrinsics(args.intrinsics);

        std::cerr << "loading weights: " << args.weights << " (device " << args.device << ")\n";
        auto model = foundationflow::FoundationFlow::from_pretrained(args.weights, args.device);
        std::cerr << "running inference on " << image1.cols << "x" << image1.rows << " (BGR)\n";
        // Warm up one inference for every benchmark shape (including single-run timings) so
        // reported latency excludes lazy CUDA/ATen initialization.
        (void)model->predict(image1, image2, depth1, depth2, intrinsics, args.depth_scale, args.camera_motion_fusion);
        std::vector<long long> times_ms;
        foundationflow::SceneFlowResult result;
        for (int repeat = 0; repeat < args.repeats; ++repeat) {
            const auto start = std::chrono::steady_clock::now();
            result =
                model->predict(image1, image2, depth1, depth2, intrinsics, args.depth_scale, args.camera_motion_fusion);
            times_ms.push_back(
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start)
                    .count());
        }
        std::sort(times_ms.begin(), times_ms.end());
        const long long median_ms = times_ms[times_ms.size() / 2];

        ff_demo_io::ensure_output_dir(args.out_dir);
        const int h = result.height;
        const int w = result.width;
        ff_demo_io::write_npy(args.out_dir + "/flow2d.npy", result.flow2d.data(), {h, w, 2});
        ff_demo_io::write_npy(args.out_dir + "/inverse_depth_change.npy", result.inverse_depth_change.data(), {h, w});
        ff_demo_io::write_npy(args.out_dir + "/flow3d.npy", result.flow3d.data(), {h, w, 3});
        ff_demo_io::write_npy(args.out_dir + "/depth2.npy", result.depth2.data(), {h, w});
        std::cout << "inference_ms " << median_ms << "\n";
        if (args.repeats > 1) {
            std::cout << "inference_runs_ms";
            for (const long long value : times_ms) {
                std::cout << " " << value;
            }
            std::cout << "\n";
        }
        std::cout << "saved outputs to " << args.out_dir << "\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}
