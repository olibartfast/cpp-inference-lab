#include "demo_io.hpp"
#include "depth_cli.hpp"

#include <algorithm>
#include <chrono>
#include <foundationflow/api.hpp>
#include <foundationflow/depth_frontend.hpp>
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
    ff_depth_cli::Options depth;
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
        } else if (ff_depth_cli::consume_option(flag, i, argc, argv, args.depth)) {
            continue;
        } else if (flag == "--help" || flag == "-h") {
            std::cout << "Usage: ff_demo --weights FILE --image1 IMG --image2 IMG "
                         "[--depth1 DEPTH --depth2 DEPTH] --intrinsics K.txt --out-dir DIR "
                         "[--device cpu|cuda] [--repeats N] [--depth-scale 2.0] "
                         "[--depth-png-scale 1000] [--no-fusion|--fusion]\n"
                      << "intrinsics K.txt: 3x3 row-major matrix (9 whitespace-separated floats).\n"
                      << "--depth-scale: model depth units per metre (2.0 indoor, ~0.19 driving).\n"
                      << "--depth-png-scale: millimetres per metre for 16-bit PNG depth (default 1000).\n"
                      << "Depth source: " << ff_depth_cli::help_text()
                      << "\ndepth1/depth2 are required only for --depth-backend precomputed.\n";
            return false;
        } else {
            throw std::runtime_error("unknown argument: " + flag);
        }
    }
    if (args.weights.empty() || args.image1.empty() || args.image2.empty() || args.intrinsics.empty() ||
        args.out_dir.empty()) {
        throw std::runtime_error("missing required arguments; use --help");
    }
    const foundationflow::DepthBackend backend = foundationflow::parse_depth_backend(args.depth.backend_name);
    if (backend == foundationflow::DepthBackend::Precomputed && (args.depth1.empty() || args.depth2.empty())) {
        throw std::runtime_error("--depth1 and --depth2 are required for --depth-backend precomputed");
    }
    if (backend != foundationflow::DepthBackend::Precomputed && args.depth.model_path.empty()) {
        throw std::runtime_error("--depth-model is required for --depth-backend " +
                                 std::string(foundationflow::depth_backend_name(backend)));
    }
    if (backend == foundationflow::DepthBackend::FoundationStereo &&
        (args.depth.right1.empty() || args.depth.right2.empty())) {
        throw std::runtime_error("--right1 and --right2 are required for --depth-backend foundationstereo");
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
        const foundationflow::Intrinsics intrinsics = ff_demo_io::load_intrinsics(args.intrinsics);

        const foundationflow::DepthBackend depth_backend = foundationflow::parse_depth_backend(args.depth.backend_name);
        cv::Mat depth1;
        cv::Mat depth2;
        if (depth_backend == foundationflow::DepthBackend::Precomputed) {
            depth1 = ff_demo_io::load_depth(args.depth1, args.depth_png_scale);
            depth2 = ff_demo_io::load_depth(args.depth2, args.depth_png_scale);
            std::cerr << "depth backend: precomputed\n";
        } else {
            const foundationflow::DepthFrontendConfig depth_config =
                ff_depth_cli::make_config(args.depth, depth_backend, args.device);
            std::cerr << "depth backend: " << foundationflow::depth_backend_name(depth_backend) << " model "
                      << args.depth.model_path << " (provider " << depth_config.device << ")\n";
            auto depth_frontend = foundationflow::DepthFrontend::create(depth_config);
            const auto depth_start = std::chrono::steady_clock::now();
            auto depths = ff_depth_cli::estimate_pair(*depth_frontend, image1, image2, intrinsics, args.depth.right1,
                                                      args.depth.right2);
            const long long depth_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - depth_start)
                    .count();
            depth1 = std::move(depths.first);
            depth2 = std::move(depths.second);
            std::cerr << "depth estimates ready in " << depth_ms << " ms\n";
        }
        ff_depth_cli::save_depth_pair(args.depth.save_depth_out, depth1, depth2);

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
