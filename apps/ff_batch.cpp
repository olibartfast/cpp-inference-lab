#include "demo_io.hpp"
#include "depth_cli.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <foundationflow/api.hpp>
#include <foundationflow/depth_frontend.hpp>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Job {
    std::string name;
    std::string image1;
    std::string image2;
    std::string depth1;
    std::string depth2;
    std::string intrinsics;
    float depth_scale{foundationflow::kDefaultDepthScale};
    std::string right1;
    std::string right2;
};

struct Args {
    std::string weights;
    std::string jobs_file;
    std::string out_root;
    std::string device{"cpu"};
    std::string log_file;
    int start{0};
    int end{-1};
    double depth_png_scale{1000.0};
    bool skip_existing{false};
    bool no_fusion{false};
    ff_depth_cli::Options depth;
};

std::vector<Job> load_jobs(const std::string &path, double depth_png_scale) {
    (void)depth_png_scale;
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("cannot open jobs file: " + path);
    }
    std::vector<Job> jobs;
    std::string line;
    int line_no = 0;
    while (std::getline(stream, line)) {
        ++line_no;
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream parser(line);
        Job job;
        std::string scale;
        if (!(parser >> job.name >> job.image1 >> job.image2 >> job.depth1 >> job.depth2 >> job.intrinsics >> scale)) {
            throw std::runtime_error("invalid jobs line " + std::to_string(line_no) + " in " + path);
        }
        job.depth_scale = std::stof(scale);
        std::string right1;
        std::string right2;
        if (parser >> right1) {
            if (!(parser >> right2)) {
                throw std::runtime_error("invalid jobs line " + std::to_string(line_no) + " in " + path +
                                         ": expected right1 and right2 columns together");
            }
            job.right1 = right1;
            job.right2 = right2;
        }
        std::string extra;
        if (parser >> extra) {
            throw std::runtime_error("invalid jobs line " + std::to_string(line_no) + " in " + path +
                                     ": unexpected extra column " + extra);
        }
        jobs.push_back(std::move(job));
    }
    return jobs;
}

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
        } else if (flag == "--jobs") {
            args.jobs_file = value();
        } else if (flag == "--out-root") {
            args.out_root = value();
        } else if (flag == "--device") {
            args.device = value();
        } else if (flag == "--log") {
            args.log_file = value();
        } else if (flag == "--start") {
            args.start = std::stoi(value());
        } else if (flag == "--end") {
            args.end = std::stoi(value());
        } else if (flag == "--depth-png-scale") {
            args.depth_png_scale = std::stod(value());
        } else if (flag == "--skip-existing") {
            args.skip_existing = true;
        } else if (flag == "--no-fusion") {
            args.no_fusion = true;
        } else if (ff_depth_cli::consume_option(flag, i, argc, argv, args.depth)) {
            continue;
        } else if (flag == "--help" || flag == "-h") {
            std::cout << "Usage: ff_batch --weights FILE --jobs TSV --out-root DIR [--device cpu|cuda] "
                         "[--start N] [--end N] [--log FILE] [--skip-existing] [--no-fusion]\n"
                      << "Depth source: " << ff_depth_cli::help_text()
                      << "\nTSV columns: name image1 image2 depth1 depth2 intrinsics depth_scale "
                         "[right1 right2]\n"
                         "depth1/depth2 are ignored by neural depth backends; right1/right2 are "
                         "required by foundationstereo.\n";
            return false;
        } else {
            throw std::runtime_error("unknown argument: " + flag);
        }
    }
    if (args.weights.empty() || args.jobs_file.empty() || args.out_root.empty()) {
        throw std::runtime_error("missing required arguments; use --help");
    }
    const foundationflow::DepthBackend backend = foundationflow::parse_depth_backend(args.depth.backend_name);
    if (backend != foundationflow::DepthBackend::Precomputed && args.depth.model_path.empty()) {
        throw std::runtime_error("--depth-model is required for --depth-backend " +
                                 std::string(foundationflow::depth_backend_name(backend)));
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
        const std::vector<Job> jobs = load_jobs(args.jobs_file, args.depth_png_scale);
        const int begin = std::max(0, args.start);
        const int finish =
            args.end < 0 ? static_cast<int>(jobs.size()) : std::min<int>(args.end, static_cast<int>(jobs.size()));
        if (begin > finish) {
            throw std::runtime_error("invalid --start/--end range");
        }
        std::ofstream log_stream;
        if (!args.log_file.empty()) {
            log_stream.open(args.log_file);
            if (!log_stream) {
                throw std::runtime_error("cannot open log file: " + args.log_file);
            }
        }
        const foundationflow::DepthBackend depth_backend = foundationflow::parse_depth_backend(args.depth.backend_name);
        std::unique_ptr<foundationflow::DepthFrontend> depth_frontend;
        if (depth_backend == foundationflow::DepthBackend::Precomputed) {
            std::cerr << "depth backend: precomputed\n";
        } else {
            const foundationflow::DepthFrontendConfig depth_config =
                ff_depth_cli::make_config(args.depth, depth_backend, args.device);
            std::cerr << "depth backend: " << foundationflow::depth_backend_name(depth_backend) << " model "
                      << args.depth.model_path << " (provider " << depth_config.device << ")\n";
            depth_frontend = foundationflow::DepthFrontend::create(depth_config);
        }
        std::cerr << "loading weights: " << args.weights << " (device " << args.device << ")\n";
        auto model = foundationflow::FoundationFlow::from_pretrained(args.weights, args.device);
        std::optional<bool> fusion;
        if (args.no_fusion) {
            fusion = false;
        }
        for (int index = begin; index < finish; ++index) {
            const Job &job = jobs[static_cast<std::size_t>(index)];
            const std::filesystem::path out_dir = std::filesystem::path(args.out_root) / job.name;
            if (args.skip_existing && std::filesystem::exists(out_dir / "flow2d.npy") &&
                std::filesystem::exists(out_dir / "flow3d.npy") &&
                std::filesystem::exists(out_dir / "inverse_depth_change.npy") &&
                std::filesystem::exists(out_dir / "depth2.npy")) {
                std::cout << "skip " << job.name << "\n" << std::flush;
                continue;
            }
            const cv::Mat image1 = cv::imread(job.image1, cv::IMREAD_COLOR);
            const cv::Mat image2 = cv::imread(job.image2, cv::IMREAD_COLOR);
            if (image1.empty() || image2.empty()) {
                throw std::runtime_error("failed to read input images for " + job.name);
            }
            const foundationflow::Intrinsics intrinsics = ff_demo_io::load_intrinsics(job.intrinsics);
            cv::Mat depth1;
            cv::Mat depth2;
            if (depth_frontend) {
                const auto depth_start = std::chrono::steady_clock::now();
                auto depths =
                    ff_depth_cli::estimate_pair(*depth_frontend, image1, image2, intrinsics, job.right1, job.right2);
                depth1 = std::move(depths.first);
                depth2 = std::move(depths.second);
                const long long depth_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                               std::chrono::steady_clock::now() - depth_start)
                                               .count();
                std::cout << "DEPTH " << job.name << " depth_ms " << depth_ms << "\n" << std::flush;
            } else {
                depth1 = ff_demo_io::load_depth(job.depth1, args.depth_png_scale);
                depth2 = ff_demo_io::load_depth(job.depth2, args.depth_png_scale);
            }
            if (!args.depth.save_depth_out.empty()) {
                ff_depth_cli::save_depth_pair((std::filesystem::path(args.depth.save_depth_out) / job.name).string(),
                                              depth1, depth2);
            }
            const auto start = std::chrono::steady_clock::now();
            const foundationflow::SceneFlowResult result =
                model->predict(image1, image2, depth1, depth2, intrinsics, job.depth_scale, fusion);
            const long long ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
            ff_demo_io::ensure_output_dir(out_dir.string());
            const int h = result.height;
            const int w = result.width;
            ff_demo_io::write_npy((out_dir / "flow2d.npy").string(), result.flow2d.data(), {h, w, 2});
            ff_demo_io::write_npy((out_dir / "inverse_depth_change.npy").string(), result.inverse_depth_change.data(),
                                  {h, w});
            ff_demo_io::write_npy((out_dir / "flow3d.npy").string(), result.flow3d.data(), {h, w, 3});
            ff_demo_io::write_npy((out_dir / "depth2.npy").string(), result.depth2.data(), {h, w});
            std::cout << "JOB " << job.name << " inference_ms " << ms << "\n" << std::flush;
            if (log_stream) {
                log_stream << "JOB " << job.name << " inference_ms " << ms << "\n" << std::flush;
            }
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}
