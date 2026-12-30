#include <cstdint>
#include <filesystem>
#include <foundationstereo/foundation_stereo.hpp>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
#include <string>

namespace {

struct Args {
    std::string model;
    std::string left;
    std::string right;
    std::string intrinsics;
    std::string out_depth;
    std::string device{"cpu"};
    float baseline_m{0.0F};
    float min_disparity{0.5F};
};

bool parse_args(int argc, char **argv, Args &args) {
    if (argc < 2) {
        return false;
    }
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for " + flag);
            }
            return argv[++i];
        };
        if (flag == "--model") {
            args.model = value();
        } else if (flag == "--left") {
            args.left = value();
        } else if (flag == "--right") {
            args.right = value();
        } else if (flag == "--intrinsics") {
            args.intrinsics = value();
        } else if (flag == "--baseline-m") {
            args.baseline_m = std::stof(value());
        } else if (flag == "--min-disparity") {
            args.min_disparity = std::stof(value());
        } else if (flag == "--device") {
            args.device = value();
        } else if (flag == "--out-depth") {
            args.out_depth = value();
        } else if (flag == "--help" || flag == "-h") {
            return false;
        } else {
            throw std::runtime_error("unknown argument: " + flag);
        }
    }
    return !args.model.empty() && !args.left.empty() && !args.right.empty() && !args.intrinsics.empty();
}

float load_fx(const std::string &path) {
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("cannot open intrinsics file: " + path);
    }
    float k[9] = {};
    for (float &value : k) {
        if (!(stream >> value)) {
            throw std::runtime_error("invalid 3x3 intrinsics file: " + path);
        }
    }
    return k[0];
}

void write_npy(const std::filesystem::path &path, const cv::Mat &mat) {
    if (mat.type() != CV_32FC1) {
        throw std::runtime_error("depth map must be CV_32FC1");
    }
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(mat.rows) + ", " +
                         std::to_string(mat.cols) + "), }";
    const std::size_t unpadded = 10U + header.size() + 1U;
    header.append((64U - (unpadded % 64U)) % 64U, ' ');
    header.push_back('\n');
    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot write " + path.string());
    }
    stream.write("\x93NUMPY", 6);
    stream.put('\x01');
    stream.put('\x00');
    const auto len = static_cast<std::uint16_t>(header.size());
    const char len_bytes[2] = {static_cast<char>(len & 0xFFU), static_cast<char>((len >> 8U) & 0xFFU)};
    stream.write(len_bytes, 2);
    stream.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (int row = 0; row < mat.rows; ++row) {
        stream.write(reinterpret_cast<const char *>(mat.ptr<float>(row)),
                     static_cast<std::streamsize>(mat.cols) * static_cast<std::streamsize>(sizeof(float)));
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        Args args;
        if (!parse_args(argc, argv, args)) {
            std::cerr << "Usage: foundation_stereo_app --model MODEL.onnx|MODEL.engine --left LEFT --right RIGHT "
                         "--intrinsics K.txt --baseline-m M [--min-disparity P] [--device cpu|cuda|tensorrt] "
                         "[--out-depth depth.npy]\n"
                         "--device selects the ONNX Runtime provider; the native TensorRT build ignores it "
                         "and caches <model-stem>.engine next to an ONNX model.\n";
            return argc < 2 ? 1 : 0;
        }
        const cv::Mat left = cv::imread(args.left, cv::IMREAD_COLOR);
        const cv::Mat right = cv::imread(args.right, cv::IMREAD_COLOR);
        if (left.empty() || right.empty()) {
            throw std::runtime_error("failed to read left/right images");
        }
        const float fx = load_fx(args.intrinsics);
        foundationstereo::Config config;
        config.device = args.device;
        config.baseline_m = args.baseline_m;
        config.min_disparity = args.min_disparity;
        auto model = foundationstereo::FoundationStereo::create(args.model, config);
        const cv::Mat depth = model->estimate_depth(left, right, fx);
        const std::filesystem::path out_path = args.out_depth.empty() ? "depth.npy" : args.out_depth;
        write_npy(out_path, depth);
        std::cout << "saved " << out_path.string() << " shape " << depth.rows << "x" << depth.cols << "\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}
