#include <foundationflow/api.hpp>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string read_file_prefix(const std::string &path, std::size_t max_bytes) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open " + path);
    }
    std::string content(max_bytes, '\0');
    stream.read(content.data(), static_cast<std::streamsize>(max_bytes));
    content.resize(static_cast<std::size_t>(stream.gcount()));
    return content;
}

cv::Mat load_npy_f32(const std::string &path, bool &was_float64) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open " + path);
    }
    char magic[8];
    stream.read(magic, 8);
    if (stream.gcount() != 8 || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("not an npy file: " + path);
    }
    const auto major = static_cast<unsigned char>(magic[6]);
    std::uint32_t header_len = 0;
    if (major == 1) {
        unsigned char len[2];
        stream.read(reinterpret_cast<char *>(len), 2);
        header_len = static_cast<std::uint32_t>(len[0]) | (static_cast<std::uint32_t>(len[1]) << 8U);
    } else {
        unsigned char len[4];
        stream.read(reinterpret_cast<char *>(len), 4);
        header_len = static_cast<std::uint32_t>(len[0]) | (static_cast<std::uint32_t>(len[1]) << 8U) |
                     (static_cast<std::uint32_t>(len[2]) << 16U) | (static_cast<std::uint32_t>(len[3]) << 24U);
    }
    std::string header(header_len, '\0');
    stream.read(header.data(), static_cast<std::streamsize>(header_len));

    auto find_shape = [&]() -> std::vector<int> {
        const auto pos = header.find("'shape':");
        if (pos == std::string::npos) {
            throw std::runtime_error("npy header missing shape: " + path);
        }
        const auto open = header.find('(', pos);
        const auto close = header.find(')', open);
        std::string body = header.substr(open + 1, close - open - 1);
        for (char &ch : body) {
            if (ch == ',') {
                ch = ' ';
            }
        }
        std::istringstream parser(body);
        std::vector<int> shape;
        int value = 0;
        while (parser >> value) {
            shape.push_back(value);
        }
        return shape;
    };
    const std::vector<int> shape = find_shape();
    if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0) {
        throw std::runtime_error("only 2-D npy arrays are supported: " + path);
    }
    const bool is_f64 = header.find("<f8") != std::string::npos || header.find("|f8") != std::string::npos;
    const bool is_f32 = header.find("<f4") != std::string::npos || header.find("|f4") != std::string::npos;
    if (!is_f32 && !is_f64) {
        throw std::runtime_error("only float32/float64 npy arrays are supported: " + path);
    }
    was_float64 = is_f64;
    const std::size_t count = static_cast<std::size_t>(shape[0]) * static_cast<std::size_t>(shape[1]);
    cv::Mat out(shape[0], shape[1], CV_32FC1);
    if (is_f32) {
        stream.read(reinterpret_cast<char *>(out.data), static_cast<std::streamsize>(count * sizeof(float)));
    } else {
        std::vector<double> temp(count);
        stream.read(reinterpret_cast<char *>(temp.data()), static_cast<std::streamsize>(count * sizeof(double)));
        for (std::size_t i = 0; i < count; ++i) {
            out.ptr<float>()[i] = static_cast<float>(temp[i]);
        }
    }
    if (!stream) {
        throw std::runtime_error("truncated npy data: " + path);
    }
    return out;
}

cv::Mat load_depth(const std::string &path, double png_scale) {
    if (path.size() >= 4 && path.substr(path.size() - 4) == ".npy") {
        bool was_f64 = false;
        return load_npy_f32(path, was_f64);
    }
    const cv::Mat raw = cv::imread(path, cv::IMREAD_ANYDEPTH);
    if (raw.empty() || raw.channels() != 1) {
        throw std::runtime_error("failed to read 16-bit depth PNG: " + path);
    }
    cv::Mat out;
    raw.convertTo(out, CV_32FC1, 1.0 / png_scale);
    return out;
}

foundationflow::Intrinsics load_intrinsics(const std::string &path, cv::Matx33d *matrix = nullptr) {
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("cannot open intrinsics: " + path);
    }
    cv::Matx33d k{};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            if (!(stream >> k(row, col))) {
                throw std::runtime_error("invalid 3x3 intrinsics file: " + path);
            }
        }
    }
    if (matrix != nullptr) {
        *matrix = k;
    }
    return foundationflow::Intrinsics{static_cast<float>(k(0, 0)), static_cast<float>(k(1, 1)),
                                      static_cast<float>(k(0, 2)), static_cast<float>(k(1, 2))};
}

void write_npy(const std::string &path, const float *data, const std::vector<int> &shape) {
    std::ostringstream shape_text;
    if (shape.size() == 1) {
        shape_text << '(' << shape[0] << ",)";
    } else {
        shape_text << '(';
        for (std::size_t i = 0; i < shape.size(); ++i) {
            if (i > 0) {
                shape_text << ", ";
            }
            shape_text << shape[i];
        }
        if (shape.size() > 1) {
            shape_text << ',';
        }
        shape_text << ')';
    }
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': " + shape_text.str() + ", }";
    const std::size_t prefix = 10;
    const std::size_t total = prefix + header.size() + 1;
    header.append((64 - (total % 64)) % 64, ' ');
    header.push_back('\n');
    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot write " + path);
    }
    stream.write("\x93NUMPY", 6);
    stream.put('\x01');
    stream.put('\0');
    const auto len = static_cast<std::uint16_t>(header.size());
    const char len_bytes[2] = {static_cast<char>(len & 0xFFU), static_cast<char>((len >> 8U) & 0xFFU)};
    stream.write(len_bytes, 2);
    stream.write(header.data(), static_cast<std::streamsize>(header.size()));
    std::size_t count = 1;
    for (const int dim : shape) {
        count *= static_cast<std::size_t>(dim);
    }
    stream.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(count * sizeof(float)));
}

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
    bool camera_motion_fusion{true};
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
        } else if (flag == "--help" || flag == "-h") {
            std::cout << "Usage: ff_demo --weights FILE --image1 IMG --image2 IMG --depth1 DEPTH --depth2 DEPTH "
                         "--intrinsics K.txt --out-dir DIR [--device cpu|cuda] [--repeats N] "
                         "[--depth-scale 2.0] [--no-fusion]\n";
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
        const cv::Mat depth1 = load_depth(args.depth1, args.depth_png_scale);
        const cv::Mat depth2 = load_depth(args.depth2, args.depth_png_scale);
        const foundationflow::Intrinsics intrinsics = load_intrinsics(args.intrinsics);

        std::cerr << "loading weights: " << args.weights << " (device " << args.device << ")\n";
        auto model = foundationflow::FoundationFlow::from_pretrained(args.weights, args.device);
        std::cerr << "running inference on " << image1.cols << "x" << image1.rows << " (BGR)\n";
        if (args.repeats > 1) {
            (void)model->predict(image1, image2, depth1, depth2, intrinsics, args.depth_scale,
                                 args.camera_motion_fusion);
        }
        std::vector<long long> times_ms;
        foundationflow::SceneFlowResult result;
        for (int repeat = 0; repeat < args.repeats; ++repeat) {
            const auto start = std::chrono::steady_clock::now();
            result =
                model->predict(image1, image2, depth1, depth2, intrinsics, args.depth_scale, args.camera_motion_fusion);
            times_ms.push_back(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                                                    start)
                                   .count());
        }
        std::sort(times_ms.begin(), times_ms.end());
        const long long median_ms = times_ms[times_ms.size() / 2];

        std::filesystem::create_directories(args.out_dir);
        const int h = result.height;
        const int w = result.width;
        write_npy(args.out_dir + "/flow2d.npy", result.flow2d.data(), {h, w, 2});
        write_npy(args.out_dir + "/inverse_depth_change.npy", result.inverse_depth_change.data(), {h, w});
        write_npy(args.out_dir + "/flow3d.npy", result.flow3d.data(), {h, w, 3});
        write_npy(args.out_dir + "/depth2.npy", result.depth2.data(), {h, w});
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
