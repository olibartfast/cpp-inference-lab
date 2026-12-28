#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <foundationflow/types.hpp>
#include <fstream>
#include <limits>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ff_demo_io {

inline cv::Mat load_npy_f32(const std::string &path, bool &was_float64) {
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
        if (!stream) {
            throw std::runtime_error("truncated npy header: " + path);
        }
        header_len = static_cast<std::uint32_t>(len[0]) | (static_cast<std::uint32_t>(len[1]) << 8U);
    } else {
        unsigned char len[4];
        stream.read(reinterpret_cast<char *>(len), 4);
        if (!stream) {
            throw std::runtime_error("truncated npy header: " + path);
        }
        header_len = static_cast<std::uint32_t>(len[0]) | (static_cast<std::uint32_t>(len[1]) << 8U) |
                     (static_cast<std::uint32_t>(len[2]) << 16U) | (static_cast<std::uint32_t>(len[3]) << 24U);
    }
    if (header_len > 1024U * 1024U) {
        throw std::runtime_error("npy header too large: " + path);
    }
    std::string header(header_len, '\0');
    stream.read(header.data(), static_cast<std::streamsize>(header_len));
    if (!stream) {
        throw std::runtime_error("truncated npy header: " + path);
    }

    auto find_shape = [&]() -> std::vector<int> {
        const auto pos = header.find("'shape':");
        if (pos == std::string::npos) {
            throw std::runtime_error("npy header missing shape: " + path);
        }
        const auto open = header.find('(', pos);
        const auto close = header.find(')', open);
        if (open == std::string::npos || close == std::string::npos) {
            throw std::runtime_error("npy header has invalid shape: " + path);
        }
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
    const auto fortran_pos = header.find("'fortran_order':");
    if (fortran_pos == std::string::npos) {
        throw std::runtime_error("npy header missing fortran_order: " + path);
    }
    const auto value_pos = header.find_first_not_of(" \t", header.find(':', fortran_pos) + 1);
    if (value_pos == std::string::npos || header.compare(value_pos, 4, "True") == 0) {
        throw std::runtime_error("Fortran-order .npy arrays are not supported: " + path);
    }
    if (header.compare(value_pos, 5, "False") != 0) {
        throw std::runtime_error("npy header has invalid fortran_order: " + path);
    }
    const bool is_f64 = header.find("<f8") != std::string::npos || header.find("|f8") != std::string::npos;
    const bool is_f32 = header.find("<f4") != std::string::npos || header.find("|f4") != std::string::npos;
    if (!is_f32 && !is_f64) {
        throw std::runtime_error("only float32/float64 npy arrays are supported: " + path);
    }
    was_float64 = is_f64;
    const auto rows = static_cast<std::size_t>(shape[0]);
    const auto cols = static_cast<std::size_t>(shape[1]);
    if (rows > std::numeric_limits<std::size_t>::max() / cols) {
        throw std::runtime_error("npy shape overflows: " + path);
    }
    const std::size_t count = rows * cols;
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

inline cv::Mat load_depth(const std::string &path, double png_scale) {
    if (path.size() >= 4 && path.substr(path.size() - 4) == ".npy") {
        bool was_f64 = false;
        return load_npy_f32(path, was_f64);
    }
    const cv::Mat raw = cv::imread(path, cv::IMREAD_ANYDEPTH);
    if (raw.empty() || raw.channels() != 1) {
        throw std::runtime_error("failed to read 16-bit depth PNG: " + path);
    }
    if (raw.depth() != CV_16U) {
        throw std::runtime_error("depth PNG must be 16-bit (CV_16U), got depth type " + std::to_string(raw.depth()) +
                                 ": " + path);
    }
    cv::Mat out;
    raw.convertTo(out, CV_32FC1, 1.0 / png_scale);
    return out;
}

inline foundationflow::Intrinsics load_intrinsics(const std::string &path, cv::Matx33d *matrix = nullptr) {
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

inline void write_npy(const std::string &path, const float *data, const std::vector<int> &shape) {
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
        if (dim <= 0 || count > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(dim)) {
            throw std::runtime_error("invalid output shape for " + path);
        }
        count *= static_cast<std::size_t>(dim);
    }
    stream.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(count * sizeof(float)));
    stream.flush();
    if (!stream) {
        throw std::runtime_error("failed to write " + path);
    }
}

inline void ensure_output_dir(const std::string &dir) {
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    if (error) {
        throw std::runtime_error("cannot create output directory " + dir + ": " + error.message());
    }
}

} // namespace ff_demo_io
