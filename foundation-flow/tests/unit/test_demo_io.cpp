#include "demo_io.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <vector>

namespace {

struct TempPath {
    std::filesystem::path path;
    explicit TempPath(const std::string &name) {
        const auto dir = std::filesystem::temp_directory_path() / "ff_demo_io_tests";
        std::filesystem::create_directories(dir);
        path = dir / name;
    }
    ~TempPath() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

void write_small_npy(const std::filesystem::path &path, bool fortran) {
    std::string header =
        std::string("{'descr': '<f4', 'fortran_order': ") + (fortran ? "True" : "False") + ", 'shape': (2, 3), }";
    const std::size_t prefix = 10;
    header.append((64 - ((prefix + header.size() + 1) % 64)) % 64, ' ');
    header.push_back('\n');
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write("\x93NUMPY", 6);
    stream.put('\x01');
    stream.put('\0');
    const auto len = static_cast<std::uint16_t>(header.size());
    const char bytes[2] = {static_cast<char>(len & 0xFFU), static_cast<char>((len >> 8U) & 0xFFU)};
    stream.write(bytes, 2);
    stream.write(header.data(), static_cast<std::streamsize>(header.size()));
    const std::vector<float> values{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    stream.write(reinterpret_cast<const char *>(values.data()),
                 static_cast<std::streamsize>(values.size() * sizeof(float)));
}

} // namespace

TEST(DemoIo, RejectsFortranOrderNpy) {
    TempPath file("fortran.npy");
    write_small_npy(file.path, true);
    bool was_f64 = false;
    try {
        (void)ff_demo_io::load_npy_f32(file.path.string(), was_f64);
        FAIL() << "expected Fortran-order rejection";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("Fortran-order"), std::string::npos);
    }
}

TEST(DemoIo, LoadsCFortranFalseNpy) {
    TempPath file("c_order.npy");
    write_small_npy(file.path, false);
    bool was_f64 = true;
    const cv::Mat depth = ff_demo_io::load_npy_f32(file.path.string(), was_f64);
    EXPECT_FALSE(was_f64);
    ASSERT_EQ(depth.rows, 2);
    ASSERT_EQ(depth.cols, 3);
    EXPECT_FLOAT_EQ(depth.at<float>(1, 2), 6.0F);
}

TEST(DemoIo, RejectsEightBitDepthPng) {
    TempPath file("depth8.png");
    const cv::Mat depth8(8, 8, CV_8UC1, cv::Scalar(100));
    ASSERT_TRUE(cv::imwrite(file.path.string(), depth8));
    EXPECT_THROW((void)ff_demo_io::load_depth(file.path.string(), 1000.0), std::runtime_error);
}

TEST(DemoIo, LoadsSixteenBitDepthPng) {
    TempPath file("depth16.png");
    const cv::Mat depth16(8, 8, CV_16UC1, cv::Scalar(2000));
    ASSERT_TRUE(cv::imwrite(file.path.string(), depth16));
    const cv::Mat depth = ff_demo_io::load_depth(file.path.string(), 1000.0);
    EXPECT_FLOAT_EQ(depth.at<float>(3, 3), 2.0F);
}

TEST(DemoIo, WriteNpyReportsFailure) {
    const std::vector<float> values{1.0F};
    EXPECT_THROW(ff_demo_io::write_npy("/nonexistent_ff_dir/out.npy", values.data(), {1}), std::runtime_error);
}
