#pragma once

#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace foundationstereo {

/// Runtime configuration for the FoundationStereo stereo backend.
struct Config {
    /// ONNX Runtime provider: cpu, cuda, or tensorrt (aliases accepted). Ignored by the
    /// native TensorRT backend build, which always runs TensorRT on the GPU.
    std::string device{"cpu"};
    /// Rectified stereo baseline in metres (must be positive).
    float baseline_m{0.0F};
    /// Disparities at or below this value (pixels) become zero depth.
    float min_disparity{0.5F};
};

/// True when this binary was compiled with ONNX Runtime support.
[[nodiscard]] bool compiled_with_onnx_runtime() noexcept;

/// True when this binary was compiled with the native TensorRT backend.
[[nodiscard]] bool compiled_with_tensorrt() noexcept;

/// Create a fixed-shape NCHW float32 RGB tensor in [0, 255] from a BGR uint8 image.
/// Resizes with cv::INTER_LINEAR; matches NVlabs/FoundationStereo's RGB 0..255 contract.
[[nodiscard]] std::vector<float> make_image_tensor(const cv::Mat &bgr_image, int out_width, int out_height);

/// Convert model-resolution disparity in pixels to metric depth in metres:
/// depth = focal_px * baseline_m / disparity_px, with non-finite or
/// disparity <= min_disparity pixels set to zero.
[[nodiscard]] cv::Mat depth_from_disparity(const cv::Mat &disparity_px, float focal_px, float baseline_m,
                                           float min_disparity = 0.5F);

/// C++ inference wrapper for a fixed-shape FoundationStereo stereo model
/// (inputs `left`, `right`; output `disp`).
///
/// The ONNX Runtime backend loads `.onnx` models with the requested execution provider.
/// The native TensorRT 11 backend loads `.engine`/`.trt`/`.plan` files directly, or parses a
/// fixed-spatial-shape `.onnx` model, builds an FP32 strongly typed engine (profiling a dynamic
/// batch axis to 1), and caches it as `<model-stem>.engine` next to the ONNX file.
class FoundationStereo {
  public:
    /// Load a fixed-shape stereo model. Errors clearly if no backend was compiled in.
    static std::unique_ptr<FoundationStereo> create(const std::string &model_path, const Config &config);

    ~FoundationStereo();
    FoundationStereo(FoundationStereo &&) noexcept;
    FoundationStereo &operator=(FoundationStereo &&) noexcept;
    FoundationStereo(const FoundationStereo &) = delete;
    FoundationStereo &operator=(const FoundationStereo &) = delete;

    [[nodiscard]] int input_width() const noexcept;
    [[nodiscard]] int input_height() const noexcept;
    [[nodiscard]] const Config &config() const noexcept;

    /// Estimate disparity in pixels at the model's fixed input resolution.
    [[nodiscard]] cv::Mat estimate_disparity(const cv::Mat &left_bgr, const cv::Mat &right_bgr) const;

    /// Estimate metric depth in metres at the left frame resolution.
    /// @param focal_x_px Left-camera horizontal focal length in pixels at left_bgr resolution.
    [[nodiscard]] cv::Mat estimate_depth(const cv::Mat &left_bgr, const cv::Mat &right_bgr, float focal_x_px) const;

  private:
    struct Impl;
    explicit FoundationStereo(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace foundationstereo
