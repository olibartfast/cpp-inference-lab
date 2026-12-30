#pragma once

#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace depthanythingv2 {

/// Runtime configuration for the Depth Anything V2 metric backend.
struct Config {
    /// ONNX Runtime provider: cpu, cuda, or tensorrt (aliases accepted). Ignored by the
    /// native TensorRT backend build, which always runs TensorRT on the GPU.
    std::string device{"cpu"};
    /// Square input resolution used only when the ONNX model has dynamic spatial dimensions
    /// in the ONNX Runtime backend; the native TensorRT backend requires fixed spatial dims.
    int process_res{518};
};

/// True when this binary was compiled with ONNX Runtime support.
[[nodiscard]] bool compiled_with_onnx_runtime() noexcept;

/// True when this binary was compiled with the native TensorRT backend.
[[nodiscard]] bool compiled_with_tensorrt() noexcept;

/// Create a direct-resized NCHW float32 RGB tensor in [0, 1] with ImageNet normalization
/// from a BGR uint8 image. Matches the DA V2 Metric ONNX input contract.
[[nodiscard]] std::vector<float> make_image_tensor(const cv::Mat &bgr_image, int out_width, int out_height);

/// Resize a metric depth map to (width, height) with cubic interpolation and replace
/// non-finite or non-positive depths with zero.
[[nodiscard]] cv::Mat resize_depth_to_frame(const cv::Mat &raw_depth_m, int width, int height);

/// C++ inference wrapper for Depth Anything V2 Metric models
/// (input `pixel_values`; output `predicted_depth` already in metres).
///
/// The ONNX Runtime backend loads `.onnx` models with the requested execution provider.
/// The native TensorRT 11 backend loads `.engine`/`.trt`/`.plan` files directly, or parses a
/// fixed-spatial-shape `.onnx` model, builds an FP32 strongly typed engine (profiling a dynamic
/// batch axis to 1), and caches it as `<model-stem>.engine` next to the ONNX file.
class DepthAnythingV2 {
  public:
    static std::unique_ptr<DepthAnythingV2> create(const std::string &model_path, const Config &config);

    ~DepthAnythingV2();
    DepthAnythingV2(DepthAnythingV2 &&) noexcept;
    DepthAnythingV2 &operator=(DepthAnythingV2 &&) noexcept;
    DepthAnythingV2(const DepthAnythingV2 &) = delete;
    DepthAnythingV2 &operator=(const DepthAnythingV2 &) = delete;

    [[nodiscard]] int input_width() const noexcept;
    [[nodiscard]] int input_height() const noexcept;
    [[nodiscard]] const Config &config() const noexcept;

    /// Estimate metric depth in metres at the input image resolution.
    [[nodiscard]] cv::Mat estimate_depth(const cv::Mat &bgr_image) const;

  private:
    struct Impl;
    explicit DepthAnythingV2(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace depthanythingv2
