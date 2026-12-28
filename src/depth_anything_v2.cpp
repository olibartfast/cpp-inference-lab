#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <depthanythingv2/depth_anything_v2.hpp>
#include <filesystem>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <utility>

#ifdef DEPTHANYTHINGV2_WITH_ONNX_RUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace depthanythingv2 {
namespace {

std::string normalize_name(const std::string &value) {
    std::string out;
    for (const char raw : value) {
        const unsigned char ch = static_cast<unsigned char>(raw);
        if (std::isspace(ch) != 0) {
            continue;
        }
        const char lower = static_cast<char>(std::tolower(ch));
        if (lower == '_' || lower == '-') {
            out.push_back('-');
        } else if (out.empty() || out.back() != '-') {
            out.push_back(lower);
        }
    }
    return out;
}

void ensure_bgr_image(const cv::Mat &image) {
    if (image.empty() || image.type() != CV_8UC3) {
        throw std::invalid_argument("depth input must be a non-empty CV_8UC3 BGR image");
    }
}

void validate_config(const Config &config) {
    if (config.process_res < 14) {
        throw std::invalid_argument("process_res must be at least 14");
    }
    const std::string device = normalize_name(config.device.empty() ? "cpu" : config.device);
    if (device != "cpu" && device != "cpuexecutionprovider" && device != "cuda" && device != "gpu" &&
        device != "cudaexecutionprovider" && device != "tensorrt" && device != "trt" &&
        device != "tensorrtexecutionprovider") {
        throw std::invalid_argument("unsupported device '" + config.device + "' (expected cpu, cuda, or tensorrt)");
    }
}

void sanitize_depth(cv::Mat &depth) {
    for (int row = 0; row < depth.rows; ++row) {
        float *values = depth.ptr<float>(row);
        for (int col = 0; col < depth.cols; ++col) {
            const float value = values[col];
            if (!std::isfinite(value) || value <= 0.0F) {
                values[col] = 0.0F;
            }
        }
    }
}

#ifdef DEPTHANYTHINGV2_WITH_ONNX_RUNTIME

Ort::Env &ort_env() {
    static Ort::Env *environment = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "depthanythingv2_inference");
    return *environment;
}

struct ProviderSelection {
    std::string label;
    std::string ort_name;
};

ProviderSelection select_provider(const std::string &requested) {
    const std::string normalized = normalize_name(requested.empty() ? "cpu" : requested);
    if (normalized == "cpu" || normalized == "cpuexecutionprovider") {
        return {"cpu", "CPUExecutionProvider"};
    }
    if (normalized == "cuda" || normalized == "gpu" || normalized == "cudaexecutionprovider") {
        return {"cuda", "CUDAExecutionProvider"};
    }
    if (normalized == "tensorrt" || normalized == "trt" || normalized == "tensorrtexecutionprovider") {
        return {"tensorrt", "TensorrtExecutionProvider"};
    }
    throw std::invalid_argument("unsupported device '" + requested + "' (expected cpu, cuda, or tensorrt)");
}

std::string format_providers(const std::vector<std::string> &providers) {
    std::string joined;
    for (const std::string &provider : providers) {
        if (!joined.empty()) {
            joined += ", ";
        }
        joined += provider;
    }
    return joined;
}

struct InputGeometry {
    int height{0};
    int width{0};
    bool dynamic_height{false};
    bool dynamic_width{false};
};

InputGeometry inspect_input_geometry(const std::vector<int64_t> &shape) {
    if (shape.size() != 4U) {
        throw std::runtime_error("Depth Anything V2 input must be rank-4 NCHW, got rank " +
                                 std::to_string(shape.size()));
    }
    if (shape[0] > 1) {
        throw std::runtime_error("Depth Anything V2 input batch size must be 1 (or dynamic)");
    }
    if (shape[1] != 3) {
        throw std::runtime_error("Depth Anything V2 input must have 3 channels");
    }
    InputGeometry geometry;
    auto decode_dim = [&](int64_t value, const char *axis) -> int {
        if (value <= 0) {
            return 0;
        }
        if (value > std::numeric_limits<int>::max()) {
            throw std::runtime_error(std::string("Depth Anything V2 ") + axis + " dimension is too large");
        }
        return static_cast<int>(value);
    };
    geometry.height = decode_dim(shape[2], "height");
    geometry.width = decode_dim(shape[3], "width");
    geometry.dynamic_height = geometry.height == 0;
    geometry.dynamic_width = geometry.width == 0;
    return geometry;
}

#endif

} // namespace

bool compiled_with_onnx_runtime() noexcept {
#ifdef DEPTHANYTHINGV2_WITH_ONNX_RUNTIME
    return true;
#else
    return false;
#endif
}

std::vector<float> make_image_tensor(const cv::Mat &bgr_image, int out_width, int out_height) {
    ensure_bgr_image(bgr_image);
    if (out_width <= 0 || out_height <= 0) {
        throw std::invalid_argument("invalid depth model input dimensions");
    }
    cv::Mat resized;
    cv::resize(bgr_image, resized, cv::Size(out_width, out_height), 0.0, 0.0, cv::INTER_LINEAR);
    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    std::vector<cv::Mat> channels;
    cv::split(rgb, channels);
    const std::size_t plane = static_cast<std::size_t>(out_width) * static_cast<std::size_t>(out_height);
    std::vector<float> tensor(plane * 3U);
    constexpr float kMeans[3] = {0.485F, 0.456F, 0.406F};
    constexpr float kStds[3] = {0.229F, 0.224F, 0.225F};
    for (int channel = 0; channel < 3; ++channel) {
        cv::Mat converted;
        channels[static_cast<std::size_t>(channel)].convertTo(converted, CV_32F, 1.0 / 255.0);
        converted = (converted - kMeans[channel]) / kStds[channel];
        if (!converted.isContinuous()) {
            converted = converted.clone();
        }
        std::memcpy(tensor.data() + static_cast<std::size_t>(channel) * plane, converted.ptr<float>(0),
                    plane * sizeof(float));
    }
    return tensor;
}

cv::Mat resize_depth_to_frame(const cv::Mat &raw_depth_m, int width, int height) {
    if (raw_depth_m.empty() || raw_depth_m.type() != CV_32FC1) {
        throw std::invalid_argument("raw depth must be non-empty CV_32FC1");
    }
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("frame dimensions must be positive");
    }
    cv::Mat depth;
    if (raw_depth_m.cols == width && raw_depth_m.rows == height) {
        depth = raw_depth_m.clone();
    } else {
        cv::resize(raw_depth_m, depth, cv::Size(width, height), 0.0, 0.0, cv::INTER_CUBIC);
    }
    sanitize_depth(depth);
    return depth;
}

struct DepthAnythingV2::Impl {
    Impl(std::string model, Config cfg) : model_path(std::move(model)), config(std::move(cfg)) {}

    std::string model_path;
    Config config;
    int input_width{0};
    int input_height{0};

#ifdef DEPTHANYTHINGV2_WITH_ONNX_RUNTIME
    std::unique_ptr<Ort::Session> session;
    std::string input_name;
    std::string output_name;

    cv::Mat run_depth(const cv::Mat &bgr_image) const {
        const std::vector<float> input = make_image_tensor(bgr_image, input_width, input_height);
        const int64_t shape[4] = {1, 3, static_cast<int64_t>(input_height), static_cast<int64_t>(input_width)};
        const Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const Ort::Value input_tensor =
            Ort::Value::CreateTensor<float>(memory_info, const_cast<float *>(input.data()), input.size(), shape, 4U);
        const char *input_names[1] = {input_name.c_str()};
        const char *output_names[1] = {output_name.c_str()};
        std::vector<Ort::Value> outputs;
        try {
            outputs = session->Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1U, output_names, 1U);
        } catch (const std::exception &error) {
            throw std::runtime_error("Depth Anything V2 ONNX inference failed: " + std::string(error.what()));
        }
        if (outputs.empty() || !outputs[0].IsTensor()) {
            throw std::runtime_error("Depth Anything V2 model returned no tensor output");
        }
        const auto type_info = outputs[0].GetTensorTypeAndShapeInfo();
        if (type_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error("Depth Anything V2 output must be float32");
        }
        const std::vector<int64_t> out_shape = type_info.GetShape();
        if (out_shape.size() < 2U) {
            throw std::runtime_error("Depth Anything V2 output must have at least 2 dimensions");
        }
        const int64_t h64 = out_shape[out_shape.size() - 2U];
        const int64_t w64 = out_shape[out_shape.size() - 1U];
        if (h64 <= 0 || w64 <= 0 || h64 > std::numeric_limits<int>::max() || w64 > std::numeric_limits<int>::max()) {
            throw std::runtime_error("Depth Anything V2 output has invalid spatial dimensions");
        }
        const int height = static_cast<int>(h64);
        const int width = static_cast<int>(w64);
        const std::size_t pixels = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
        const float *data_ptr = outputs[0].GetTensorData<float>();
        if (data_ptr == nullptr) {
            throw std::runtime_error("Depth Anything V2 output data is null");
        }
        cv::Mat depth(height, width, CV_32FC1);
        std::memcpy(depth.ptr<float>(0), data_ptr, pixels * sizeof(float));
        return depth;
    }
#endif
};

DepthAnythingV2::DepthAnythingV2(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
DepthAnythingV2::~DepthAnythingV2() = default;
DepthAnythingV2::DepthAnythingV2(DepthAnythingV2 &&) noexcept = default;
DepthAnythingV2 &DepthAnythingV2::operator=(DepthAnythingV2 &&) noexcept = default;

std::unique_ptr<DepthAnythingV2> DepthAnythingV2::create(const std::string &model_path, const Config &config) {
    validate_config(config);
    if (model_path.empty()) {
        throw std::invalid_argument("model_path is required for Depth Anything V2");
    }
    if (!std::filesystem::is_regular_file(model_path)) {
        throw std::invalid_argument("Depth Anything V2 model file does not exist: " + model_path);
    }
#ifndef DEPTHANYTHINGV2_WITH_ONNX_RUNTIME
    throw std::runtime_error("Depth Anything V2 requires ONNX Runtime; rebuild with "
                             "-DDEPTHANYTHINGV2_WITH_ONNX_RUNTIME=ON -DDEPTHANYTHINGV2_ONNXRUNTIME_ROOT=...");
#else
    (void)ort_env();
    const ProviderSelection provider = select_provider(config.device);
    const std::vector<std::string> available = Ort::GetAvailableProviders();
    if (std::find(available.begin(), available.end(), provider.ort_name) == available.end()) {
        throw std::runtime_error("ONNX Runtime provider " + provider.label + " (" + provider.ort_name +
                                 ") is not available; available providers: " + format_providers(available));
    }
    try {
        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (provider.label == "cuda") {
            OrtCUDAProviderOptions cuda_options{};
            cuda_options.device_id = 0;
            options.AppendExecutionProvider_CUDA(cuda_options);
        } else if (provider.label == "tensorrt") {
            OrtTensorRTProviderOptions trt_options{};
            trt_options.device_id = 0;
            trt_options.trt_fp16_enable = 0;
            options.AppendExecutionProvider_TensorRT(trt_options);
        }
        auto impl = std::make_unique<Impl>(model_path, config);
        impl->session = std::make_unique<Ort::Session>(ort_env(), model_path.c_str(), options);
        if (impl->session->GetInputCount() != 1U || impl->session->GetOutputCount() == 0U) {
            throw std::runtime_error("Depth Anything V2 ONNX model must have one input and at least one output");
        }
        Ort::AllocatorWithDefaultOptions allocator;
        auto input_name = impl->session->GetInputNameAllocated(0U, allocator);
        impl->input_name = input_name.get();
        const auto input_type_info = impl->session->GetInputTypeInfo(0U);
        const auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
        if (input_tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error("Depth Anything V2 ONNX input must be float32");
        }
        const InputGeometry geometry = inspect_input_geometry(input_tensor_info.GetShape());
        impl->input_height = geometry.dynamic_height ? config.process_res : geometry.height;
        impl->input_width = geometry.dynamic_width ? config.process_res : geometry.width;
        auto output_name = impl->session->GetOutputNameAllocated(0U, allocator);
        impl->output_name = output_name.get();
        return std::unique_ptr<DepthAnythingV2>(new DepthAnythingV2(std::move(impl)));
    } catch (const std::exception &error) {
        throw std::runtime_error("failed to load ONNX depth model '" + model_path + "': " + error.what());
    }
#endif
}

int DepthAnythingV2::input_width() const noexcept { return impl_ ? impl_->input_width : 0; }
int DepthAnythingV2::input_height() const noexcept { return impl_ ? impl_->input_height : 0; }
const Config &DepthAnythingV2::config() const noexcept {
    static const Config empty{};
    return impl_ ? impl_->config : empty;
}

cv::Mat DepthAnythingV2::estimate_depth(const cv::Mat &bgr_image) const {
    if (!impl_) {
        throw std::logic_error("DepthAnythingV2 is moved-from");
    }
    ensure_bgr_image(bgr_image);
#ifndef DEPTHANYTHINGV2_WITH_ONNX_RUNTIME
    throw std::runtime_error("DepthAnythingV2 was not compiled with ONNX Runtime");
#else
    const cv::Mat raw = impl_->run_depth(bgr_image);
    return resize_depth_to_frame(raw, bgr_image.cols, bgr_image.rows);
#endif
}

} // namespace depthanythingv2
