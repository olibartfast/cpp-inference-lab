#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <foundationstereo/foundation_stereo.hpp>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <utility>

#ifdef FOUNDATIONSTEREO_WITH_ONNX_RUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace foundationstereo {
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

void ensure_bgr_image(const cv::Mat &image, const char *label) {
    if (image.empty() || image.type() != CV_8UC3) {
        throw std::invalid_argument(std::string(label) + " must be a non-empty CV_8UC3 BGR image");
    }
}

void validate_config(const Config &config) {
    if (!std::isfinite(config.baseline_m) || config.baseline_m <= 0.0F) {
        throw std::invalid_argument("baseline_m must be positive finite");
    }
    if (!std::isfinite(config.min_disparity) || config.min_disparity < 0.0F) {
        throw std::invalid_argument("min_disparity must be finite and non-negative");
    }
    const std::string device = normalize_name(config.device.empty() ? "cpu" : config.device);
    if (device != "cpu" && device != "cpuexecutionprovider" && device != "cuda" && device != "gpu" &&
        device != "cudaexecutionprovider" && device != "tensorrt" && device != "trt" &&
        device != "tensorrtexecutionprovider") {
        throw std::invalid_argument("unsupported device '" + config.device + "' (expected cpu, cuda, or tensorrt)");
    }
}

#ifdef FOUNDATIONSTEREO_WITH_ONNX_RUNTIME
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

Ort::Env &ort_env() {
    static Ort::Env *environment = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "foundationstereo_inference");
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
};

InputGeometry inspect_input_geometry(const std::vector<int64_t> &shape, const std::string &label) {
    if (shape.size() != 4) {
        throw std::runtime_error(label + " must be rank-4 NCHW, got rank " + std::to_string(shape.size()));
    }
    if (shape[0] > 1) {
        throw std::runtime_error(label + " batch size must be 1 (or dynamic), got " + std::to_string(shape[0]));
    }
    if (shape[1] != 3) {
        throw std::runtime_error(label + " must have 3 input channels, got " + std::to_string(shape[1]));
    }
    if (shape[2] <= 0 || shape[3] <= 0) {
        throw std::runtime_error(label + " must have fixed spatial input dimensions (export with "
                                         "FoundationStereo scripts/make_onnx.py --height H --width W)");
    }
    if (shape[2] > std::numeric_limits<int>::max() || shape[3] > std::numeric_limits<int>::max()) {
        throw std::runtime_error(label + " spatial dimensions are too large");
    }
    return {static_cast<int>(shape[2]), static_cast<int>(shape[3])};
}

#endif

} // namespace

bool compiled_with_onnx_runtime() noexcept {
#ifdef FOUNDATIONSTEREO_WITH_ONNX_RUNTIME
    return true;
#else
    return false;
#endif
}

std::vector<float> make_image_tensor(const cv::Mat &bgr_image, int out_width, int out_height) {
    ensure_bgr_image(bgr_image, "stereo input");
    if (out_width <= 0 || out_height <= 0) {
        throw std::invalid_argument("invalid stereo model input dimensions");
    }
    cv::Mat resized;
    cv::resize(bgr_image, resized, cv::Size(out_width, out_height), 0.0, 0.0, cv::INTER_LINEAR);
    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    std::vector<cv::Mat> channels;
    cv::split(rgb, channels);
    const std::size_t plane = static_cast<std::size_t>(out_width) * static_cast<std::size_t>(out_height);
    std::vector<float> tensor(plane * 3U);
    for (int channel = 0; channel < 3; ++channel) {
        cv::Mat converted;
        channels[static_cast<std::size_t>(channel)].convertTo(converted, CV_32F);
        if (!converted.isContinuous()) {
            converted = converted.clone();
        }
        std::memcpy(tensor.data() + static_cast<std::size_t>(channel) * plane, converted.ptr<float>(0),
                    plane * sizeof(float));
    }
    return tensor;
}

cv::Mat depth_from_disparity(const cv::Mat &disparity_px, float focal_px, float baseline_m, float min_disparity) {
    if (disparity_px.empty() || disparity_px.type() != CV_32FC1) {
        throw std::invalid_argument("FoundationStereo disparity must be non-empty CV_32FC1");
    }
    if (!std::isfinite(focal_px) || focal_px <= 0.0F) {
        throw std::invalid_argument("FoundationStereo focal_px must be positive finite");
    }
    if (!std::isfinite(baseline_m) || baseline_m <= 0.0F) {
        throw std::invalid_argument("FoundationStereo baseline_m must be positive finite");
    }
    if (!std::isfinite(min_disparity) || min_disparity < 0.0F) {
        throw std::invalid_argument("FoundationStereo min_disparity must be finite and non-negative");
    }
    cv::Mat depth(disparity_px.size(), CV_32FC1);
    for (int row = 0; row < disparity_px.rows; ++row) {
        const float *disp = disparity_px.ptr<float>(row);
        float *out = depth.ptr<float>(row);
        for (int col = 0; col < disparity_px.cols; ++col) {
            const float value = disp[col];
            if (!std::isfinite(value) || value <= min_disparity) {
                out[col] = 0.0F;
                continue;
            }
            const float z = focal_px * baseline_m / value;
            out[col] = (std::isfinite(z) && z > 0.0F) ? z : 0.0F;
        }
    }
    return depth;
}

struct FoundationStereo::Impl {
    Impl(std::string model, Config cfg) : model_path(std::move(model)), config(std::move(cfg)) {}

    std::string model_path;
    Config config;
    int input_width{0};
    int input_height{0};

#ifdef FOUNDATIONSTEREO_WITH_ONNX_RUNTIME
    std::unique_ptr<Ort::Session> session;
    std::vector<std::string> input_names;
    std::string output_name;
    std::size_t left_input_index{0};
    std::size_t right_input_index{1};

    cv::Mat run_disparity(const cv::Mat &left_bgr, const cv::Mat &right_bgr) const {
        const std::vector<float> left_tensor = make_image_tensor(left_bgr, input_width, input_height);
        const std::vector<float> right_tensor = make_image_tensor(right_bgr, input_width, input_height);
        const int64_t shape[4] = {1, 3, static_cast<int64_t>(input_height), static_cast<int64_t>(input_width)};
        const Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const std::vector<float> *left = &left_tensor;
        const std::vector<float> *right = &right_tensor;
        std::vector<const float *> data = {left->data(), right->data()};
        std::vector<const char *> names = {input_names[left_input_index].c_str(),
                                           input_names[right_input_index].c_str()};
        if (left_input_index > right_input_index) {
            std::swap(data[0], data[1]);
            std::swap(names[0], names[1]);
        }
        std::vector<Ort::Value> values;
        values.reserve(2U);
        for (const float *ptr : data) {
            values.push_back(
                Ort::Value::CreateTensor<float>(memory_info, const_cast<float *>(ptr), left_tensor.size(), shape, 4U));
        }
        const char *out_name = output_name.c_str();
        std::vector<Ort::Value> outputs;
        try {
            outputs = session->Run(Ort::RunOptions{nullptr}, names.data(), values.data(), values.size(), &out_name, 1U);
        } catch (const std::exception &error) {
            throw std::runtime_error("FoundationStereo ONNX inference failed: " + std::string(error.what()));
        }
        if (outputs.empty() || !outputs[0].IsTensor()) {
            throw std::runtime_error("FoundationStereo model returned no tensor output");
        }
        const auto type_info = outputs[0].GetTensorTypeAndShapeInfo();
        if (type_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error("FoundationStereo output must be float32");
        }
        const std::vector<int64_t> out_shape = type_info.GetShape();
        if (out_shape.size() < 2U) {
            throw std::runtime_error("FoundationStereo output must have at least 2 dimensions");
        }
        const int64_t h64 = out_shape[out_shape.size() - 2U];
        const int64_t w64 = out_shape[out_shape.size() - 1U];
        if (h64 <= 0 || w64 <= 0 || h64 > std::numeric_limits<int>::max() || w64 > std::numeric_limits<int>::max()) {
            throw std::runtime_error("FoundationStereo output has invalid spatial dimensions");
        }
        const int height = static_cast<int>(h64);
        const int width = static_cast<int>(w64);
        const std::size_t pixels = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
        const float *data_ptr = outputs[0].GetTensorData<float>();
        if (data_ptr == nullptr) {
            throw std::runtime_error("FoundationStereo output data is null");
        }
        cv::Mat disparity(height, width, CV_32FC1);
        std::memcpy(disparity.ptr<float>(0), data_ptr, pixels * sizeof(float));
        return disparity;
    }
#endif
};

FoundationStereo::FoundationStereo(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
FoundationStereo::~FoundationStereo() = default;
FoundationStereo::FoundationStereo(FoundationStereo &&) noexcept = default;
FoundationStereo &FoundationStereo::operator=(FoundationStereo &&) noexcept = default;

std::unique_ptr<FoundationStereo> FoundationStereo::create(const std::string &model_path, const Config &config) {
    validate_config(config);
    if (model_path.empty()) {
        throw std::invalid_argument("model_path is required for FoundationStereo");
    }
    if (!std::filesystem::is_regular_file(model_path)) {
        throw std::invalid_argument("FoundationStereo model file does not exist: " + model_path);
    }
#ifndef FOUNDATIONSTEREO_WITH_ONNX_RUNTIME
    throw std::runtime_error("FoundationStereo requires ONNX Runtime; rebuild with "
                             "-DFOUNDATIONSTEREO_WITH_ONNX_RUNTIME=ON -DFOUNDATIONSTEREO_ONNXRUNTIME_ROOT=...");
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
        const std::size_t input_count = impl->session->GetInputCount();
        if (input_count < 2U || impl->session->GetOutputCount() == 0U) {
            throw std::runtime_error("FoundationStereo ONNX model must have left/right inputs and one output");
        }
        Ort::AllocatorWithDefaultOptions allocator;
        impl->input_names.reserve(input_count);
        std::vector<InputGeometry> geometries;
        geometries.reserve(input_count);
        for (std::size_t i = 0; i < input_count; ++i) {
            auto name = impl->session->GetInputNameAllocated(i, allocator);
            impl->input_names.emplace_back(name.get());
            const auto type_info = impl->session->GetInputTypeInfo(i);
            const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                throw std::runtime_error("FoundationStereo ONNX inputs must be float32");
            }
            geometries.push_back(inspect_input_geometry(tensor_info.GetShape(), "input " + impl->input_names.back()));
        }
        int left_index = -1;
        int right_index = -1;
        for (std::size_t i = 0; i < impl->input_names.size(); ++i) {
            const std::string lowered = normalize_name(impl->input_names[i]);
            if (lowered.find("left") != std::string::npos) {
                left_index = static_cast<int>(i);
            }
            if (lowered.find("right") != std::string::npos) {
                right_index = static_cast<int>(i);
            }
        }
        if (left_index < 0 && right_index < 0) {
            left_index = 0;
            right_index = 1;
        } else if (left_index < 0 || right_index < 0) {
            throw std::runtime_error("FoundationStereo ONNX model needs named left and right inputs");
        }
        impl->left_input_index = static_cast<std::size_t>(left_index);
        impl->right_input_index = static_cast<std::size_t>(right_index);
        const InputGeometry &left = geometries[impl->left_input_index];
        const InputGeometry &right = geometries[impl->right_input_index];
        if (left.height != right.height || left.width != right.width) {
            throw std::runtime_error("FoundationStereo left/right inputs must have matching shapes");
        }
        auto output_name = impl->session->GetOutputNameAllocated(0U, allocator);
        impl->output_name = output_name.get();
        impl->input_width = left.width;
        impl->input_height = left.height;
        return std::unique_ptr<FoundationStereo>(new FoundationStereo(std::move(impl)));
    } catch (const std::exception &error) {
        throw std::runtime_error("failed to load ONNX depth model '" + model_path + "': " + error.what());
    }
#endif
}

int FoundationStereo::input_width() const noexcept { return impl_ ? impl_->input_width : 0; }
int FoundationStereo::input_height() const noexcept { return impl_ ? impl_->input_height : 0; }
const Config &FoundationStereo::config() const noexcept {
    static const Config empty{};
    return impl_ ? impl_->config : empty;
}

cv::Mat FoundationStereo::estimate_disparity(const cv::Mat &left_bgr, const cv::Mat &right_bgr) const {
    if (!impl_) {
        throw std::logic_error("FoundationStereo is moved-from");
    }
    ensure_bgr_image(left_bgr, "left stereo image");
    ensure_bgr_image(right_bgr, "right stereo image");
    if (left_bgr.size() != right_bgr.size()) {
        throw std::invalid_argument("left and right stereo images must have the same size");
    }
#ifndef FOUNDATIONSTEREO_WITH_ONNX_RUNTIME
    throw std::runtime_error("FoundationStereo was not compiled with ONNX Runtime");
#else
    return impl_->run_disparity(left_bgr, right_bgr);
#endif
}

cv::Mat FoundationStereo::estimate_depth(const cv::Mat &left_bgr, const cv::Mat &right_bgr, float focal_x_px) const {
    if (!impl_) {
        throw std::logic_error("FoundationStereo is moved-from");
    }
    ensure_bgr_image(left_bgr, "left stereo image");
    ensure_bgr_image(right_bgr, "right stereo image");
    if (left_bgr.size() != right_bgr.size()) {
        throw std::invalid_argument("left and right stereo images must have the same size");
    }
    if (!std::isfinite(focal_x_px) || focal_x_px <= 0.0F) {
        throw std::invalid_argument("focal_x_px must be positive finite");
    }
#ifndef FOUNDATIONSTEREO_WITH_ONNX_RUNTIME
    throw std::runtime_error("FoundationStereo was not compiled with ONNX Runtime");
#else
    const cv::Mat disparity = impl_->run_disparity(left_bgr, right_bgr);
    const float fx_model = focal_x_px * static_cast<float>(impl_->input_width) / static_cast<float>(left_bgr.cols);
    cv::Mat depth = depth_from_disparity(disparity, fx_model, impl_->config.baseline_m, impl_->config.min_disparity);
    if (depth.cols != left_bgr.cols || depth.rows != left_bgr.rows) {
        cv::Mat resized;
        cv::resize(depth, resized, cv::Size(left_bgr.cols, left_bgr.rows), 0.0, 0.0, cv::INTER_LINEAR);
        depth = std::move(resized);
    }
    sanitize_depth(depth);
    return depth;
#endif
}

} // namespace foundationstereo
