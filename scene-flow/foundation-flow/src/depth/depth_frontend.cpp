#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <foundationflow/depth_frontend.hpp>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef FOUNDATIONFLOW_WITH_ONNX_RUNTIME
#include <onnxruntime_cxx_api.h>
#endif

#ifdef FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS
#include <da3/depth_anything3_inference.hpp>
#include <da3/processing_utils.hpp>
#include <depthanythingv2/depth_anything_v2.hpp>
#include <foundationstereo/foundation_stereo.hpp>
#endif

namespace foundationflow {
namespace {

std::string normalize_name(const std::string &value) {
    std::string out;
    out.reserve(value.size());
    bool pending_dash = false;
    for (const char raw : value) {
        const unsigned char ch = static_cast<unsigned char>(raw);
        if (std::isspace(ch) != 0) {
            pending_dash = !out.empty();
            continue;
        }
        const char lower = static_cast<char>(std::tolower(ch));
        if (lower == '_' || lower == ' ' || lower == '-') {
            if (!out.empty() && out.back() != '-') {
                out.push_back('-');
            }
            pending_dash = false;
            continue;
        }
        if (pending_dash && !out.empty() && out.back() != '-') {
            out.push_back('-');
        }
        pending_dash = false;
        out.push_back(lower);
    }
    while (!out.empty() && out.back() == '-') {
        out.pop_back();
    }
    return out;
}

void ensure_intrinsics(const Intrinsics &intrinsics) {
    if (!std::isfinite(intrinsics.fx) || !std::isfinite(intrinsics.fy) || intrinsics.fx <= 0.0F ||
        intrinsics.fy <= 0.0F) {
        throw std::invalid_argument("depth backend requires positive finite fx and fy");
    }
}

void validate_config_common(const DepthFrontendConfig &config) {
    if (config.backend == DepthBackend::Precomputed) {
        throw std::invalid_argument("precomputed depth mode does not use DepthFrontend");
    }
    if (config.model_path.empty()) {
        throw std::invalid_argument("--depth-model is required for depth backend " +
                                    std::string(depth_backend_name(config.backend)));
    }
    if (!std::filesystem::is_regular_file(config.model_path)) {
        throw std::invalid_argument("depth model file does not exist: " + config.model_path);
    }
    if (config.process_res < 0) {
        throw std::invalid_argument("--depth-process-res must be positive");
    }
    if (config.process_res > 0 && config.process_res < 14) {
        throw std::invalid_argument("--depth-process-res must be at least 14");
    }
    if (config.backend == DepthBackend::FoundationStereo) {
        if (!std::isfinite(config.baseline_m) || config.baseline_m <= 0.0F) {
            throw std::invalid_argument("--baseline-m must be positive finite for FoundationStereo");
        }
        if (!std::isfinite(config.min_disparity) || config.min_disparity < 0.0F) {
            throw std::invalid_argument("--min-disparity must be finite and non-negative");
        }
    }
}

#if defined(FOUNDATIONFLOW_WITH_ONNX_RUNTIME) || defined(FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS)

void ensure_bgr_image(const cv::Mat &image, const char *label) {
    if (image.empty()) {
        throw std::invalid_argument(std::string(label) + " is empty");
    }
    if (image.type() != CV_8UC3) {
        throw std::invalid_argument(std::string(label) + " must be CV_8UC3 BGR");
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

cv::Mat resize_depth_map(const cv::Mat &map, int width, int height, int interpolation) {
    if (map.cols == width && map.rows == height) {
        return map.clone();
    }
    cv::Mat resized;
    cv::resize(map, resized, cv::Size(width, height), 0.0, 0.0, interpolation);
    return resized;
}

#if defined(FOUNDATIONFLOW_WITH_ONNX_RUNTIME) && !defined(FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS)
Ort::Env &ort_env() {
    // Keep the environment alive for the process lifetime to avoid static destruction-order
    // issues with sessions created by different frontends.
    static Ort::Env *environment = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "foundationflow_depth");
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
    throw std::invalid_argument("unsupported depth device '" + requested + "' (expected cpu, cuda, or tensorrt)");
}

bool provider_available(const std::string &ort_name, std::vector<std::string> *available_out = nullptr) {
    const std::vector<std::string> available = Ort::GetAvailableProviders();
    if (available_out != nullptr) {
        *available_out = available;
    }
    return std::find(available.begin(), available.end(), ort_name) != available.end();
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
    InputGeometry geometry;
    auto decode_dim = [&](int64_t value, const char *axis) -> int {
        if (value <= 0) {
            return 0;
        }
        if (value > static_cast<int64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error(label + " " + axis + " dimension is too large");
        }
        return static_cast<int>(value);
    };
    geometry.height = decode_dim(shape[2], "height");
    geometry.width = decode_dim(shape[3], "width");
    geometry.dynamic_height = geometry.height == 0;
    geometry.dynamic_width = geometry.width == 0;
    return geometry;
}

std::vector<float> make_image_tensor(const cv::Mat &bgr, int out_width, int out_height, bool imagenet_normalization) {
    if (out_width <= 0 || out_height <= 0) {
        throw std::invalid_argument("invalid depth model input dimensions");
    }
    ensure_bgr_image(bgr, "RGB input");
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(out_width, out_height), 0.0, 0.0, cv::INTER_LINEAR);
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
        if (imagenet_normalization) {
            channels[static_cast<std::size_t>(channel)].convertTo(converted, CV_32F, 1.0 / 255.0);
            converted = (converted - kMeans[channel]) / kStds[channel];
        } else {
            channels[static_cast<std::size_t>(channel)].convertTo(converted, CV_32F);
        }
        if (!converted.isContinuous()) {
            converted = converted.clone();
        }
        std::memcpy(tensor.data() + static_cast<std::size_t>(channel) * plane, converted.ptr<float>(0),
                    plane * sizeof(float));
    }
    return tensor;
}

struct TensorOutput {
    std::vector<float> data;
    std::vector<int64_t> shape;
};

cv::Mat map_from_tensor_output(const TensorOutput &output, const std::string &label) {
    if (output.shape.size() < 2) {
        throw std::runtime_error(label + " output must have at least 2 dimensions");
    }
    const std::size_t rank = output.shape.size();
    const int64_t h64 = output.shape[rank - 2U];
    const int64_t w64 = output.shape[rank - 1U];
    if (h64 <= 0 || w64 <= 0 || h64 > std::numeric_limits<int>::max() || w64 > std::numeric_limits<int>::max()) {
        throw std::runtime_error(label + " output has invalid spatial dimensions");
    }
    const int height = static_cast<int>(h64);
    const int width = static_cast<int>(w64);
    const std::size_t pixels = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    if (output.data.size() != pixels) {
        throw std::runtime_error(label + " output element count " + std::to_string(output.data.size()) +
                                 " does not match spatial shape " + std::to_string(height) + "x" +
                                 std::to_string(width) + " (batch > 1 is not supported)");
    }
    cv::Mat map(height, width, CV_32FC1);
    std::memcpy(map.ptr<float>(0), output.data.data(), pixels * sizeof(float));
    return map;
}
#endif
#endif

} // namespace

DepthBackend parse_depth_backend(const std::string &name) {
    const std::string normalized = normalize_name(name);
    if (normalized.empty()) {
        throw std::invalid_argument("depth backend name is empty");
    }
    if (normalized == "precomputed" || normalized == "none" || normalized == "files" || normalized == "depth-files") {
        return DepthBackend::Precomputed;
    }
    if (normalized == "da2" || normalized == "depth-anything-v2" || normalized == "depthanythingv2" ||
        normalized == "depth-anything-2") {
        return DepthBackend::DepthAnythingV2;
    }
    if (normalized == "da3" || normalized == "depth-anything-v3" || normalized == "depthanythingv3" ||
        normalized == "depth-anything-3" || normalized == "da3-metric" || normalized == "da3metric-large") {
        return DepthBackend::DepthAnythingV3;
    }
    if (normalized == "foundationstereo" || normalized == "foundation-stereo" || normalized == "fs") {
        return DepthBackend::FoundationStereo;
    }
    throw std::invalid_argument("unsupported depth backend '" + name +
                                "' (expected precomputed, da2, da3, or foundationstereo)");
}

const char *depth_backend_name(DepthBackend backend) noexcept {
    switch (backend) {
    case DepthBackend::Precomputed:
        return "precomputed";
    case DepthBackend::DepthAnythingV2:
        return "da2";
    case DepthBackend::DepthAnythingV3:
        return "da3";
    case DepthBackend::FoundationStereo:
        return "foundationstereo";
    }
    return "unknown";
}

bool depth_backend_requires_stereo(DepthBackend backend) noexcept { return backend == DepthBackend::FoundationStereo; }

bool depth_backend_requires_model(DepthBackend backend) noexcept { return backend != DepthBackend::Precomputed; }

bool depth_frontend_compiled_with_onnx_runtime() noexcept {
#if defined(FOUNDATIONFLOW_WITH_ONNX_RUNTIME) && !defined(FOUNDATIONFLOW_DEPTH_TENSORRT)
    return true;
#else
    return false;
#endif
}

std::vector<std::string> depth_frontend_available_providers() {
#if defined(FOUNDATIONFLOW_WITH_ONNX_RUNTIME) && !defined(FOUNDATIONFLOW_DEPTH_TENSORRT)
    return Ort::GetAvailableProviders();
#else
    return {};
#endif
}

int depth_round_to_multiple(int value, int multiple) noexcept {
    if (multiple <= 0) {
        return value;
    }
    const int lower = (value / multiple) * multiple;
    const int upper = lower + multiple;
    return (std::abs(upper - value) <= std::abs(value - lower)) ? upper : lower;
}

std::pair<int, int> compute_depth_anything3_input_size(int frame_height, int frame_width, int process_res,
                                                       int patch_size) noexcept {
    if (frame_height <= 0 || frame_width <= 0 || process_res <= 0 || patch_size <= 0) {
        return {0, 0};
    }
    const float scale = static_cast<float>(process_res) / static_cast<float>(std::max(frame_height, frame_width));
    const int scaled_h = std::max(1, static_cast<int>(std::round(static_cast<float>(frame_height) * scale)));
    const int scaled_w = std::max(1, static_cast<int>(std::round(static_cast<float>(frame_width) * scale)));
    const int out_h = std::max(patch_size, depth_round_to_multiple(scaled_h, patch_size));
    const int out_w = std::max(patch_size, depth_round_to_multiple(scaled_w, patch_size));
    return {out_h, out_w};
}

float compute_depth_anything3_metric_scale(const Intrinsics &intrinsics, int frame_width, int frame_height,
                                           int input_width, int input_height) {
    if (frame_width <= 0 || frame_height <= 0 || input_width <= 0 || input_height <= 0) {
        throw std::invalid_argument("DA3 metric scale requires positive frame and model input dimensions");
    }
    ensure_intrinsics(intrinsics);
    const float fx_input = intrinsics.fx * static_cast<float>(input_width) / static_cast<float>(frame_width);
    const float fy_input = intrinsics.fy * static_cast<float>(input_height) / static_cast<float>(frame_height);
    return 0.5F * (fx_input + fy_input) / 300.0F;
}

cv::Mat depth_from_stereo_disparity(const cv::Mat &disparity_px, float focal_px, float baseline_m,
                                    float min_disparity) {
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

struct DepthFrontend::Impl {
    explicit Impl(DepthFrontendConfig cfg) : config(std::move(cfg)) {}

    DepthFrontendConfig config;
#if defined(FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS)
    std::unique_ptr<depthanythingv2::DepthAnythingV2> da2;
    std::unique_ptr<DepthAnything3Inference> da3;
    std::unique_ptr<foundationstereo::FoundationStereo> fs;
#elif defined(FOUNDATIONFLOW_WITH_ONNX_RUNTIME)
    std::unique_ptr<Ort::Session> session;
    std::vector<std::string> input_names;
    std::string output_name;
    std::vector<InputGeometry> input_geometries;
    std::size_t left_input_index{0};
    std::size_t right_input_index{1};

    TensorOutput run(const std::vector<std::string> &ordered_names, std::vector<std::vector<float>> &buffers,
                     const std::vector<std::vector<int64_t>> &shapes) {
        if (buffers.size() != ordered_names.size() || shapes.size() != ordered_names.size() || buffers.empty()) {
            throw std::logic_error("depth frontend input bookkeeping mismatch");
        }
        const Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<Ort::Value> values;
        values.reserve(buffers.size());
        std::vector<const char *> names;
        names.reserve(ordered_names.size());
        for (std::size_t i = 0; i < buffers.size(); ++i) {
            if (buffers[i].empty()) {
                throw std::logic_error("depth frontend input buffer is empty");
            }
            values.push_back(Ort::Value::CreateTensor<float>(memory_info, buffers[i].data(), buffers[i].size(),
                                                             shapes[i].data(), shapes[i].size()));
            names.push_back(ordered_names[i].c_str());
        }
        const char *out_name_ptr = output_name.c_str();
        std::vector<Ort::Value> outputs;
        try {
            outputs =
                session->Run(Ort::RunOptions{nullptr}, names.data(), values.data(), values.size(), &out_name_ptr, 1U);
        } catch (const std::exception &error) {
            throw std::runtime_error("ONNX Runtime depth inference failed: " + std::string(error.what()));
        }
        if (outputs.empty() || !outputs[0].IsTensor()) {
            throw std::runtime_error("ONNX depth model returned no tensor output");
        }
        const auto info = outputs[0].GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error("ONNX depth model output must be float32");
        }
        const std::vector<int64_t> shape = info.GetShape();
        std::size_t count = 1U;
        for (const int64_t dim : shape) {
            if (dim <= 0) {
                throw std::runtime_error("ONNX depth model returned a dynamic/empty output shape");
            }
            const auto dim_size = static_cast<std::size_t>(dim);
            if (count > std::numeric_limits<std::size_t>::max() / dim_size) {
                throw std::runtime_error("ONNX depth model output shape overflows element count");
            }
            count *= dim_size;
        }
        const float *data = outputs[0].GetTensorData<float>();
        if (data == nullptr) {
            throw std::runtime_error("ONNX depth model output data is null");
        }
        TensorOutput result;
        result.shape = shape;
        result.data.assign(data, data + count);
        return result;
    }
#endif
};

DepthFrontend::DepthFrontend(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
DepthFrontend::~DepthFrontend() = default;
DepthFrontend::DepthFrontend(DepthFrontend &&) noexcept = default;
DepthFrontend &DepthFrontend::operator=(DepthFrontend &&) noexcept = default;

DepthBackend DepthFrontend::backend() const noexcept {
    return impl_ ? impl_->config.backend : DepthBackend::Precomputed;
}

const DepthFrontendConfig &DepthFrontend::config() const noexcept {
    static const DepthFrontendConfig empty_config{};
    return impl_ ? impl_->config : empty_config;
}

std::unique_ptr<DepthFrontend> DepthFrontend::create(const DepthFrontendConfig &config) {
    validate_config_common(config);
#if defined(FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS)
#ifdef FOUNDATIONFLOW_DEPTH_TENSORRT
    const std::string tensorrt_device = normalize_name(config.device.empty() ? "tensorrt" : config.device);
    if (tensorrt_device != "tensorrt" && tensorrt_device != "trt" && tensorrt_device != "engine" &&
        tensorrt_device != "tensorrt-engine" && tensorrt_device != "tensorrtexecutionprovider" &&
        tensorrt_device != "tensorrt-execution-provider") {
        throw std::invalid_argument("this build uses the native TensorRT depth backends; --depth-device must "
                                    "be tensorrt (got '" +
                                    config.device + "')");
    }
    // The sibling libraries validate their accepted provider strings; pass the canonical value
    // so all FoundationFlow aliases (engine, tensorrt-engine, ...) work consistently.
    const std::string forwarded_device = "tensorrt";
#else
    const std::string forwarded_device = config.device;
#endif
    auto impl = std::make_unique<Impl>(config);
    try {
        switch (config.backend) {
        case DepthBackend::DepthAnythingV2: {
            depthanythingv2::Config external;
            external.device = forwarded_device;
            external.process_res = config.process_res > 0 ? config.process_res : 518;
            impl->da2 = depthanythingv2::DepthAnythingV2::create(config.model_path, external);
            break;
        }
        case DepthBackend::DepthAnythingV3: {
            ::Config external;
            external.device = forwarded_device;
            external.process_res = config.process_res > 0 ? config.process_res : 504;
            impl->da3 = std::make_unique<DepthAnything3Inference>(std::filesystem::path(config.model_path), external);
            break;
        }
        case DepthBackend::FoundationStereo: {
            foundationstereo::Config external;
            external.device = forwarded_device;
            external.baseline_m = config.baseline_m;
            external.min_disparity = config.min_disparity;
            impl->fs = foundationstereo::FoundationStereo::create(config.model_path, external);
            break;
        }
        case DepthBackend::Precomputed:
            throw std::invalid_argument("precomputed depth mode does not use DepthFrontend");
        }
    } catch (const std::invalid_argument &) {
        throw;
    } catch (const std::exception &error) {
        throw std::runtime_error("failed to load ONNX depth model '" + config.model_path + "': " + error.what());
    }
    return std::unique_ptr<DepthFrontend>(new DepthFrontend(std::move(impl)));
#elif !defined(FOUNDATIONFLOW_WITH_ONNX_RUNTIME)
    throw std::runtime_error("runtime depth backend '" + std::string(depth_backend_name(config.backend)) +
                             "' requires ONNX Runtime; rebuild with -DFOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON "
                             "-DONNXRUNTIME_ROOT=/path/to/onnxruntime");
#else
    // Create the ONNX Runtime environment before constructing SessionOptions or appending an
    // execution provider: provider initialization logs through the environment's default logger.
    (void)ort_env();
    const ProviderSelection provider = select_provider(config.device);
    std::vector<std::string> available;
    if (!provider_available(provider.ort_name, &available)) {
        throw std::runtime_error("ONNX Runtime provider " + provider.label + " (" + provider.ort_name +
                                 ") is not available; available providers: " + format_providers(available));
    }

    auto impl = std::make_unique<Impl>(config);

    // Provider selection must happen before session creation. The CUDA/TensorRT providers are
    // appended in preference order and fall back to CPU for unsupported nodes.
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
        // CPU is ONNX Runtime's default execution provider when no provider is appended.
        impl->session = std::make_unique<Ort::Session>(ort_env(), config.model_path.c_str(), options);

        const std::size_t input_count = impl->session->GetInputCount();
        if (input_count == 0U || impl->session->GetOutputCount() == 0U) {
            throw std::runtime_error("depth ONNX model has no inputs or outputs");
        }
        if (config.backend == DepthBackend::FoundationStereo) {
            if (input_count < 2U) {
                throw std::runtime_error("FoundationStereo ONNX model must have left and right inputs");
            }
        } else if (input_count != 1U) {
            throw std::runtime_error(std::string(depth_backend_name(config.backend)) +
                                     " ONNX model must have exactly one image input");
        }

        Ort::AllocatorWithDefaultOptions allocator;
        impl->input_names.reserve(input_count);
        impl->input_geometries.reserve(input_count);
        for (std::size_t i = 0; i < input_count; ++i) {
            auto input_name = impl->session->GetInputNameAllocated(i, allocator);
            impl->input_names.emplace_back(input_name.get());
            const auto type_info = impl->session->GetInputTypeInfo(i);
            const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                throw std::runtime_error("depth ONNX model inputs must be float32");
            }
            const auto shape = tensor_info.GetShape();
            impl->input_geometries.push_back(inspect_input_geometry(shape, "input " + impl->input_names.back()));
        }
        auto output_name = impl->session->GetOutputNameAllocated(0U, allocator);
        impl->output_name = output_name.get();

        if (config.backend == DepthBackend::FoundationStereo) {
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
            const InputGeometry &left = impl->input_geometries[impl->left_input_index];
            const InputGeometry &right = impl->input_geometries[impl->right_input_index];
            if (left.dynamic_height || left.dynamic_width || right.dynamic_height || right.dynamic_width) {
                throw std::runtime_error("FoundationStereo ONNX model must have fixed spatial input dimensions "
                                         "(export with scripts/make_onnx.py --height H --width W)");
            }
            if (left.height != right.height || left.width != right.width) {
                throw std::runtime_error("FoundationStereo left/right inputs must have matching shapes");
            }
        }
    } catch (const std::exception &error) {
        throw std::runtime_error("failed to load ONNX depth model '" + config.model_path + "': " + error.what());
    }
    return std::unique_ptr<DepthFrontend>(new DepthFrontend(std::move(impl)));
#endif
}

cv::Mat DepthFrontend::estimate_monocular(const cv::Mat &bgr_image, const Intrinsics &intrinsics) const {
    if (!impl_) {
        throw std::logic_error("DepthFrontend is moved-from");
    }
#if defined(FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS)
    if (impl_->config.backend == DepthBackend::FoundationStereo) {
        throw std::invalid_argument("FoundationStereo is a stereo backend; use estimate_stereo");
    }
    ensure_bgr_image(bgr_image, "depth input image");
    ensure_intrinsics(intrinsics);

    if (impl_->config.backend == DepthBackend::DepthAnythingV2) {
        if (!impl_->da2) {
            throw std::logic_error("DepthFrontend DA2 model is not initialized");
        }
        return impl_->da2->estimate_depth(bgr_image);
    }
    if (impl_->config.backend == DepthBackend::DepthAnythingV3) {
        if (!impl_->da3) {
            throw std::logic_error("DepthFrontend DA3 model is not initialized");
        }
        int orig_h = 0;
        int orig_w = 0;
        int out_h = 0;
        int out_w = 0;
        std::vector<float> input = impl_->da3->preprocess_image(bgr_image, orig_h, orig_w, out_h, out_w);
        impl_->da3->run_inference(input, out_h, out_w);
        ::DepthResult raw = impl_->da3->postprocess_outputs(out_h, out_w, orig_h, orig_w, false);
        const float scale = da3::processing::metric_scale_from_intrinsics(intrinsics.fx, intrinsics.fy, bgr_image.cols,
                                                                          bgr_image.rows, out_w, out_h);
        cv::Mat map = da3::processing::metric_depth_map_scaled(raw.depth, scale);
        map = resize_depth_map(map, bgr_image.cols, bgr_image.rows, cv::INTER_LINEAR);
        sanitize_depth(map);
        return map;
    }
    throw std::logic_error("DepthFrontend has no model for the configured backend");
#elif !defined(FOUNDATIONFLOW_WITH_ONNX_RUNTIME)
    (void)bgr_image;
    (void)intrinsics;
    throw std::runtime_error("DepthFrontend was not compiled with ONNX Runtime");
#else
    if (impl_->config.backend == DepthBackend::FoundationStereo) {
        throw std::invalid_argument("FoundationStereo is a stereo backend; use estimate_stereo");
    }
    ensure_bgr_image(bgr_image, "depth input image");
    ensure_intrinsics(intrinsics);

    const int frame_width = bgr_image.cols;
    const int frame_height = bgr_image.rows;
    const InputGeometry &geometry = impl_->input_geometries[0];
    int input_height = geometry.height;
    int input_width = geometry.width;
    if (geometry.dynamic_height || geometry.dynamic_width) {
        if (impl_->config.backend == DepthBackend::DepthAnythingV3) {
            const int process_res = impl_->config.process_res > 0 ? impl_->config.process_res : 504;
            const auto computed = compute_depth_anything3_input_size(frame_height, frame_width, process_res, 14);
            if (computed.first <= 0 || computed.second <= 0) {
                throw std::runtime_error("failed to compute DA3 input size");
            }
            if (geometry.dynamic_height) {
                input_height = computed.first;
            }
            if (geometry.dynamic_width) {
                input_width = computed.second;
            }
        } else {
            const int process_res = impl_->config.process_res > 0 ? impl_->config.process_res : 518;
            input_height = process_res;
            input_width = process_res;
        }
    }
    if (input_height <= 0 || input_width <= 0) {
        throw std::runtime_error("depth ONNX model has invalid input dimensions");
    }

    std::vector<float> input = make_image_tensor(bgr_image, input_width, input_height, true);
    std::vector<std::vector<float>> buffers;
    buffers.push_back(std::move(input));
    std::vector<std::vector<int64_t>> shapes;
    shapes.push_back({1, 3, static_cast<int64_t>(input_height), static_cast<int64_t>(input_width)});
    const std::vector<std::string> names = {impl_->input_names[0]};
    const TensorOutput output = impl_->run(names, buffers, shapes);
    cv::Mat map = map_from_tensor_output(output, std::string(depth_backend_name(impl_->config.backend)) + " depth");

    int interpolation = cv::INTER_CUBIC;
    if (impl_->config.backend == DepthBackend::DepthAnythingV3) {
        const float scale =
            compute_depth_anything3_metric_scale(intrinsics, frame_width, frame_height, input_width, input_height);
        cv::Mat scaled;
        map.convertTo(scaled, CV_32F, static_cast<double>(scale));
        map = std::move(scaled);
        interpolation = cv::INTER_LINEAR;
    }
    map = resize_depth_map(map, frame_width, frame_height, interpolation);
    sanitize_depth(map);
    return map;
#endif
}

cv::Mat DepthFrontend::estimate_stereo(const cv::Mat &left_bgr, const cv::Mat &right_bgr,
                                       const Intrinsics &intrinsics) const {
    if (!impl_) {
        throw std::logic_error("DepthFrontend is moved-from");
    }
#if defined(FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS)
    if (impl_->config.backend != DepthBackend::FoundationStereo) {
        throw std::invalid_argument("estimate_stereo is only valid for the FoundationStereo backend");
    }
    ensure_bgr_image(left_bgr, "left stereo image");
    ensure_bgr_image(right_bgr, "right stereo image");
    if (left_bgr.size() != right_bgr.size()) {
        throw std::invalid_argument("left and right stereo images must have the same size");
    }
    ensure_intrinsics(intrinsics);
    if (!impl_->fs) {
        throw std::logic_error("DepthFrontend FoundationStereo model is not initialized");
    }
    return impl_->fs->estimate_depth(left_bgr, right_bgr, intrinsics.fx);
#elif !defined(FOUNDATIONFLOW_WITH_ONNX_RUNTIME)
    (void)left_bgr;
    (void)right_bgr;
    (void)intrinsics;
    throw std::runtime_error("DepthFrontend was not compiled with ONNX Runtime");
#else
    if (impl_->config.backend != DepthBackend::FoundationStereo) {
        throw std::invalid_argument("estimate_stereo is only valid for the FoundationStereo backend");
    }
    ensure_bgr_image(left_bgr, "left stereo image");
    ensure_bgr_image(right_bgr, "right stereo image");
    if (left_bgr.size() != right_bgr.size()) {
        throw std::invalid_argument("left and right stereo images must have the same size");
    }
    ensure_intrinsics(intrinsics);

    const InputGeometry &left_geometry = impl_->input_geometries[impl_->left_input_index];
    const InputGeometry &right_geometry = impl_->input_geometries[impl_->right_input_index];
    const int input_height = left_geometry.height;
    const int input_width = left_geometry.width;
    if (input_height <= 0 || input_width <= 0 || left_geometry.height != right_geometry.height ||
        left_geometry.width != right_geometry.width) {
        throw std::runtime_error("FoundationStereo ONNX model has invalid fixed input dimensions");
    }

    std::vector<float> left_tensor = make_image_tensor(left_bgr, input_width, input_height, false);
    std::vector<float> right_tensor = make_image_tensor(right_bgr, input_width, input_height, false);
    std::vector<std::vector<float>> buffers;
    std::vector<std::vector<int64_t>> shapes;
    std::vector<std::string> names;
    buffers.reserve(2U);
    shapes.reserve(2U);
    names.reserve(2U);
    if (impl_->left_input_index == 0U) {
        buffers.push_back(std::move(left_tensor));
        shapes.push_back({1, 3, static_cast<int64_t>(input_height), static_cast<int64_t>(input_width)});
        names.push_back(impl_->input_names[impl_->left_input_index]);
        buffers.push_back(std::move(right_tensor));
        shapes.push_back({1, 3, static_cast<int64_t>(input_height), static_cast<int64_t>(input_width)});
        names.push_back(impl_->input_names[impl_->right_input_index]);
    } else {
        // Preserve the model's input order if the ONNX graph declared right before left.
        buffers.push_back(std::move(right_tensor));
        shapes.push_back({1, 3, static_cast<int64_t>(input_height), static_cast<int64_t>(input_width)});
        names.push_back(impl_->input_names[impl_->right_input_index]);
        buffers.push_back(std::move(left_tensor));
        shapes.push_back({1, 3, static_cast<int64_t>(input_height), static_cast<int64_t>(input_width)});
        names.push_back(impl_->input_names[impl_->left_input_index]);
    }
    const TensorOutput output = impl_->run(names, buffers, shapes);
    const cv::Mat disparity = map_from_tensor_output(output, "FoundationStereo disparity");

    const float fx_model = intrinsics.fx * static_cast<float>(input_width) / static_cast<float>(left_bgr.cols);
    cv::Mat depth_model =
        depth_from_stereo_disparity(disparity, fx_model, impl_->config.baseline_m, impl_->config.min_disparity);
    cv::Mat depth = resize_depth_map(depth_model, left_bgr.cols, left_bgr.rows, cv::INTER_LINEAR);
    sanitize_depth(depth);
    return depth;
#endif
}

} // namespace foundationflow
