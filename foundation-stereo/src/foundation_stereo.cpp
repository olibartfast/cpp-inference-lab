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
#include <string>
#include <utility>
#include <vector>

#ifdef FOUNDATIONSTEREO_WITH_ONNX_RUNTIME
#include <onnxruntime_cxx_api.h>
#endif

#ifdef FOUNDATIONSTEREO_WITH_TENSORRT
#include <NvInfer.h>
#include <NvInferVersion.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <fstream>
#include <iostream>
#include <memory>

#if NV_TENSORRT_MAJOR < 11
#error "TensorRT 11 or newer is required for the FoundationStereo TensorRT backend"
#endif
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

#if defined(FOUNDATIONSTEREO_WITH_ONNX_RUNTIME) || defined(FOUNDATIONSTEREO_WITH_TENSORRT)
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
#endif

#ifdef FOUNDATIONSTEREO_WITH_ONNX_RUNTIME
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

#elif defined(FOUNDATIONSTEREO_WITH_TENSORRT)

class TrtLogger : public nvinfer1::ILogger {
  public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kWARNING && msg != nullptr) {
            std::cerr << "[TensorRT] " << msg << '\n';
        }
    }
};

struct TrtDeleter {
    template <typename T> void operator()(T *obj) const noexcept { delete obj; }
};

template <typename T> using TrtPtr = std::unique_ptr<T, TrtDeleter>;

void check_cuda(cudaError_t status, const char *what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

std::string lowercase_ascii(const std::string &value) {
    std::string out = value;
    for (char &ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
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

bool compiled_with_tensorrt() noexcept {
#ifdef FOUNDATIONSTEREO_WITH_TENSORRT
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
#elif defined(FOUNDATIONSTEREO_WITH_TENSORRT)
    ~Impl() { release_cuda(); }

    void initialize(const std::string &path) {
        runtime.reset(nvinfer1::createInferRuntime(logger));
        if (!runtime) {
            throw std::runtime_error("failed to create TensorRT runtime");
        }
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "failed to create CUDA stream");
        const std::filesystem::path model(path);
        const std::string extension = model.extension().string();
        bool loaded = false;
        if (extension == ".engine" || extension == ".trt" || extension == ".plan") {
            loaded = deserialize_engine(model);
            if (!loaded) {
                throw std::runtime_error("failed to deserialize TensorRT engine '" + path + "'");
            }
        } else {
            std::filesystem::path engine_path = model;
            engine_path.replace_extension(".engine");
            if (std::filesystem::exists(engine_path)) {
                loaded = deserialize_engine(engine_path);
            }
            if (!loaded) {
                build_engine(model, engine_path);
            }
        }
        context.reset(engine->createExecutionContext());
        if (!context) {
            throw std::runtime_error("failed to create TensorRT execution context");
        }
        configure_bindings();
    }

    cv::Mat run_disparity(const cv::Mat &left_bgr, const cv::Mat &right_bgr) const {
        const std::vector<float> left_tensor = make_image_tensor(left_bgr, input_width, input_height);
        const std::vector<float> right_tensor = make_image_tensor(right_bgr, input_width, input_height);
        if (left_tensor.size() != input_elements || right_tensor.size() != input_elements) {
            throw std::runtime_error("TensorRT input size mismatch");
        }
        check_cuda(cudaMemcpyAsync(left_device, left_tensor.data(), left_tensor.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream),
                   "failed to copy left input tensor to device");
        check_cuda(cudaMemcpyAsync(right_device, right_tensor.data(), right_tensor.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream),
                   "failed to copy right input tensor to device");
        if (!context->enqueueV3(stream)) {
            throw std::runtime_error("TensorRT inference execution failed");
        }
        check_cuda(cudaMemcpyAsync(const_cast<float *>(output_host.data()), output_device,
                                   output_host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
                   "failed to copy output tensor from device");
        check_cuda(cudaStreamSynchronize(stream), "TensorRT stream synchronization failed");
        cv::Mat disparity(output_height, output_width, CV_32FC1);
        std::memcpy(disparity.ptr<float>(0), output_host.data(), output_host.size() * sizeof(float));
        return disparity;
    }

  private:
    void release_cuda() noexcept {
        if (stream != nullptr) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        if (left_device != nullptr) {
            cudaFree(left_device);
            left_device = nullptr;
        }
        if (right_device != nullptr) {
            cudaFree(right_device);
            right_device = nullptr;
        }
        if (output_device != nullptr) {
            cudaFree(output_device);
            output_device = nullptr;
        }
        context.reset();
        engine.reset();
        runtime.reset();
    }

    bool deserialize_engine(const std::filesystem::path &engine_path) {
        std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
        if (!file) {
            return false;
        }
        const std::streamoff end = file.tellg();
        if (end <= 0) {
            return false;
        }
        const std::size_t size = static_cast<std::size_t>(end);
        file.seekg(0, std::ios::beg);
        std::vector<char> buffer(size);
        if (!file.read(buffer.data(), static_cast<std::streamsize>(size))) {
            return false;
        }
        engine.reset(runtime->deserializeCudaEngine(buffer.data(), size));
        return engine != nullptr;
    }

    struct InputSpec {
        std::string name;
        nvinfer1::Dims dims{};
    };

    static InputSpec validate_network_input(const nvinfer1::ITensor *input, const std::string &label) {
        if (input == nullptr) {
            throw std::runtime_error("FoundationStereo TensorRT " + label + " input is missing");
        }
        const nvinfer1::Dims dims = input->getDimensions();
        if (dims.nbDims != 4 || dims.d[1] != 3) {
            throw std::runtime_error("FoundationStereo TensorRT " + label +
                                     " input must be rank-4 NCHW with 3 channels");
        }
        if (dims.d[2] <= 0 || dims.d[3] <= 0) {
            throw std::runtime_error("FoundationStereo TensorRT " + label +
                                     " input has dynamic spatial dimensions; export with "
                                     "--height/--width");
        }
        if (dims.d[0] > 1) {
            throw std::runtime_error("FoundationStereo TensorRT " + label + " batch size must be 1 or a dynamic axis");
        }
        if (input->getType() != nvinfer1::DataType::kFLOAT) {
            throw std::runtime_error("FoundationStereo TensorRT " + label + " input must be float32");
        }
        InputSpec spec;
        spec.name = input->getName();
        spec.dims = dims;
        return spec;
    }

    void build_engine(const std::filesystem::path &onnx_path, const std::filesystem::path &engine_path) {
        TrtPtr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
        if (!builder) {
            throw std::runtime_error("failed to create TensorRT builder");
        }
        TrtPtr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
        if (!network) {
            throw std::runtime_error("failed to create TensorRT network definition");
        }
        TrtPtr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
        if (!parser) {
            throw std::runtime_error("failed to create TensorRT ONNX parser");
        }
        if (!parser->parseFromFile(onnx_path.string().c_str(),
                                   static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
            std::string errors;
            for (int i = 0; i < parser->getNbErrors(); ++i) {
                const nvonnxparser::IParserError *error = parser->getError(i);
                if (error != nullptr) {
                    errors += "\n  ";
                    errors += error->desc();
                }
            }
            throw std::runtime_error("failed to parse ONNX model '" + onnx_path.string() + "' with TensorRT" + errors);
        }
        if (network->getNbInputs() != 2 || network->getNbOutputs() != 1) {
            throw std::runtime_error(
                "FoundationStereo TensorRT model must have exactly left/right inputs and one output");
        }
        InputSpec specs[2] = {validate_network_input(network->getInput(0), "input"),
                              validate_network_input(network->getInput(1), "input")};
        int left_index = -1;
        int right_index = -1;
        for (int i = 0; i < 2; ++i) {
            const std::string name = lowercase_ascii(specs[i].name);
            if (name.find("left") != std::string::npos) {
                left_index = i;
            }
            if (name.find("right") != std::string::npos) {
                right_index = i;
            }
        }
        if (left_index < 0 && right_index < 0) {
            left_index = 0;
            right_index = 1;
        } else if (left_index < 0 || right_index < 0) {
            throw std::runtime_error("FoundationStereo TensorRT model needs named left and right inputs");
        }
        const InputSpec &left = specs[left_index];
        const InputSpec &right = specs[right_index];
        if (left.dims.d[2] != right.dims.d[2] || left.dims.d[3] != right.dims.d[3]) {
            throw std::runtime_error("FoundationStereo left/right inputs must have matching shapes");
        }

        TrtPtr<nvinfer1::IBuilderConfig> builder_config(builder->createBuilderConfig());
        if (!builder_config) {
            throw std::runtime_error("failed to create TensorRT builder config");
        }
        // The correlation/feature volume subgraphs need a multi-gigabyte workspace; 4 GiB
        // made the tactic search fail on the official 23-51-11 export.
        builder_config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 16ULL << 30);
        nvinfer1::IOptimizationProfile *profile = nullptr;
        for (const InputSpec &spec : specs) {
            if (spec.dims.d[0] < 0) {
                if (profile == nullptr) {
                    profile = builder->createOptimizationProfile();
                    if (profile == nullptr) {
                        throw std::runtime_error("failed to create TensorRT optimization profile");
                    }
                }
                const nvinfer1::Dims fixed{4, {1, spec.dims.d[1], spec.dims.d[2], spec.dims.d[3]}};
                const bool ok = profile->setDimensions(spec.name.c_str(), nvinfer1::OptProfileSelector::kMIN, fixed) &&
                                profile->setDimensions(spec.name.c_str(), nvinfer1::OptProfileSelector::kOPT, fixed) &&
                                profile->setDimensions(spec.name.c_str(), nvinfer1::OptProfileSelector::kMAX, fixed);
                if (!ok) {
                    throw std::runtime_error("failed to configure TensorRT optimization profile for dynamic batch");
                }
            }
        }
        if (profile != nullptr && builder_config->addOptimizationProfile(profile) < 0) {
            throw std::runtime_error("failed to add TensorRT optimization profile");
        }

        engine.reset(builder->buildEngineWithConfig(*network, *builder_config));
        if (!engine) {
            throw std::runtime_error("TensorRT engine build failed for '" + onnx_path.string() + "'");
        }
        TrtPtr<nvinfer1::IHostMemory> serialized(engine->serialize());
        if (!serialized) {
            throw std::runtime_error("failed to serialize TensorRT engine");
        }
        std::ofstream out(engine_path, std::ios::binary);
        if (!out) {
            throw std::runtime_error("failed to open TensorRT engine cache for writing: " + engine_path.string());
        }
        out.write(static_cast<const char *>(serialized->data()), static_cast<std::streamsize>(serialized->size()));
        if (!out) {
            throw std::runtime_error("failed to write TensorRT engine cache: " + engine_path.string());
        }
    }

    void configure_bindings() {
        const int32_t count = engine->getNbIOTensors();
        std::vector<std::string> input_names;
        int output_count = 0;
        for (int32_t i = 0; i < count; ++i) {
            const char *name = engine->getIOTensorName(i);
            if (name == nullptr) {
                continue;
            }
            if (engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT) {
                throw std::runtime_error(std::string("TensorRT binding '") + name + "' is not float32");
            }
            const nvinfer1::TensorIOMode mode = engine->getTensorIOMode(name);
            if (mode == nvinfer1::TensorIOMode::kINPUT) {
                input_names.emplace_back(name);
            } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
                if (output_count > 0) {
                    throw std::runtime_error("FoundationStereo TensorRT engine must have one output tensor");
                }
                output_count = 1;
                output_name = name;
            }
        }
        if (input_names.size() != 2U || output_count != 1) {
            throw std::runtime_error("FoundationStereo TensorRT engine needs left/right inputs and one output");
        }
        int left_index = -1;
        int right_index = -1;
        for (std::size_t i = 0; i < input_names.size(); ++i) {
            const std::string name = lowercase_ascii(input_names[i]);
            if (name.find("left") != std::string::npos) {
                left_index = static_cast<int>(i);
            }
            if (name.find("right") != std::string::npos) {
                right_index = static_cast<int>(i);
            }
        }
        if (left_index < 0 && right_index < 0) {
            left_index = 0;
            right_index = 1;
        } else if (left_index < 0 || right_index < 0) {
            throw std::runtime_error("FoundationStereo TensorRT model needs named left and right inputs");
        }
        left_name = input_names[static_cast<std::size_t>(left_index)];
        right_name = input_names[static_cast<std::size_t>(right_index)];

        const nvinfer1::Dims left_dims = engine->getTensorShape(left_name.c_str());
        const nvinfer1::Dims right_dims = engine->getTensorShape(right_name.c_str());
        if (left_dims.nbDims != 4 || right_dims.nbDims != 4 || left_dims.d[1] != 3 || right_dims.d[1] != 3) {
            throw std::runtime_error("FoundationStereo TensorRT inputs must be rank-4 NCHW with 3 channels");
        }
        if (left_dims.d[2] <= 0 || left_dims.d[3] <= 0 || right_dims.d[2] <= 0 || right_dims.d[3] <= 0 ||
            left_dims.d[2] > std::numeric_limits<int>::max() || left_dims.d[3] > std::numeric_limits<int>::max()) {
            throw std::runtime_error("FoundationStereo TensorRT inputs have unsupported spatial dimensions");
        }
        if (left_dims.d[2] != right_dims.d[2] || left_dims.d[3] != right_dims.d[3]) {
            throw std::runtime_error("FoundationStereo TensorRT left/right inputs must have matching shapes");
        }
        if (left_dims.d[0] > 1 || right_dims.d[0] > 1) {
            throw std::runtime_error("FoundationStereo TensorRT batch size must be 1");
        }
        input_height = static_cast<int>(left_dims.d[2]);
        input_width = static_cast<int>(left_dims.d[3]);
        const nvinfer1::Dims shape{4, {1, 3, left_dims.d[2], left_dims.d[3]}};
        if (!context->setInputShape(left_name.c_str(), shape) || !context->setInputShape(right_name.c_str(), shape)) {
            throw std::runtime_error("failed to set TensorRT input shapes");
        }
        input_elements = 3U * static_cast<std::size_t>(input_height) * static_cast<std::size_t>(input_width);

        const nvinfer1::Dims output_dims = context->getTensorShape(output_name.c_str());
        if (output_dims.nbDims < 2) {
            throw std::runtime_error("FoundationStereo TensorRT output must have at least 2 dimensions");
        }
        std::size_t elements = 1U;
        std::vector<int64_t> out_shape;
        out_shape.reserve(static_cast<std::size_t>(output_dims.nbDims));
        for (int32_t i = 0; i < output_dims.nbDims; ++i) {
            if (output_dims.d[i] <= 0) {
                throw std::runtime_error("FoundationStereo TensorRT output has dynamic dimensions");
            }
            const auto dim = static_cast<std::size_t>(output_dims.d[i]);
            if (elements > std::numeric_limits<std::size_t>::max() / dim) {
                throw std::runtime_error("FoundationStereo TensorRT output shape overflows element count");
            }
            elements *= dim;
            out_shape.push_back(output_dims.d[i]);
        }
        const int64_t h64 = out_shape[out_shape.size() - 2U];
        const int64_t w64 = out_shape[out_shape.size() - 1U];
        if (h64 <= 0 || w64 <= 0 || h64 > std::numeric_limits<int>::max() || w64 > std::numeric_limits<int>::max()) {
            throw std::runtime_error("FoundationStereo TensorRT output has invalid spatial dimensions");
        }
        output_height = static_cast<int>(h64);
        output_width = static_cast<int>(w64);
        const std::size_t spatial = static_cast<std::size_t>(output_height) * static_cast<std::size_t>(output_width);
        if (elements != spatial) {
            throw std::runtime_error("FoundationStereo TensorRT output batch size must be 1");
        }
        output_elements = elements;
        output_host.assign(output_elements, 0.0F);

        const std::size_t input_bytes = input_elements * sizeof(float);
        const std::size_t output_bytes = output_elements * sizeof(float);
        check_cuda(cudaMalloc(&left_device, input_bytes), "failed to allocate TensorRT left input buffer");
        check_cuda(cudaMalloc(&right_device, input_bytes), "failed to allocate TensorRT right input buffer");
        check_cuda(cudaMalloc(&output_device, output_bytes), "failed to allocate TensorRT output buffer");
        if (!context->setTensorAddress(left_name.c_str(), left_device) ||
            !context->setTensorAddress(right_name.c_str(), right_device) ||
            !context->setTensorAddress(output_name.c_str(), output_device)) {
            throw std::runtime_error("failed to bind TensorRT tensor addresses");
        }
    }

    TrtLogger logger;
    TrtPtr<nvinfer1::IRuntime> runtime;
    TrtPtr<nvinfer1::ICudaEngine> engine;
    TrtPtr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream{nullptr};
    std::string left_name;
    std::string right_name;
    std::string output_name;
    void *left_device{nullptr};
    void *right_device{nullptr};
    void *output_device{nullptr};
    std::size_t input_elements{0};
    std::size_t output_elements{0};
    int output_width{0};
    int output_height{0};
    std::vector<float> output_host;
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
#if defined(FOUNDATIONSTEREO_WITH_ONNX_RUNTIME)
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
#elif defined(FOUNDATIONSTEREO_WITH_TENSORRT)
    try {
        auto impl = std::make_unique<Impl>(model_path, config);
        impl->initialize(model_path);
        return std::unique_ptr<FoundationStereo>(new FoundationStereo(std::move(impl)));
    } catch (const std::exception &error) {
        throw std::runtime_error("failed to load TensorRT depth model '" + model_path + "': " + error.what());
    }
#else
    throw std::runtime_error("FoundationStereo requires ONNX Runtime or TensorRT; rebuild with "
                             "-DFOUNDATIONSTEREO_WITH_ONNX_RUNTIME=ON -DFOUNDATIONSTEREO_ONNXRUNTIME_ROOT=... "
                             "or -DFOUNDATIONSTEREO_USE_TENSORRT=ON -DFOUNDATIONSTEREO_TENSORRT_ROOTDIR=...");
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
#if defined(FOUNDATIONSTEREO_WITH_ONNX_RUNTIME) || defined(FOUNDATIONSTEREO_WITH_TENSORRT)
    return impl_->run_disparity(left_bgr, right_bgr);
#else
    throw std::runtime_error("FoundationStereo was not compiled with ONNX Runtime or TensorRT");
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
#if defined(FOUNDATIONSTEREO_WITH_ONNX_RUNTIME) || defined(FOUNDATIONSTEREO_WITH_TENSORRT)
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
#else
    throw std::runtime_error("FoundationStereo was not compiled with ONNX Runtime or TensorRT");
#endif
}

} // namespace foundationstereo
