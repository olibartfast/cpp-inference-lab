#ifdef USE_ONNX_RUNTIME

#include "onnx_runtime_backend.hpp"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace da3::backend {
namespace {

std::string normalize_device(const std::string &value) {
    std::string out;
    for (const char raw : value) {
        const auto ch = static_cast<unsigned char>(raw);
        if (std::isspace(ch) != 0 || ch == '_' || ch == '-') {
            continue;
        }
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

struct ProviderSelection {
    std::string label;
    std::string ort_name;
};

ProviderSelection select_provider(const std::string &requested) {
    const std::string normalized = normalize_device(requested.empty() ? "cpu" : requested);
    if (normalized == "cpu" || normalized == "cpuexecutionprovider") {
        return {"cpu", "CPUExecutionProvider"};
    }
    if (normalized == "cuda" || normalized == "gpu" || normalized == "cudaexecutionprovider") {
        return {"cuda", "CUDAExecutionProvider"};
    }
    if (normalized == "tensorrt" || normalized == "trt" || normalized == "tensorrtexecutionprovider") {
        return {"tensorrt", "TensorrtExecutionProvider"};
    }
    throw std::invalid_argument("unsupported ONNX Runtime device '" + requested +
                                "' (expected cpu, cuda, or tensorrt)");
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

void configure_provider(Ort::SessionOptions &session_options, const std::string &device) {
    const ProviderSelection provider = select_provider(device);
    const std::vector<std::string> available = Ort::GetAvailableProviders();
    if (std::find(available.begin(), available.end(), provider.ort_name) == available.end()) {
        throw std::runtime_error("ONNX Runtime provider " + provider.label + " (" + provider.ort_name +
                                 ") is not available; available providers: " + format_providers(available));
    }
    if (provider.label == "cuda") {
        OrtCUDAProviderOptions cuda_options{};
        cuda_options.device_id = 0;
        session_options.AppendExecutionProvider_CUDA(cuda_options);
    } else if (provider.label == "tensorrt") {
        OrtTensorRTProviderOptions trt_options{};
        trt_options.device_id = 0;
        trt_options.trt_fp16_enable = 0;
        session_options.AppendExecutionProvider_TensorRT(trt_options);
    }
}

} // namespace

OnnxRuntimeBackend::OnnxRuntimeBackend(std::string device)
    : env_(std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "DA3Inference")),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)), device_(std::move(device)) {}

std::vector<int64_t> OnnxRuntimeBackend::initialize(const std::filesystem::path &model_path,
                                                    const std::vector<int64_t> &input_shape) {
    if (!std::filesystem::exists(model_path)) {
        throw std::runtime_error("Model file does not exist: " + model_path.string());
    }

    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    configure_provider(session_options, device_);

    session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), session_options);

    // Auto-detect input shape from model if spatial dimensions are 0.
    // Static models report concrete H/W; dynamic-axes exports (see
    // export_onnx.py) report symbolic dims (-1) — accept those and keep the
    // {1,3,0,0} placeholder; run_inference() supplies the real per-call shape.
    std::vector<int64_t> detected_shape = input_shape;
    if (input_shape.size() >= 4 && (input_shape[2] == 0 || input_shape[3] == 0)) {
        Ort::TypeInfo input_type_info = session_->GetInputTypeInfo(0);
        auto tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
        auto shape = tensor_info.GetShape();

        if (shape.size() == 4 && shape[1] == 3) {
            if (shape[2] > 0 && shape[3] > 0) {
                detected_shape = shape;
                std::cout << "[ONNX Runtime] Auto-detected static input shape: [";
                for (size_t i = 0; i < shape.size(); ++i) {
                    std::cout << shape[i];
                    if (i + 1 < shape.size()) {
                        std::cout << ", ";
                    }
                }
                std::cout << "]" << std::endl;
            } else {
                std::cout << "[ONNX Runtime] Model has dynamic spatial dims; using per-call shapes." << std::endl;
            }
        } else {
            throw std::runtime_error("Could not auto-detect valid input shape from model.");
        }
    }

    // Get input name from model
    Ort::AllocatedStringPtr input_name_ptr = session_->GetInputNameAllocated(0, allocator_);
    input_name_string_ = input_name_ptr.get();
    input_name_ = input_name_string_.c_str();
    std::cout << "[ONNX Runtime] Input name: " << input_name_string_ << std::endl;

    // Get output names from model
    const size_t num_outputs = session_->GetOutputCount();
    std::cout << "[ONNX Runtime] Model has " << num_outputs << " outputs:" << std::endl;

    output_name_strings_.reserve(num_outputs);
    for (size_t i = 0; i < num_outputs; ++i) {
        Ort::AllocatedStringPtr output_name_ptr = session_->GetOutputNameAllocated(i, allocator_);
        std::string output_name(output_name_ptr.get());
        std::cout << "  Output " << i << ": " << output_name << std::endl;
        output_name_strings_.push_back(output_name);
    }

    // Get pointers after all strings are stored
    std::transform(output_name_strings_.begin(), output_name_strings_.end(), std::back_inserter(output_names_),
                   [](const auto &name) { return name.c_str(); });

    return detected_shape;
}

void OnnxRuntimeBackend::run_inference(std::span<const float> input_data, const std::vector<int64_t> &input_shape) {
    Ort::Value input_tensor =
        Ort::Value::CreateTensor<float>(memory_info_, const_cast<float *>(input_data.data()), input_data.size(),
                                        input_shape.data(), input_shape.size());

    ort_output_tensors_ = session_->Run(Ort::RunOptions{nullptr}, &input_name_, &input_tensor, 1, output_names_.data(),
                                        output_names_.size());
}

size_t OnnxRuntimeBackend::get_output_count() const { return output_name_strings_.size(); }

void OnnxRuntimeBackend::get_output_data(size_t output_index, float *data, size_t size) {
    if (output_index >= ort_output_tensors_.size()) {
        throw std::out_of_range("Output index out of range");
    }

    const float *tensor_data = ort_output_tensors_[output_index].GetTensorData<float>();
    auto shape = ort_output_tensors_[output_index].GetTensorTypeAndShapeInfo().GetShape();

    const size_t tensor_size = std::accumulate(shape.begin(), shape.end(), size_t{1},
                                               [](size_t acc, int64_t dim) { return acc * static_cast<size_t>(dim); });

    if (tensor_size != size) {
        throw std::runtime_error("Output tensor size mismatch. Expected: " + std::to_string(size) +
                                 ", Got: " + std::to_string(tensor_size));
    }

    std::copy(tensor_data, tensor_data + size, data);
}

std::vector<int64_t> OnnxRuntimeBackend::get_output_shape(size_t output_index) const {
    if (output_index >= ort_output_tensors_.size()) {
        throw std::out_of_range("Output index out of range");
    }

    return ort_output_tensors_[output_index].GetTensorTypeAndShapeInfo().GetShape();
}

} // namespace da3::backend

#endif // USE_ONNX_RUNTIME
