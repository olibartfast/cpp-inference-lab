// Wave 0 ONNX Runtime hybrid comparison runner (exported neural subgraphs + C++ decoder loops).
//
// Neural stages (DINOv3 backbone + context/matching pyramids, update block, mask head) run
// through ONNX Runtime; correlation, depth sampling, robust rigid fit, convex upsampling, and
// camera-motion fusion run in C++ using the existing LibTorch/ATen loop implementation.
// This is a diagnostic spike tool, not a second production runtime.

#include "demo_io.hpp"
#include "engine_internal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <foundationflow/config.hpp>
#include <foundationflow/postprocessing.hpp>
#include <foundationflow/preprocessing.hpp>
#include <foundationflow/types.hpp>
#include <iostream>
#include <map>
#include <memory>
#include <onnxruntime_cxx_api.h>
#include <opencv2/imgcodecs.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <torch/torch.h>
#include <utility>
#include <vector>

namespace {

using foundationflow::Intrinsics;
using foundationflow::ModelConfig;

Ort::Env &ort_env() {
    static Ort::Env *environment = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "foundationflow_hybrid");
    return *environment;
}

Ort::SessionOptions make_session_options(const std::string &provider, int threads) {
    Ort::SessionOptions options;
    if (threads > 0) {
        options.SetIntraOpNumThreads(threads);
    }
    const std::vector<std::string> available = Ort::GetAvailableProviders();
    auto has = [&](const std::string &name) {
        return std::find(available.begin(), available.end(), name) != available.end();
    };
    if (provider == "cpu") {
        return options;
    }
    if (provider == "cuda") {
        if (!has("CUDAExecutionProvider")) {
            throw std::runtime_error("ONNX Runtime CUDAExecutionProvider is not available");
        }
        OrtCUDAProviderOptions provider_options{};
        provider_options.device_id = 0;
        options.AppendExecutionProvider_CUDA(provider_options);
        return options;
    }
    if (provider == "tensorrt") {
        if (!has("TensorrtExecutionProvider")) {
            throw std::runtime_error("ONNX Runtime TensorrtExecutionProvider is not available");
        }
        OrtTensorRTProviderOptions provider_options{};
        provider_options.device_id = 0;
        options.AppendExecutionProvider_TensorRT(provider_options);
        return options;
    }
    throw std::invalid_argument("unsupported ORT provider '" + provider + "' (expected cpu, cuda, or tensorrt)");
}

class HybridOnnxModel {
  public:
    HybridOnnxModel(const std::string &path, const std::string &provider, int threads)
        : session_(create_session(path, provider, threads)) {
        Ort::AllocatorWithDefaultOptions allocator;
        for (std::size_t i = 0; i < session_->GetInputCount(); ++i) {
            auto name = session_->GetInputNameAllocated(i, allocator);
            input_names_.emplace_back(name.get());
        }
        for (std::size_t i = 0; i < session_->GetOutputCount(); ++i) {
            auto name = session_->GetOutputNameAllocated(i, allocator);
            output_names_.emplace_back(name.get());
        }
    }

    [[nodiscard]] const std::vector<std::string> &input_names() const { return input_names_; }
    [[nodiscard]] const std::vector<std::string> &output_names() const { return output_names_; }

    std::vector<torch::Tensor> run(const std::vector<torch::Tensor> &inputs, const torch::Device &device) {
        if (inputs.size() != input_names_.size()) {
            throw std::logic_error("ONNX Runtime hybrid input count mismatch");
        }
        const Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<torch::Tensor> cpu_inputs;
        cpu_inputs.reserve(inputs.size());
        std::vector<Ort::Value> values;
        values.reserve(inputs.size());
        std::vector<const char *> names;
        names.reserve(input_names_.size());
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            cpu_inputs.emplace_back(inputs[i].to(torch::kCPU, torch::kFloat32).contiguous());
            const torch::Tensor &tensor = cpu_inputs.back();
            values.emplace_back(Ort::Value::CreateTensor<float>(
                memory_info, tensor.data_ptr<float>(), static_cast<std::size_t>(tensor.numel()), tensor.sizes().data(),
                static_cast<std::size_t>(tensor.dim())));
            names.push_back(input_names_[i].c_str());
        }
        std::vector<const char *> output_names;
        output_names.reserve(output_names_.size());
        for (const std::string &name : output_names_) {
            output_names.push_back(name.c_str());
        }
        std::vector<Ort::Value> outputs = session_->Run(Ort::RunOptions{nullptr}, names.data(), values.data(),
                                                        values.size(), output_names.data(), output_names.size());
        std::vector<torch::Tensor> converted;
        converted.reserve(outputs.size());
        for (Ort::Value &value : outputs) {
            if (!value.IsTensor()) {
                throw std::runtime_error("ONNX Runtime hybrid output is not a tensor");
            }
            const auto info = value.GetTensorTypeAndShapeInfo();
            if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                throw std::runtime_error("ONNX Runtime hybrid output must be float32");
            }
            const std::vector<int64_t> shape = info.GetShape();
            torch::Tensor tensor = torch::empty(shape, torch::TensorOptions().dtype(torch::kFloat32));
            const std::size_t count = static_cast<std::size_t>(tensor.numel());
            const float *data = value.GetTensorData<float>();
            if (count > 0 && data == nullptr) {
                throw std::runtime_error("ONNX Runtime hybrid output data is null");
            }
            if (count > 0) {
                std::memcpy(tensor.data_ptr<float>(), data, count * sizeof(float));
            }
            converted.push_back(tensor.to(device));
        }
        return converted;
    }

  private:
    static std::unique_ptr<Ort::Session> create_session(const std::string &path, const std::string &provider,
                                                        int threads) {
        // Construct the ORT environment before SessionOptions/provider setup; the CUDA/TensorRT
        // providers require the logging manager to exist first.
        Ort::Env &environment = ort_env();
        Ort::SessionOptions options = make_session_options(provider, threads);
        return std::make_unique<Ort::Session>(environment, path.c_str(), options);
    }

    std::unique_ptr<Ort::Session> session_;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
};

torch::Tensor signed_log(const torch::Tensor &values) { return at::sign(values) * at::log1p(values.abs()); }

torch::Tensor rigid_prior_features(const torch::Tensor &coords0, const torch::Tensor &flow, const torch::Tensor &rigid,
                                   const torch::Tensor &inlier) {
    const int64_t height = coords0.size(1);
    const int64_t width = coords0.size(2);
    const torch::Tensor x = coords0.select(-1, 0) + flow.select(-1, 0);
    const torch::Tensor y = coords0.select(-1, 1) + flow.select(-1, 1);
    const torch::Tensor beyond_x = at::relu(-x) - at::relu(x - static_cast<double>(width - 1));
    const torch::Tensor beyond_y = at::relu(-y) - at::relu(y - static_cast<double>(height - 1));
    const torch::Tensor outside = ((beyond_x != 0.0) | (beyond_y != 0.0)).to(flow.dtype());
    const torch::Tensor far = (at::stack({beyond_x, beyond_y}, -1) / 10.0).clamp(-5.0, 5.0);
    const torch::Tensor rigid_residual = signed_log(rigid.slice(-1, 0, 2) - flow.slice(-1, 0, 2));
    const torch::Tensor depth_residual = (10.0 * (rigid.slice(-1, 2, 3) - flow.slice(-1, 2, 3))).clamp(-50.0, 50.0);
    return at::cat({signed_log(flow.slice(-1, 0, 2)), outside.unsqueeze(-1), far, rigid_residual, depth_residual,
                    inlier.unsqueeze(-1)},
                   -1);
}

std::pair<torch::Tensor, torch::Tensor> safe_inverse_depth(const torch::Tensor &depth) {
    const torch::Tensor valid = at::isfinite(depth) & (depth > 0.0);
    const torch::Tensor inverse = at::where(valid, depth.reciprocal(), at::zeros_like(depth));
    return {inverse, valid};
}

torch::Tensor subsample_depth(const torch::Tensor &depth, int64_t stride) {
    const int64_t offset = (stride - 1) / 2;
    const auto long_options = depth.options().dtype(torch::kLong);
    const torch::Tensor rows = at::arange(offset, depth.size(1), stride, long_options);
    const torch::Tensor cols = at::arange(offset, depth.size(2), stride, long_options);
    return depth.index_select(1, rows).index_select(2, cols);
}

torch::Tensor get_grid(int64_t batch, int64_t height, int64_t width, int64_t scale,
                       const torch::TensorOptions &options) {
    const int64_t h = height / scale;
    const int64_t w = width / scale;
    const auto float_options = options.dtype(torch::kFloat32);
    const torch::Tensor y = at::arange(h, float_options).view({h, 1}).expand({h, w});
    const torch::Tensor x = at::arange(w, float_options).view({1, w}).expand({h, w});
    return at::stack({x, y}, -1).unsqueeze(0).repeat({batch, 1, 1, 1}).contiguous();
}

std::pair<torch::Tensor, torch::Tensor> depth_sampler(const torch::Tensor &depths, const torch::Tensor &coords) {
    const int64_t height = depths.size(1);
    const int64_t width = depths.size(2);
    const torch::Tensor x = coords.select(-1, 0);
    const torch::Tensor y = coords.select(-1, 1);
    const torch::Tensor xgrid = 2.0 * x / static_cast<double>(width - 1) - 1.0;
    const torch::Tensor ygrid = 2.0 * y / static_cast<double>(height - 1) - 1.0;
    const torch::Tensor grid = at::stack({xgrid, ygrid}, -1);
    const torch::Tensor sampled = at::grid_sampler_2d(depths.unsqueeze(1), grid, 0, 0, true).squeeze(1);
    const torch::Tensor mask = (xgrid > -1.0) & (ygrid > -1.0) & (xgrid < 1.0) & (ygrid < 1.0);
    return {sampled, mask.unsqueeze(-1).to(torch::kFloat32)};
}

class CorrBlock {
  public:
    CorrBlock(const torch::Tensor &fmap1, const torch::Tensor &fmap2, int num_levels, int radius)
        : fmap1_(fmap1.contiguous()), radius_(radius) {
        torch::Tensor current = fmap2.contiguous();
        fmap2_levels_.push_back(current);
        for (int level = 1; level < num_levels; ++level) {
            current = at::avg_pool2d(current, {2, 2}, {2, 2});
            fmap2_levels_.push_back(current.contiguous());
        }
        scale_ = 1.0 / std::sqrt(static_cast<double>(fmap1.size(1)));
    }

    torch::Tensor operator()(const torch::Tensor &coords) const {
        const torch::Tensor coords_c = coords.contiguous();
        std::vector<torch::Tensor> taps;
        taps.reserve(fmap2_levels_.size() * static_cast<std::size_t>((2 * radius_ + 1) * (2 * radius_ + 1)));
        for (std::size_t level = 0; level < fmap2_levels_.size(); ++level) {
            const torch::Tensor &feature2 = fmap2_levels_[level];
            const int64_t height2 = feature2.size(2);
            const int64_t width2 = feature2.size(3);
            const double divisor = std::pow(2.0, static_cast<double>(level));
            const torch::Tensor points = coords_c / divisor;
            const torch::Tensor px = points.select(-1, 0);
            const torch::Tensor py = points.select(-1, 1);
            for (int dx = -radius_; dx <= radius_; ++dx) {
                const torch::Tensor x = px + static_cast<double>(dx);
                for (int dy = -radius_; dy <= radius_; ++dy) {
                    const torch::Tensor y = py + static_cast<double>(dy);
                    const torch::Tensor grid = at::stack({2.0 * x / static_cast<double>(width2 - 1) - 1.0,
                                                          2.0 * y / static_cast<double>(height2 - 1) - 1.0},
                                                         -1);
                    const torch::Tensor sampled = at::grid_sampler_2d(feature2, grid, 0, 0, true);
                    taps.push_back((fmap1_ * sampled).sum(1) * scale_);
                }
            }
        }
        return at::stack(taps, 1);
    }

  private:
    torch::Tensor fmap1_;
    std::vector<torch::Tensor> fmap2_levels_;
    int radius_{};
    double scale_{};
};

torch::Tensor cvx_upsample(const torch::Tensor &data, const torch::Tensor &mask, int64_t mask_scale = 2) {
    const int64_t batch = data.size(0);
    const int64_t ht = data.size(1);
    const int64_t wd = data.size(2);
    const int64_t dim = data.size(3);
    const torch::Tensor data_nchw = data.permute({0, 3, 1, 2});
    torch::Tensor weights_mask = mask.view({batch, 1, 9, mask_scale, mask_scale, ht, wd});
    weights_mask = at::softmax(weights_mask, 2);
    torch::Tensor up_data = at::im2col(data_nchw, {3, 3}, {1, 1}, {1, 1}, {1, 1});
    up_data = up_data.view({batch, dim, 9, 1, 1, ht, wd});
    up_data = (weights_mask * up_data).sum(2);
    up_data = up_data.permute({0, 4, 2, 5, 3, 1});
    return up_data.reshape({batch, mask_scale * ht, mask_scale * wd, dim});
}

torch::Tensor upsample_projective_flow(const torch::Tensor &flow, const torch::Tensor &mask) {
    const torch::Tensor upsampled = cvx_upsample(flow, mask);
    return at::cat({2.0 * upsampled.slice(-1, 0, 2), upsampled.slice(-1, 2, 3)}, -1);
}

struct Args {
    std::string encoder_onnx;
    std::string update_onnx;
    std::string mask_onnx;
    std::string image1;
    std::string image2;
    std::string depth1;
    std::string depth2;
    std::string intrinsics;
    std::string out_dir;
    std::string provider{"cpu"};
    std::string device{"cpu"};
    double depth_png_scale{1000.0};
    float depth_scale{foundationflow::kDefaultDepthScale};
    int repeats{1};
    int threads{0};
    std::optional<bool> camera_motion_fusion;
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
        if (flag == "--encoder-onnx") {
            args.encoder_onnx = value();
        } else if (flag == "--update-onnx") {
            args.update_onnx = value();
        } else if (flag == "--mask-onnx") {
            args.mask_onnx = value();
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
        } else if (flag == "--provider") {
            args.provider = value();
        } else if (flag == "--device") {
            args.device = value();
        } else if (flag == "--depth-png-scale") {
            args.depth_png_scale = std::stod(value());
        } else if (flag == "--depth-scale") {
            args.depth_scale = std::stof(value());
        } else if (flag == "--repeats") {
            args.repeats = std::stoi(value());
            if (args.repeats <= 0) {
                throw std::runtime_error("--repeats must be positive");
            }
        } else if (flag == "--threads") {
            args.threads = std::stoi(value());
            if (args.threads < 0) {
                throw std::runtime_error("--threads must be non-negative");
            }
        } else if (flag == "--no-fusion") {
            args.camera_motion_fusion = false;
        } else if (flag == "--fusion") {
            args.camera_motion_fusion = true;
        } else if (flag == "--help" || flag == "-h") {
            std::cout << "Usage: ff_hybrid_demo --encoder-onnx FILE --update-onnx FILE --mask-onnx FILE "
                         "--image1 IMG --image2 IMG --depth1 DEPTH --depth2 DEPTH --intrinsics K --out-dir DIR "
                         "[--provider cpu|cuda|tensorrt] [--device cpu|cuda] [--repeats N] [--depth-scale 2.0] "
                         "[--no-fusion|--fusion] [--threads N]\n";
            return false;
        } else {
            throw std::runtime_error("unknown argument: " + flag);
        }
    }
    if (args.encoder_onnx.empty() || args.update_onnx.empty() || args.mask_onnx.empty() || args.image1.empty() ||
        args.image2.empty() || args.depth1.empty() || args.depth2.empty() || args.intrinsics.empty() ||
        args.out_dir.empty()) {
        throw std::runtime_error("missing required arguments; use --help");
    }
    return true;
}

torch::Device parse_torch_device(const std::string &name) {
    if (name == "cpu") {
        return torch::Device(torch::kCPU);
    }
    if (name == "cuda" || name == "cuda:0") {
        return torch::Device(torch::kCUDA, 0);
    }
    throw std::invalid_argument("unsupported LibTorch loop device '" + name + "' (expected cpu or cuda)");
}

torch::Tensor tensor_from_prepared(const std::vector<float> &data, std::initializer_list<int64_t> shape,
                                   const torch::Device &device) {
    torch::Tensor tensor =
        torch::from_blob(const_cast<float *>(data.data()), shape, torch::TensorOptions().dtype(torch::kFloat32))
            .clone();
    return tensor.to(device);
}

foundationflow::SceneFlowResult run_hybrid(const Args &args, HybridOnnxModel &encoder, HybridOnnxModel &update_model,
                                           HybridOnnxModel &mask_model, const cv::Mat &bgr1, const cv::Mat &bgr2,
                                           const cv::Mat &depth1_m, const cv::Mat &depth2_m,
                                           const Intrinsics &intrinsics, const ModelConfig &config, bool use_fusion,
                                           const torch::Device &loop_device) {
    const foundationflow::PreparedInputs prepared = foundationflow::prepare_images_and_depths(
        bgr1, bgr2, depth1_m, depth2_m, args.depth_scale, config.coarsest_scale);
    if (prepared.padded_height < 4 * config.coarsest_scale || prepared.padded_width < 4 * config.coarsest_scale) {
        throw std::invalid_argument("input is too small for hybrid inference");
    }

    torch::NoGradGuard no_grad;
    const int64_t height = prepared.padded_height;
    const int64_t width = prepared.padded_width;
    const torch::Tensor image1 = tensor_from_prepared(prepared.image1, {1, 3, height, width}, torch::kCPU);
    const torch::Tensor image2 = tensor_from_prepared(prepared.image2, {1, 3, height, width}, torch::kCPU);
    const torch::Tensor depth1 = tensor_from_prepared(prepared.depth1, {1, height, width}, loop_device);
    const torch::Tensor depth2 = tensor_from_prepared(prepared.depth2, {1, height, width}, loop_device);
    torch::Tensor intrinsics_tensor = torch::tensor({intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy},
                                                    torch::TensorOptions().dtype(torch::kFloat32))
                                          .view({1, 4})
                                          .to(loop_device);

    const std::vector<torch::Tensor> encoder_outputs = encoder.run({image1, image2}, loop_device);
    if (encoder_outputs.size() != 12) {
        throw std::runtime_error("encoder ONNX model must return 12 outputs");
    }
    std::vector<torch::Tensor> context_pyramid(encoder_outputs.begin(), encoder_outputs.begin() + 4);
    std::vector<std::pair<torch::Tensor, torch::Tensor>> matching_pyramid;
    for (std::size_t i = 0; i < 4; ++i) {
        matching_pyramid.emplace_back(encoder_outputs[4 + 2 * i], encoder_outputs[5 + 2 * i]);
    }

    torch::Tensor flow =
        at::zeros({1, height / 16, width / 16, 3}, torch::TensorOptions().dtype(torch::kFloat32).device(loop_device));
    std::optional<foundationflow::internal::RigidMotion> rigid_motion;
    for (std::size_t index = 0; index < 4; ++index) {
        const torch::Tensor &fmap1 = matching_pyramid[index].first;
        const torch::Tensor &fmap2 = matching_pyramid[index].second;
        const CorrBlock corr_block(fmap1.to(torch::kFloat32), fmap2.to(torch::kFloat32), config.correlation_levels,
                                   config.correlation_radius);
        const auto context_split =
            context_pyramid[index].to(torch::kFloat32).split({config.hidden_dim, config.context_dim}, 1);
        torch::Tensor net = at::tanh(context_split[0]);
        const torch::Tensor inp = at::relu(context_split[1]);
        const int64_t scale = 16 >> index;
        const torch::Tensor intrinsics_scale = intrinsics_tensor / static_cast<double>(scale);
        const torch::Tensor depth1_scale = subsample_depth(depth1, scale);
        const torch::Tensor depth2_scale = subsample_depth(depth2, scale);
        const auto inv1_pair = safe_inverse_depth(depth1_scale);
        const torch::Tensor inv_depth1 = inv1_pair.first;
        const torch::Tensor depth1_valid = inv1_pair.second;
        const torch::Tensor inv_depth2 = safe_inverse_depth(depth2_scale).first;
        const torch::Tensor coords0 = get_grid(1, height, width, scale, image1.options()).to(loop_device);

        for (int iteration = 0; iteration < config.iterations[index]; ++iteration) {
            const torch::Tensor coords1 = coords0 + flow.slice(-1, 0, 2);
            const auto sampled_pair = depth_sampler(inv_depth2, coords1);
            torch::Tensor sampled_inv_depth2 = sampled_pair.first;
            const torch::Tensor depth2_in_bounds = sampled_pair.second;
            const torch::Tensor predicted_inv_depth2 = inv_depth1 + flow.select(-1, 2);
            const torch::Tensor depth2_valid = depth2_in_bounds.squeeze(-1).to(torch::kBool) &
                                               at::isfinite(sampled_inv_depth2) & (sampled_inv_depth2 > 0.0) &
                                               depth1_valid;
            sampled_inv_depth2 = at::where(depth2_valid, sampled_inv_depth2, predicted_inv_depth2);
            const torch::Tensor depth_residual = (sampled_inv_depth2 - predicted_inv_depth2).unsqueeze(-1);
            const torch::Tensor correlation = corr_block(coords1);

            foundationflow::internal::RigidFitResult rigid_fit = foundationflow::internal::fit_rigid_motion(
                coords0, inv_depth1, depth1_valid, flow, intrinsics_scale, rigid_motion, config.rigid_prior_iterations);
            rigid_motion = rigid_fit.motion;
            const torch::Tensor rigid_prior =
                rigid_prior_features(coords0, flow, rigid_fit.rigid_flow, rigid_fit.inlier);
            std::vector<torch::Tensor> update_outputs =
                update_model.run({net, inp, correlation, flow, depth_residual, rigid_prior}, loop_device);
            if (update_outputs.size() != 2) {
                throw std::runtime_error("update-block ONNX model must return 2 outputs");
            }
            net = update_outputs[0];
            flow = flow + update_outputs[1].to(torch::kFloat32);
        }
        std::vector<torch::Tensor> mask_outputs = mask_model.run({net}, loop_device);
        if (mask_outputs.size() != 1) {
            throw std::runtime_error("mask-head ONNX model must return 1 output");
        }
        flow = upsample_projective_flow(flow, mask_outputs[0]);
    }

    torch::Tensor prediction = flow;
    if (use_fusion) {
        prediction = foundationflow::internal::camera_motion_fusion_postprocess(prediction, depth1, intrinsics_tensor,
                                                                                config.camera_motion_fusion_iterations);
    }
    prediction = prediction.to(torch::kCPU).to(torch::kFloat32).contiguous();
    const auto flow_span =
        std::span<const float>(prediction.data_ptr<float>(), static_cast<std::size_t>(prediction.numel()));
    return foundationflow::decode_scene_flow(flow_span, prepared.padded_height, prepared.padded_width, prepared.depth1,
                                             prepared.original_height, prepared.original_width, intrinsics,
                                             args.depth_scale, config.max_depth_ratio);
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
        const cv::Mat depth1 = ff_demo_io::load_depth(args.depth1, args.depth_png_scale);
        const cv::Mat depth2 = ff_demo_io::load_depth(args.depth2, args.depth_png_scale);
        const Intrinsics intrinsics = ff_demo_io::load_intrinsics(args.intrinsics);
        if (!std::isfinite(intrinsics.fx) || !std::isfinite(intrinsics.fy) || !std::isfinite(intrinsics.cx) ||
            !std::isfinite(intrinsics.cy) || intrinsics.fx == 0.0F || intrinsics.fy == 0.0F) {
            throw std::invalid_argument("intrinsics must be finite with non-zero fx and fy");
        }
        const torch::Device loop_device = parse_torch_device(args.device);
        const ModelConfig config;
        const bool use_fusion = args.camera_motion_fusion.value_or(config.camera_motion_fusion_enabled);
        HybridOnnxModel encoder(args.encoder_onnx, args.provider, args.threads);
        HybridOnnxModel update_model(args.update_onnx, args.provider, args.threads);
        HybridOnnxModel mask_model(args.mask_onnx, args.provider, args.threads);
        const auto expected_inputs = std::vector<std::string>{"image1", "image2"};
        if (encoder.input_names() != expected_inputs) {
            throw std::runtime_error("encoder ONNX model input names do not match image1,image2");
        }

        std::cerr << "running hybrid inference on " << image1.cols << "x" << image1.rows << " (provider "
                  << args.provider << ", loop device " << args.device << ")\n";
        (void)run_hybrid(args, encoder, update_model, mask_model, image1, image2, depth1, depth2, intrinsics, config,
                         use_fusion, loop_device);
        std::vector<long long> times_ms;
        foundationflow::SceneFlowResult result;
        for (int repeat = 0; repeat < args.repeats; ++repeat) {
            const auto start = std::chrono::steady_clock::now();
            result = run_hybrid(args, encoder, update_model, mask_model, image1, image2, depth1, depth2, intrinsics,
                                config, use_fusion, loop_device);
            times_ms.push_back(
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start)
                    .count());
        }
        std::sort(times_ms.begin(), times_ms.end());
        const long long median_ms = times_ms[times_ms.size() / 2];

        ff_demo_io::ensure_output_dir(args.out_dir);
        const int h = result.height;
        const int w = result.width;
        ff_demo_io::write_npy(args.out_dir + "/flow2d.npy", result.flow2d.data(), {h, w, 2});
        ff_demo_io::write_npy(args.out_dir + "/inverse_depth_change.npy", result.inverse_depth_change.data(), {h, w});
        ff_demo_io::write_npy(args.out_dir + "/flow3d.npy", result.flow3d.data(), {h, w, 3});
        ff_demo_io::write_npy(args.out_dir + "/depth2.npy", result.depth2.data(), {h, w});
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
