#include "engine_internal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace foundationflow::internal {
namespace {

constexpr int64_t kEmbedDim = 1024;
constexpr int64_t kDepth = 24;
constexpr int64_t kHeads = 16;
constexpr int64_t kHeadDim = 64;
constexpr int64_t kPatchSize = 16;
constexpr int64_t kPrefixTokens = 5; // cls + 4 storage tokens
constexpr double kPi = 3.14159265358979323846;

torch::Tensor rope_apply(const torch::Tensor &x, const torch::Tensor &sin, const torch::Tensor &cos) {
    const auto parts = x.chunk(2, -1);
    const torch::Tensor rotated = at::cat({-parts[1], parts[0]}, -1);
    return (x * cos) + (rotated * sin);
}

} // namespace

std::vector<torch::Tensor> dinov3_forward(const WeightStore &weights, const torch::Tensor &images,
                                          const std::vector<int> &output_layers) {
    if (images.dim() != 4 || images.size(1) != 3) {
        throw std::invalid_argument("dinov3_forward expects (B, 3, H, W)");
    }
    const int64_t batch = images.size(0);
    const int64_t height = images.size(2);
    const int64_t width = images.size(3);
    if (height % kPatchSize != 0 || width % kPatchSize != 0) {
        throw std::invalid_argument("dinov3_forward input must be divisible by patch size 16");
    }
    const int64_t h = height / kPatchSize;
    const int64_t w = width / kPatchSize;
    const auto float_options = images.options().dtype(torch::kFloat32);
    const std::string root = "backbone.dinov3.vit.";

    torch::Tensor tokens =
        at::conv2d(images, weights.get(root + "patch_embed.proj.weight"), weights.get(root + "patch_embed.proj.bias"),
                   std::vector<int64_t>{kPatchSize, kPatchSize});
    tokens = tokens.flatten(2).transpose(1, 2); // (B, hw, C)
    const torch::Tensor cls = weights.get(root + "cls_token").expand({batch, -1, -1});
    const torch::Tensor storage = weights.get(root + "storage_tokens").expand({batch, -1, -1});
    tokens = at::cat({cls, storage, tokens}, 1);

    // Axial RoPE, computed once in float32 and hoisted out of the block loop (eval mode).
    const torch::Tensor coords_h = at::arange(0.5, static_cast<double>(h), float_options) / static_cast<double>(h);
    const torch::Tensor coords_w = at::arange(0.5, static_cast<double>(w), float_options) / static_cast<double>(w);
    torch::Tensor coords = at::stack({coords_h.view({h, 1}).expand({h, w}), coords_w.view({1, w}).expand({h, w})}, -1);
    coords = 2.0 * coords.flatten(0, 1) - 1.0; // (hw, 2)
    const torch::Tensor periods = weights.get(root + "rope_embed.periods").to(torch::kFloat32);
    torch::Tensor angles = (2.0 * kPi) * coords.unsqueeze(-1) / periods.view({1, 1, -1});
    angles = angles.flatten(1, 2).repeat({1, 2});                        // (hw, 64)
    const torch::Tensor sin = at::sin(angles).unsqueeze(0).unsqueeze(0); // (1, 1, hw, 64)
    const torch::Tensor cos = at::cos(angles).unsqueeze(0).unsqueeze(0);

    std::map<int, torch::Tensor> captured;
    for (int64_t layer = 0; layer < kDepth; ++layer) {
        const std::string prefix = root + "blocks." + std::to_string(layer) + ".";
        const torch::Tensor norm1 = at::layer_norm(tokens, {kEmbedDim}, weights.get(prefix + "norm1.weight"),
                                                   weights.get(prefix + "norm1.bias"), 1e-5);
        torch::Tensor qkv =
            at::linear(norm1, weights.get(prefix + "attn.qkv.weight"),
                       weights.get(prefix + "attn.qkv.bias") * weights.get(prefix + "attn.qkv.bias_mask"));
        const int64_t seq_len = qkv.size(1);
        qkv = qkv.reshape({batch, seq_len, 3, kHeads, kHeadDim});
        const auto chunks = qkv.unbind(2);
        torch::Tensor q = chunks[0].transpose(1, 2);
        torch::Tensor k = chunks[1].transpose(1, 2);
        const torch::Tensor v = chunks[2].transpose(1, 2);

        auto apply_rope_to_suffix = [&](const torch::Tensor &tensor) {
            const torch::Tensor prefix_part = tensor.slice(2, 0, kPrefixTokens);
            const torch::Tensor suffix = tensor.slice(2, kPrefixTokens, tensor.size(2));
            const torch::Tensor rotated = rope_apply(suffix, sin, cos);
            return at::cat({prefix_part, rotated.to(tensor.dtype())}, 2);
        };
        q = apply_rope_to_suffix(q);
        k = apply_rope_to_suffix(k);

        torch::Tensor attn = at::scaled_dot_product_attention(q, k, v);
        attn = attn.transpose(1, 2).reshape({batch, seq_len, kEmbedDim});
        const torch::Tensor attn_out =
            at::linear(attn, weights.get(prefix + "attn.proj.weight"), weights.get(prefix + "attn.proj.bias"));
        tokens = tokens + attn_out * weights.get(prefix + "ls1.gamma");

        const torch::Tensor norm2 = at::layer_norm(tokens, {kEmbedDim}, weights.get(prefix + "norm2.weight"),
                                                   weights.get(prefix + "norm2.bias"), 1e-5);
        const torch::Tensor mlp = at::linear(
            at::gelu(at::linear(norm2, weights.get(prefix + "mlp.fc1.weight"), weights.get(prefix + "mlp.fc1.bias"))),
            weights.get(prefix + "mlp.fc2.weight"), weights.get(prefix + "mlp.fc2.bias"));
        tokens = tokens + mlp * weights.get(prefix + "ls2.gamma");

        if (std::find(output_layers.begin(), output_layers.end(), static_cast<int>(layer)) != output_layers.end()) {
            const torch::Tensor normed = at::layer_norm(tokens, {kEmbedDim}, weights.get(root + "norm.weight"),
                                                        weights.get(root + "norm.bias"), 1e-5);
            const torch::Tensor patches = normed.slice(1, kPrefixTokens, normed.size(1));
            captured[static_cast<int>(layer)] =
                patches.reshape({batch, h, w, kEmbedDim}).permute({0, 3, 1, 2}).contiguous();
        }
    }

    std::vector<torch::Tensor> outputs;
    outputs.reserve(output_layers.size());
    for (const int layer : output_layers) {
        const auto it = captured.find(layer);
        if (it == captured.end()) {
            throw std::runtime_error("dinov3 output layer was not captured: " + std::to_string(layer));
        }
        outputs.push_back(it->second);
    }
    return outputs;
}

} // namespace foundationflow::internal
