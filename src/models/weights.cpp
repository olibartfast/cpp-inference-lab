#include "engine_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace foundationflow::internal {
namespace {

constexpr std::uint64_t kTensorAlignment = 64U;
constexpr std::size_t kMinEntryBytes = 2U + 2U + 4U + 8U + 8U; // name_len + dtype/reserved + ndim + offset + nbytes
constexpr int kDinov3Depth = 24;

std::uint16_t read_u16(const std::vector<std::uint8_t> &data, std::size_t &offset) {
    if (data.size() - offset < 2U) {
        throw std::runtime_error("FFW1 truncated header (u16)");
    }
    std::uint16_t value = 0;
    std::memcpy(&value, data.data() + offset, sizeof(value));
    offset += 2U;
    return value;
}

std::uint32_t read_u32(const std::vector<std::uint8_t> &data, std::size_t &offset) {
    if (data.size() - offset < 4U) {
        throw std::runtime_error("FFW1 truncated header (u32)");
    }
    std::uint32_t value = 0;
    std::memcpy(&value, data.data() + offset, sizeof(value));
    offset += 4U;
    return value;
}

std::uint64_t read_u64(const std::vector<std::uint8_t> &data, std::size_t &offset) {
    if (data.size() - offset < 8U) {
        throw std::runtime_error("FFW1 truncated header (u64)");
    }
    std::uint64_t value = 0;
    std::memcpy(&value, data.data() + offset, sizeof(value));
    offset += 8U;
    return value;
}

void validate_config(const ModelConfig &config) {
    if (config.decoder_dim <= 0 || config.direct_head_dim <= 0 || config.hidden_dim <= 0 || config.context_dim <= 0) {
        throw std::runtime_error("FFW1 config dimensions must be positive");
    }
    if (config.context_dim != 3 * config.hidden_dim) {
        throw std::runtime_error("FFW1 config requires context_dim == 3 * hidden_dim");
    }
    if (config.correlation_levels <= 0 || config.correlation_radius < 0 || config.rigid_prior_iterations < 0) {
        throw std::runtime_error("FFW1 config has invalid correlation/rigid-prior settings");
    }
    for (const int iterations : config.iterations) {
        if (iterations <= 0) {
            throw std::runtime_error("FFW1 config iterations must be positive");
        }
    }
    if (config.camera_motion_fusion_iterations <= 0) {
        throw std::runtime_error("FFW1 config fusion iterations must be positive");
    }
    for (const int layer : config.context_feature_layers) {
        if (layer < 0 || layer >= kDinov3Depth) {
            throw std::runtime_error("FFW1 config context_feature_layers out of range");
        }
    }
    for (const int layer : config.matching_feature_layers) {
        if (layer < 0 || layer >= kDinov3Depth) {
            throw std::runtime_error("FFW1 config matching_feature_layers out of range");
        }
    }
}

ModelConfig parse_config_blob(const std::vector<std::uint8_t> &blob) {
    std::size_t offset = 0;
    auto require = [&](std::size_t bytes) {
        if (blob.size() - offset < bytes) {
            throw std::runtime_error("FFW1 truncated config blob");
        }
    };
    auto read_i32 = [&]() -> int {
        require(4U);
        std::int32_t value = 0;
        std::memcpy(&value, blob.data() + offset, sizeof(value));
        offset += 4U;
        return static_cast<int>(value);
    };
    require(2U);
    std::uint16_t name_len = 0;
    std::memcpy(&name_len, blob.data() + offset, sizeof(name_len));
    offset += 2U;
    require(name_len);
    const std::string dinov3_size(reinterpret_cast<const char *>(blob.data() + offset), name_len);
    offset += name_len;
    if (dinov3_size != "vitl16") {
        throw std::runtime_error("FFW1 unsupported dinov3_size: " + dinov3_size);
    }

    ModelConfig config;
    config.decoder_dim = read_i32();
    config.direct_head_dim = read_i32();
    config.hidden_dim = read_i32();
    config.context_dim = read_i32();
    for (int &value : config.iterations) {
        value = read_i32();
    }
    config.correlation_levels = read_i32();
    config.correlation_radius = read_i32();
    config.rigid_prior_iterations = read_i32();
    for (int &value : config.context_feature_layers) {
        value = read_i32();
    }
    for (int &value : config.matching_feature_layers) {
        value = read_i32();
    }
    require(1U);
    const std::uint8_t fusion_enabled = blob[offset++];
    if (fusion_enabled != 0U && fusion_enabled != 1U) {
        throw std::runtime_error("FFW1 invalid fusion-enabled flag");
    }
    config.camera_motion_fusion_enabled = fusion_enabled == 1U;
    config.camera_motion_fusion_iterations = read_i32();
    if (offset != blob.size()) {
        throw std::runtime_error("FFW1 config blob has trailing bytes");
    }
    validate_config(config);
    return config;
}

void add_expected(std::unordered_set<std::string> &expected, const std::string &base,
                  std::initializer_list<const char *> suffixes) {
    for (const char *suffix : suffixes) {
        expected.insert(base + suffix);
    }
}

void validate_weight_keys(const std::unordered_map<std::string, torch::Tensor> &tensors, const ModelConfig &config) {
    std::unordered_set<std::string> expected;
    expected.reserve(tensors.size() + 16U);

    const std::string vit = "backbone.dinov3.vit.";
    for (const char *name : {"cls_token", "mask_token", "norm.bias", "norm.weight", "patch_embed.proj.bias",
                             "patch_embed.proj.weight", "rope_embed.periods", "storage_tokens"}) {
        expected.insert(vit + name);
    }
    for (int layer = 0; layer < kDinov3Depth; ++layer) {
        const std::string base = vit + "blocks." + std::to_string(layer) + ".";
        add_expected(expected, base,
                     {"attn.proj.bias", "attn.proj.weight", "attn.qkv.bias", "attn.qkv.bias_mask", "attn.qkv.weight",
                      "ls1.gamma", "ls2.gamma", "mlp.fc1.bias", "mlp.fc1.weight", "mlp.fc2.bias", "mlp.fc2.weight",
                      "norm1.bias", "norm1.weight", "norm2.bias", "norm2.weight"});
    }

    const std::string matching = "backbone.matching_encoder.";
    for (const char *conv :
         {"local_encoder.conv2", "local_encoder.conv4", "local_encoder.conv8", "local_encoder.conv16"}) {
        add_expected(expected, matching + conv, {".bias", ".weight"});
    }
    for (const int layer : config.matching_feature_layers) {
        add_expected(expected, matching + "reduce." + std::to_string(layer), {".bias", ".weight"});
    }
    for (int index = 0; index < 4; ++index) {
        const std::string suffix = std::to_string(index);
        for (const char *branch : {"img_proj.", "dino_proj.", "refine."}) {
            add_expected(expected, matching + branch + suffix, {".bias", ".weight"});
        }
    }

    const std::string context = "motion_head.context_encoder.";
    for (int index = 0; index < 4; ++index) {
        const std::string suffix = std::to_string(index);
        add_expected(expected, context + "reduce." + suffix, {".bias", ".weight"});
        add_expected(expected, context + "out." + suffix, {".bias", ".weight"});
        if (index > 0) {
            add_expected(expected, context + "resample." + suffix, {".bias", ".weight"});
            add_expected(expected, context + "fuse." + suffix, {".bias", ".weight"});
        }
    }

    const std::string update = "motion_head.update_block.";
    for (const char *name :
         {"correlation_encoder.0", "correlation_encoder.2", "correlation_encoder.4", "motion_enc.0", "motion_enc.2",
          "motion_extra.0", "motion_extra.2", "gru.convz1", "gru.convz2", "gru.convr1", "gru.convr2", "gru.convq1",
          "gru.convq2", "delta.0", "delta.2", "mask.0", "mask.2"}) {
        add_expected(expected, update + name, {".bias", ".weight"});
    }

    for (const std::string &name : expected) {
        if (tensors.find(name) == tensors.end()) {
            throw std::runtime_error("FFW1 missing required tensor: " + name);
        }
    }
    for (const auto &entry : tensors) {
        if (expected.find(entry.first) == expected.end()) {
            throw std::runtime_error("FFW1 unexpected tensor: " + entry.first);
        }
    }
}

} // namespace

WeightStore::WeightStore(const std::string &path, const torch::Device &device) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open FFW1 weights file: " + path);
    }
    const std::streamsize size = stream.tellg();
    if (size <= 0) {
        throw std::runtime_error("empty FFW1 weights file: " + path);
    }
    stream.seekg(0, std::ios::beg);
    auto buffer = std::make_shared<std::vector<std::uint8_t>>(static_cast<std::size_t>(size));
    if (!stream.read(reinterpret_cast<char *>(buffer->data()), size)) {
        throw std::runtime_error("failed to read FFW1 weights file: " + path);
    }

    const auto &data = *buffer;
    std::size_t offset = 0;
    if (data.size() < 16U || std::memcmp(data.data(), "FFW1", 4U) != 0) {
        throw std::runtime_error("bad FFW1 magic in " + path);
    }
    offset = 4U;
    const std::uint32_t version = read_u32(data, offset);
    const std::uint32_t count = read_u32(data, offset);
    const std::uint32_t reserved = read_u32(data, offset);
    if (reserved != 0U) {
        throw std::runtime_error("unsupported FFW1 reserved field in " + path);
    }
    ModelConfig config;
    if (version == 2U) {
        const std::uint32_t config_len = read_u32(data, offset);
        if (config_len > data.size() - offset) {
            throw std::runtime_error("FFW1 truncated config blob in " + path);
        }
        const std::vector<std::uint8_t> config_blob(data.begin() + static_cast<std::ptrdiff_t>(offset),
                                                    data.begin() + static_cast<std::ptrdiff_t>(offset + config_len));
        offset += config_len;
        try {
            config = parse_config_blob(config_blob);
        } catch (const std::runtime_error &error) {
            throw std::runtime_error(path + ": " + error.what());
        }
    } else if (version == 1U) {
        validate_config(config);
    } else {
        throw std::runtime_error("unsupported FFW1 version in " + path);
    }

    if (count > (data.size() - offset) / kMinEntryBytes) {
        throw std::runtime_error("FFW1 tensor count exceeds file size in " + path);
    }

    struct Entry {
        std::string name;
        std::vector<std::int64_t> shape;
        std::uint64_t rel_offset;
        std::uint64_t nbytes;
    };
    std::vector<Entry> entries;
    entries.reserve(count);
    for (std::uint32_t index = 0; index < count; ++index) {
        const std::uint16_t name_len = read_u16(data, offset);
        if (name_len > data.size() - offset) {
            throw std::runtime_error("FFW1 truncated tensor name");
        }
        std::string name(reinterpret_cast<const char *>(data.data() + offset), name_len);
        offset += name_len;
        if (data.size() - offset < 2U) {
            throw std::runtime_error("FFW1 truncated tensor dtype");
        }
        const std::uint8_t dtype = data[offset];
        ++offset; // dtype
        ++offset; // reserved
        if (dtype != 0U) {
            throw std::runtime_error("FFW1 unsupported dtype for " + name);
        }
        const std::uint32_t ndim = read_u32(data, offset);
        if (ndim > 8U) {
            throw std::runtime_error("FFW1 unsupported rank for " + name);
        }
        std::vector<std::int64_t> shape;
        shape.reserve(ndim);
        for (std::uint32_t d = 0; d < ndim; ++d) {
            const std::uint64_t raw_dim = read_u64(data, offset);
            if (raw_dim == 0U || raw_dim > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                throw std::runtime_error("FFW1 invalid tensor dimension for " + name);
            }
            shape.push_back(static_cast<std::int64_t>(raw_dim));
        }
        const std::uint64_t rel_offset = read_u64(data, offset);
        const std::uint64_t nbytes = read_u64(data, offset);
        entries.push_back(Entry{std::move(name), std::move(shape), rel_offset, nbytes});
    }
    const std::size_t aligned_offset = offset + ((kTensorAlignment - (offset % kTensorAlignment)) % kTensorAlignment);
    if (aligned_offset < offset || aligned_offset > data.size()) {
        throw std::runtime_error("FFW1 data start beyond file size");
    }
    const std::size_t data_start = aligned_offset;
    const std::size_t data_size = data.size() - data_start;

    std::vector<std::pair<std::uint64_t, std::uint64_t>> extents;
    extents.reserve(entries.size());
    config_ = config;
    std::shared_ptr<std::vector<std::uint8_t>> owned = std::move(buffer);
    tensors_.reserve(entries.size());
    for (const Entry &entry : entries) {
        if (tensors_.find(entry.name) != tensors_.end()) {
            throw std::runtime_error("FFW1 duplicate tensor name: " + entry.name);
        }
        std::uint64_t expected_elements = 1U;
        for (const std::int64_t dim : entry.shape) {
            const auto value = static_cast<std::uint64_t>(dim);
            if (expected_elements > std::numeric_limits<std::uint64_t>::max() / value) {
                throw std::runtime_error("FFW1 tensor element count overflows for " + entry.name);
            }
            expected_elements *= value;
        }
        if (expected_elements > std::numeric_limits<std::uint64_t>::max() / sizeof(float)) {
            throw std::runtime_error("FFW1 tensor byte count overflows for " + entry.name);
        }
        const std::uint64_t expected_bytes = expected_elements * sizeof(float);
        if (expected_bytes != entry.nbytes) {
            throw std::runtime_error("FFW1 invalid tensor extent for " + entry.name);
        }
        if (entry.rel_offset % kTensorAlignment != 0U) {
            throw std::runtime_error("FFW1 misaligned tensor offset for " + entry.name);
        }
        if (entry.rel_offset > data_size || entry.nbytes > data_size - entry.rel_offset) {
            throw std::runtime_error("FFW1 tensor extent out of file bounds for " + entry.name);
        }
        if (entry.nbytes > 0U) {
            extents.emplace_back(entry.rel_offset, entry.rel_offset + entry.nbytes);
        }
        auto *ptr = reinterpret_cast<float *>(owned->data() + data_start + entry.rel_offset);
        torch::Tensor tensor = torch::from_blob(ptr, entry.shape, torch::TensorOptions().dtype(torch::kFloat32));
        if (!device.is_cpu()) {
            tensor = tensor.to(device);
        }
        tensors_.emplace(entry.name, std::move(tensor));
    }
    std::sort(extents.begin(), extents.end());
    for (std::size_t i = 1; i < extents.size(); ++i) {
        if (extents[i].first < extents[i - 1].second) {
            throw std::runtime_error("FFW1 tensor data regions overlap");
        }
    }
    validate_weight_keys(tensors_, config_);
    if (device.is_cpu()) {
        buffer_ = std::move(owned);
    }
}

const torch::Tensor &WeightStore::get(const std::string &name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("missing weight tensor: " + name);
    }
    return it->second;
}

bool WeightStore::has(const std::string &name) const { return tensors_.find(name) != tensors_.end(); }

std::size_t WeightStore::size() const { return tensors_.size(); }

const ModelConfig &WeightStore::config() const { return config_; }

} // namespace foundationflow::internal
