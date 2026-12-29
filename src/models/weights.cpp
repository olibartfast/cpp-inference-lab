#include "engine_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace foundationflow::internal {
namespace {

using nlohmann::json;

constexpr std::uint64_t kMaxHeaderBytes = 100'000'000U; // same limit as the reference safetensors library
constexpr int kDinov3Depth = 24;

void validate_config(const ModelConfig &config) {
    if (config.decoder_dim <= 0 || config.direct_head_dim <= 0 || config.hidden_dim <= 0 || config.context_dim <= 0) {
        throw std::runtime_error("model config dimensions must be positive");
    }
    if (config.context_dim != 3 * config.hidden_dim) {
        throw std::runtime_error("model config requires context_dim == 3 * hidden_dim");
    }
    if (config.correlation_levels <= 0 || config.correlation_radius < 0 || config.rigid_prior_iterations < 0) {
        throw std::runtime_error("model config has invalid correlation/rigid-prior settings");
    }
    for (const int iterations : config.iterations) {
        if (iterations <= 0) {
            throw std::runtime_error("model config iterations must be positive");
        }
    }
    if (config.camera_motion_fusion_iterations <= 0) {
        throw std::runtime_error("model config fusion iterations must be positive");
    }
    for (const int layer : config.context_feature_layers) {
        if (layer < 0 || layer >= kDinov3Depth) {
            throw std::runtime_error("model config context_feature_layers out of range");
        }
    }
    for (const int layer : config.matching_feature_layers) {
        if (layer < 0 || layer >= kDinov3Depth) {
            throw std::runtime_error("model config matching_feature_layers out of range");
        }
    }
}

int read_config_int(const json &value) {
    if (!value.is_number_integer()) {
        throw std::runtime_error("model config expects an integer, got " + value.dump());
    }
    const auto number = value.get<std::int64_t>();
    if (number < std::numeric_limits<int>::min() || number > std::numeric_limits<int>::max()) {
        throw std::runtime_error("model config integer out of range: " + value.dump());
    }
    return static_cast<int>(number);
}

// Keys absent from the checkpoint config keep the ModelConfig defaults, which mirror upstream's YAML.
ModelConfig parse_config(const json &source) {
    if (!source.is_object()) {
        throw std::runtime_error("model config is not a JSON object");
    }
    const std::string dinov3_size = source.value("dinov3_size", "vitl16");
    if (dinov3_size != "vitl16") {
        throw std::runtime_error("unsupported dinov3_size: " + dinov3_size);
    }
    auto read = [&source](const char *key, int &out) {
        if (const auto it = source.find(key); it != source.end()) {
            out = read_config_int(*it);
        }
    };
    auto read_array = [&source](const char *key, auto &out) {
        if (const auto it = source.find(key); it != source.end()) {
            if (!it->is_array() || it->size() != out.size()) {
                throw std::runtime_error(std::string("model config has a wrong number of values for ") + key);
            }
            std::transform(it->begin(), it->end(), out.begin(), read_config_int);
        }
    };

    ModelConfig config;
    read("decoder_dim", config.decoder_dim);
    read("direct_head_dim", config.direct_head_dim);
    read("hidden_dim", config.hidden_dim);
    read("context_dim", config.context_dim);
    read_array("iterations", config.iterations);
    read("correlation_levels", config.correlation_levels);
    read("correlation_radius", config.correlation_radius);
    read("rigid_prior_iterations", config.rigid_prior_iterations);
    read_array("context_feature_layers", config.context_feature_layers);
    read_array("matching_feature_layers", config.matching_feature_layers);
    // Upstream disables the fusion with a null (or absent) entry.
    const auto fusion = source.find("camera_motion_fusion_postprocess");
    config.camera_motion_fusion_enabled = fusion != source.end() && !fusion->is_null();
    if (config.camera_motion_fusion_enabled && fusion->is_object() && fusion->contains("iterations")) {
        config.camera_motion_fusion_iterations = read_config_int(fusion->at("iterations"));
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
            throw std::runtime_error("missing required tensor: " + name);
        }
    }
    for (const auto &entry : tensors) {
        if (expected.find(entry.first) == expected.end()) {
            throw std::runtime_error("unexpected tensor: " + entry.first);
        }
    }
}

// safetensors forbids duplicate keys, but nlohmann::json would silently keep the last one.
json parse_header(const std::string &text) {
    std::unordered_set<std::string> names;
    return json::parse(text, [&names](int depth, json::parse_event_t event, json &parsed) {
        if (depth == 1 && event == json::parse_event_t::key && !names.insert(parsed.get<std::string>()).second) {
            throw std::runtime_error("duplicate tensor name: " + parsed.get<std::string>());
        }
        return true;
    });
}

std::uint64_t read_unsigned(const json &value, const std::string &name) {
    if (!value.is_number_unsigned()) {
        throw std::runtime_error("invalid shape or data_offsets for " + name);
    }
    return value.get<std::uint64_t>();
}

struct Entry {
    std::string name;
    std::vector<std::int64_t> shape;
    std::uint64_t begin;
    std::uint64_t end;
};

Entry parse_entry(const std::string &name, const json &info) {
    if (info.at("dtype") != "F32") {
        throw std::runtime_error("expected dtype F32 for " + name + ", got " + info.at("dtype").dump());
    }
    const json &offsets = info.at("data_offsets");
    if (!offsets.is_array() || offsets.size() != 2U || !info.at("shape").is_array()) {
        throw std::runtime_error("invalid shape or data_offsets for " + name);
    }
    Entry entry{name, {}, read_unsigned(offsets[0], name), read_unsigned(offsets[1], name)};
    constexpr auto kMaxElements = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / sizeof(float);
    std::uint64_t elements = 1U;
    for (const json &value : info.at("shape")) {
        const std::uint64_t dim = read_unsigned(value, name);
        if (dim == 0U || dim > kMaxElements / elements) {
            throw std::runtime_error("invalid tensor dimensions for " + name);
        }
        elements *= dim;
        entry.shape.push_back(static_cast<std::int64_t>(dim));
    }
    if (entry.end < entry.begin || entry.end - entry.begin != elements * sizeof(float)) {
        throw std::runtime_error("data_offsets do not match the shape of " + name);
    }
    return entry;
}

std::pair<std::unordered_map<std::string, torch::Tensor>, ModelConfig> load_safetensors(const std::string &path,
                                                                                        const torch::Device &device) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open file");
    }
    const auto file_size = static_cast<std::uint64_t>(stream.tellg());
    stream.seekg(0, std::ios::beg);

    // Layout: uint64 little-endian header length, JSON header, tensor data.
    std::array<unsigned char, 8> prefix{};
    stream.read(reinterpret_cast<char *>(prefix.data()), static_cast<std::streamsize>(prefix.size()));
    std::uint64_t header_size = 0;
    for (std::size_t byte = 0; byte < prefix.size(); ++byte) {
        header_size |= static_cast<std::uint64_t>(prefix[byte]) << (8U * byte);
    }
    if (!stream || header_size > kMaxHeaderBytes || header_size > file_size - prefix.size()) {
        throw std::runtime_error("not a safetensors file; create one with deploy/convert_checkpoint.py");
    }
    std::string header_text(static_cast<std::size_t>(header_size), '\0');
    stream.read(header_text.data(), static_cast<std::streamsize>(header_size));
    const json header = parse_header(header_text);
    const std::uint64_t data_size = file_size - prefix.size() - header_size;

    json metadata = json::object();
    std::vector<Entry> entries;
    for (const auto &[name, info] : header.items()) {
        if (name == "__metadata__") {
            metadata = info;
        } else {
            entries.push_back(parse_entry(name, info));
        }
    }
    if (!metadata.contains("config")) {
        throw std::runtime_error("no model config in the metadata; create the file with deploy/convert_checkpoint.py");
    }
    const ModelConfig config = parse_config(json::parse(metadata.at("config").get<std::string>()));

    // Tensors must cover the data section exactly, which rules out overlaps, holes and out-of-bounds offsets.
    std::sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) { return a.begin < b.begin; });
    std::uint64_t position = 0;
    for (const Entry &entry : entries) {
        if (entry.begin != position) {
            throw std::runtime_error("tensor data overlaps or has a hole at " + entry.name);
        }
        position = entry.end;
    }
    if (position != data_size) {
        throw std::runtime_error("file size does not match the tensor data described by the header");
    }

    // On CPU every tensor is a view that shares ownership of this buffer.
    const torch::Tensor data =
        torch::empty({static_cast<std::int64_t>(data_size / sizeof(float))}, torch::TensorOptions(torch::kFloat32));
    if (!stream.read(static_cast<char *>(data.data_ptr()), static_cast<std::streamsize>(data_size))) {
        throw std::runtime_error("failed to read tensor data");
    }
    std::unordered_map<std::string, torch::Tensor> tensors;
    tensors.reserve(entries.size());
    for (const Entry &entry : entries) {
        const auto first = static_cast<std::int64_t>(entry.begin / sizeof(float));
        const auto last = static_cast<std::int64_t>(entry.end / sizeof(float));
        tensors.emplace(entry.name, data.slice(0, first, last).view(entry.shape).to(device));
    }
    return {std::move(tensors), config};
}

} // namespace

WeightStore::WeightStore(const std::string &path, const torch::Device &device) {
    try {
        std::tie(tensors_, config_) = load_safetensors(path, device);
        validate_weight_keys(tensors_, config_);
    } catch (const std::exception &error) {
        throw std::runtime_error("cannot load weights from " + path + ": " + error.what());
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
