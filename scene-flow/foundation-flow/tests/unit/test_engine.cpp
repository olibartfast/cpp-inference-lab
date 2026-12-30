#include "engine_internal.hpp"

#include <cstdint>
#include <filesystem>
#include <foundationflow/api.hpp>
#include <fstream>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <torch/torch.h>
#include <unordered_set>
#include <vector>

namespace {

using foundationflow::Intrinsics;
using foundationflow::internal::WeightStore;
using nlohmann::json;

struct TempFile {
    std::filesystem::path path;
    TempFile(const std::string &name, const std::string &suffix) {
        const auto dir = std::filesystem::temp_directory_path() / "ff_engine_tests";
        std::filesystem::create_directories(dir);
        path = dir / (name + suffix);
    }
    ~TempFile() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

void add_keys(std::unordered_set<std::string> &keys, const std::string &base,
              std::initializer_list<const char *> suffixes) {
    for (const char *suffix : suffixes) {
        keys.insert(base + suffix);
    }
}

std::vector<std::string> expected_keys() {
    std::unordered_set<std::string> keys;
    const std::string vit = "backbone.dinov3.vit.";
    for (const char *name : {"cls_token", "mask_token", "norm.bias", "norm.weight", "patch_embed.proj.bias",
                             "patch_embed.proj.weight", "rope_embed.periods", "storage_tokens"}) {
        keys.insert(vit + name);
    }
    for (int layer = 0; layer < 24; ++layer) {
        add_keys(keys, vit + "blocks." + std::to_string(layer) + ".",
                 {"attn.proj.bias", "attn.proj.weight", "attn.qkv.bias", "attn.qkv.bias_mask", "attn.qkv.weight",
                  "ls1.gamma", "ls2.gamma", "mlp.fc1.bias", "mlp.fc1.weight", "mlp.fc2.bias", "mlp.fc2.weight",
                  "norm1.bias", "norm1.weight", "norm2.bias", "norm2.weight"});
    }
    const std::string matching = "backbone.matching_encoder.";
    for (const char *conv :
         {"local_encoder.conv2", "local_encoder.conv4", "local_encoder.conv8", "local_encoder.conv16"}) {
        add_keys(keys, matching + conv, {".bias", ".weight"});
    }
    for (const int layer : {17, 11}) {
        add_keys(keys, matching + "reduce." + std::to_string(layer), {".bias", ".weight"});
    }
    for (int index = 0; index < 4; ++index) {
        const std::string suffix = std::to_string(index);
        for (const char *branch : {"img_proj.", "dino_proj.", "refine."}) {
            add_keys(keys, matching + branch + suffix, {".bias", ".weight"});
        }
    }
    const std::string context = "motion_head.context_encoder.";
    for (int index = 0; index < 4; ++index) {
        const std::string suffix = std::to_string(index);
        add_keys(keys, context + "reduce." + suffix, {".bias", ".weight"});
        add_keys(keys, context + "out." + suffix, {".bias", ".weight"});
        if (index > 0) {
            add_keys(keys, context + "resample." + suffix, {".bias", ".weight"});
            add_keys(keys, context + "fuse." + suffix, {".bias", ".weight"});
        }
    }
    const std::string update = "motion_head.update_block.";
    for (const char *name :
         {"correlation_encoder.0", "correlation_encoder.2", "correlation_encoder.4", "motion_enc.0", "motion_enc.2",
          "motion_extra.0", "motion_extra.2", "gru.convz1", "gru.convz2", "gru.convr1", "gru.convr2", "gru.convq1",
          "gru.convq2", "delta.0", "delta.2", "mask.0", "mask.2"}) {
        add_keys(keys, update + name, {".bias", ".weight"});
    }
    return {keys.begin(), keys.end()};
}

json default_config() {
    return json::parse(R"({
        "dinov3_size": "vitl16", "dinov3_ckpt": null,
        "context_feature_layers": [23, 17, 11, 4], "matching_feature_layers": [17, 11],
        "decoder_dim": 256, "direct_head_dim": 256, "hidden_dim": 256, "context_dim": 768,
        "iterations": [4, 5, 5, 6], "correlation_levels": 2, "correlation_radius": 4,
        "rigid_prior_iterations": 4, "camera_motion_fusion_postprocess": {"iterations": 25},
        "inference_precision": "fp32", "inference_compile": false
    })");
}

json make_header(const std::vector<std::string> &keys, const json &config = default_config()) {
    json header;
    header["__metadata__"] = {{"format", "pt"}, {"config", config.dump()}};
    std::uint64_t offset = 0;
    for (const std::string &key : keys) {
        header[key] = {{"dtype", "F32"}, {"shape", {1}}, {"data_offsets", {offset, offset + 4U}}};
        offset += 4U;
    }
    return header;
}

void write_safetensors(const std::filesystem::path &path, const std::string &header, std::size_t tensor_count) {
    std::vector<float> data(tensor_count);
    std::iota(data.begin(), data.end(), 0.0F);
    const std::uint64_t header_size = header.size();
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(reinterpret_cast<const char *>(&header_size), sizeof(header_size));
    stream.write(header.data(), static_cast<std::streamsize>(header.size()));
    stream.write(reinterpret_cast<const char *>(data.data()),
                 static_cast<std::streamsize>(data.size() * sizeof(float)));
    if (!stream) {
        throw std::runtime_error("failed to write test weights");
    }
}

void expect_rejected(const std::string &header, std::size_t tensor_count, const std::string &reason) {
    TempFile file("rejected", ".safetensors");
    write_safetensors(file.path, header, tensor_count);
    try {
        WeightStore store(file.path.string(), torch::Device(torch::kCPU));
        FAIL() << "expected rejection: " << reason;
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find(reason), std::string::npos) << error.what();
    }
}

} // namespace

TEST(EngineWeights, LoadsCompleteFileAndConfig) {
    TempFile file("complete", ".safetensors");
    const std::vector<std::string> keys = expected_keys();
    json config = default_config();
    config["camera_motion_fusion_postprocess"] = nullptr;
    config["iterations"] = {1, 2, 3, 4};
    write_safetensors(file.path, make_header(keys, config).dump(), keys.size());
    const WeightStore store(file.path.string(), torch::Device(torch::kCPU));
    EXPECT_EQ(store.size(), 466U);
    for (std::size_t index = 0; index < keys.size(); ++index) {
        EXPECT_EQ(store.get(keys[index]).item<float>(), static_cast<float>(index));
    }
    EXPECT_FALSE(store.config().camera_motion_fusion_enabled);
    EXPECT_EQ(store.config().iterations[3], 4);
    EXPECT_EQ(store.config().hidden_dim, 256);
    EXPECT_EQ(store.config().context_feature_layers[0], 23);
}

TEST(EngineWeights, RejectsIncompleteCheckpoint) {
    std::vector<std::string> keys = expected_keys();
    keys.pop_back();
    expect_rejected(make_header(keys).dump(), keys.size(), "missing required tensor");
}

TEST(EngineWeights, RejectsUnexpectedTensor) {
    std::vector<std::string> keys = expected_keys();
    keys.push_back("unexpected.tensor");
    expect_rejected(make_header(keys).dump(), keys.size(), "unexpected tensor");
}

TEST(EngineWeights, RejectsOverflowingDimensions) {
    json header = make_header({"a"});
    header["a"]["shape"] = {std::uint64_t{1} << 32U, std::uint64_t{1} << 32U};
    expect_rejected(header.dump(), 1U, "invalid tensor dimensions");
}

TEST(EngineWeights, RejectsShapeAndOffsetMismatch) {
    json header = make_header({"a"});
    header["a"]["shape"] = {2};
    expect_rejected(header.dump(), 1U, "data_offsets do not match");
}

TEST(EngineWeights, RejectsTruncatedData) {
    expect_rejected(make_header({"a", "b"}).dump(), 1U, "file size does not match");
}

TEST(EngineWeights, RejectsOverlapsAndHoles) {
    json header = make_header({"a", "b"});
    header["b"]["data_offsets"] = {0, 4};
    expect_rejected(header.dump(), 2U, "overlaps or has a hole");
    header["b"]["data_offsets"] = {8, 12};
    expect_rejected(header.dump(), 3U, "overlaps or has a hole");
}

TEST(EngineWeights, RejectsOtherDtypes) {
    json header = make_header({"a"});
    header["a"]["dtype"] = "BF16";
    header["a"]["shape"] = {2}; // BF16 with two elements still occupies the 4 data bytes
    expect_rejected(header.dump(), 1U, "expected dtype F32");
}

TEST(EngineWeights, RejectsDuplicateTensorName) {
    std::string header = make_header({"a"}).dump();
    header.insert(1U, R"("a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)");
    expect_rejected(header, 1U, "duplicate tensor name");
}

TEST(EngineWeights, RejectsMissingOrInvalidConfig) {
    json header = make_header({"a"});
    header.erase("__metadata__");
    expect_rejected(header.dump(), 1U, "no model config");
    json config = default_config();
    config["context_dim"] = 1;
    expect_rejected(make_header({"a"}, config).dump(), 1U, "context_dim == 3 * hidden_dim");
}

TEST(EngineWeights, RejectsOtherFileFormats) {
    TempFile file("other", ".pth");
    std::ofstream(file.path, std::ios::binary) << "PK\x03\x04 not a safetensors file";
    EXPECT_THROW(WeightStore(file.path.string(), torch::Device(torch::kCPU)), std::runtime_error);
}

TEST(EngineFusion, DoesNotReseedGlobalRngAndIsDeterministic) {
    auto &generator = at::globalContext().defaultGenerator(torch::kCPU);
    const std::uint64_t seed_before = generator.current_seed();
    const torch::Tensor prediction = torch::full({1, 16, 16, 3}, 0.01, torch::TensorOptions().dtype(torch::kFloat32));
    const torch::Tensor depth = torch::full({1, 16, 16}, 2.0, torch::TensorOptions().dtype(torch::kFloat32));
    const torch::Tensor intrinsics =
        torch::tensor({20.0F, 20.0F, 8.0F, 8.0F}, torch::TensorOptions().dtype(torch::kFloat32)).reshape({1, 4});
    const torch::Tensor first =
        foundationflow::internal::camera_motion_fusion_postprocess(prediction, depth, intrinsics);
    const torch::Tensor second =
        foundationflow::internal::camera_motion_fusion_postprocess(prediction, depth, intrinsics);
    EXPECT_EQ(generator.current_seed(), seed_before);
    EXPECT_TRUE(torch::equal(first, second));
}

TEST(EngineApi, RejectsTooSmallInputBeforeInference) {
    TempFile file("api", ".safetensors");
    const std::vector<std::string> keys = expected_keys();
    write_safetensors(file.path, make_header(keys).dump(), keys.size());
    auto model = foundationflow::FoundationFlow::from_pretrained(file.path.string(), "cpu");
    const cv::Mat image(48, 48, CV_8UC3, cv::Scalar(0, 0, 0));
    const cv::Mat depth(48, 48, CV_32FC1, cv::Scalar(1.0F));
    const Intrinsics k{100.0F, 100.0F, 24.0F, 24.0F};
    try {
        (void)model->predict(image, image, depth, depth, k);
        FAIL() << "expected too-small input rejection";
    } catch (const std::invalid_argument &error) {
        EXPECT_NE(std::string(error.what()).find("too small"), std::string::npos);
    }
}

TEST(EngineApi, RejectsInvalidIntrinsicsBeforeInference) {
    TempFile file("api_intr", ".safetensors");
    const std::vector<std::string> keys = expected_keys();
    write_safetensors(file.path, make_header(keys).dump(), keys.size());
    auto model = foundationflow::FoundationFlow::from_pretrained(file.path.string(), "cpu");
    const cv::Mat image(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
    const cv::Mat depth(64, 64, CV_32FC1, cv::Scalar(1.0F));
    const Intrinsics bad{0.0F, 100.0F, 32.0F, 32.0F};
    EXPECT_THROW((void)model->predict(image, image, depth, depth, bad), std::invalid_argument);
}
