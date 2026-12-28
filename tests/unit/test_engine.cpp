#include "engine_internal.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <foundationflow/api.hpp>
#include <fstream>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <torch/torch.h>
#include <unordered_set>
#include <vector>

namespace {

using foundationflow::Intrinsics;
using foundationflow::internal::WeightStore;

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

void append_u16(std::vector<std::uint8_t> &out, std::uint16_t value) {
    const char bytes[2] = {static_cast<char>(value & 0xFFU), static_cast<char>((value >> 8U) & 0xFFU)};
    out.insert(out.end(), bytes, bytes + 2);
}

void append_u32(std::vector<std::uint8_t> &out, std::uint32_t value) {
    const std::uint8_t bytes[4] = {
        static_cast<std::uint8_t>(value & 0xFFU), static_cast<std::uint8_t>((value >> 8U) & 0xFFU),
        static_cast<std::uint8_t>((value >> 16U) & 0xFFU), static_cast<std::uint8_t>((value >> 24U) & 0xFFU)};
    out.insert(out.end(), bytes, bytes + 4);
}

void append_i32(std::vector<std::uint8_t> &out, std::int32_t value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    append_u32(out, bits);
}

void append_u64(std::vector<std::uint8_t> &out, std::uint64_t value) {
    for (int byte = 0; byte < 8; ++byte) {
        out.push_back(static_cast<std::uint8_t>((value >> (8 * byte)) & 0xFFU));
    }
}

std::vector<std::uint8_t> default_config_blob(bool fusion = true) {
    std::vector<std::uint8_t> blob;
    const std::string size = "vitl16";
    append_u16(blob, static_cast<std::uint16_t>(size.size()));
    blob.insert(blob.end(), size.begin(), size.end());
    for (const int value : {256, 256, 256, 768}) {
        append_i32(blob, value);
    }
    for (const int value : {4, 5, 5, 6}) {
        append_i32(blob, value);
    }
    for (const int value : {2, 4, 4}) {
        append_i32(blob, value);
    }
    for (const int value : {23, 17, 11, 4}) {
        append_i32(blob, value);
    }
    for (const int value : {17, 11}) {
        append_i32(blob, value);
    }
    blob.push_back(fusion ? 1U : 0U);
    append_i32(blob, 25);
    return blob;
}

struct SyntheticSpec {
    std::vector<std::string> keys;
    bool v2{true};
    std::vector<std::uint8_t> config;
    std::uint64_t forced_dim{1};
    bool corrupt_first_offset{false};
    bool misalign{false};
    bool duplicate_first{false};
    bool overlap_first_two{false};
};

void write_ffw1(const std::filesystem::path &path, const SyntheticSpec &spec) {
    const std::uint32_t count = static_cast<std::uint32_t>(spec.keys.size() + (spec.duplicate_first ? 1U : 0U));
    std::vector<std::uint8_t> header;
    header.insert(header.end(), {'F', 'F', 'W', '1'});
    append_u32(header, spec.v2 ? 2U : 1U);
    append_u32(header, count);
    append_u32(header, 0U);
    if (spec.v2) {
        append_u32(header, static_cast<std::uint32_t>(spec.config.size()));
        header.insert(header.end(), spec.config.begin(), spec.config.end());
    }
    std::uint64_t offset = 0;
    std::size_t entry_index = 0;
    auto append_entry = [&](auto &&self, const std::string &key) -> void {
        append_u16(header, static_cast<std::uint16_t>(key.size()));
        header.insert(header.end(), key.begin(), key.end());
        header.push_back(0U);
        header.push_back(0U);
        append_u32(header, 1U);
        append_u64(header, spec.forced_dim);
        if (spec.corrupt_first_offset && entry_index == 0U) {
            append_u64(header, UINT64_MAX - 63U);
        } else if (spec.misalign) {
            append_u64(header, offset + 1U);
        } else if (spec.overlap_first_two && entry_index == 1U) {
            append_u64(header, 0U);
        } else {
            append_u64(header, offset);
        }
        append_u64(header, 4U);
        offset += 64U;
        ++entry_index;
        if (spec.duplicate_first && entry_index == 1U) {
            self(self, key);
        }
    };
    for (const std::string &key : spec.keys) {
        append_entry(append_entry, key);
    }
    while (header.size() % 64U != 0U) {
        header.push_back(0U);
    }
    const std::uint64_t data_bytes = std::max<std::uint64_t>(64U, offset);
    std::vector<std::uint8_t> data(static_cast<std::size_t>(data_bytes), 0U);
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(reinterpret_cast<const char *>(header.data()), static_cast<std::streamsize>(header.size()));
    stream.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!stream) {
        throw std::runtime_error("failed to write test weights");
    }
}

} // namespace

TEST(EngineWeights, LoadsCompleteSyntheticV2AndConfig) {
    TempFile file("complete", ".ffweights");
    SyntheticSpec spec;
    spec.keys = expected_keys();
    spec.config = default_config_blob(false);
    write_ffw1(file.path, spec);
    WeightStore store(file.path.string(), torch::Device(torch::kCPU));
    EXPECT_EQ(store.size(), 466U);
    EXPECT_FALSE(store.config().camera_motion_fusion_enabled);
    EXPECT_EQ(store.config().hidden_dim, 256);
    EXPECT_EQ(store.config().context_feature_layers[0], 23);
}

TEST(EngineWeights, RejectsIncompleteCheckpoint) {
    TempFile file("incomplete", ".ffweights");
    SyntheticSpec spec;
    spec.keys = expected_keys();
    spec.keys.pop_back();
    spec.config = default_config_blob();
    write_ffw1(file.path, spec);
    EXPECT_THROW(WeightStore(file.path.string(), torch::Device(torch::kCPU)), std::runtime_error);
}

TEST(EngineWeights, RejectsUnexpectedTensor) {
    TempFile file("unexpected", ".ffweights");
    SyntheticSpec spec;
    spec.keys = expected_keys();
    spec.keys.push_back("unexpected.tensor");
    spec.config = default_config_blob();
    write_ffw1(file.path, spec);
    EXPECT_THROW(WeightStore(file.path.string(), torch::Device(torch::kCPU)), std::runtime_error);
}

TEST(EngineWeights, RejectsOverflowingDimensions) {
    TempFile file("overflow_dim", ".ffweights");
    SyntheticSpec spec;
    spec.keys = {"backbone.dinov3.vit.norm.weight"};
    spec.config = default_config_blob();
    spec.forced_dim = std::uint64_t{1} << 61U;
    write_ffw1(file.path, spec);
    EXPECT_THROW(WeightStore(file.path.string(), torch::Device(torch::kCPU)), std::runtime_error);
}

TEST(EngineWeights, RejectsOutOfBoundsOffsetWithoutWrapping) {
    TempFile file("offset_oob", ".ffweights");
    SyntheticSpec spec;
    spec.keys = expected_keys();
    spec.config = default_config_blob();
    spec.corrupt_first_offset = true;
    write_ffw1(file.path, spec);
    EXPECT_THROW(WeightStore(file.path.string(), torch::Device(torch::kCPU)), std::runtime_error);
}

TEST(EngineWeights, RejectsMisalignedOffsets) {
    TempFile file("misaligned", ".ffweights");
    SyntheticSpec spec;
    spec.keys = expected_keys();
    spec.config = default_config_blob();
    spec.misalign = true;
    write_ffw1(file.path, spec);
    EXPECT_THROW(WeightStore(file.path.string(), torch::Device(torch::kCPU)), std::runtime_error);
}

TEST(EngineWeights, RejectsInvalidConfig) {
    TempFile file("bad_config", ".ffweights");
    SyntheticSpec spec;
    spec.keys = expected_keys();
    spec.config = default_config_blob();
    // Corrupt context_dim (offset: 2 + 6 + 12 bytes) to 1.
    spec.config[20] = 1U;
    spec.config[21] = 0U;
    spec.config[22] = 0U;
    spec.config[23] = 0U;
    write_ffw1(file.path, spec);
    EXPECT_THROW(WeightStore(file.path.string(), torch::Device(torch::kCPU)), std::runtime_error);
}

TEST(EngineWeights, RejectsDuplicateTensorName) {
    TempFile file("duplicate", ".ffweights");
    SyntheticSpec spec;
    spec.keys = expected_keys();
    spec.config = default_config_blob();
    spec.duplicate_first = true;
    write_ffw1(file.path, spec);
    EXPECT_THROW(WeightStore(file.path.string(), torch::Device(torch::kCPU)), std::runtime_error);
}

TEST(EngineWeights, RejectsOverlappingTensorRegions) {
    TempFile file("overlap", ".ffweights");
    SyntheticSpec spec;
    spec.keys = expected_keys();
    spec.config = default_config_blob();
    spec.overlap_first_two = true;
    write_ffw1(file.path, spec);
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
    TempFile file("api", ".ffweights");
    SyntheticSpec spec;
    spec.keys = expected_keys();
    spec.config = default_config_blob();
    write_ffw1(file.path, spec);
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
    TempFile file("api_intr", ".ffweights");
    SyntheticSpec spec;
    spec.keys = expected_keys();
    spec.config = default_config_blob();
    write_ffw1(file.path, spec);
    auto model = foundationflow::FoundationFlow::from_pretrained(file.path.string(), "cpu");
    const cv::Mat image(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
    const cv::Mat depth(64, 64, CV_32FC1, cv::Scalar(1.0F));
    const Intrinsics bad{0.0F, 100.0F, 32.0F, 32.0F};
    EXPECT_THROW((void)model->predict(image, image, depth, depth, bad), std::invalid_argument);
}
