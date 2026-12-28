#include "engine_internal.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace foundationflow::internal {
namespace {

std::uint16_t read_u16(const std::vector<std::uint8_t> &data, std::size_t &offset) {
    if (offset + 2U > data.size()) {
        throw std::runtime_error("FFW1 truncated header (u16)");
    }
    std::uint16_t value = 0;
    std::memcpy(&value, data.data() + offset, sizeof(value));
    offset += 2U;
    return value;
}

std::uint32_t read_u32(const std::vector<std::uint8_t> &data, std::size_t &offset) {
    if (offset + 4U > data.size()) {
        throw std::runtime_error("FFW1 truncated header (u32)");
    }
    std::uint32_t value = 0;
    std::memcpy(&value, data.data() + offset, sizeof(value));
    offset += 4U;
    return value;
}

std::uint64_t read_u64(const std::vector<std::uint8_t> &data, std::size_t &offset) {
    if (offset + 8U > data.size()) {
        throw std::runtime_error("FFW1 truncated header (u64)");
    }
    std::uint64_t value = 0;
    std::memcpy(&value, data.data() + offset, sizeof(value));
    offset += 8U;
    return value;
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
    if (version != 1U || reserved != 0U) {
        throw std::runtime_error("unsupported FFW1 version/reserved field in " + path);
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
        if (offset + name_len > data.size()) {
            throw std::runtime_error("FFW1 truncated tensor name");
        }
        std::string name(reinterpret_cast<const char *>(data.data() + offset), name_len);
        offset += name_len;
        if (offset + 2U > data.size()) {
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
            shape.push_back(static_cast<std::int64_t>(read_u64(data, offset)));
        }
        const std::uint64_t rel_offset = read_u64(data, offset);
        const std::uint64_t nbytes = read_u64(data, offset);
        entries.push_back(Entry{std::move(name), std::move(shape), rel_offset, nbytes});
    }
    const std::size_t data_start = (offset + 63U) & ~std::size_t{63U};
    if (data_start > data.size()) {
        throw std::runtime_error("FFW1 data start beyond file size");
    }

    buffer_ = std::move(buffer);
    tensors_.reserve(entries.size());
    for (const Entry &entry : entries) {
        std::int64_t expected = 1;
        for (const std::int64_t dim : entry.shape) {
            expected *= dim;
        }
        const auto expected_bytes = static_cast<std::uint64_t>(expected) * sizeof(float);
        if (expected_bytes != entry.nbytes || data_start + entry.rel_offset + entry.nbytes > data.size()) {
            throw std::runtime_error("FFW1 invalid tensor extent for " + entry.name);
        }
        auto *ptr = reinterpret_cast<float *>(buffer_->data() + data_start + entry.rel_offset);
        torch::Tensor tensor = torch::from_blob(ptr, entry.shape, torch::TensorOptions().dtype(torch::kFloat32));
        if (!device.is_cpu()) {
            tensor = tensor.to(device);
        }
        tensors_.emplace(entry.name, std::move(tensor));
    }
}

const torch::Tensor &WeightStore::get(const std::string &name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("missing weight tensor: " + name);
    }
    return it->second;
}

bool WeightStore::has(const std::string &name) const {
    return tensors_.find(name) != tensors_.end();
}

std::size_t WeightStore::size() const {
    return tensors_.size();
}

} // namespace foundationflow::internal
