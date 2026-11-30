// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include <tt_stl/span.hpp>

#include "tensor_generated.h"

#include "tensor/flatbuffer/tensor_file_layout.hpp"

#include "ttnn/tensor/types.hpp"
#include "ttnn/tensor/tensor_spec.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn {

// Converts FlatBuffer tensor to Tensor object, using inline file storage to offset into `tensor_data`.
// The data is provided in `tensor_data` and `memory_pin` to load the tensor data lazily.
//
// Only inline file storage (data stored in same file) is currently supported.
Tensor from_flatbuffer(
    const ttnn::flatbuffer::Tensor* fb_tensor,
    ttsl::Span<std::byte> tensor_data,
    const tt::tt_metal::MemoryPin& memory_pin);

// Where one shard's bytes sit in the file's data section.
struct FlatbufferShardExtent {
    uint64_t offset = 0;
    uint64_t size = 0;
};

// Returns the host buffer holding the bytes of the shard with the given index and extent.
using FlatbufferShardLoader = std::function<tt::tt_metal::HostBuffer(size_t, const FlatbufferShardExtent&)>;

// The extent of every shard in `fb_tensor`, checked to lie within a data section of `data_size` bytes.
std::vector<FlatbufferShardExtent> shard_extents(const ttnn::flatbuffer::Tensor* fb_tensor, uint64_t data_size);

// Like the overload above, but each shard's bytes come from `load_shard` instead of a view into one buffer.
Tensor from_flatbuffer(
    const ttnn::flatbuffer::Tensor* fb_tensor, uint64_t data_size, const FlatbufferShardLoader& load_shard);

// Wraps `size_bytes` of `data` in a host buffer typed for `spec`'s data type, kept alive by `memory_pin`.
tt::tt_metal::HostBuffer create_host_buffer_from_bytes(
    uint64_t size_bytes,
    const tt::tt_metal::TensorSpec& spec,
    ttsl::Span<std::byte> data,
    const tt::tt_metal::MemoryPin& memory_pin);

// Converts Tensor object to FlatBuffer representation, writing the serialized flatbuffer object to `builder` and
// recording tensor buffers that need to be serialized in-order to `buffers` vector, each with the offset it must
// be written at. Replicated buffers are deduplicated, so that the number of copies that need to be written out
// from `buffers` is minimized.
//
// The shards are checked against the tensor topology first (verify_shards_match_topology); a caller that has run that
// check on `tensor` already passes `verify_shards = false`.
//
// Only inline file storage (data stored in the same file) is currently supported.
flatbuffers::Offset<ttnn::flatbuffer::Tensor> to_flatbuffer(
    const Tensor& tensor,
    flatbuffers::FlatBufferBuilder& builder,
    std::vector<SerializedTensorBuffer>& buffers,
    bool verify_shards = true);

}  // namespace ttnn
