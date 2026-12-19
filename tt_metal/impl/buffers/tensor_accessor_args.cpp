// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include <limits>

#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>

namespace tt::tt_metal {

namespace {
constexpr size_t kMaxNumDimensions = 8;

namespace CMAKE_UNIQUE_NAMESPACE {
void append_sharded_args(
    const Buffer& buffer, tensor_accessor::ArgsConfig args_config, std::vector<uint32_t>& args, bool is_runtime) {
    TT_FATAL(buffer.buffer_distribution_spec(), "Buffer must have a buffer distribution spec");

    const auto& buffer_distribution_spec = buffer.buffer_distribution_spec().value();
    const auto& tensor_shape = buffer_distribution_spec.tensor_shape_in_pages();
    const auto& shard_shape = buffer_distribution_spec.shard_shape_in_pages();
    const auto& bank_coords = buffer_distribution_spec.cores();

    auto add_layout_flags = is_runtime && args_config.test(tensor_accessor::ArgConfig::RuntimeIsDram);
    auto add_rank = args_config.test(tensor_accessor::ArgConfig::RuntimeRank) == is_runtime;
    auto add_num_banks = args_config.test(tensor_accessor::ArgConfig::RuntimeNumBanks) == is_runtime;
    auto add_tensor_shape = args_config.test(tensor_accessor::ArgConfig::RuntimeTensorShape) == is_runtime;
    auto add_shard_shape = args_config.test(tensor_accessor::ArgConfig::RuntimeShardShape) == is_runtime;
    auto add_bank_coords = args_config.test(tensor_accessor::ArgConfig::RuntimeBankCoords) == is_runtime;

    size_t rank = tensor_shape.size();
    size_t n_banks = bank_coords.size();
    TT_FATAL(rank <= kMaxNumDimensions, "Rank must be less than or equal to {}", kMaxNumDimensions);

    size_t n_args = add_layout_flags + add_rank + add_num_banks + (rank * add_tensor_shape) +
                    (rank * add_shard_shape) + (n_banks * add_bank_coords);
    if (!is_runtime) {
        n_args += 2;  // +1 for args_config, +1 for aligned_page_size
    }
    args.reserve(args.size() + n_args);

    if (!is_runtime) {
        args.push_back(args_config.raw());
        auto aligned_page_size = buffer.aligned_page_size();
        TT_FATAL(
            aligned_page_size <= std::numeric_limits<uint32_t>::max(),
            "Aligned page size {} exceeds uint32_t max {}",
            aligned_page_size,
            std::numeric_limits<uint32_t>::max());
        args.push_back(static_cast<uint32_t>(aligned_page_size));
    } else if (add_layout_flags) {
        args.push_back(tensor_accessor::pack_runtime_layout_flags(/*is_sharded=*/true, buffer.is_dram()));
    }

    if (add_rank) {
        args.push_back(rank);
    }
    if (add_num_banks) {
        // The num_banks word (compile-time or runtime) carries the shard-contiguous flag in its top bit, so the
        // distribution strategy needs no extra arg/slot and no ArgConfig bit. pack/unpack (arg_config.hpp) are the
        // single source of truth for this layout.
        const bool pack_shard_contiguous =
            buffer_distribution_spec.shard_distribution_strategy() == ShardDistributionStrategy::CONTIGUOUS_1D;
        TT_FATAL(
            n_banks < tensor_accessor::ShardContiguousBit,
            "num_banks {} is too large to pack the shard-contiguous flag",
            n_banks);
        args.push_back(tensor_accessor::pack_num_banks(static_cast<uint32_t>(n_banks), pack_shard_contiguous));
    }
    if (add_tensor_shape) {
        args.insert(args.end(), tensor_shape.cbegin(), tensor_shape.cend());
    }
    if (add_shard_shape) {
        args.insert(args.end(), shard_shape.cbegin(), shard_shape.cend());
    }

    if (add_bank_coords) {
        auto* device = buffer.device();
        auto bank_type = buffer.core_type();
        // Each coordinate is packed into 8 bits; a larger one would be silently truncated to another bank's coordinate.
        auto check_coord = [](const NodeCoord& coord) {
            TT_FATAL(coord.x <= 0xFF && coord.y <= 0xFF, "Bank coordinate {} does not fit into 8 bits", coord);
            return coord;
        };
        for (size_t i = 0; i < n_banks; i += 2) {
            // We don't virtualize DRAM coord, since we need logical x coord == bank_id to calculate the address
            const auto coord1 = check_coord(
                buffer.is_dram() ? bank_coords[i] : device->virtual_core_from_logical_core(bank_coords[i], bank_type));

            if (i + 1 < n_banks) {
                // Pack two coordinates into one uint32_t if we have a pair
                const auto coord2 = check_coord(
                    buffer.is_dram() ? bank_coords[i + 1]
                                     : device->virtual_core_from_logical_core(bank_coords[i + 1], bank_type));
                args.push_back(
                    ((coord2.x & 0xFF) << 24) | ((coord2.y & 0xFF) << 16) | ((coord1.x & 0xFF) << 8) |
                    (coord1.y & 0xFF));
            } else {
                // Handle odd number of coordinates by setting the second coordinate to zero
                args.push_back(((coord1.x & 0xFF) << 8) | (coord1.y & 0xFF));
            }
        }
    }
}

void append_interleaved_args(
    const Buffer* buffer, tensor_accessor::ArgsConfig args_config, std::vector<uint32_t>& args, bool is_runtime) {
    if (!is_runtime) {
        args.push_back(args_config.raw());
    } else if (args_config.test(tensor_accessor::ArgConfig::RuntimeIsDram)) {
        args.push_back(
            tensor_accessor::pack_runtime_layout_flags(/*is_sharded=*/false, buffer ? buffer->is_dram() : false));
    }
    // The aligned page size goes to exactly one of the two vectors: the compile-time args, or the common runtime args
    // under RuntimePageSize.
    if (args_config.test(tensor_accessor::ArgConfig::RuntimePageSize) != is_runtime) {
        return;
    }
    auto aligned_page_size = buffer ? buffer->aligned_page_size() : 0;
    TT_FATAL(
        aligned_page_size <= std::numeric_limits<uint32_t>::max(),
        "Aligned page size {} exceeds uint32_t max {}",
        aligned_page_size,
        std::numeric_limits<uint32_t>::max());
    args.push_back(static_cast<uint32_t>(aligned_page_size));
}
}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

TensorAccessorArgs::TensorAccessorArgs(const Buffer& buffer, tensor_accessor::ArgsConfig args_config) :
    buffer_(&buffer), args_config_(args_config) {
    update_args_config();
}

TensorAccessorArgs::TensorAccessorArgs(const Buffer* buffer, tensor_accessor::ArgsConfig args_config) :
    buffer_(buffer), args_config_(args_config) {
    update_args_config();
}
TensorAccessorArgs::TensorAccessorArgs(const std::shared_ptr<Buffer>& buffer, tensor_accessor::ArgsConfig args_config) :
    TensorAccessorArgs(buffer.get(), args_config) {}

TensorAccessorArgs::TensorAccessorArgs(const distributed::MeshBuffer& buffer, tensor_accessor::ArgsConfig args_config) :
    buffer_(buffer.get_reference_buffer()), args_config_(args_config) {
    update_args_config();
}

TensorAccessorArgs::TensorAccessorArgs(const distributed::MeshBuffer* buffer, tensor_accessor::ArgsConfig args_config) :
    buffer_(buffer ? buffer->get_reference_buffer() : nullptr), args_config_(args_config) {
    update_args_config();
}

TensorAccessorArgs::TensorAccessorArgs(
    const std::shared_ptr<distributed::MeshBuffer>& buffer, tensor_accessor::ArgsConfig args_config) :
    TensorAccessorArgs(buffer.get(), args_config) {}

TensorAccessorArgs::TensorAccessorArgs(const MeshTensor& tensor, tensor_accessor::ArgsConfig args_config) :
    TensorAccessorArgs(tensor.mesh_buffer(), args_config) {}

TensorAccessorArgs::TensorAccessorArgs(
    ttsl::optional_reference<const MeshTensor> tensor, tensor_accessor::ArgsConfig args_config) :
    buffer_(tensor ? tensor->mesh_buffer().get_reference_buffer() : nullptr), args_config_(args_config) {
    update_args_config();
}

TensorAccessorArgs TensorAccessorArgs::create_dram_interleaved() {
    TensorAccessorArgs args;
    args.args_config_ = tensor_accessor::ArgConfig::IsDram;
    return args;
}

TensorAccessorArgs TensorAccessorArgs::create_l1_interleaved() { return TensorAccessorArgs(); }

void TensorAccessorArgs::update_args_config() {
    if (!buffer_) {
        args_config_ = tensor_accessor::ArgConfig::None;
        return;
    }
    // A TensorAccessor addresses every node at one base address, which a per-core allocated buffer doesn't have.
    TT_FATAL(
        !experimental::per_core_allocation::is_per_core_allocation(*buffer_),
        "A per-core allocated buffer cannot build a TensorAccessor: each node knows only its own address. "
        "Use a per-node tensor binding with LocalTensorAccessor instead.");

    if (buffer_->buffer_distribution_spec().has_value()) {
        args_config_.set(tensor_accessor::ArgConfig::Sharded);
        // Reject it on the host: the device-side TensorAccessorArgs rejects it only when the kernel is compiled, with
        // an error that doesn't name the buffer.
        TT_FATAL(
            !args_config_.test(tensor_accessor::ArgConfig::RuntimePageSize),
            "RuntimePageSize is not supported for a sharded buffer");
        TT_FATAL(
            !args_config_.test(tensor_accessor::ArgConfig::RuntimeIsDram),
            "RuntimeIsDram is not supported for a sharded buffer");
    } else {
        // An interleaved buffer can take only its page size and/or DRAM/L1 flag at runtime.
        args_config_ = (args_config_ & tensor_accessor::ArgConfig::RuntimePageSize) |
                       (args_config_ & tensor_accessor::ArgConfig::RuntimeIsDram);
    }
    if (!args_config_.test(tensor_accessor::ArgConfig::RuntimeIsDram)) {
        args_config_.set(tensor_accessor::ArgConfig::IsDram, buffer_->is_dram());
    }

    if (args_config_.test(tensor_accessor::ArgConfig::RuntimeRank)) {
        TT_FATAL(
            args_config_.test(tensor_accessor::ArgConfig::RuntimeTensorShape) &&
                args_config_.test(tensor_accessor::ArgConfig::RuntimeShardShape),
            "If rank is runtime, tensor_shape and shard_shape must also be runtime");
    }
    if (args_config_.test(tensor_accessor::ArgConfig::RuntimeNumBanks)) {
        TT_FATAL(
            args_config_.test(tensor_accessor::ArgConfig::RuntimeBankCoords),
            "If num_banks is runtime, bank_coords must also be runtime");
    }
}

void TensorAccessorArgs::append_to(
    std::vector<uint32_t>& compile_time_args, std::vector<uint32_t>& common_runtime_args) const {
    if (args_config_.test(tensor_accessor::ArgConfig::Sharded)) {
        CMAKE_UNIQUE_NAMESPACE::append_sharded_args(*buffer_, args_config_, compile_time_args, /* is_runtime */ false);
        CMAKE_UNIQUE_NAMESPACE::append_sharded_args(*buffer_, args_config_, common_runtime_args, /* is_runtime */ true);
    } else {
        CMAKE_UNIQUE_NAMESPACE::append_interleaved_args(
            buffer_, args_config_, compile_time_args, /* is_runtime */ false);
        CMAKE_UNIQUE_NAMESPACE::append_interleaved_args(
            buffer_, args_config_, common_runtime_args, /* is_runtime */ true);
    }
}

void TensorAccessorArgs::append_to(std::vector<uint32_t>& compile_time_args) const {
    TT_FATAL(
        (args_config_ & tensor_accessor::ArgConfig::Runtime).raw() == 0,
        "Common runtime arguments are required for ArgsConfig {}",
        args_config_.raw());
    if (args_config_.test(tensor_accessor::ArgConfig::Sharded)) {
        CMAKE_UNIQUE_NAMESPACE::append_sharded_args(*buffer_, args_config_, compile_time_args, /* is_runtime */ false);
    } else {
        CMAKE_UNIQUE_NAMESPACE::append_interleaved_args(
            buffer_, args_config_, compile_time_args, /* is_runtime */ false);
    }
}

std::vector<uint32_t> TensorAccessorArgs::get_compile_time_args() const {
    std::vector<uint32_t> compile_time_args;
    if (args_config_.test(tensor_accessor::ArgConfig::Sharded)) {
        CMAKE_UNIQUE_NAMESPACE::append_sharded_args(*buffer_, args_config_, compile_time_args, /* is_runtime */ false);
    } else {
        CMAKE_UNIQUE_NAMESPACE::append_interleaved_args(
            buffer_, args_config_, compile_time_args, /* is_runtime */ false);
    }
    return compile_time_args;
}

std::vector<uint32_t> TensorAccessorArgs::get_common_runtime_args() const {
    std::vector<uint32_t> common_runtime_args;
    if (args_config_.test(tensor_accessor::ArgConfig::Sharded)) {
        CMAKE_UNIQUE_NAMESPACE::append_sharded_args(*buffer_, args_config_, common_runtime_args, /* is_runtime */ true);
    } else {
        CMAKE_UNIQUE_NAMESPACE::append_interleaved_args(
            buffer_, args_config_, common_runtime_args, /* is_runtime */ true);
    }
    return common_runtime_args;
}

}  // namespace tt::tt_metal
