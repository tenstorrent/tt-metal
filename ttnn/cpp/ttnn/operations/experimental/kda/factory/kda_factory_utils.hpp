// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <initializer_list>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim::kda_factory_detail {

void check_allocated_device_tensor(const Tensor& tensor, std::string_view operation_name, std::string_view tensor_name);
void check_layout(
    const Tensor& tensor,
    tt::tt_metal::Layout required_layout,
    std::string_view operation_name,
    std::string_view tensor_name);
void check_dtype(
    const Tensor& tensor,
    tt::tt_metal::DataType required_dtype,
    std::string_view operation_name,
    std::string_view tensor_name);
void check_dtype_in(
    const Tensor& tensor,
    std::span<const tt::tt_metal::DataType> accepted_dtypes,
    std::string_view accepted_dtype_names,
    std::string_view operation_name,
    std::string_view tensor_name);
void check_matching_dtype(
    const Tensor& lhs, const Tensor& rhs, std::string_view operation_name, std::string_view tensor_group_name);
void check_same_device(
    const Tensor& reference, const Tensor& candidate, std::string_view operation_name, std::string_view candidate_name);
void check_interleaved(const Tensor& tensor, std::string_view operation_name, std::string_view tensor_name);
void check_standard_32x32_tile(const Tensor& tensor, std::string_view operation_name, std::string_view tensor_name);
void check_unpadded_shape(const Tensor& tensor, std::string_view operation_name, std::string_view tensor_name);
void check_device_scalar(
    const Tensor& reference, const Tensor& scalar, std::string_view operation_name, std::string_view scalar_name);
// A cached program refreshes each buffer argument through its own binding on a program-cache hit; one buffer passed as
// two arguments leaves the bindings ambiguous, and the cached program would keep reading and writing the first call's
// buffers. Absent optional tensors are passed as nullptr and skipped.
// A program-cache hit matches every spec the miss validated, but not where the tensors live: each input, absent
// optional ones passed as nullptr, must be allocated on the reference's mesh.
void check_allocated_on_device(
    const Tensor& reference,
    std::initializer_list<std::pair<const Tensor*, std::string_view>> tensors,
    std::string_view operation_name);

void check_distinct_buffers(
    std::initializer_list<std::pair<const Tensor*, std::string_view>> tensors, std::string_view operation_name);
void check_actual_start(const Tensor& reference, const Tensor& actual_start, std::string_view operation_name);
void check_output_interleaved(const tt::tt_metal::MemoryConfig& memory_config, std::string_view operation_name);

// A state slab `[entries, ...]` addressed at entry `index * scale + offset`, `index` being the replicated UINT32
// `slab_index` scalar read on device (a captured trace follows it). The kernels take {slab, limit, scale, offset},
// index < limit <=> entry < entries; without a slab {0, 1, 1, 0}, entry 0.
std::array<uint32_t, 4> slab_kernel_args(const Tensor* slab, uint32_t scale, uint32_t offset);
// An allocated DRAM slab (any layout: kernels use its TensorAccessor), and a slab_index scalar and entry for it.
void check_slab_index(
    const Tensor& reference,
    const Tensor& slab,
    const Tensor& slab_index,
    uint32_t scale,
    uint32_t offset,
    std::string_view operation_name);
void check_compute_config(const DeviceComputeKernelConfig& config, std::string_view operation_name);
// Kernels that form FP32 values in DST need a 32-bit DST; `reason` says what the operation forms there.
void check_fp32_dest_acc(
    const DeviceComputeKernelConfig& config, std::string_view operation_name, std::string_view reason);

// Affine summaries are one tensor [S, N, K, K+V] holding K rows of [E | B] (E = A - I) per transform: slot 0 holds head
// transforms and slot 1, when present, tail transforms. Kernels address it by page through TensorAccessor.
struct PackedSummaryShape {
    uint32_t slots;
    uint32_t transforms;
    uint32_t key_dim;
    uint32_t value_dim;
};
// Interleaved, height-sharded and ND-sharded placements are accepted.
void check_summary_memory_layout(
    const tt::tt_metal::MemoryConfig& memory_config, std::string_view operation_name, std::string_view tensor_name);
PackedSummaryShape check_packed_summaries(const Tensor& summaries, std::string_view operation_name);

struct KdaPrepWorkDist {
    std::vector<tt::tt_metal::CoreCoord> cores;
    std::vector<uint32_t> wi_start;
    std::vector<uint32_t> wi_count;
    tt::tt_metal::CoreRangeSet core_set;
};

// Row-major over the grid, skipping `excluded` (a core another kernel of the program occupies).
KdaPrepWorkDist distribute_prep(
    tt::tt_metal::CoreCoord grid,
    uint32_t total,
    uint32_t core_cap,
    std::optional<tt::tt_metal::CoreCoord> excluded = std::nullopt);

// One core per (head, value block). A head's state columns evolve independently, so its value tiles are split
// across as many cores as fit. A head's blocks share one grid column or one grid row (heads may mix the two when
// neither alone fits the split) so value block 0 can multicast the value-independent inputs to the rest.
struct ValueBlockDistribution {
    std::vector<tt::tt_metal::CoreCoord> cores;
    std::vector<uint32_t> head;
    std::vector<uint32_t> value_block;
    uint32_t value_blocks = 1;
    uint32_t value_tiles_per_core = 1;
    tt::tt_metal::CoreRangeSet core_set;
};

ValueBlockDistribution distribute_value_blocks(
    tt::tt_metal::CoreCoord grid, uint32_t batch_heads, uint32_t value_tiles);

// The physical segment (one column, or one row) a core's value-block multicast addresses, ordered for NoC 0: value
// block 0 (the sender) gets its siblings' segment, every other block gets the sender. All zero when a head has one
// block.
struct ValueBlockPeers {
    uint32_t x0 = 0;
    uint32_t y0 = 0;
    uint32_t x1 = 0;
    uint32_t y1 = 0;
};

template <typename Device>
ValueBlockPeers value_block_peers(const Device& device, const ValueBlockDistribution& distribution, uint32_t index) {
    if (distribution.value_blocks == 1) {
        return {};
    }
    const uint32_t value_block = distribution.value_block[index];
    const uint32_t sender_index = index - value_block;
    const auto first =
        device.worker_core_from_logical_core(distribution.cores[value_block == 0 ? sender_index + 1 : sender_index]);
    const auto last =
        device.worker_core_from_logical_core(distribution.cores[sender_index + distribution.value_blocks - 1]);
    return {
        static_cast<uint32_t>(first.x),
        static_cast<uint32_t>(first.y),
        static_cast<uint32_t>(last.x),
        static_cast<uint32_t>(last.y)};
}

// Descriptor-factory helpers of the KDA generic-program ops.
// The cores, merged into rectangles (which dispatch writes in one multicast each).
tt::tt_metal::CoreRangeSet merged_core_set(std::span<const tt::tt_metal::CoreCoord> cores);
// Whether the set holds exactly these cores.
bool same_cores(const tt::tt_metal::CoreRangeSet& set, std::span<const tt::tt_metal::CoreCoord> cores);
// The cores a height-sharded tensor's shards are on, shard by shard.
std::vector<tt::tt_metal::CoreCoord> shard_cores(const Tensor& tensor);
tt::tt_metal::CBDescriptor cb_descriptor(
    uint32_t index, uint32_t pages, uint32_t page_size, tt::DataFormat format, const tt::tt_metal::CoreRangeSet& cores);
// The compute kernel's hardware settings; check_compute_config rejects the packer_l1_acc the descriptor cannot carry.
tt::tt_metal::ComputeConfigDescriptor compute_config_descriptor(
    tt::ARCH arch, const DeviceComputeKernelConfig& compute_kernel_config);

}  // namespace ttnn::experimental::prim::kda_factory_detail
