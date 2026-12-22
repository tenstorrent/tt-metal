// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <internal/disaggregation/cache_tensor_layout_spec.hpp>

#include <map>
#include <mutex>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt_stl/assert.hpp>
#include <tt-umd/soc_arch_descriptor.hpp>

#include "llrt/hal.hpp"

namespace tt::tt_metal::internal::disaggregation {

using tt::constants::TILE_HEIGHT;
using tt::constants::TILE_WIDTH;

namespace {

// NOC-local DRAM bank order: a flash-op / migration locality CHOICE (blaze's OPTIMAL_DRAM_BANK_ORDER),
// NOT an arch fact the SoC descriptor exposes — so it is defined here (the one place), keyed by arch.
inline constexpr std::array<uint32_t, 8> kBlackholeOptimalDramBankOrder = {1, 3, 2, 0, 5, 7, 6, 4};

// The NdShardSpec shard_shape, aligned to the tensor's logical rank. The addresser reads the
// intra-device layout (seq granule, feature width) off this instead of bespoke spec fields.
const Shape& shard_shape_of(const TensorSpec& tensor) {
    const auto& nd = tensor.memory_config().nd_shard_spec();
    TT_FATAL(nd.has_value(), "KvLayoutSpec.tensor must be ND-sharded (its shard spec carries the layout)");
    return nd->shard_shape;
}

}  // namespace

std::optional<uint32_t> KvLayoutSpec::sequence_axis() const {
    if (!has_sequence()) {
        return std::nullopt;
    }
    const auto& shape = tensor.logical_shape();
    const Shape& shard = shard_shape_of(tensor);
    const uint32_t rank = static_cast<uint32_t>(shape.rank());
    // The sequence axis is the one the allocation chops into many DRAM token blocks: a non-feature
    // axis (feature axes are full-width, `shard[i] == shape[i]`) whose shard granule is smaller than
    // its extent. A TILE tensor pages at TILE_WIDTH, so its sequence axis has that granule. A
    // ROW_MAJOR tensor pages one token at a time, and its sequence shard granule is the writer's
    // choice (TILE_WIDTH for a tile-tracked cache, down to 1 for GLM 5.4's one-token-per-row FP8
    // sliding-window attention cache) — so any granule smaller than the extent qualifies here.
    //
    // Batch and head axes also have `granule < extent` (granule 1, extent > 1), so we pick the LAST
    // such axis before the feature axes: by convention the sequence sits between batch/head and the
    // feature dims, so the last non-feature chopped axis is the sequence one on every spec the TILE
    // rule used to match, while also admitting a ROW_MAJOR cache whose sequence granule is not 32.
    std::optional<uint32_t> candidate;
    for (uint32_t i = 0; i < rank; ++i) {
        const uint32_t g = static_cast<uint32_t>(shard[i]);
        const uint32_t ext = static_cast<uint32_t>(shape[i]);
        if (g == 0 || ext <= g) {
            continue;  // feature axis (granule == extent) or degenerate
        }
        if (tensor.layout() == Layout::TILE && g != TILE_WIDTH) {
            continue;  // a TILE cache only pages at the TILE_WIDTH block
        }
        candidate = i;
    }
    return candidate;
}

uint64_t feature_width(const TensorSpec& tensor) {
    const auto& shape = tensor.logical_shape();
    const Shape& shard = shard_shape_of(tensor);
    const uint32_t rank = static_cast<uint32_t>(shape.rank());
    // Feature axes are the ones whose shard granule spans the full logical extent (the seq axis is
    // tiled at the token block; batch/slot and head-shard axes have granule 1).
    uint64_t f = 1;
    for (uint32_t i = 0; i < rank; ++i) {
        if (static_cast<uint32_t>(shard[i]) == static_cast<uint32_t>(shape[i])) {
            f *= static_cast<uint64_t>(shape[i]);
        }
    }
    return f;
}

uint32_t chunk_size_bytes(const KvLayoutSpec& spec, uint32_t tokens_per_chunk) {
    const TensorSpec& tensor = spec.tensor;
    const uint64_t page_bytes = tensor.compute_page_size_bytes();
    if (tensor.layout() == Layout::ROW_MAJOR) {
        const uint64_t alignment = dram_alignment(spec.arch);
        const uint64_t aligned_page_bytes = (page_bytes + alignment - 1) / alignment * alignment;
        return static_cast<uint32_t>(tokens_per_chunk * aligned_page_bytes);
    }
    const uint64_t f = feature_width(tensor);
    return static_cast<uint32_t>((tokens_per_chunk / TILE_HEIGHT) * (f / TILE_WIDTH) * page_bytes);
}

uint32_t dram_alignment(tt::ARCH arch) {
    static std::mutex mutex;
    static std::map<tt::ARCH, uint32_t> alignments;
    const std::lock_guard<std::mutex> lock(mutex);
    auto it = alignments.find(arch);
    if (it == alignments.end()) {
        const Hal hal(
            arch,
            /*is_base_routing_fw_enabled=*/false,
            /*enable_2_erisc_mode=*/false,
            /*profiler_dram_bank_size_per_risc_bytes=*/0,
            /*enable_dram_backed_cq=*/false);
        it = alignments.emplace(arch, hal.get_alignment(HalMemType::DRAM)).first;
    }
    return it->second;
}

uint32_t num_dram_banks(tt::ARCH arch) {
    // The DRAM channel count IS an arch fact — read it from the SoC arch descriptor (the `dram:` block of
    // umd .../soc_descs/<arch>.yaml). SocArchDescriptor is host-constructible from a bare ARCH; no
    // device/cluster needed. get_dram_cores() is channel-major, so its outer size is the bank count.
    return static_cast<uint32_t>(tt::umd::SocArchDescriptor(arch).get_dram_cores().size());
}

std::span<const uint32_t> optimal_bank_order(tt::ARCH arch) {
    switch (arch) {
        case tt::ARCH::BLACKHOLE: return kBlackholeOptimalDramBankOrder;
        default: TT_THROW("optimal_bank_order: no NOC-local bank order encoded for arch {}", static_cast<int>(arch));
    }
}

}  // namespace tt::tt_metal::internal::disaggregation
