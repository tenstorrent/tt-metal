// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/access_validity.h"
#include "internal/tensor/const.h"
#include "internal/tensor/page_coord.h"

namespace tensor_accessor {

// How a sharded tensor's pages are split into shards and spread over banks, as TensorAccessor maps them.
// Invariant: rank <= MAX_RANK, and every shape dim is nonzero.
struct ShardDistribution {
    uint32_t rank = 0;
    uint32_t num_banks = 0;
    // Shards are packed into banks in contiguous runs (true) or spread round-robin across banks (false).
    bool is_shard_contiguous = false;
    uint32_t tensor_shape_in_pages[MAX_RANK] = {};
    uint32_t shard_shape_in_pages[MAX_RANK] = {};
};

// The shard grid of a sharded tensor, the same on every node.
// Invariant: every field after `distribution` is derived from `distribution`.
struct ShardGeometry {
    ShardDistribution distribution;
    // The number of shards along each dim.
    uint32_t shard_grid[MAX_RANK] = {};
    // The number of pages in one shard.
    uint32_t shard_volume = 0;
    uint32_t num_shards = 0;
    // Some shards are partial: their pages past the tensor's edge are padding.
    bool has_partial_shards = false;
};

// Returns the shard geometry of a sharded tensor distributed as `distribution`.
constexpr ShardGeometry make_shard_geometry(const ShardDistribution& distribution) {
    ShardGeometry geometry{distribution};
    geometry.shard_volume = 1;
    geometry.num_shards = 1;
    for (uint32_t i = 0; i < distribution.rank; ++i) {
        const uint32_t tensor_dim = distribution.tensor_shape_in_pages[i];
        const uint32_t shard_dim = distribution.shard_shape_in_pages[i];
        geometry.shard_grid[i] = (tensor_dim + shard_dim - 1) / shard_dim;
        geometry.shard_volume *= shard_dim;
        geometry.num_shards *= geometry.shard_grid[i];
        geometry.has_partial_shards = geometry.has_partial_shards || tensor_dim % shard_dim != 0;
    }
    return geometry;
}

// Which pages of one node's L1 region hold tensor data. Plain data, so that an LLK operand can carry a copy.
// Invariant: when has_gaps is set, the node's slot s holds shard first_shard_id + s * shard_id_stride of `geometry`.
struct LtaLayout {
    // No page at or past this local page holds tensor data.
    uint32_t num_valid_pages = 0;
    // Some pages before num_valid_pages are padding of partial shards. The fields below are used only when set.
    bool has_gaps = false;
    uint32_t first_shard_id = 0;
    uint32_t shard_id_stride = 0;
    ShardGeometry geometry{};
};

// Returns the layout of the L1 region of the node with bank `bank_index` of a sharded tensor with shard geometry
// `geometry`; bank_index is kNoBankIndex, or any value past the last bank, for a node that holds no bank.
constexpr LtaLayout make_sharded_lta_layout(const ShardGeometry& geometry, uint32_t bank_index) {
    const ShardDistribution& distribution = geometry.distribution;
    if (bank_index >= distribution.num_banks) {
        return LtaLayout{};
    }
    uint32_t first_shard_id = bank_index;
    uint32_t shard_id_stride = distribution.num_banks;
    uint32_t num_local_shards = 0;
    if (distribution.is_shard_contiguous) {
        const uint32_t shards_per_bank = geometry.num_shards / distribution.num_banks;
        first_shard_id = bank_index * shards_per_bank;
        shard_id_stride = 1;
        num_local_shards = shards_per_bank;
    } else if (bank_index < geometry.num_shards) {
        num_local_shards = (geometry.num_shards - bank_index + distribution.num_banks - 1) / distribution.num_banks;
    }
    return LtaLayout{
        num_local_shards * geometry.shard_volume,
        geometry.has_partial_shards,
        first_shard_id,
        shard_id_stride,
        geometry,
    };
}

// Returns the layout of a node's L1 region of an interleaved tensor whose first `num_valid_pages` local pages hold
// data.
constexpr LtaLayout make_interleaved_lta_layout(uint32_t num_valid_pages) { return LtaLayout{num_valid_pages}; }

// Returns whether page `local_page` of a node's L1 region with layout `layout` holds tensor data.
// A page holds no tensor data when it is padding of a partial shard, when its shard is past the last shard, or, for an
// interleaved tensor, when it is past the bank's last page.
constexpr bool is_local_page_valid(const LtaLayout& layout, uint32_t local_page) {
    if (local_page >= layout.num_valid_pages) {
        return false;
    }
    if (!layout.has_gaps) {
        return true;
    }
    const ShardGeometry& geometry = layout.geometry;
    const ShardDistribution& distribution = geometry.distribution;
    const uint32_t shard_id = layout.first_shard_id + (local_page / geometry.shard_volume) * layout.shard_id_stride;
    uint32_t shard_coord[MAX_RANK] = {};
    uint32_t local_coord[MAX_RANK] = {};
    uint32_t global_coord[MAX_RANK] = {};
    detail::unflatten_row_major(shard_id, geometry.shard_grid, distribution.rank, shard_coord);
    detail::unflatten_row_major(
        local_page % geometry.shard_volume, distribution.shard_shape_in_pages, distribution.rank, local_coord);
    return detail::shard_page_in_tensor(
        distribution.rank,
        shard_coord,
        local_coord,
        distribution.shard_shape_in_pages,
        distribution.tensor_shape_in_pages,
        global_coord);
}

namespace detail {

// Returns whether every page of a node's L1 region with layout `layout` and pages of `page_size` bytes, from the page
// that holds byte `first_byte` to the page that holds byte `last_byte`, holds tensor data.
constexpr bool are_local_byte_pages_valid(
    const LtaLayout& layout, uint32_t page_size, uint32_t first_byte, uint32_t last_byte) {
    const uint32_t first_page = first_byte / page_size;
    const uint32_t last_page = last_byte / page_size;
    if (last_page >= layout.num_valid_pages) {
        return false;
    }
    if (!layout.has_gaps) {
        return true;
    }
    for (uint32_t page = first_page; page <= last_page; ++page) {
        if (!is_local_page_valid(layout, page)) {
            return false;
        }
    }
    return true;
}

}  // namespace detail

// Returns whether every page of a node's L1 region with layout `layout` and pages of `page_size` bytes that the
// `num_bytes` bytes at `byte_offset` touch holds tensor data. An empty range touches no page.
constexpr bool are_local_bytes_valid(
    const LtaLayout& layout, uint32_t page_size, uint32_t byte_offset, uint32_t num_bytes) {
    if (num_bytes == 0) {
        return true;
    }
    // The range's last byte must be addressable.
    if (num_bytes - 1 > 0xFFFFFFFFu - byte_offset) {
        return false;
    }
    return detail::are_local_byte_pages_valid(layout, page_size, byte_offset, byte_offset + (num_bytes - 1));
}

// Returns whether every page of a node's L1 region with layout `layout` and pages of `page_size` bytes that the
// `num_bytes` bytes at `byte_offset` touch holds tensor data. An empty range is Valid. A range whose last byte is past
// the end of the address space is Invalid: no page there holds tensor data.
constexpr AccessValidity check_local_bytes(
    const LtaLayout& layout, uint32_t page_size, uint64_t byte_offset, uint64_t num_bytes) {
    if (num_bytes == 0) {
        return AccessValidity::Valid;
    }
    if (byte_offset > 0xFFFFFFFFu || num_bytes - 1 > 0xFFFFFFFFu - byte_offset) {
        return AccessValidity::Invalid;
    }
    return detail::are_local_byte_pages_valid(
               layout,
               page_size,
               static_cast<uint32_t>(byte_offset),
               static_cast<uint32_t>(byte_offset + (num_bytes - 1)))
               ? AccessValidity::Valid
               : AccessValidity::Invalid;
}

}  // namespace tensor_accessor
