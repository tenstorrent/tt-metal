// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Paged KV pool addressing shared by every reader of an indexed KV cache.
//
// The pool holds fixed-size blocks as [pool_blocks * num_layers, heads, block_t, Wt] tiles: one batch entry per
// (physical block, layer), so one block id covers every layer of the cache. A request's logical cache is
// [max_blocks * block_t] tile rows per head; its page-table row maps logical block b to physical block row[b].
// Entries past the pool clamp to its last block, the trash block the host maps unused entries to.

#pragma once

#include <cstdint>

#include "dataflow_common.hpp"

namespace paged_kv_pool {

struct BlockMap {
    const volatile tt_l1_ptr uint32_t* row;
    uint32_t layer;
    uint32_t num_layers;
    uint32_t pool_blocks;
    uint32_t block_t;
    uint32_t heads;
    uint32_t Wt;

    uint32_t block_pages() const { return block_t * Wt; }

    // First tile of a logical block's head in the pool.
    uint32_t block_base(uint32_t logical_block, uint32_t head) const {
        const uint32_t physical = std::min(static_cast<uint32_t>(row[logical_block]), pool_blocks - 1);
        return ((physical * num_layers + layer) * heads + head) * block_pages();
    }

    // Pool page of one head's logical page (row-major tiles).
    uint32_t page(uint32_t head, uint32_t logical_page) const {
        const uint32_t pages = block_pages();
        return block_base(logical_page / pages, head) + logical_page % pages;
    }
};

// Reads the slot's page-table row into the CB and binds it to one layer.
template <typename PageTableArgs>
BlockMap read_block_map(
    Noc noc,
    uint32_t cb_id,
    uint32_t slot,
    const PageTableArgs& page_table_args,
    uint32_t page_table_addr,
    uint32_t page_table_stick_size,
    uint32_t layer,
    uint32_t num_layers,
    uint32_t pool_blocks,
    uint32_t block_t,
    uint32_t heads,
    uint32_t Wt) {
    return BlockMap{
        read_page_table_for_batch(noc, cb_id, slot, page_table_args, page_table_addr, page_table_stick_size),
        layer,
        num_layers,
        pool_blocks,
        block_t,
        heads,
        Wt};
}

// PaddedAddrGenerator over a paged pool: reads split at block edges.
template <typename ReaderType>
struct PagedAddrGenerator {
    ReaderType reader;
    BlockMap map;
    uint32_t logical_t;

    PagedAddrGenerator(const ReaderType& reader, const BlockMap& map, uint32_t logical_t) :
        reader(reader), map(map), logical_t(logical_t) {}

    // Same contract as PaddedAddrGenerator::issue_reads; slice.d0 is ignored (the map holds the slot).
    void issue_reads(
        const Slice& slice,
        uint32_t end_seq_tile,
        uint32_t dst_cb_id,
        uint32_t dst_addr,
        uint32_t outer_stride,
        uint32_t inner_stride,
        uint32_t barrier_threshold) const {
        const uint32_t rows = slice.get_d2_size();
        const uint32_t cols = slice.get_d3_size();
        const uint32_t bound = std::min(logical_t, end_seq_tile);
        const uint32_t valid_rows = slice.d2_start >= bound ? 0 : std::min(rows, bound - slice.d2_start);
        uint32_t barrier_count = 0;
        for (uint32_t done = 0; done < valid_rows;) {
            const uint32_t row = slice.d2_start + done;
            const uint32_t offset = row % map.block_t;
            const uint32_t segment = std::min(map.block_t - offset, valid_rows - done);
            issue_block_reads(
                reader,
                map.block_base(row / map.block_t, slice.d1) + offset * map.Wt + slice.d3_start,
                map.Wt,
                segment,
                cols,
                done,
                dst_addr,
                outer_stride,
                inner_stride,
                barrier_threshold,
                barrier_count);
            done += segment;
        }
        zero_fill_block(reader, rows - valid_rows, cols, valid_rows, dst_cb_id, dst_addr, outer_stride, inner_stride);
    }
};

}  // namespace paged_kv_pool
