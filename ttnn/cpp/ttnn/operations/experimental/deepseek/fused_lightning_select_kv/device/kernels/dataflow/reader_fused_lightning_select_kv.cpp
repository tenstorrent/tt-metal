// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Streams this core's share of the paged key cache to compute, one block at a time (compute scores
// it against every query row), then gathers the first half of this core's selected kv_cache rows
// into the output (the writer does the rest on the other NoC).

#define COMPRESS_RATE 4
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ckernel.h"
#include "api/debug/kernel_profiler.hpp"
#include "experimental/kernel_args.h"
#include "ttnn/operations/data_movement/common/kernels/common.hpp"
#include "ttnn/operations/experimental/deepseek/fused_lightning_select_kv/device/kernels/dataflow/gather_kv_rows.hpp"
#include "ttnn/operations/experimental/deepseek/fused_lightning_select_kv/device/kernels/dataflow/select_helper.hpp"

void kernel_main() {
    // ---- Compile-time args ----
    [[maybe_unused]] constexpr uint32_t k = get_arg(args::k);
    constexpr uint32_t num_queries = get_arg(args::num_queries);                      // Sq
    constexpr uint32_t num_query_group_tiles = get_arg(args::num_query_group_tiles);  // Sq * Hi / 8 * D / 32 8x32 tiles
    constexpr uint32_t num_weight_tiles = get_arg(args::num_weight_tiles);            // Sq * Hi / 32 1x32 tiles
    constexpr uint32_t page_block_size = get_arg(args::page_block_size);
    constexpr uint32_t num_tiles_per_block_of_key = get_arg(args::num_tiles_per_block_of_key);
    [[maybe_unused]] constexpr uint32_t kv_stage_rows = get_arg(args::kv_stage_rows);
    // sel: {num_keys, pad, pad, pad, first output page per query row..., rows..., masks...}
    [[maybe_unused]] constexpr uint32_t kSelPagesWord = 4;
    [[maybe_unused]] constexpr uint32_t sel_rows_word = get_arg(args::sel_rows_word);
    [[maybe_unused]] constexpr uint32_t sel_max_rows = get_arg(args::sel_max_rows);
    constexpr uint32_t num_parts = get_arg(args::num_parts);
    // QUERY_ROW (a row split): the inputs hold num_rows_in rows and this device selects row query_row of
    // them; its count (cur_pos or num_keys) and page-table row are entry query_row when indexed, else entry 0.
    constexpr uint32_t num_rows_in = get_arg(args::num_rows_in);
    [[maybe_unused]] constexpr uint32_t counts_indexed = get_arg(args::counts_indexed);
    [[maybe_unused]] constexpr uint32_t page_row_indexed = get_arg(args::page_row_indexed);
    // cur_pos (or num_keys) arrives at byte 0 and part_index (or query_row) at byte 128; the counts go to the
    // writer at kMaxKeysWord (the most keys of any query row), kPartWord and kRowKeysWord + j (query row j).
    // QUERY_ROW_PARTS (a row split with a key split too): query_row at byte 128 and part_index at byte 192
    // (kMaxKeysWord, read out before that word is written).
    constexpr uint32_t kPosReadBytes = (num_rows_in * sizeof(uint32_t) + 63) / 64 * 64;
    static_assert(kPosReadBytes <= 128, "per-row positions must fit below part_index");
    constexpr uint32_t kPartIndexWord = 32;
    constexpr uint32_t kMaxKeysWord = 48;
    constexpr uint32_t kPartWord = 49;
    constexpr uint32_t kRowKeysWord = 64;

    // ---- Runtime args ----
    const uint32_t core_index = get_arg(args::core_index);
    const uint32_t num_cores = get_arg(args::num_cores);

    // ---- Tensors ----
    // query and head_weights have no accessor: dfb::query and dfb::weights are borrowed from this
    // core's replicated shards.
    const auto key_cache = TensorAccessor(tensor::key_cache);
    [[maybe_unused]] const auto kv_cache = TensorAccessor(tensor::kv_cache);
    const auto page_table = TensorAccessor(tensor::page_table);
    [[maybe_unused]] const auto cur_pos = TensorAccessor(tensor::cur_pos);
    [[maybe_unused]] const auto output = TensorAccessor(tensor::output);
#if defined(PARTIAL_OUTPUT) && (!defined(QUERY_ROW) || defined(QUERY_ROW_PARTS))
    const auto part_index = TensorAccessor(tensor::part_index);
#endif
#ifdef QUERY_ROW
    const auto query_row_index = TensorAccessor(tensor::query_row);
#endif
#ifdef HAS_VALID_LENGTH
    // tensor::valid_length only exists when the optional tensor is bound.
    [[maybe_unused]] const auto valid_length = TensorAccessor(tensor::valid_length);
#endif
#ifdef HAS_NUM_KEYS
    const auto num_keys_count = TensorAccessor(tensor::num_keys);
#endif

    // ---- Dataflow buffers ----
    DataflowBuffer query_rm_dfb(dfb::query_rm);  // producer -> compute (borrowed, 8-row strips of query)
    DataflowBuffer key_dfb(dfb::key);            // producer -> compute
    DataflowBuffer weights_dfb(dfb::weights);    // producer -> compute (borrowed, already resident)
    DataflowBuffer ctrl_dfb(dfb::ctrl);          // producer -> compute
    DataflowBuffer indices_dfb(dfb::indices);    // consumer <- compute
    DataflowBuffer kv_dfb(dfb::kv);              // reader-local staging for gathered kv rows
    DataflowBuffer cur_pos_dfb(dfb::cur_pos);    // producer -> writer (selectable keys per query row, part)
    DataflowBuffer blocks_dfb(dfb::blocks);      // producer -> writer (physical block of each local block)
    DataflowBuffer sel_dfb(dfb::sel);            // consumer <- writer (selected kv_cache rows)
    DataflowBuffer helper_dfb(dfb::helper);      // consumer <- writer (owner-sum jobs, see select_helper.hpp)

    Noc noc;

    // Before cur_pos is pushed (the writer posts no job before it has it): no job seen, none done.
    volatile tt_l1_ptr uint32_t* const helper_mbox =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(helper_dfb.get_read_ptr());
    helper_mbox[kHelperSeq] = 0;
    helper_mbox[kHelperDone] = 0;

    // Scoring inputs for compute. The query and weight rows are already in L1, so publishing them
    // is the whole job.
    query_rm_dfb.push_back(num_query_group_tiles);
    weights_dfb.push_back(num_weight_tiles);

    cur_pos_dfb.reserve_back(1);
    volatile tt_l1_ptr uint32_t* key_count =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cur_pos_dfb.get_write_ptr());
#ifdef QUERY_ROW
    noc.async_read(
        query_row_index, cur_pos_dfb, 64, {.page_id = 0}, {.offset_bytes = kPartIndexWord * sizeof(uint32_t)});
#ifdef QUERY_ROW_PARTS
    noc.async_read(part_index, cur_pos_dfb, 64, {.page_id = 0}, {.offset_bytes = kMaxKeysWord * sizeof(uint32_t)});
#endif
#elif defined(PARTIAL_OUTPUT)
    noc.async_read(part_index, cur_pos_dfb, 64, {.page_id = 0}, {.offset_bytes = kPartIndexWord * sizeof(uint32_t)});
#endif
#ifdef HAS_NUM_KEYS
    noc.async_read(num_keys_count, cur_pos_dfb, kPosReadBytes, {.page_id = 0}, {.offset_bytes = 0});
#else
    noc.async_read(cur_pos, cur_pos_dfb, kPosReadBytes, {.page_id = 0}, {.offset_bytes = 0});
#endif
    noc.async_read_barrier();
    invalidate_l1_cache();
#ifdef QUERY_ROW
    const uint32_t query_row = key_count[kPartIndexWord];
    const uint32_t first_count = counts_indexed ? query_row : 0;
#else
    constexpr uint32_t first_count = 0;
#endif
    // Every query row scores the keys of the row with the most; the writer masks each row's extra.
    uint32_t max_keys = 0;
    for (uint32_t row = 0; row < num_queries; ++row) {
#ifdef HAS_NUM_KEYS
        const uint32_t row_keys = key_count[first_count + row];
#else
        // cur_pos is inclusive, so cur_pos + 1 tokens have been compressed into this many keys.
        const uint32_t row_keys = (key_count[first_count + row] + 1) / COMPRESS_RATE;
#endif
        key_count[kRowKeysWord + row] = row_keys;
        max_keys = std::max(max_keys, row_keys);
    }
    const uint32_t num_keys = max_keys;
#if defined(QUERY_ROW_PARTS)
    const uint32_t part = key_count[kMaxKeysWord];
#elif defined(PARTIAL_OUTPUT) && !defined(QUERY_ROW)
    const uint32_t part = key_count[kPartIndexWord];
#else
    const uint32_t part = 0;
#endif
    key_count[kMaxKeysWord] = num_keys;
    key_count[kPartWord] = part;
    cur_pos_dfb.push_back(1);
    // This device's part of the blocks, then this core's share of it; the writer splits the same way.
    const uint32_t total_num_blocks = tt::data_movement::common::div_up(num_keys, page_block_size);
    const uint32_t blocks_per_part = tt::data_movement::common::div_up(total_num_blocks, num_parts);
    const uint32_t part_start = std::min(blocks_per_part * part, total_num_blocks);
    const uint32_t part_blocks = std::min(blocks_per_part, total_num_blocks - part_start);
    const uint32_t work_per_core = tt::data_movement::common::div_up(part_blocks, num_cores);
    const uint32_t start_block = part_start + std::min(work_per_core * core_index, part_blocks);
    const uint32_t end_block = std::min(start_block + work_per_core, part_start + part_blocks);

    // Entry 0 tells compute how many blocks to score. Entry 1 stays reserved and never pushed: it is
    // this kernel's scratch for page-table chunks.
    // DPRINT(
    //     "num_keys: {}, core_index:{} total_num_blocks: {}, work_per_core: {}, start_block: {}, end_block: {}, "
    //     "num_blocks_to_process: {}\n",
    //     num_keys,
    //     core_index,
    //     total_num_blocks,
    //     work_per_core,
    //     start_block,
    //     end_block,
    //     end_block - start_block);
    ctrl_dfb.reserve_back(2);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_dfb.get_write_ptr())[0] = end_block - start_block;
#ifdef QUERY_ROW
    // Compute scores this row of the replicas.
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_dfb.get_write_ptr())[1] = query_row;
#endif
    ctrl_dfb.push_back(1);
    volatile tt_l1_ptr uint32_t* page_table_chunk =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_dfb.get_write_ptr());

    // The writer maps its selected keys to kv_cache rows through this copy of the page-table slice.
    blocks_dfb.reserve_back(1);
    volatile tt_l1_ptr uint32_t* physical_blocks =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(blocks_dfb.get_write_ptr());

#ifdef PAGE_TABLE_ROW
    // This session's page-table row (a row split's row's entry when the tensor holds one per row).
    const auto page_table_row_gen = TensorAccessor(tensor::page_table_row);
#ifdef QUERY_ROW
    const uint32_t page_row_entry = page_row_indexed ? query_row : 0;
#else
    constexpr uint32_t page_row_entry = 0;
#endif
    noc.async_read(page_table_row_gen, ctrl_dfb, 64, {.page_id = 0}, {.offset_bytes = page_row_entry / 16 * 64});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const uint32_t page_table_row = page_table_chunk[page_row_entry % 16];
#else
    const uint32_t page_table_row = 0;
#endif

    // Each 64 B DRAM-aligned chunk of the page table holds 16 uint32_t entries.
    uint32_t loaded_chunk = UINT32_MAX;
    for (uint32_t block = start_block; block < end_block; ++block) {
        const uint32_t chunk = block / 16;
        if (chunk != loaded_chunk) {
            noc.async_read(
                page_table, ctrl_dfb, 64, {.page_id = page_table_row, .offset_bytes = 64 * chunk}, {.offset_bytes = 0});
            noc.async_read_barrier();
            loaded_chunk = chunk;
        }

        const uint32_t physical_block = page_table_chunk[block % 16];
        physical_blocks[block - start_block] = physical_block;
        const uint32_t first_tile_id = physical_block * num_tiles_per_block_of_key;

        key_dfb.reserve_back(num_tiles_per_block_of_key);
#ifdef KEY_CACHE_INTERLEAVED
        // Interleaved tiles round-robin over the banks, so each tile is its own read.
        const uint32_t tile_bytes = key_dfb.get_entry_size();
        for (uint32_t t = 0; t < num_tiles_per_block_of_key; ++t) {
            noc.async_read(
                key_cache, key_dfb, tile_bytes, {.page_id = first_tile_id + t}, {.offset_bytes = t * tile_bytes});
        }
#else
        // ND-sharded with one block per shard: the block is contiguous in one bank.
        noc.async_read(
            key_cache,
            key_dfb,
            num_tiles_per_block_of_key * key_dfb.get_entry_size(),
            {.page_id = first_tile_id},
            {.offset_bytes = 0});
#endif
        noc.async_read_barrier();
        key_dfb.push_back(num_tiles_per_block_of_key);
    }
    if (end_block > start_block) {
        (void)ckernel::load_blocking(&physical_blocks[end_block - start_block - 1]);
    }
    blocks_dfb.push_back(1);

    indices_dfb.wait_front(1);
    indices_dfb.pop_front(1);

    // Serve the writer's owner-sum jobs until it posts the exit (after its first radix select).
    {
        uint32_t seen = 0;
        while (true) {
            uint32_t seq;
            do {
                invalidate_l1_cache();
                seq = helper_mbox[kHelperSeq];
            } while (seq == seen);
            seen = seq;
            if (helper_mbox[kHelperCmd] == kHelperCmdExit) {
                break;
            }
            DeviceZoneScopedN("SEL-HELPER");
            const uint32_t live = helper_mbox[kHelperLive];
            const uint32_t num_active = helper_mbox[kHelperNumActive];
            const uint32_t split = helper_mbox[kHelperSplit];
            const uint32_t first_word = helper_mbox[kHelperFirstWord];
            const uint32_t my_words = helper_mbox[kHelperMyWords];
            const uint32_t first_slice = helper_mbox[kHelperFirstSlice];
            const uint32_t scatter_addr = helper_mbox[kHelperScatterAddr];
            const uint32_t hist_addr = helper_mbox[kHelperHistAddr];
            const uint32_t chunk_words = helper_mbox[kHelperChunkWords];
            const uint32_t row_slices = helper_mbox[kHelperRowSlices];
            for (uint32_t c = split; c < num_active; ++c) {
                noc.async_read(
                    UnicastEndpoint{},
                    UnicastEndpoint{},
                    my_words * sizeof(uint32_t),
                    {.noc_x = get_common_vararg(2 * c),
                     .noc_y = get_common_vararg(2 * c + 1),
                     .addr = hist_addr + first_word * sizeof(uint32_t)},
                    {.addr = scatter_addr + c * chunk_words * sizeof(uint32_t)});
            }
            noc.async_read_barrier();
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            // Partial sums go to entry split, the first of this half: slice s's bins are read for slice s only.
            uint32_t* const part = reinterpret_cast<uint32_t*>(scatter_addr) + split * chunk_words;
            for (uint32_t s = 0; s < my_words / 4; ++s) {
                if (((live >> ((first_slice + s) / row_slices)) & 1) == 0) {
                    continue;
                }
                sum_slice(part + s * 4, chunk_words, num_active - split, part + s * 4);
            }
            // Stores retire in order, so the writer that sees kHelperDone sees the sums.
            asm volatile("" ::: "memory");
            helper_mbox[kHelperDone] = seq;
        }
    }

#ifndef PARTIAL_OUTPUT
    // The writer lists this core's selected rows once each, in local key order, with the query rows
    // that selected them; this kernel takes the first half.
    sel_dfb.wait_front(1);
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* sel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sel_dfb.get_read_ptr());
    const uint32_t num_rows = sel[0];
    uint32_t out_pages[num_queries];
    for (uint32_t row = 0; row < num_queries; ++row) {
        out_pages[row] = sel[kSelPagesWord + row];
    }
    {
        DeviceZoneScopedN("SEL-GATHER-RD");
        gather_selected_kv_rows<kv_stage_rows, num_queries>(
            noc,
            kv_cache,
            output,
            kv_dfb,
            sel + sel_rows_word,
            sel + sel_rows_word + sel_max_rows,
            0,
            num_rows / 2,
            out_pages);
    }
    sel_dfb.pop_front(1);
#endif
}
