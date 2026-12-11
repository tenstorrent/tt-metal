// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_plan on the TRISCs: workers 2-4 of a core take their share of the L1 loops BRISC and NCRISC run
// (sparse_kv_plan.cpp, run_helper): bucket, scatter, dirty map, copy lists, OR, ranks, their share of the owner
// slot, bases, the rewrite and the rank pages.
// No NoC: BRISC and NCRISC move the data. Sync through the cb_misc words (kPlanMiscSync), released by BRISC's push of
// cb_misc.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "sparse_kv_plan_work.hpp"

void kernel_main() {
    constexpr uint32_t bitmap_words = get_named_compile_time_arg_val("bitmap_words");
    constexpr uint32_t cores = get_named_compile_time_arg_val("cores");
    constexpr uint32_t total_chunks = get_named_compile_time_arg_val("total_chunks");
    constexpr uint32_t bucket_cap = get_named_compile_time_arg_val("bucket_cap");
    constexpr uint32_t num_devices = get_named_compile_time_arg_val("num_devices");
    constexpr uint32_t stripe_chunk = get_named_compile_time_arg_val("stripe_chunk");
    constexpr uint32_t words_per_block = stripe_chunk / kPlanTableRowsPerWord;
    constexpr uint32_t range_blocks = get_named_compile_time_arg_val("range_blocks");
    constexpr uint32_t range_words = plan_owner_stride(num_devices);
    constexpr uint32_t max_rows = bitmap_words * kPlanTableRowsPerWord;
    constexpr uint32_t array_words = plan_dirty_array_words(cores);
    constexpr uint32_t word_bytes = sizeof(uint32_t);
    // Circular buffers (the program factory's PlanCb).
    constexpr uint32_t cb_table_image = get_named_compile_time_arg_val("cb_table_image");
    constexpr uint32_t cb_idx = get_named_compile_time_arg_val("cb_idx");
    constexpr uint32_t cb_dirty_chunks = get_named_compile_time_arg_val("cb_dirty_chunks");
    constexpr uint32_t cb_dirty_maps = get_named_compile_time_arg_val("cb_dirty_maps");
    constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
    constexpr uint32_t cb_partials = get_named_compile_time_arg_val("cb_partials");
    constexpr uint32_t cb_misc = get_named_compile_time_arg_val("cb_misc");
    constexpr uint32_t cb_buckets = get_named_compile_time_arg_val("cb_buckets");
    constexpr uint32_t cb_word_ranks = get_named_compile_time_arg_val("cb_word_ranks");
    const uint32_t index_count = get_arg_val<uint32_t>(PlanRuntimeArgs::index_count);
    const uint32_t core_idx = get_arg_val<uint32_t>(PlanRuntimeArgs::core_index);
    constexpr uint32_t worker = UNPACK(2) MATH(3) PACK(4);

    // BRISC zeroed the sync words: UNPACK waits for its cb_misc push; MATH and PACK block in get_tile_address's
    // mailbox read until UNPACK has passed that wait and posted the address (cb_api.h), so none reads a stale sync
    // word.
    UNPACK_SYNC((cb_wait_front(cb_misc, 1)));
    const uint32_t misc_l1 = get_tile_address(cb_misc, 0);
    const uint32_t idx_l1 = get_tile_address(cb_idx, 0);
    const uint32_t table_image_l1 = get_tile_address(cb_table_image, 0);
    const uint32_t dirty_chunks_l1 = get_tile_address(cb_dirty_chunks, 0);
    const uint32_t dirty_maps_l1 = get_tile_address(cb_dirty_maps, 0);
    const uint32_t scratch_l1 = get_tile_address(cb_scratch, 0);
    const uint32_t buckets_l1 = get_tile_address(cb_buckets, 0);
    auto* word_ranks = reinterpret_cast<uint16_t*>(get_tile_address(cb_word_ranks, 0));
    auto* partials = reinterpret_cast<uint32_t*>(get_tile_address(cb_partials, 0));

    auto* misc = reinterpret_cast<uint32_t*>(misc_l1);
    auto* idx = reinterpret_cast<uint32_t*>(idx_l1);
    uint32_t* bitmap = reinterpret_cast<uint32_t*>(table_image_l1) + kPlanTableBitmapOff;
    auto* dirty_chunks = reinterpret_cast<uint8_t*>(dirty_chunks_l1);
    auto* dirty_maps = reinterpret_cast<uint32_t*>(dirty_maps_l1);
    auto* scratch = reinterpret_cast<uint32_t*>(scratch_l1);
    auto* buckets = reinterpret_cast<uint32_t*>(buckets_l1);
    // The same L1 buffer holds scatter buckets, then lists of contributing cores, then outgoing rank pages.
    auto* lists = reinterpret_cast<uint16_t*>(buckets);
    uint32_t* copies = misc + kPlanMiscCopies;

    const uint32_t sem_step = misc_l1 + kPlanMiscSync * word_bytes;
    const uint32_t sem_zeroed = misc_l1 + (kPlanMiscSync + 1) * word_bytes;
    auto sem_done = [&](uint32_t w) { return misc_l1 + (kPlanMiscSync + 2 + w) * word_bytes; };

    // 1. Scatter and map the dirty chunks (as run_helper's scatter_and_map).
    wait_at_least(sem_step, kStepScatter);
    if (plan_skipped(sem_step)) {
        return;
    }
    misc[kPlanMiscRowEnd + worker] = scatter_step<max_rows>(
        idx, index_count, buckets, bucket_cap, misc + kPlanMiscBucketed, bitmap, dirty_chunks, worker, sem_done, [&]() {
            wait_at_least(sem_zeroed, 1);
        });
    sync_workers(sem_done, worker, kScattered);
    map_dirty<cores, total_chunks>(dirty_chunks, dirty_maps + kPlanMyDirtyMap * array_words, worker);
    sync_workers(sem_done, worker, kMapped);

    // 2. Reduce: this worker's share of the copy lists, then of the OR (as run_helper's or_step).
    wait_at_least(sem_step, kStepReduce);
    list_copies<cores>(dirty_maps + kPlanColumn * array_words, misc[kPlanMiscChunks], lists, copies, worker);
    sync_workers(sem_done, worker, kListed);
    or_copies<cores>(scratch, lists, copies, misc[kPlanMiscChunks], core_idx, bitmap, worker);
    post(sem_done(worker), kOred);

    // 3. Ranks of this core's ranges (not table_only).
    constexpr bool table_only = get_named_compile_time_arg_val("table_only") != 0;
    wait_at_least(sem_step, kStepRanks);
    if constexpr (!table_only) {
        visit_ranges<cores, range_blocks>(
            core_idx,
            misc[kPlanMiscRanges],
            misc[kPlanMiscActiveBlocks],
            [&](uint32_t range, uint32_t first_block, uint32_t end) {
                range_ranks<num_devices, words_per_block>(
                    bitmap, word_ranks, partials + range * range_words, first_block, end, worker);
            });
        post(sem_done(worker), kRanked);
    }
    // NCRISC waits for kSlotted before writing the owner slot. BRISC can exchange ranks in parallel.
    if (core_idx < num_devices) {
        build_slot_share<num_devices, words_per_block>(bitmap, scratch, core_idx, misc[kPlanMiscActiveBlocks], worker);
        post(sem_done(worker), kSlotted);
    }
    if constexpr (table_only) {
        return;
    }

    // 4. Bases and 5. rewrite of this worker's share of the indices, and its share of the core's rank pages.
    wait_at_least(sem_step, kStepBases);
    bases_and_rewrite<
        num_devices,
        max_rows,
        stripe_chunk,
        range_blocks,
        cores,
        get_named_compile_time_arg_val("rank_page_words")>(
        idx, index_count, bitmap, word_ranks, partials, misc, buckets, core_idx, worker, sem_done);
}
