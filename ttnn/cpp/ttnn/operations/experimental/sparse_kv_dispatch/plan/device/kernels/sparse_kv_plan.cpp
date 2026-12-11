// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/alignment.h"
#include "api/dataflow/dataflow_api.h"
#include "sparse_kv_plan_work.hpp"

#include <algorithm>
#include <cstdint>

// sparse_kv_plan: turns one chip's top-k indices into sparse_kv_dispatch's plan.
//   table:   one owner-major slot per owner: the header, then the owner's blocks' bitmap words (one bit per needed
//            cache row) and their summary (layout: the Plan table section of sparse_kv_plan_constants.hpp).
//   compact: every index rewritten to its compact-buffer page, run base of its owner + rank, where rank is how many
//            needed rows of the same owner come before it. Ranks need the whole bitmap, hence the steps below.
//   rank:    the dispatch's landing table: page 0 the owners' run bases, page 1 + b block b's word ranks and words.
//
// Every core of the grid takes 1/cores of the indices, and its five workers share the L1 work (loops in
// sparse_kv_plan_work.hpp): BRISC (worker 0) drives the steps and does the NoC traffic, NCRISC (worker 1, this file
// as the helper) shares the NoC pushes and the write-back, the TRISCs (workers 2-4, sparse_kv_plan_trisc.cpp) only
// the L1 loops. Within a core, BRISC posts each step and the workers report on their done words; across cores,
// exchange(k) gathers on core 0, which multicasts the result back to all.
//
//   0. Load:    read this core's indices; zero its private full-size bitmap and its dirty-chunk flags.
//   1. Scatter: set this core's indices' bits in its own bitmap, without atomics: each worker buckets its indices by
//               the worker that owns their bitmap word, then sets bits only in its own words. Marks the 512-row chunks
//               it touched and the largest row seen; exchange 1 agrees on the largest row any core needs.
//   2. Reduce:  merge the cores' bitmaps. Chunk c is reduced by core c % cores (cyclic, so the chunks every core
//               touches spread out): each core pushes its dirty copies there, the reducer ORs them, and exchange 2
//               gives every core the final bitmap.
//   3. Ranks:   per range of range_blocks blocks (dealt cyclically to cores), each word's rank within its owner and
//               each owner's count; exchange 3 shares them. Meanwhile NCRISC and the TRISCs build core o's slot
//               (owner o < chips) from the final bitmap, which NCRISC writes.
//   4. Bases:   per owner, the running offset of each range, the total, and the compact-buffer run base.
//   5. Rewrite: every worker rewrites its share of the indices and stages its share of the core's rank pages; BRISC
//               and NCRISC write both back, a half each.

constexpr uint32_t num_devices = get_named_compile_time_arg_val("num_devices");
constexpr uint32_t stripe_chunk = get_named_compile_time_arg_val("stripe_chunk");
constexpr uint32_t cores = get_named_compile_time_arg_val("cores");
constexpr uint32_t total_chunks = get_named_compile_time_arg_val("total_chunks");  // 512-row chunks of the bitmap
constexpr auto split_source = static_cast<PlanSplitSource>(get_named_compile_time_arg_val("split_source"));
constexpr bool has_split = split_source != kPlanNoSplit;
// The plan runs only for chunks starting at or after this row (0: always), read from the chunk start.
constexpr uint32_t active_from = get_named_compile_time_arg_val("active_from");
static_assert(active_from == 0 || has_split, "active_from needs the chunk start");
// Only the table (for a natural_landing dispatch): steps 0-2 and the owner slots, no ranks, compact indices or rank
// table.
constexpr bool table_only = get_named_compile_time_arg_val("table_only") != 0;
constexpr uint32_t bitmap_words = get_named_compile_time_arg_val("bitmap_words");
constexpr uint32_t bucket_cap = get_named_compile_time_arg_val("bucket_cap");  // indices per (from, to) scatter bucket
constexpr uint32_t range_blocks =
    get_named_compile_time_arg_val("range_blocks");  // blocks per rank range, a multiple of num_devices
constexpr uint32_t topk = get_named_compile_time_arg_val("topk");
// This file runs on both data movement processors: BRISC drives (worker 0), NCRISC helps (worker 1).
constexpr bool is_helper = get_named_compile_time_arg_val("is_helper") != 0;
constexpr uint32_t max_rows = bitmap_words * kPlanTableRowsPerWord;
constexpr uint32_t range_words = plan_owner_stride(num_devices);  // a range's partials
static_assert(cores >= num_devices, "core o builds owner o's slot");
constexpr auto indices_args = TensorAccessorArgs<0>();
constexpr auto table_args = TensorAccessorArgs<indices_args.next_compile_time_args_offset()>();
constexpr auto compact_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr auto split_args =
    // Without a split tensor reuse the indices accessor.
    TensorAccessorArgs<split_source == kPlanSplitTensor ? compact_args.next_compile_time_args_offset() : 0>();
// the rank table (the last output): page 0 the run bases, page 1 + b block b's word ranks and words
constexpr auto rank_args = TensorAccessorArgs<
    split_source == kPlanSplitTensor ? split_args.next_compile_time_args_offset()
                                     : compact_args.next_compile_time_args_offset()>();
constexpr uint32_t words_per_block = stripe_chunk / kPlanTableRowsPerWord;
constexpr uint32_t index_bytes = sizeof(uint32_t);  // one top-k index
constexpr uint32_t word_bytes = sizeof(uint32_t);   // one bitmap / table / scratch word
constexpr uint32_t rank_bytes = sizeof(uint16_t);   // one word_ranks entry
constexpr uint32_t kCoordsPerCore = 2;              // common args: (x, y) per core
constexpr uint32_t kZeroSeedBytes = 8192;           // zero(): zeroed from MEM_ZEROS, then copied over the rest
constexpr uint32_t array_words = plan_dirty_array_words(cores);
constexpr uint32_t bitmap_off = kPlanTableBitmapOff;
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

// Per-core buffers and arguments used by both data movement processors.
struct PlanWorker {
    const uint32_t indices_addr = get_arg_val<uint32_t>(PlanRuntimeArgs::indices);
    const uint32_t table_addr = get_arg_val<uint32_t>(PlanRuntimeArgs::table);
    const uint32_t compact_addr = get_arg_val<uint32_t>(PlanRuntimeArgs::compact);
    const uint32_t core_idx = get_arg_val<uint32_t>(PlanRuntimeArgs::core_index);
    const uint32_t first_index =
        get_arg_val<uint32_t>(PlanRuntimeArgs::first_index);  // this core's indices: flat [first, first + count)
    const uint32_t index_count = get_arg_val<uint32_t>(PlanRuntimeArgs::index_count);
    // BRISC and NCRISC (each on its own NoC) split the NoC work in two halves: step 2's reducers and step 5's
    // write-back.
    static constexpr uint32_t brisc_reducers = cores / 2;  // BRISC pushes to reducers [0, this), NCRISC to the rest
    const uint32_t brisc_indices = index_count / 2;        // BRISC writes back idx [0, this), NCRISC the rest
    // The chunk start: its tensor's address (kPlanSplitTensor) or the row itself (kPlanSplitValue).
    const uint32_t split_arg = has_split ? get_arg_val<uint32_t>(PlanRuntimeArgs::chunk_start) : 0;
    const uint32_t rank_addr = get_arg_val<uint32_t>(PlanRuntimeArgs::rank_table);
    // Common runtime args: every core's (x, y), in row-major order.
    static uint32_t core_x(uint32_t core) { return get_common_arg_val<uint32_t>(kCoordsPerCore * core); }
    static uint32_t core_y(uint32_t core) { return get_common_arg_val<uint32_t>(kCoordsPerCore * core + 1); }
    // NoC address of `l1` on plan core `core`.
    static uint64_t core_noc_addr(uint32_t core, uint32_t l1) { return get_noc_addr(core_x(core), core_y(core), l1); }
    // Multicast address of `l1` on every plan core.
    static uint64_t all_cores_mcast_addr(uint32_t l1) {
        return get_noc_multicast_addr(core_x(0), core_y(0), core_x(cores - 1), core_y(cores - 1), l1);
    }

    decltype(TensorAccessor(indices_args, 0u, 0u)) indices =
        TensorAccessor(indices_args, indices_addr, topk * sizeof(uint32_t));
    // One slot page per owner: the header, then that owner's block bitmaps.
    decltype(TensorAccessor(table_args, 0u, 0u)) table =
        TensorAccessor(table_args, table_addr, get_named_compile_time_arg_val("slot_bytes"));
    decltype(TensorAccessor(compact_args, 0u, 0u)) compact =
        TensorAccessor(compact_args, compact_addr, topk * sizeof(uint32_t));

    const uint32_t table_image_l1 = get_write_ptr(cb_table_image);
    const uint32_t idx_l1 = get_write_ptr(cb_idx);
    const uint32_t dirty_chunks_l1 = get_write_ptr(cb_dirty_chunks);
    const uint32_t dirty_maps_l1 = get_write_ptr(cb_dirty_maps);
    const uint32_t scratch_l1 = get_write_ptr(cb_scratch);
    const uint32_t misc_l1 = get_write_ptr(cb_misc);
    // Plain pointers: every NOC transfer into these buffers is followed by a barrier, and every worker hand-off by a
    // fence (post / wait_at_least).
    uint32_t* table_image = reinterpret_cast<uint32_t*>(
        table_image_l1);  // this core's L1 bitmap image (a header's room, then the whole bitmap)
    uint32_t* bitmap = table_image + bitmap_off;
    uint32_t* idx = reinterpret_cast<uint32_t*>(idx_l1);  // this core's indices, rewritten in place in step 5
    uint8_t* dirty_chunks = reinterpret_cast<uint8_t*>(dirty_chunks_l1);  // [chunk]: 1 if this core set a bit in it
    uint32_t* dirty_maps = reinterpret_cast<uint32_t*>(dirty_maps_l1);    // the PlanDirtyMap arrays
    uint32_t* scratch = reinterpret_cast<uint32_t*>(scratch_l1);  // as a reducer: the chunk copies other cores pushed
    const uint32_t partials_l1 = get_write_ptr(cb_partials);
    uint32_t* partials = reinterpret_cast<uint32_t*>(partials_l1);  // [range][owner]: owner's needed rows in the range
    const uint32_t word_ranks_l1 = get_write_ptr(cb_word_ranks);
    // [word]: this owner's needed rows before the word, within its range (16 bits: plan_word_ranks_fit).
    uint16_t* word_ranks = reinterpret_cast<uint16_t*>(word_ranks_l1);
    uint32_t* misc = reinterpret_cast<uint32_t*>(misc_l1);  // words shared between the workers (kPlanMisc*)
    uint32_t* buckets = reinterpret_cast<uint32_t*>(get_write_ptr(cb_buckets));
    uint32_t* copies = misc + kPlanMiscCopies;

    // Intra-core sync: words of cb_misc (the TRISCs have no semaphore API), which BRISC zeroes and then releases with
    // a push of cb_misc (CB counters restart every launch, the words do not).
    const uint32_t sem_step = misc_l1 + kPlanMiscSync * word_bytes;
    // Waits until BRISC has started step `step`.
    void wait_for_step(uint32_t step) { wait_at_least(sem_step, step); }
    // Each worker publishes progress in its own L1 word.
    struct DoneSemaphore {
        uint32_t first_address;
        uint32_t operator()(uint32_t worker) const { return first_address + worker * word_bytes; }
    };
    DoneSemaphore sem_done{misc_l1 + (kPlanMiscSync + 2) * word_bytes};
    // Release the helpers only after BRISC has cleared the previous invocation's synchronization words.
    void initialize_workers() {
        if constexpr (is_helper) {
            cb_wait_front(cb_misc, 1);
        } else {
            for (uint32_t w = 0; w < kPlanMiscSyncWords; ++w) {
                misc[kPlanMiscSync + w] = 0;
            }
            local_semaphore::fence();
            cb_reserve_back(cb_misc, 1);
            cb_push_back(cb_misc, 1);
        }
    }

    uint32_t* my_dirty_map = dirty_maps + kPlanMyDirtyMap * array_words;
    const uint32_t column_l1 = dirty_maps_l1 + kPlanColumn * array_words * sizeof(uint32_t);
    const uint32_t row_ends_l1 = dirty_maps_l1 + kPlanRowEnds * array_words * sizeof(uint32_t);
    // Push this core's dirty copies of reducers [first_reducer, end_reducer)'s chunks to their scratch slots, then add
    // its map word into each reducer's column (the atomic adds land in zeroed words, one writer each).
    void push(uint32_t first_reducer, uint32_t end_reducer) {
        constexpr uint32_t chunk_bytes = kPlanChunkWords * sizeof(uint32_t);
        for (uint32_t reducer = first_reducer; reducer < end_reducer; ++reducer) {
            for (uint32_t dirty_bits = my_dirty_map[reducer]; dirty_bits != 0; dirty_bits &= dirty_bits - 1) {
                const uint32_t reducer_chunk = __builtin_ctz(dirty_bits);  // which of the reducer's chunks
                const uint32_t chunk = reducer + reducer_chunk * cores;    // chunks are dealt cyclically to reducers
                // The reducer keeps every core's copy of its chunk reducer_chunk at scratch slot [reducer_chunk][core].
                const uint32_t slot_l1 = scratch_l1 + (reducer_chunk * cores + core_idx) * chunk_bytes;
                noc_async_write(
                    table_image_l1 + (bitmap_off + chunk * kPlanChunkWords) * sizeof(uint32_t),
                    core_noc_addr(reducer, slot_l1),
                    chunk_bytes);
            }
        }
        for (uint32_t reducer = first_reducer; reducer < end_reducer; ++reducer) {
            if (my_dirty_map[reducer] != 0) {
                noc_semaphore_inc(
                    core_noc_addr(reducer, column_l1 + core_idx * sizeof(uint32_t)), my_dirty_map[reducer]);
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
    // Between bucketing and scatter: BRISC, whose NoC writes zero the bitmap, announces it is zero; the other workers
    // wait for that.
    const uint32_t sem_zeroed = misc_l1 + (kPlanMiscSync + 1) * word_bytes;
    void sync_zeroed_bitmap() {
        if constexpr (is_helper) {
            wait_at_least(sem_zeroed, 1);
        } else {
            noc_async_write_barrier();
            post(sem_zeroed, 1);
        }
    }
    // Scatter this worker's indices and publish the dirty chunks for reduction.
    void scatter_and_map(uint32_t worker) {
        misc[kPlanMiscRowEnd + worker] = scatter_step<max_rows>(
            idx,
            index_count,
            buckets,
            bucket_cap,
            misc + kPlanMiscBucketed,
            bitmap,
            dirty_chunks,
            worker,
            sem_done,
            [this]() { sync_zeroed_bitmap(); });
        sync_workers(sem_done, worker, kScattered);
        map_dirty<cores, total_chunks>(dirty_chunks, my_dirty_map, worker);
        sync_workers(sem_done, worker, kMapped);
    }
    uint16_t* lists = reinterpret_cast<uint16_t*>(buckets);  // the buckets are spent by the OR
    // Merge the copies of each dirty chunk assigned to this reducer.
    void or_step(uint32_t worker) {
        list_copies<cores>(dirty_maps + kPlanColumn * array_words, misc[kPlanMiscChunks], lists, copies, worker);
        sync_workers(sem_done, worker, kListed);
        or_copies<cores>(scratch, lists, copies, misc[kPlanMiscChunks], core_idx, bitmap, worker);
        post(sem_done(worker), kOred);  // report only: BRISC waits for it
    }
    // This core's rank ranges (visit_ranges in sparse_kv_plan_work.hpp).
    template <typename Visit>
    void for_my_ranges(Visit&& visit) {
        visit_ranges<cores, range_blocks>(core_idx, misc[kPlanMiscRanges], misc[kPlanMiscActiveBlocks], visit);
    }
    // Compute per-owner ranks for this worker's share of the core's ranges.
    void ranks(uint32_t worker) {
        for_my_ranges([&](uint32_t range, uint32_t first_block, uint32_t end_block) {
            range_ranks<num_devices, words_per_block>(
                bitmap, word_ranks, partials + range * range_words, first_block, end_block, worker);
        });
    }

    // Calls visit(index_row, col, pos, len) for each run of this core's indices that lies in one index row: the run
    // starts at column col of that row and at position pos of idx.
    template <typename Visit>
    void for_each_run(Visit&& visit) {
        const uint32_t end = first_index + index_count;
        for (uint32_t i = first_index; i < end;) {
            const uint32_t index_row = i / topk;
            const uint32_t col = i % topk;
            const uint32_t len = std::min(topk - col, end - i);
            visit(index_row, col, i - first_index, len);
            i += len;
        }
    }
    // Writes the rewritten positions [first_pos, end_pos) of idx back to the compact indices, once every worker has
    // rewritten its share. BRISC and NCRISC each take half.
    void write_back(uint32_t first_pos, uint32_t end_pos) {
        for (uint32_t w = 0; w < kPlanWorkers; ++w) {
            wait_at_least(sem_done(w), kRewritten);
        }
        for_each_run([&](uint32_t index_row, uint32_t col, uint32_t pos, uint32_t len) {
            // The part of this run inside [first_pos, end_pos).
            const uint32_t from = std::max(pos, first_pos);
            const uint32_t to = std::min(pos + len, end_pos);
            if (from < to) {
                noc_async_write(
                    idx_l1 + from * index_bytes,
                    compact.get_noc_addr(index_row) + (col + from - pos) * index_bytes,
                    (to - from) * index_bytes);
            }
        });
        noc_async_write_barrier();
    }

    // The rank pages: this core's share of the active blocks, one page each, staged by every worker at cb_buckets
    // (free since step 2) in bases_and_rewrite; core 0 also stages page 0, the owners' run bases, after them.
    static constexpr uint32_t page_words = get_named_compile_time_arg_val("rank_page_words");
    static constexpr uint32_t page_bytes = page_words * word_bytes;
    const uint32_t stage_l1 = get_write_ptr(cb_buckets);
    uint32_t* stage = reinterpret_cast<uint32_t*>(stage_l1);
    // Writes this core's staged pages [first, end) (once every worker staged its share).
    void write_rank_pages(uint32_t first, uint32_t end) {
        const auto rank_table = TensorAccessor(rank_args, rank_addr, page_bytes);
        const uint32_t b0 = rank_blocks_begin<cores>(misc[kPlanMiscActiveBlocks], core_idx);
        for (uint32_t j = first; j < end; ++j) {
            noc_async_write(stage_l1 + j * page_bytes, rank_table.get_noc_addr(1 + b0 + j), page_bytes);
        }
    }
    // Count this core's active block pages. Core zero writes the additional run-base page separately.
    uint32_t my_rank_pages() {
        const uint32_t active_blocks = misc[kPlanMiscActiveBlocks];
        return rank_blocks_begin<cores>(active_blocks, core_idx + 1) -
               rank_blocks_begin<cores>(active_blocks, core_idx);
    }
    // Use the global ranks to rewrite indices and stage the rank pages for dispatch.
    void bases_rewrite_and_stage(uint32_t worker) {
        bases_and_rewrite<num_devices, max_rows, stripe_chunk, range_blocks, cores, page_words>(
            idx, index_count, bitmap, word_ranks, partials, misc, stage, core_idx, worker, sem_done);
    }

    // NCRISC (worker 1): follows BRISC's steps, does its share, the second half of the NoC pushes and write-back, and
    // core o's owner slot.
    void run_helper() {
        constexpr uint32_t worker = 1;

        // 1. Scatter, map the dirty chunks and push the second half of the dirty copies.
        wait_for_step(kStepScatter);
        if (plan_skipped(sem_step)) {
            return;
        }
        scatter_and_map(worker);
        push(brisc_reducers, cores);
        post(sem_done(worker), kPushed);  // report only: BRISC waits for it

        // 2. Reduce: OR this core's share of the received copies.
        wait_for_step(kStepReduce);
        or_step(worker);

        // 3. Ranks; then, while BRISC is in exchange 3, owner core_idx's slot (with the TRISCs), written from here.
        wait_for_step(kStepRanks);
        if constexpr (!table_only) {
            ranks(worker);
            post(sem_done(worker), kRanked);  // report only: BRISC waits for it
        }
        if (core_idx < num_devices) {
            const uint32_t active_blocks = misc[kPlanMiscActiveBlocks];
            const uint32_t owner_words =
                build_slot_share<num_devices, words_per_block>(bitmap, scratch, core_idx, active_blocks, worker);
            // NCRISC writes the whole slot, so all three TRISCs must finish their bitmap and summary words first.
            for (uint32_t w = 2; w < kPlanWorkers; ++w) {
                wait_at_least(sem_done(w), kSlotted);
            }
            const uint32_t groups = (owner_words + 31) / 32;
            const bool summary = owner_words <= kPlanTableSummaryWords * 32;
            for (uint32_t w = 0; w < kPlanTableSummaryOff; ++w) {
                scratch[w] = 0;  // (a deterministic slot)
            }
            for (uint32_t g = summary ? groups : 0; g < kPlanTableSummaryWords; ++g) {
                scratch[kPlanTableSummaryOff + g] = 0;
            }
            scratch[kPlanTableWordActiveBlocks] = active_blocks;
            scratch[kPlanTableWordSplitBlock] = has_split ? misc[kPlanMiscSplit] / stripe_chunk : active_blocks;
            scratch[kPlanTableWordHasSplit] = has_split ? 1 : 0;
            scratch[kPlanTableWordHasSummary] = summary ? kPlanTableSummaryMagic : 0;
            const uint32_t words = bitmap_off + owner_words;
            const uint32_t padded = (words + 15) & ~15u;
            for (uint32_t w = words; w < padded; ++w) {
                scratch[w] = 0;  // (the write is whole 64 B: a deterministic tail)
            }
            noc_async_write(scratch_l1, table.get_noc_addr(core_idx), padded * word_bytes);
        }
        if constexpr (table_only) {
            noc_async_write_barrier();
            return;
        }

        // 4. Bases and 5. rewrite; then write back the second half of the indices and of the rank pages.
        wait_for_step(kStepBases);
        bases_rewrite_and_stage(worker);
        write_back(brisc_indices, index_count);  // (after every worker's kRewritten: the pages are staged too)
        const uint32_t pages = my_rank_pages();
        write_rank_pages(pages / 2, pages);
        noc_async_write_barrier();
    }

    // BRISC waits for the other workers to report `progress`.
    void wait_workers(uint32_t progress) {
        for (uint32_t w = 1; w < kPlanWorkers; ++w) {
            wait_at_least(sem_done(w), progress);
        }
    }
    // NoC transfers between L1s move whole L1_ALIGNMENT (16 B) units.
    static uint32_t l1_transfer_bytes(uint32_t bytes) { return align(bytes, L1_ALIGNMENT); }
    // Gather on core 0, which multicasts the spans back: concurrent multicasts from every core serialize on the
    // NOC. spans(send) calls send(l1, bytes) for each span to multicast. `round` is 1, 2, 3: the arrive count is
    // never reset, so core 0 waits for cores * round arrivals.
    template <typename Spans>
    void exchange(uint32_t round, Spans&& spans) {
        const uint32_t arrive_sem = get_semaphore(kPlanSemArrive);
        const uint32_t go_sem = get_semaphore(kPlanSemGo);
        noc_async_write_barrier();
        noc_semaphore_inc(core_noc_addr(0, arrive_sem), 1);
        noc_async_atomic_barrier();
        if (core_idx == 0) {
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrive_sem), cores * round);
            if constexpr (cores > 1) {
                // Linked: the go value lands after the spans on every core, with no ack round trip between. A span
                // is empty when no index on this chip is set (every row masked); the go value still goes out.
                spans([&](uint32_t l1, uint32_t bytes) {
                    if (bytes != 0) {
                        noc_async_write_multicast(
                            l1, all_cores_mcast_addr(l1), l1_transfer_bytes(bytes), cores - 1, true);
                    }
                });
                noc_async_writes_flushed();  // the previous go value has left misc
                misc[kPlanMiscGo] = round;
                noc_semaphore_set_multicast(
                    misc_l1 + kPlanMiscGo * word_bytes, all_cores_mcast_addr(go_sem), cores - 1);
            }
        } else {
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_sem), round);
        }
    }
    // Queue a copy at the same L1 offset on core zero. The next exchange waits for the write.
    void to_root(uint32_t l1, uint32_t bytes) { noc_async_write(l1, core_noc_addr(0, l1), l1_transfer_bytes(bytes)); }
    // Zero [addr, addr + bytes): up to kZeroSeedBytes from the zeros region, then copies of that seed.
    static void zero(uint32_t addr, uint32_t bytes) {
        const uint32_t seed = std::min(bytes, kZeroSeedBytes);
        for (uint32_t off = 0; off < seed; off += MEM_ZEROS_SIZE) {
            noc_async_write(MEM_ZEROS_BASE, get_noc_addr(addr + off), std::min<uint32_t>(seed - off, MEM_ZEROS_SIZE));
        }
        noc_async_write_barrier();
        for (uint32_t off = seed; off < bytes; off += seed) {
            noc_async_write(addr, get_noc_addr(addr + off), std::min(bytes - off, seed));
        }
    }

    // BRISC (worker 0): drives the steps, the NoC loads, the cross-core exchanges and the table writes.
    void run_driver() {
        constexpr uint32_t worker = 0;
        if constexpr (split_source == kPlanSplitTensor) {
            const auto split = TensorAccessor(split_args, split_arg);
            noc_async_read(split.get_noc_addr(0), misc_l1 + kPlanMiscSplit * word_bytes, sizeof(uint32_t));
        } else if constexpr (split_source == kPlanSplitValue) {
            misc[kPlanMiscSplit] = split_arg;
        }
        if constexpr (active_from != 0) {
            // A chunk before active_from needs no plan: release the workers to return.
            noc_async_read_barrier();
            if (*reinterpret_cast<volatile uint32_t*>(misc_l1 + kPlanMiscSplit * word_bytes) < active_from) {
                post(sem_step, kStepSkip);
                return;
            }
        }
        // Load indices while the NoC clears the bitmap. Workers can bucket indices before the clears finish.
        for_each_run([&](uint32_t index_row, uint32_t col, uint32_t pos, uint32_t len) {
            noc_async_read(
                indices.get_noc_addr(index_row) + col * index_bytes, idx_l1 + pos * index_bytes, len * index_bytes);
        });
        zero(table_image_l1 + bitmap_off * word_bytes, bitmap_words * word_bytes);
        zero(dirty_chunks_l1, l1_transfer_bytes(total_chunks));  // one byte per chunk
        zero(column_l1, array_words * word_bytes);
        noc_async_read_barrier();

        // 1. Scatter, map the dirty chunks and push the dirty copies to their reducers.
        post(sem_step, kStepScatter);
        scatter_and_map(worker);
        uint32_t my_row_end = 0;  // largest row this core needs + 1
        for (uint32_t w = 0; w < kPlanWorkers; ++w) {
            my_row_end = std::max(my_row_end, misc[kPlanMiscRowEnd + w]);
        }
        dirty_maps[kPlanRowEnds * array_words + core_idx] = my_row_end;
        push(0, brisc_reducers);
        wait_at_least(sem_done(1), kPushed);
        noc_async_write(
            row_ends_l1 + core_idx * word_bytes, core_noc_addr(0, row_ends_l1 + core_idx * word_bytes), word_bytes);
        exchange(1, [&](auto&& send) { send(row_ends_l1, cores * word_bytes); });

        // 2. Reduce-scatter. Only rows up to the largest one any core saw are active.
        uint32_t active_rows = 0;
        for (uint32_t core = 0; core < cores; ++core) {
            active_rows = std::max(active_rows, dirty_maps[kPlanRowEnds * array_words + core]);
        }
        const uint32_t active_blocks = div_up(active_rows, stripe_chunk);
        const uint32_t active_words = active_blocks * words_per_block;
        const uint32_t active_chunks = div_up(active_words, kPlanChunkWords);
        // The reduce chunks this core owns: core_idx, core_idx + cores, ...
        const uint32_t my_chunks = core_idx < active_chunks ? div_up(active_chunks - core_idx, cores) : 0;
        misc[kPlanMiscActiveBlocks] = active_blocks;
        misc[kPlanMiscChunks] = my_chunks;
        post(sem_step, kStepReduce);
        or_step(worker);
        wait_workers(kOred);
        for (uint32_t my_chunk = 0; my_chunk < my_chunks; ++my_chunk) {
            if (copies[my_chunk] != 0) {  // chunks no core touched stay zero on core 0 too
                const uint32_t chunk = core_idx + my_chunk * cores;
                const uint32_t chunk_l1 = table_image_l1 + (bitmap_off + chunk * kPlanChunkWords) * word_bytes;
                to_root(chunk_l1, kPlanChunkWords * word_bytes);
            }
        }
        exchange(2, [&](auto&& send) { send(table_image_l1 + bitmap_off * word_bytes, active_words * word_bytes); });
        // 3. Ranks and per-owner partial counts of this core's block ranges.
        const uint32_t ranges = div_up(active_blocks, range_blocks);
        misc[kPlanMiscRanges] = ranges;
        post(sem_step, kStepRanks);
        if constexpr (table_only) {
            noc_async_write_barrier();  // (exchange 2's multicasts) NCRISC and the TRISCs build the owner slot
            return;
        }
        ranks(worker);
        wait_workers(kRanked);
        for_my_ranges([&](uint32_t range, uint32_t first_block, uint32_t end_block) {
            to_root(
                word_ranks_l1 + first_block * words_per_block * rank_bytes,
                (end_block - first_block) * words_per_block * rank_bytes);
            to_root(partials_l1 + range * range_words * word_bytes, range_words * word_bytes);
        });
        exchange(3, [&](auto&& send) {
            send(word_ranks_l1, active_words * rank_bytes);
            send(partials_l1, ranges * range_words * word_bytes);
        });

        // 4. Owner bases and 5. rewrite, all workers; then this core's half of the indices and rank pages (core 0
        // also page 0, the owners' run bases).
        post(sem_step, kStepBases);
        bases_rewrite_and_stage(worker);
        wait_workers(kRewritten);
        const uint32_t pages = my_rank_pages();
        if (core_idx == 0) {
            const auto rank_table = TensorAccessor(rank_args, rank_addr, page_bytes);
            uint32_t* page0 = stage + pages * page_words;
            for (uint32_t i = 0; i < page_words; ++i) {
                page0[i] = i < num_devices ? misc[kPlanMiscBase + i] : 0u;
            }
            noc_async_write(stage_l1 + pages * page_bytes, rank_table.get_noc_addr(0), page_bytes);
        }
        write_rank_pages(0, pages / 2);
        write_back(0, brisc_indices);
    }
};

void kernel_main() {
    PlanWorker worker;
    worker.initialize_workers();
    if constexpr (is_helper) {
        worker.run_helper();
    } else {
        worker.run_driver();
    }
}
