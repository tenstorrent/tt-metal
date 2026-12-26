// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// down_weight_reader: streams a down core's down weights from DRAM; with row-major y, also writes y
// Runs on: down cores (one kernel per column-width group), RISCV_1 (NCRISC), NoC 0
//
// Down weights. This core's slice of every scheduled expert's down weights is a sequence of [K block x columns]
// blocks, one read per block from a contiguous run in one DRAM bank: block k in the bank named by entry k % banks of
// this core's bank pattern (the bank(s) nearest the core; FlatRoutedExpertPlan::down_bank_pattern). The
// blocks go into the in1 ring of down_compute.cpp, up to `batch` reads per read barrier. The ring holds about two
// experts' blocks, so the next expert's blocks load while the current one computes.
//
// y. With row-major y (flat_options::y_row_major) the y rows are written from here, on NoC 0, because the BRISC's
// NoC 1 carries the h chain (down_core_writer.cpp); the row-major y writer (y_row_major.hpp) is polled while the
// weight reads wait. When the op runs with the combine, the same writer hands the rows to the combine's cores instead
// of writing DRAM, and this kernel reports each finished expert to the combine (combine_done.hpp).
//
// Named compile-time args: down_weight_cb (the in1 CB), weight_tile_bytes, down_weight_reads_per_barrier; flat_options:
// down_block_tiles (tiles per block), down_blocks_per_expert, local_experts, row_tiles_per_sub_block, down_columns (y
// tile columns this core writes), hidden_tiles (y tile columns in all)
// Runtime args: 0 down weights address, 1 this core's bank pattern (4 bits an entry), 2 byte offset of this core's
// region base in its banks,
// 3.. the schedule args (expert_schedule.hpp); with row-major y then the y address and this core's first y tile
// column; running with the combine then this core's writer index, report and hand-off args (flat_program.hpp)
#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "combine_done.hpp"
#include "expert_schedule.hpp"
#include "flat_options.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "y_row_major.hpp"
#include "ksplit_rs.hpp"

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table, or the runtime args: moe_block_args.hpp)
    constexpr uint32_t in1_cb = get_named_compile_time_arg_val("down_weight_cb");
    constexpr uint32_t block_tiles = flat_options::down_block_tiles;
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("weight_tile_bytes");
    constexpr uint32_t batch = get_named_compile_time_arg_val("down_weight_reads_per_barrier");
    constexpr uint32_t local_experts = flat_options::local_experts;
    static_assert(flat_options::row_tiles_per_sub_block == kSubBlockRowTiles);
    constexpr uint32_t y_columns = flat_options::down_columns;
    constexpr uint32_t y_hidden_tiles = flat_options::hidden_tiles;
    constexpr uint32_t block_bytes = block_tiles * tile_bytes;
    constexpr uint32_t blocks_per_expert = flat_options::down_blocks_per_expert;
    constexpr uint32_t banks = flat_options::down_weight_banks;
    constexpr uint32_t ring_blocks = flat_options::down_weight_ring_blocks;
    constexpr bool reads_per_load = flat_options::down_weights_per_load;
    constexpr bool writes_y = flat_options::y_row_major;

    // The layout (defined at FlatRoutedExpertPlan::down_bank_pattern): block k is in bank pos_bank[j], j = k % banks
    // (arg 1: entry j's bank in bits 4 j ..), (k / banks) x pos_count[j] + pos_rank[j] blocks past the core's region
    // base there - pos_count[j]: the pattern's entries naming that bank, pos_rank[j]: those before j
    const uint32_t pattern = moe_block_args::arg(1);
    const uint32_t run_address = moe_block_args::arg(0) + moe_block_args::arg(2);
    uint32_t pos_bank[banks], pos_count[banks], pos_rank[banks];
    for (uint32_t j = 0; j < banks; ++j) {
        pos_bank[j] = (pattern >> (4 * j)) & 0xF;
        pos_count[j] = 0;
        pos_rank[j] = 0;
        for (uint32_t i = 0; i < banks; ++i) {
            const uint32_t b = (pattern >> (4 * i)) & 0xF;
            pos_count[j] += b == pos_bank[j];
            pos_rank[j] += (b == pos_bank[j] && i < j);
        }
    }
    // LAB (FLAT_LAB_FLAGS 16): the down weight reads on NoC 1 (y and the reduce-scatter stay on this RISC's NoC 0).
    // The BRISC owns NoC 1: it never uses the read command buffer again once it has published the schedule (CB 6), so
    // the reads start after that, and complete by transaction id (the response counter is not this RISC's alone).
    constexpr bool reads_noc1 = (flat_options::lab_flags & 16) != 0;
    // LAB (flag 32 too): a batch that found room in the ring at once (the compute is catching up with the reads) goes
    // over NoC 1; one that waited for room (the ring was full) goes over NoC 0, off the h exchange's NoC
    constexpr bool adaptive = reads_noc1 && (flat_options::lab_flags & 32) != 0;
    // Bits 10-13 (sub-blocks, 0: off) with bit 14: NoC 1 only for a call whose experts average fewer sub-blocks than
    // that. Short experts wait on their weights, and two NoCs deliver them faster at a low clock. Long experts wait on
    // h, which has NoC 1 to itself when these reads stay on NoC 0.
    constexpr uint32_t long_expert = (flat_options::lab_flags >> 10) & 15;
    constexpr bool by_average = (flat_options::lab_flags & (1u << 14)) != 0;
    static_assert(long_expert == 0 || by_average);
    uint8_t read_noc = reads_noc1 ? 1 : noc_index;
    constexpr uint32_t kReadTrid = 8;
    auto block_source = [&](uint32_t block) {
        const uint32_t j = block % banks;
        return get_noc_addr_from_bank_id<true>(
            pos_bank[j], run_address + ((block / banks) * pos_count[j] + pos_rank[j]) * block_bytes, read_noc);
    };

    constexpr uint32_t schedule_args = 3;
    ExpertSchedule schedule;
    load_schedule<local_experts>(schedule, schedule_args, schedule_scratch(ScratchOwner::Ncrisc));
    // The blocks this core reads, in order. With down_weights_per_load (a pinned schedule) a load's blocks are read
    // once, into the load's ring region, and the compute frees them after the load's last use; otherwise each entry's
    // blocks are read in turn (a pinned expert's chunks each read its blocks again), into the next ring slots.
    const uint32_t total = (reads_per_load ? schedule.loads : schedule.entries) * blocks_per_expert;
    const uint32_t ring_base = get_write_ptr(in1_cb);  // (nothing pushed yet)
    auto destination = [&](uint32_t block, uint32_t in_batch) {
        if constexpr (reads_per_load) {
            const uint32_t region = schedule.load_region[block / blocks_per_expert];
            return ring_base + (region * blocks_per_expert + block % blocks_per_expert) * block_bytes;
        } else {
            return get_write_ptr(in1_cb) + in_batch * block_bytes;
        }
    };
    auto expert_block = [&](uint32_t block) {
        const uint32_t expert = reads_per_load ? schedule.load_expert[block / blocks_per_expert]
                                               : schedule.expert[block / blocks_per_expert];
        return expert * blocks_per_expert + block % blocks_per_expert;
    };

    // the y writer (row-major y), and its progress reports when running with the combine
    using YWriter =
        std::conditional_t<writes_y, RowMajorYWriter<tt::CBIndex::c_16, y_columns, y_hidden_tiles>, NoYWriter>;
    constexpr uint32_t y_args = schedule_args + kScheduleArgs;
    YWriter y_writer(writes_y ? moe_block_args::arg(y_args) : 0, writes_y ? moe_block_args::arg(y_args + 1) : 0);
    CombineProgress<> combine_progress;
    combine_progress.init(schedule, local_experts, true);
    uint32_t sub_blocks_written = 0;
    // (LAB K-split: the team's reduce-scatter, polled here: RS args after the schedule args)
    constexpr uint32_t ks = flat_options::down_ksplit;
    TeamReduceScatter<ks, flat_options::row_tiles_per_sub_block> rs;
    if constexpr (ks > 1) {
        rs.init(flat_options::rs_arg_base, schedule.total_sub_blocks);
    }
    auto poll_y = [&]() {
        if constexpr (ks > 1) {
            rs.poll();
        }
        if constexpr (writes_y) {
            y_writer.issue(schedule);
            if (y_writer.retire(schedule)) {
                ++sub_blocks_written;
                combine_progress.wrote(schedule.expert[y_writer.done_entry]);
                combine_progress.report(false);
            }
        }
    };

    if constexpr (reads_noc1 && long_expert != 0) {
        read_noc = schedule.total_sub_blocks < long_expert * schedule.entries ? 1 : noc_index;
    }
    if constexpr (reads_noc1) {
        while (*get_cb_tiles_received_ptr(tt::CBIndex::c_6) == 0) {
            invalidate_l1_cache();
        }
    }
    // LAB: a rolling window of reads by transaction id, each block published as it lands in order, instead of batches
    // with a barrier (ids 1 .. 6 on this NoC: the reduce-scatter has 7, the y writer 8 ..)
    constexpr uint32_t window = get_named_compile_time_arg_val("down_read_window");
    static_assert(window == 0 || (window <= 6 && !reads_noc1));
    if constexpr (window != 0) {
        constexpr uint32_t w = window ? window : 1;
        uint32_t issued = 0, landed = 0;
        while (landed < total) {
            invalidate_l1_cache();
            while (issued < total && issued - landed < w &&
                   cb_pages_reservable_at_back(in1_cb, (issued - landed + 1) * block_tiles)) {
                uint32_t dst;
                if constexpr (reads_per_load) {
                    dst = destination(issued, 0);
                } else {
                    dst = ring_base + (issued % ring_blocks) * block_bytes;
                }
                noc_async_read_set_trid(1 + issued % w);
                noc_async_read(block_source(expert_block(issued)), dst, (flat_options::lab_flags & (1u << 23)) ? 64u : block_bytes);
                ++issued;
            }
            while (landed < issued) {
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + landed % w)) {
                    break;
                }
                cb_push_back(in1_cb, block_tiles);
                ++landed;
            }
            poll_y();
        }
        noc_async_read_set_trid(0);
    }
    for (uint32_t block = window != 0 ? total : 0; block < total;) {
        uint32_t count = total - block < batch ? total - block : batch;
        if constexpr (reads_per_load) {
            // a batch must not straddle a load boundary: its reservation could need slots of the next load, which a
            // pinned schedule frees only once a later load retires (a deadlock)
            const uint32_t load_left = blocks_per_expert - block % blocks_per_expert;
            count = count < load_left ? count : load_left;
        } else {
            // a batch must not straddle the ring's end either: block b sits in ring slot b % ring_blocks (as the
            // compute reads it), while a batch's reads land linearly from the write pointer, past the ring's end
            const uint32_t ring_left = ring_blocks - block % ring_blocks;
            count = count < ring_left ? count : ring_left;
        }
        uint32_t landing[batch];
        bool waited = false;
        for (uint32_t i = 0; i < count; ++i) {
            while (!cb_pages_reservable_at_back(in1_cb, (i + 1) * block_tiles)) {
                waited = true;
                poll_y();
            }
            cb_reserve_back(in1_cb, (i + 1) * block_tiles);
            landing[i] = destination(block + i, i);
        }
        if constexpr (adaptive) {
            read_noc = waited ? noc_index : 1;
        }
        const bool by_trid = reads_noc1 && read_noc != noc_index;
        for (uint32_t i = 0; i < count; ++i) {
            if (by_trid) {
                noc_async_read_set_trid(kReadTrid + i, read_noc);
            }
            noc_async_read(block_source(expert_block(block + i)), landing[i], (flat_options::lab_flags & (1u << 23)) ? 64u : block_bytes, read_noc);  // LABFREE
        }
        if (by_trid) {
            while (!noc_cmd_buf_ready(read_noc, read_cmd_buf)) {
            }
            for (uint32_t i = 0; i < count; ++i) {
                while (!ncrisc_noc_read_with_transaction_id_flushed(read_noc, kReadTrid + i)) {
                    poll_y();
                }
            }
            invalidate_l1_cache();
        } else {
            while (!ncrisc_noc_reads_flushed(noc_index)) {
                poll_y();
            }
            noc_async_read_barrier();
        }
        cb_push_back(in1_cb, count * block_tiles);
        if constexpr (ks > 1) {
            rs.poll();
        }
        block += count;
    }
    if constexpr (reads_noc1) {
        noc_async_read_set_trid(0, 1);
    }
    if constexpr (ks > 1) {
        while (!rs.done()) {
            poll_y();  // (the y writer too: compute waits on both)
        }
        noc_async_write_set_trid(0);
    }
    if constexpr (writes_y) {
        while (sub_blocks_written < schedule.total_sub_blocks) {
            invalidate_l1_cache();
            poll_y();
        }
        y_writer.finish();
        noc_async_write_barrier();
        combine_progress.report();    // the experts this core writes nothing of
        noc_async_write_set_trid(0);  // (the next program's plain writes carry ID 0)
    }
    // leave no NoC transaction in flight (reads, writes, atomics, posted writes): the next program starts clean
    noc_async_full_barrier();
}
