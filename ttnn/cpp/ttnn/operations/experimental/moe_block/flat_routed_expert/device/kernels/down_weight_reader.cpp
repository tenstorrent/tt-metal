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
#include "flat_preload_here.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "y_row_major.hpp"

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
    auto block_source = [&](uint32_t block) {
        const uint32_t j = block % banks;
        return get_noc_addr_from_bank_id<true>(
            pos_bank[j], run_address + ((block / banks) * pos_count[j] + pos_rank[j]) * block_bytes);
    };

    constexpr uint32_t schedule_args = 3;
    ExpertSchedule schedule;
    load_schedule<local_experts>(schedule, schedule_args, schedule_scratch(ScratchOwner::Ncrisc));
    // The blocks this core reads, in order. With down_weights_per_load (a pinned schedule) a load's blocks are read
    // once, into the load's ring region, and the compute frees them after the load's last use; otherwise each entry's
    // blocks are read in turn (a pinned expert's chunks each read its blocks again), into the next ring slots.
    uint32_t total = (reads_per_load ? schedule.loads : schedule.entries) * blocks_per_expert;
    // preload: the first preload_down_loads loads' (entries') blocks are read by a preload_only launch into the ring
    // (the same slots these reads would fill); this launch counts them landed and reads from the next block on
    const uint32_t pre_dn = flat_preload::down_loads();  // (0 on a core a preload left out)
    const uint32_t pre_loads = (reads_per_load ? schedule.loads : schedule.entries) < pre_dn
                                   ? (reads_per_load ? schedule.loads : schedule.entries)
                                   : pre_dn;
    const uint32_t pre_blocks = pre_loads * blocks_per_expert;
    if constexpr (flat_options::preload_only) {
        total = pre_blocks;
    }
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
    auto poll_y = [&]() {
        if constexpr (writes_y && !flat_options::preload_only) {
            y_writer.issue(schedule);
            if (y_writer.retire(schedule)) {
                ++sub_blocks_written;
                combine_progress.wrote(schedule.expert[y_writer.done_entry]);
                combine_progress.report(false);
            }
        }
    };

    // svc_down (FLAT_FEATURES): the DRISC service copies this core's blocks (a device seat: its control page here, its
    // queue and doorbell in the seat DRISC's L1, written over NoC 0). A load's blocks are contiguous in the bank and in
    // the ring region, so each command copies up to CHUNK of them; up to 8 queued; a chunk is pushed once done_count
    // covers it. The NCRISC is then left with the row-major y hand-off.
    constexpr bool svc = get_named_compile_time_arg_val("down_svc") != 0;
    if constexpr (svc) {
        static_assert(reads_per_load, "svc_down: the ring takes whole loads (pinned regions)");
        constexpr uint32_t a = get_named_compile_time_arg_val("down_svc_args_at");
        const uint32_t sx = moe_block_args::arg(a), sy = moe_block_args::arg(a + 1);
        const uint64_t q_noc = get_noc_addr(sx, sy, moe_block_args::arg(a + 2));
        const uint64_t bell_noc = get_noc_addr(sx, sy, moe_block_args::arg(a + 3));
        volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(moe_block_args::arg(a + 4));
        const uint32_t bank_xy = moe_block_args::arg(a + 5), my_xy = moe_block_args::arg(a + 6);
        const uint32_t chunk = moe_block_args::arg(a + 7);
        const uint32_t per_load = (blocks_per_expert + chunk - 1) / chunk;
        // (preload: commands c0 .. of this launch's loads - a preload_only launch the first pre_loads' commands, a
        // preloaded launch the rest, its preloaded blocks pushed as landed first)
        const uint32_t c_pre = pre_loads * per_load;
        const uint32_t c0 = flat_options::preload_only ? 0 : c_pre;
        const uint32_t n_cmd = flat_options::preload_only ? c_pre : schedule.loads * per_load;
        if constexpr (!flat_options::preload_only) {
            if (pre_blocks) {
                cb_reserve_back(in1_cb, pre_blocks * block_tiles);
                cb_push_back(in1_cb, pre_blocks * block_tiles);
            }
        }
        struct Cmd {
            uint32_t src_lo, src_hi, dst_lo, dst_hi, size;
            uint16_t src_xy, dst_xy;
        };
        const uint32_t mirror = schedule_scratch(ScratchOwner::Ncrisc) + flat_options::schedule_scratch_bytes;
        volatile tt_l1_ptr Cmd* q = reinterpret_cast<volatile tt_l1_ptr Cmd*>(mirror);
        invalidate_l1_cache();
        const uint32_t base = *done;  // (done_count and the doorbell run over the seat's life; each call drains)
        auto blocks_of = [&](uint32_t c) {
            const uint32_t k0 = (c % per_load) * chunk;
            return blocks_per_expert - k0 < chunk ? blocks_per_expert - k0 : chunk;
        };
        uint32_t issued = c0, pushed = c0, reserved_blocks = 0;
        while (pushed < n_cmd) {
            invalidate_l1_cache();
            if (issued < n_cmd && issued - pushed < 8) {
                const uint32_t nb = blocks_of(issued);
                if (cb_pages_reservable_at_back(in1_cb, (reserved_blocks + nb) * block_tiles)) {
                    const uint32_t l = issued / per_load, k0 = (issued % per_load) * chunk;
                    const uint32_t e = (base + issued - c0) & 7;
                    q[e].src_lo = run_address + (schedule.load_expert[l] * blocks_per_expert + k0) * block_bytes;
                    q[e].src_hi = 0;
                    q[e].dst_lo = ring_base + (schedule.load_region[l] * blocks_per_expert + k0) * block_bytes;
                    q[e].dst_hi = 0;
                    q[e].size = nb * block_bytes;
                    q[e].src_xy = static_cast<uint16_t>(bank_xy);
                    q[e].dst_xy = static_cast<uint16_t>(my_xy & 0xFFF);
                    noc_async_write(mirror, q_noc, 8 * sizeof(Cmd));
                    noc_async_write_barrier();  // (the queue entry lands before the doorbell counts it)
                    noc_inline_dw_write(bell_noc, base + issued - c0 + 1);
                    reserved_blocks += nb;
                    ++issued;
                }
            }
            const uint32_t completed = c0 + (*done - base);
            while (pushed < completed) {
                const uint32_t nb = blocks_of(pushed);
                cb_reserve_back(in1_cb, reserved_blocks * block_tiles);  // (already reservable: no wait)
                cb_push_back(in1_cb, nb * block_tiles);
                reserved_blocks -= nb;
                ++pushed;
            }
            poll_y();
        }
        noc_async_write_barrier();
    }
    uint32_t first_block = 0;
    if constexpr (!flat_options::preload_only && !svc) {
        if (pre_blocks) {
            cb_reserve_back(in1_cb, pre_blocks * block_tiles);
            cb_push_back(in1_cb, pre_blocks * block_tiles);
            first_block = pre_blocks;
        }
    }
    for (uint32_t block = first_block; block < (svc ? 0u : total);) {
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
        for (uint32_t i = 0; i < count; ++i) {
            while (!cb_pages_reservable_at_back(in1_cb, (i + 1) * block_tiles)) {
                poll_y();
            }
            cb_reserve_back(in1_cb, (i + 1) * block_tiles);
            landing[i] = destination(block + i, i);
        }
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_read(block_source(expert_block(block + i)), landing[i], block_bytes);
        }
        while (!ncrisc_noc_reads_flushed(noc_index)) {
            poll_y();
        }
        noc_async_read_barrier();
        cb_push_back(in1_cb, count * block_tiles);
        block += count;
    }
    if constexpr (flat_options::preload_only) {
        noc_async_full_barrier();
        return;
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
