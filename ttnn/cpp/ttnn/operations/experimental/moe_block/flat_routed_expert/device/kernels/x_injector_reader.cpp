// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// x_injector_reader: reads every active expert's token rows of x from DRAM into the tilizer's row-major CB
// Runs on: four x feeders (p.x_feeder_cores), RISCV_0 (BRISC), NoC 1
// Responsibilities:
//  - reads x rows (dispatch buffer, or rows token_index[r] of x: flat_options::x_indexed) from DRAM over NoC 1, every
//    fourth super-block from its offset; rows past an expert's token count are skipped
//  - writes 32-row x super-block-wide chunks into the row-major CB (x_row_major_cb) and its super-block count into CB 6
//  - syncs only through those CBs with x_injector_tilize_compute; the tiles go on via x_injector_writer
// The dispatch buffer is interleaved. Each row spans x_pages_per_row pages. The reader fetches one
// super-block segment (super_block_tiles x 32 bf16 elements) per live row, then publishes chunks of 32
// rows to the tilizer. For indexed X it first reads the token indices into its own BRISC scratch.
// The NCRISC scratch on feeder 0 must remain intact while the other cores pull the schedule.
//
// Runtime arguments 0..2 hold the X address, feeder count and feeder index. The schedule arguments
// follow at 3, then the optional token index address.
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "flat_accessors.hpp"
#include "flat_options.hpp"
#include "expert_schedule.hpp"

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table, or the runtime args: moe_block_args.hpp)
    constexpr uint32_t rm_cb = get_named_compile_time_arg_val("x_row_major_cb");
    constexpr uint32_t row_bytes = get_named_compile_time_arg_val("x_page_bytes");
    constexpr uint32_t num_e = flat_options::local_experts;
    constexpr uint32_t xr = flat_options::x_row_tiles;  // (the x path's sub-blocks: to_x_schedule)
    constexpr uint32_t nsb = flat_options::super_blocks_per_sub_block;
    constexpr uint32_t batch = get_named_compile_time_arg_val("row_chunks_per_read_barrier");
    constexpr uint32_t sbt = flat_options::super_block_tiles;
    constexpr uint32_t seg = sbt * 64;  // one row of a super-block: sbt tiles x 32 bf16
    // x page = row_bytes (x_page_bytes) / pages per row (x_pages_per_row): a token row is PPR consecutive pages (PPR 8
    // at H 4096 spreads every row over the 8 DRAM banks); a segment is one read (page >= seg) or seg / page reads
    constexpr uint32_t ppr = get_named_compile_time_arg_val("x_pages_per_row");
    constexpr uint32_t pread = row_bytes < seg ? row_bytes : seg;
    const auto xg = TensorAccessor(flat_acc::x, moe_block_args::arg(0), row_bytes);
    auto read_seg = [&](uint32_t row, uint32_t j, uint32_t dst) {
        const uint32_t b = j * seg;
        for (uint32_t q = 0; q < seg; q += pread) {
            noc_async_read(xg.get_noc_addr(row * ppr + (b + q) / row_bytes, (b + q) % row_bytes), dst + q, pread);
        }
    };
    // x_indexed: one page holds the whole [1, rows] index row: address it as bank 0's page 0 plus a byte offset
    uint64_t idx_base = 0;
    if constexpr (flat_options::x_indexed) {
        constexpr uint32_t token_index_arg = get_named_compile_time_arg_val("token_index_arg");
        idx_base = TensorAccessor(flat_acc::token_index, moe_block_args::arg(token_index_arg), 4).get_noc_addr(0);
    }
    // (XR x 32 words, <= 512 B: within this RISC's schedule scratch)
    const uint32_t idx_l1 = schedule_scratch(ScratchOwner::Brisc);
    uint32_t in_batch = 0, l1 = 0;
    auto flush = [&]() {
        noc_async_read_barrier();
        cb_push_back(rm_cb, 32 * in_batch);
        in_batch = 0;
    };
    uint32_t num_feeders = moe_block_args::arg(1), feeder_index = moe_block_args::arg(2);
    uint32_t global_sb = 0;  // super-block index in stream order
    // The schedule: the active experts' regions (RT 3.. are the expert_schedule.hpp args, CB 7 this RISC's scratch);
    // the tilizer gets this feeder's super-block count in CB 6.
    ExpertSchedule schedule;
    load_schedule<num_e>(schedule, 3, schedule_scratch(ScratchOwner::Brisc));
    to_x_schedule(schedule);
    {
        const uint32_t total_super_blocks = schedule.total_sub_blocks * nsb;
        cb_reserve_back(tt::CBIndex::c_6, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(tt::CBIndex::c_6)) =
            total_super_blocks > feeder_index ? (total_super_blocks - feeder_index + num_feeders - 1) / num_feeders : 0;
        cb_push_back(tt::CBIndex::c_6, 1);
    }
    for (uint32_t a = 0; a < schedule.entries; ++a) {
        const uint32_t off = schedule.first_row[a], count = schedule.tokens[a];
        const uint32_t subs = (count + xr * 32 - 1) / (xr * 32);
        for (uint32_t s = 0; s < subs; ++s) {
            volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);
            if constexpr (flat_options::x_indexed) {
                bool needs_indices = false;  // does this feeder take any of the sub-block's super-blocks
                for (uint32_t j = 0; j < nsb && !needs_indices; ++j) {
                    needs_indices = (global_sb + j) % num_feeders == feeder_index;
                }
                if (needs_indices) {
                    const uint32_t rows = count - s * xr * 32 < xr * 32 ? count - s * xr * 32 : xr * 32;
                    // whole 32-row groups: the region is padded to 32 rows, so the read stays inside it
                    noc_async_read(
                        idx_base + (off + s * xr * 32) * 4, reinterpret_cast<uint32_t>(idx), (rows + 31) / 32 * 128);
                    noc_async_read_barrier();
                }
            }
            for (uint32_t j = 0; j < nsb; ++j, ++global_sb) {
                if (global_sb % num_feeders != feeder_index) {
                    continue;
                }
                for (uint32_t m = 0; m < xr; ++m) {
                    if (in_batch == 0) {
                        cb_reserve_back(rm_cb, 32 * batch);
                        l1 = get_write_ptr(rm_cb);
                    }
                    const uint32_t dst = l1 + in_batch * 32 * seg;
                    const uint32_t r0 = s * xr * 32 + m * 32;
                    for (uint32_t r = 0; r < 32 && r0 + r < count; ++r) {
                        read_seg(flat_options::x_indexed ? idx[m * 32 + r] : off + r0 + r, j, dst + r * seg);
                    }
                    if (++in_batch == batch) {
                        flush();
                    }
                }
            }
        }
    }
    if (in_batch) {
        flush();
    }
    // leave no NoC transaction in flight (reads, writes, atomics, posted writes): the next program starts clean
    noc_async_full_barrier();
}
