// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Gather packed rows by expert index into the input CB.
// Two 512-element Kimi rows share one physical tile. DRAM reads need 64-byte alignment,
// so gather their exponent blocks separately and splice the relevant two halves in L1.
// A 1024-element row segment already fills a whole tile.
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
    constexpr uint32_t sbt = flat_options::super_block_tiles;
    constexpr uint32_t tile = flat_options::x_tile_bytes;
    constexpr uint32_t gathered_tiles = 32;
    static_assert(flat_options::x_indexed && tile == 1088 && (sbt == 32 || sbt == 16));
    const auto xg = TensorAccessor(flat_acc::x, moe_block_args::arg(0), row_bytes);
    // x_indexed: one page holds the whole [1, rows] index row: address it as bank 0's page 0 plus a byte offset
    uint64_t idx_base = 0;
    if constexpr (flat_options::x_indexed) {
        constexpr uint32_t token_index_arg = get_named_compile_time_arg_val("token_index_arg");
        idx_base = TensorAccessor(flat_acc::token_index, moe_block_args::arg(token_index_arg), 4).get_noc_addr(0);
    }
    // (XR x 32 words, <= 512 B: within this RISC's schedule scratch)
    const uint32_t idx_l1 = schedule_scratch(ScratchOwner::Brisc);
    constexpr uint32_t batch = get_named_compile_time_arg_val("row_chunks_per_read_barrier");
    // Multi-row activation blocks compete with the gate/up prefetch when it can issue
    // multiple reads per core. In that configuration, break up each 32-row gather.
    // Two waits at rows 12 and 24 suppressed long combine stalls on Blackhole.
    // With one weight read in flight the same waits increase block latency.
    constexpr bool limit_read_bursts = xr > 1 && flat_options::gate_up_reads_in_flight > 1;
    constexpr uint32_t rows_per_burst = 12;
    uint32_t in_batch = 0, l1 = 0;
    const auto flush = [&]() {
        noc_async_read_barrier();
        cb_push_back(rm_cb, gathered_tiles * in_batch);
        in_batch = 0;
    };
    uint32_t stride = moe_block_args::arg(1), soff = moe_block_args::arg(2);
    uint32_t g = 0;  // super-block index in stream order
    // The schedule: the active experts' regions (RT 3.. are the expert_schedule.hpp args, CB 7 this RISC's scratch);
    // the tilizer gets this relay's super-block count in CB 6.
    ExpertSchedule schedule;
    load_schedule<num_e>(schedule, 3, schedule_scratch(ScratchOwner::Brisc));
    to_x_schedule(schedule);
    {
        const uint32_t tot = schedule.total_sub_blocks * nsb;
        cb_reserve_back(tt::CBIndex::c_6, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(tt::CBIndex::c_6)) =
            (tot > soff ? (tot - soff + stride - 1) / stride : 0) | (soff << 16) | (stride << 24);
        cb_push_back(tt::CBIndex::c_6, 1);
    }
    for (uint32_t a = 0; a < schedule.entries; ++a) {
        const uint32_t off = schedule.first_row[a], count = schedule.tokens[a];
        const uint32_t subs = (count + xr * 32 - 1) / (xr * 32);
        for (uint32_t s = 0; s < subs; ++s) {
            volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);
            if constexpr (flat_options::x_indexed) {
                bool mine = false;  // does this relay take any of the sub-block's super-blocks
                for (uint32_t j = 0; j < nsb && !mine; ++j) {
                    mine = (g + j) % stride == soff;
                }
                if (mine) {
                    const uint32_t rows = count - s * xr * 32 < xr * 32 ? count - s * xr * 32 : xr * 32;
                    // whole 32-row groups: the region is padded to 32 rows, so the read stays inside it
                    noc_async_read(
                        idx_base + (off + s * xr * 32) * 4, reinterpret_cast<uint32_t>(idx), (rows + 31) / 32 * 128);
                    noc_async_read_barrier();
                }
            }
            for (uint32_t j = 0; j < nsb; ++j, ++g) {
                if (g % stride != soff) {
                    continue;
                }
                for (uint32_t m = 0; m < xr; ++m) {
                    if (in_batch == 0) {
                        cb_reserve_back(rm_cb, gathered_tiles * batch);
                        l1 = get_write_ptr(rm_cb);
                    }
                    const uint32_t dst = l1 + in_batch * gathered_tiles * tile;
                    const uint32_t r0 = s * xr * 32 + m * 32;
                    const uint32_t live = r0 >= count ? 0 : (count - r0 < 32 ? count - r0 : 32);
                    const uint32_t start = j * sbt;
                    const uint32_t at = (start / gathered_tiles) * tile;
                    const uint32_t half = (start % gathered_tiles) * 32;
                    if constexpr (limit_read_bursts) {
                        const auto* rows = idx + m * 32;
                        for (uint32_t r = 0; r < live; ++r) {
                            if (r != 0 && r % rows_per_burst == 0) {
                                noc_async_read_barrier();
                            }
                            const auto addr = xg.get_noc_addr(rows[r], at);
                            noc_async_read_one_packet(addr, dst + r * 64, 64);
                            noc_async_read_one_packet(
                                addr + 64 + half, dst + gathered_tiles * 64 + r * 1024 + half, sbt * 32);
                        }
                    } else {
                        const auto fetch = [&](uint32_t r, uint64_t addr) {
                            noc_async_read_one_packet(addr, dst + r * 64, 64);
                            noc_async_read_one_packet(
                                addr + 64 + half, dst + gathered_tiles * 64 + r * 1024 + half, sbt * 32);
                        };
                        uint32_t r = 0;
                        for (; r + 4 <= live; r += 4) {
                            const uint64_t a = xg.get_noc_addr(idx[m * 32 + r], at);
                            const uint64_t b = xg.get_noc_addr(idx[m * 32 + r + 1], at);
                            const uint64_t c = xg.get_noc_addr(idx[m * 32 + r + 2], at);
                            const uint64_t d = xg.get_noc_addr(idx[m * 32 + r + 3], at);
                            fetch(r, a);
                            fetch(r + 1, b);
                            fetch(r + 2, c);
                            fetch(r + 3, d);
                        }
                        for (; r < live; ++r) {
                            fetch(r, xg.get_noc_addr(idx[m * 32 + r], at));
                        }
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
