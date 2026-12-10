// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// x_injector_writer: symmetric direct x feeder (4 feeders, zero primary relays, zero helper->primary hop).
// Runs on: all 4 relay cores (p.relay_cores[0..3]), RISCV_1 (NCRISC), NoC 0.
// Responsibilities:
//  - Feeder 0 also acts as schedule leader (reads schedule once and broadcasts SCHED_READY).
//  - Consumes tilized super-blocks from local sb_cb (CB 1, produced by x_injector_tilize_compute on this core).
//  - Writes each super-block g = hb * stride + off directly into BOTH snake heads' x_ring slots
//    (g * per_sb + k) % x_slots using non-blocking TRID pipelining (never couples west & east snakes).
//  - Retires TRIDs asynchronously and increments this feeder's arrival semaphore (x_feeder_arr_sem) on each head.
//
// RT: 0 x_ring addr, 1 head0 xy, 2 head1 xy, 3 stride (4), 4 off (0..3), 5 reserved,
//     6..12 expert_schedule.hpp args
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "flat_options.hpp"
#include "expert_schedule.hpp"

void kernel_main() {
    moe_block_args::load();
    constexpr uint32_t sb_cb = get_named_compile_time_arg_val("x_super_block_cb");
    constexpr uint32_t arr_sem_id = get_named_compile_time_arg_val("x_feeder_arr_sem");
    constexpr uint32_t xr = flat_options::x_row_tiles;
    constexpr uint32_t tb = flat_options::x_tile_bytes;
    constexpr uint32_t x_slots = flat_options::x_ring_xblocks;
    constexpr uint32_t kblk = flat_options::x_block_k_tiles;
    constexpr uint32_t num_e = flat_options::local_experts;
    constexpr uint32_t nsb = flat_options::super_blocks_per_sub_block;
    constexpr uint32_t sbt = flat_options::super_block_tiles;
    constexpr uint32_t per_sb = sbt / kblk;
    constexpr uint32_t sb_tiles = xr * sbt;
    static_assert(sbt % kblk == 0);
    constexpr uint32_t blk_bytes = xr * kblk * tb;
    constexpr uint32_t piece = kblk * tb;

    const uint32_t ring = moe_block_args::arg(0);
    const uint32_t head_xy[2] = {moe_block_args::arg(1), moe_block_args::arg(2)};
    const uint32_t stride = moe_block_args::arg(3);
    const uint32_t off = moe_block_args::arg(4);

    const uint64_t head_arr[2] = {
        get_noc_addr(head_xy[0] >> 16, head_xy[0] & 0xFFFF, get_semaphore(arr_sem_id)),
        get_noc_addr(head_xy[1] >> 16, head_xy[1] & 0xFFFF, get_semaphore(arr_sem_id)),
    };
    volatile tt_l1_ptr uint32_t* head_freed[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6)),
    };

    constexpr uint32_t schedule_args = 6;
    ExpertSchedule schedule;
    load_schedule<num_e>(schedule, schedule_args, schedule_scratch(ScratchOwner::Ncrisc));

    to_x_schedule(schedule);
    const uint32_t tot_sb = schedule.total_sub_blocks * nsb;
    const uint32_t my_sb = tot_sb > off ? (tot_sb - off + stride - 1u) / stride : 0u;

    constexpr uint32_t kChainDepth = 4;
    uint32_t cb_iss = 0, cb_done = 0;
    uint8_t trid_head[kChainDepth] = {0, 0, 0, 0};

    auto chain_retire = [&](uint32_t keep) {
        while (cb_done < cb_iss && !noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
        }
        while (cb_done < cb_iss && (cb_iss - cb_done > keep || ncrisc_noc_nonposted_write_with_transaction_id_flushed(
                                                                   noc_index, 1u + (cb_done % kChainDepth)))) {
            while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, 1u + (cb_done % kChainDepth))) {
            }
            noc_semaphore_inc(head_arr[trid_head[cb_done % kChainDepth]], 1);
            ++cb_done;
        }
    };

    // Prefer writing local head first (west feeders 0,2 -> head 0 first; east feeders 1,3 -> head 1 first)
    const uint32_t h_first = (stride == 2u) ? (off & 1u) : ((off >= 2u) ? 1u : 0u);

    for (uint32_t hb = 0; hb < my_sb; ++hb) {
        const uint32_t g = hb * stride + off;
        const uint32_t lr = sub_block_row_tiles(schedule, g / nsb);
        ASSERT(lr >= 1 && lr <= xr);
        // Poll TRID retirements while waiting for tilizer to finish sb_cb
        while (!cb_pages_available_at_front(sb_cb, sb_tiles)) {
            chain_retire(kChainDepth);
        }
        cb_wait_front(sb_cb, sb_tiles);
        const uint32_t src = get_read_ptr(sb_cb);
        const uint32_t need = g * per_sb + per_sb;
        const uint32_t n_heads = (head_xy[0] == head_xy[1]) ? 1u : 2u;
        uint32_t h_mask = (n_heads == 1u) ? 0x1u : 0x3u;
        while (h_mask) {
            bool progress = false;
            invalidate_l1_cache();
            for (uint32_t hi = 0; hi < n_heads; ++hi) {
                const uint32_t h = (n_heads == 1u) ? 0u : (hi ^ h_first);
                if (!(h_mask & (1u << h))) {
                    continue;
                }
                if (need <= *head_freed[h] + x_slots) {
                    chain_retire(kChainDepth - 1u);
                    const uint32_t slot = cb_iss % kChainDepth;
                    const uint32_t trid = 1u + slot;
                    const uint32_t hxy = head_xy[h];
                    for (uint32_t k = 0; k < per_sb; ++k) {
                        const uint32_t dst = ring + ((g * per_sb + k) % x_slots) * blk_bytes;
                        for (uint32_t m = 0; m < lr; ++m) {
                            noc_async_write_one_packet_with_trid(
                                src + (m * sbt + k * kblk) * tb,
                                get_noc_addr(hxy >> 16, hxy & 0xFFFF, dst + m * piece),
                                piece,
                                trid,
                                write_cmd_buf,
                                noc_index,
                                flat_options::x_vc);
                        }
                    }
                    trid_head[slot] = static_cast<uint8_t>(h);
                    ++cb_iss;
                    h_mask &= ~(1u << h);
                    progress = true;
                }
            }
            chain_retire(kChainDepth);
            if (!progress) {
                invalidate_l1_cache();
            }
        }
        // Only need data read out of local L1 before releasing sb_cb back to tilizer!
        noc_async_writes_flushed();
        cb_pop_front(sb_cb, sb_tiles);
    }

    chain_retire(0);
    noc_async_write_set_trid(0);
    noc_async_write_barrier();
    noc_async_full_barrier();
}
