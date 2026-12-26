// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// x_injector_writer: symmetric direct x feeder (one of four).
// Runs on: all four feeders (p.x_feeder_cores[0..3]), RISCV_1 (NCRISC), NoC 0.
// Responsibilities:
//  - Feeder 0 also acts as schedule leader (reads the schedule once and signals each worker).
//  - Consumes tilized super-blocks from local sb_cb (CB 1, produced by x_injector_tilize_compute on this core).
//  - Writes each super-block global_sb = local_sb * num_feeders + feeder_index directly into both snake heads'
//    x_ring slots (global_sb * blocks_per_super_block + k) % x_slots using non-blocking TRID pipelining.
//  - Retires TRIDs asynchronously and increments this feeder's arrival semaphore (x_feeder_arr_sem) on each head.
//
// RT: 0 x_ring addr, 1 head0 xy, 2 head1 xy, 3 num_feeders (4), 4 feeder_index (0..3),
//     5..11 expert_schedule.hpp args
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "flat_options.hpp"
#include "expert_schedule.hpp"
#include "lab_prof.hpp"

void kernel_main() {
    moe_block_args::load();
    constexpr uint32_t sb_cb = get_named_compile_time_arg_val("x_super_block_cb");
    constexpr uint32_t arrival_sem_id = get_named_compile_time_arg_val("x_feeder_arr_sem");
    constexpr uint32_t xr = flat_options::x_row_tiles;
    constexpr uint32_t tb = flat_options::x_tile_bytes;
    constexpr uint32_t x_slots = flat_options::x_ring_xblocks;
    constexpr uint32_t kblk = flat_options::x_block_k_tiles;
    constexpr uint32_t num_e = flat_options::local_experts;
    constexpr uint32_t nsb = flat_options::super_blocks_per_sub_block;
    constexpr uint32_t sbt = flat_options::super_block_tiles;
    constexpr uint32_t blocks_per_super_block = sbt / kblk;
    constexpr uint32_t sb_tiles = xr * sbt;
    static_assert(sbt % kblk == 0);
    constexpr uint32_t block_bytes = xr * kblk * tb;
    constexpr uint32_t packet_bytes = kblk * tb;

    const uint32_t x_ring = moe_block_args::arg(0);
    const uint32_t head_xy[2] = {moe_block_args::arg(1), moe_block_args::arg(2)};
    const uint32_t num_feeders = moe_block_args::arg(3);
    const uint32_t feeder_index = moe_block_args::arg(4);

    const uint64_t head_arrival_addr[2] = {
        get_noc_addr(head_xy[0] >> 16, head_xy[0] & 0xFFFF, get_semaphore(arrival_sem_id)),
        get_noc_addr(head_xy[1] >> 16, head_xy[1] & 0xFFFF, get_semaphore(arrival_sem_id)),
    };
    volatile tt_l1_ptr uint32_t* freed_blocks[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(flat_options::x_head0_freed_sem)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(flat_options::x_head1_freed_sem)),
    };

    constexpr uint32_t schedule_args = 5;
    ExpertSchedule schedule;
    load_schedule<num_e>(schedule, schedule_args, schedule_scratch(ScratchOwner::Ncrisc));

    to_x_schedule(schedule);
    const uint32_t total_super_blocks = schedule.total_sub_blocks * nsb;
    const uint32_t feeder_super_blocks =
        total_super_blocks > feeder_index ? (total_super_blocks - feeder_index + num_feeders - 1u) / num_feeders : 0u;

    constexpr uint32_t kMaxInflightBatches = 4;
    uint32_t batches_issued = 0, batches_retired = 0;
    uint8_t batch_destination[kMaxInflightBatches] = {0, 0, 0, 0};

    auto retire_batches = [&](uint32_t max_pending) {
        while (batches_retired < batches_issued && !noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
        }
        while (batches_retired < batches_issued && (batches_issued - batches_retired > max_pending ||
                                                    ncrisc_noc_nonposted_write_with_transaction_id_flushed(
                                                        noc_index, 1u + (batches_retired % kMaxInflightBatches)))) {
            while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(
                noc_index, 1u + (batches_retired % kMaxInflightBatches))) {
            }
            noc_semaphore_inc(head_arrival_addr[batch_destination[batches_retired % kMaxInflightBatches]], 1);
            ++batches_retired;
        }
    };

    // Prefer writing local head first (even feeders prefer west, odd feeders east).
    const uint32_t preferred_head = feeder_index & 1u;

    uint32_t lab_wd = 0, lab_wc = 0, lab_fl = 0;  // (LAB: waiting for tilized x / head credits / writes leaving L1)
    for (uint32_t local_sb = 0; local_sb < feeder_super_blocks; ++local_sb) {
        const uint32_t global_sb = local_sb * num_feeders + feeder_index;
        const uint32_t active_row_tiles = sub_block_row_tiles(schedule, global_sb / nsb);
        ASSERT(active_row_tiles >= 1 && active_row_tiles <= xr);
        // Poll TRID retirements while waiting for tilizer to finish sb_cb.
        LAB_WAIT(lab_wd, while (!cb_pages_available_at_front(sb_cb, sb_tiles)) { retire_batches(kMaxInflightBatches); });
        cb_wait_front(sb_cb, sb_tiles);
        const uint32_t src = get_read_ptr(sb_cb);
        const uint32_t required_blocks = global_sb * blocks_per_super_block + blocks_per_super_block;
        uint32_t pending_heads = 0x3u;
        while (pending_heads) {
            bool progress = false;
            invalidate_l1_cache();
            for (uint32_t step = 0; step < 2u; ++step) {
                const uint32_t head = step ^ preferred_head;
                if (!(pending_heads & (1u << head))) {
                    continue;
                }
                if (required_blocks <= *freed_blocks[head] + x_slots) {
                    retire_batches(kMaxInflightBatches - 1u);
                    const uint32_t slot = batches_issued % kMaxInflightBatches;
                    const uint32_t trid = 1u + slot;
                    const uint32_t dst_xy = head_xy[head];
                    for (uint32_t k = 0; k < blocks_per_super_block; ++k) {
                        const uint32_t dst =
                            x_ring + ((global_sb * blocks_per_super_block + k) % x_slots) * block_bytes;
                        for (uint32_t m = 0; m < active_row_tiles; ++m) {
                            noc_async_write_one_packet_with_trid(
                                src + (m * sbt + k * kblk) * tb,
                                get_noc_addr(dst_xy >> 16, dst_xy & 0xFFFF, dst + m * packet_bytes),
                                (flat_options::lab_flags & (1u << 26)) ? 64u : packet_bytes,  // LABFREE2
                                trid,
                                write_cmd_buf,
                                noc_index,
                                flat_options::x_vc);
                        }
                    }
                    batch_destination[slot] = static_cast<uint8_t>(head);
                    ++batches_issued;
                    pending_heads &= ~(1u << head);
                    progress = true;
                }
            }
            retire_batches(kMaxInflightBatches);
            if (!progress) {
                LAB_WAIT(lab_wc, for (uint32_t i = 0; i < 4; ++i) { invalidate_l1_cache(); });
            }
        }
        // Only need data read out of local L1 before releasing sb_cb back to tilizer.
        LAB_WAIT(lab_fl, noc_async_writes_flushed());
        cb_pop_front(sb_cb, sb_tiles);
    }
    LAB_REPORT("XI_WAIT_DATA", lab_wd);
    LAB_REPORT("XI_WAIT_CREDIT", lab_wc);
    LAB_REPORT("XI_FLUSH", lab_fl);
    LAB_REPORT("XI_SBLOCKS", feeder_super_blocks * 1350);

    retire_batches(0);
    noc_async_write_set_trid(0);
    noc_async_write_barrier();
    // leave no NoC transaction in flight (the next launch reuses this RISC's command buffer)
    noc_async_full_barrier();
}
