// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// x_injector_writer: symmetric direct x feeder (4 feeders, zero primary relays, zero helper->primary hop).
// Runs on: all four relay cores (p.relay_cores[0..3]), RISCV_1 (NCRISC), NoC 0.
// Responsibilities:
//  - Feeder 0 also acts as schedule leader and (when drisc_gu_poster) posts self-contained DRISC_GU stream jobs.
//  - Consumes tilized super-blocks from local sb_cb (CB 1, produced by x_injector_tilize_compute on this core).
//  - Writes each super-block global_sb = local_sb * num_feeders + feeder_index directly into both snake heads'
//    x_ring slots (global_sb * blocks_per_super_block + k) % x_slots using non-blocking TRID pipelining.
//  - Retires TRIDs asynchronously and increments this feeder's arrival semaphore (x_feeder_arr_sem) on each head.
//
// RT: 0 x_ring addr, 1 head0 xy, 2 head1 xy, 3 num_feeders (4), 4 feeder_index (0..3), 5 drisc_stage_addr,
//     6..12 expert_schedule.hpp args, [13.. drisc_gu_poster args on feeder 0]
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
    constexpr uint32_t blocks_per_super_block = sbt / kblk;
    constexpr uint32_t sb_tiles = xr * sbt;
    static_assert(sbt % kblk == 0);
    constexpr uint32_t blk_bytes = xr * kblk * tb;
    constexpr uint32_t piece = kblk * tb;

    const uint32_t ring = moe_block_args::arg(0);
    const uint32_t head_xy[2] = {moe_block_args::arg(1), moe_block_args::arg(2)};
    const uint32_t num_feeders = moe_block_args::arg(3);
    const uint32_t feeder_index = moe_block_args::arg(4);
    const uint32_t drisc_stage_addr = moe_block_args::arg(5);

    const uint64_t head_arr[2] = {
        get_noc_addr(head_xy[0] >> 16, head_xy[0] & 0xFFFF, get_semaphore(arr_sem_id)),
        get_noc_addr(head_xy[1] >> 16, head_xy[1] & 0xFFFF, get_semaphore(arr_sem_id)),
    };
    volatile tt_l1_ptr uint32_t* head_freed[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(flat_options::x_head0_freed_sem)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(flat_options::x_head1_freed_sem)),
    };

    constexpr uint32_t schedule_args = 6;
    ExpertSchedule schedule;
    load_schedule<num_e>(schedule, schedule_args, schedule_scratch(ScratchOwner::Ncrisc));

    if constexpr (flat_options::drisc_gu_poster != 0) {
        if (schedule.loads > 0) {
            constexpr uint32_t call_addr = flat_options::drisc_stream_call_addr;
            constexpr uint32_t recv_addr = flat_options::drisc_stream_recv_addr;
            constexpr uint32_t bell_addr = flat_options::drisc_stream_bell_addr;
            uint32_t cur = schedule_args + kScheduleArgs;
            uint32_t stage_off = 0;
            uint32_t bell_sxy[16];
            uint32_t n_bells = 0;

            auto post_group = [&](uint32_t dst_call_addr,
                                  uint32_t dst_recv_addr,
                                  bool record_bells,
                                  uint32_t blk_bytes,
                                  uint32_t chunk_bytes,
                                  uint32_t grant_sem_id,
                                  uint32_t data_sem_id,
                                  uint32_t per_e,
                                  uint32_t ring_blks,
                                  uint32_t dma_cap,
                                  uint32_t flags,
                                  bool use_entries) {
                const uint32_t w_base = moe_block_args::arg(cur++);
                const uint32_t ring_base = moe_block_args::arg(cur++);
                const uint32_t n_seats = moe_block_args::arg(cur++);
                const uint32_t n_ld = use_entries ? schedule.entries : schedule.loads;
                const uint32_t common_addr = drisc_stage_addr + stage_off;
                stage_off += 304u;
                const uint32_t recv_base = drisc_stage_addr + stage_off;
                stage_off += n_seats * 64u;
                volatile tt_l1_ptr uint32_t* hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(common_addr);
                hdr[0] = w_base;
                hdr[1] = ring_base;
                hdr[2] = blk_bytes;
                hdr[3] = chunk_bytes;
                hdr[4] = get_semaphore(grant_sem_id);
                hdr[5] = get_semaphore(data_sem_id);
                hdr[6] = (per_e & 0xFFFFu) | ((ring_blks & 0xFFu) << 16) | ((n_ld & 0xFFu) << 24);
                hdr[7] = (dma_cap & 0xFFu) | ((flags & 0xFFFFFFu) << 8);
                volatile tt_l1_ptr uint16_t* ploads = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(hdr + 8);
                if (use_entries) {
                    for (uint32_t l = 0; l < n_ld; ++l) {
                        ploads[l] = static_cast<uint16_t>(schedule.expert[l]);
                    }
                } else {
                    for (uint32_t l = 0; l < n_ld; ++l) {
                        ploads[l] =
                            static_cast<uint16_t>(schedule.load_expert[l] | (uint32_t(schedule.load_region[l]) << 8));
                    }
                }
                for (uint32_t i = 0; i < n_seats; ++i) {
                    const uint32_t sxy = moe_block_args::arg(cur++);
                    const uint32_t n_rx = moe_block_args::arg(cur++);
                    if (record_bells) {
                        bell_sxy[n_bells++] = sxy;
                    }
                    volatile tt_l1_ptr uint32_t* rx =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_base + i * 64u);
                    rx[0] = n_rx;
                    rx[1] = moe_block_args::arg(cur++);  // xy01
                    rx[2] = moe_block_args::arg(cur++);  // xy23
                    rx[3] = moe_block_args::arg(cur++);  // xy45
                    rx[4] = moe_block_args::arg(cur++);  // xy67
                    for (uint32_t r = 0; r < 8; ++r) {
                        rx[5 + r] = (r < n_rx) ? moe_block_args::arg(cur++) : 0u;
                    }
                    rx[13] = 0;
                    rx[14] = 0;
                    rx[15] = 0;
                }
                (void)hdr[0];
                asm volatile("fence" ::: "memory");
                const uint32_t common_bytes = 32u + ((2u * n_ld + 15u) & ~15u);
                for (uint32_t i = 0; i < n_seats; ++i) {
                    const uint32_t sxy = bell_sxy[i];
                    noc_async_write(common_addr, get_noc_addr(sxy >> 16, sxy & 0xFFFF, dst_call_addr), common_bytes);
                    noc_async_write(recv_base + i * 64u, get_noc_addr(sxy >> 16, sxy & 0xFFFF, dst_recv_addr), 64u);
                }
            };

            post_group(
                call_addr,
                recv_addr,
                true,
                flat_options::gate_up_block_bytes,
                flat_options::drisc_chunk_bytes,
                flat_options::gate_up_grant_sem,
                flat_options::gate_up_data_sem,
                flat_options::gate_up_blocks_per_expert,
                flat_options::gate_up_weight_ring_blocks,
                flat_options::drisc_dma_cap,
                flat_options::drisc_stream_flags,
                false);
            if constexpr (flat_options::drisc_dn != 0) {
                post_group(
                    call_addr + 0x240u,
                    call_addr + 0x380u,
                    false,
                    flat_options::drisc_dn_block_bytes,
                    flat_options::drisc_dn_block_bytes,
                    1u,
                    4u,
                    flat_options::drisc_dn_per_e,
                    flat_options::drisc_dn_ring_blocks,
                    flat_options::drisc_dn_dma_cap,
                    flat_options::drisc_dn_stream_flags,
                    !flat_options::down_weights_per_load);
            }
            noc_async_writes_flushed();
            constexpr uint32_t bell_inc = (flat_options::drisc_dn != 0) ? 2u : 1u;
            for (uint32_t i = 0; i < n_bells; ++i) {
                const uint32_t sxy = bell_sxy[i];
                noc_semaphore_inc(get_noc_addr(sxy >> 16, sxy & 0xFFFF, bell_addr), bell_inc);
            }
            noc_async_atomic_barrier();
        }
    }

    to_x_schedule(schedule);
    const uint32_t total_super_blocks = schedule.total_sub_blocks * nsb;
    const uint32_t feeder_super_blocks =
        total_super_blocks > feeder_index ? (total_super_blocks - feeder_index + num_feeders - 1u) / num_feeders : 0u;

    constexpr uint32_t kChainDepth = 4;
    uint32_t batches_issued = 0, batches_retired = 0;
    uint8_t batch_head[kChainDepth] = {0, 0, 0, 0};

    auto chain_retire = [&](uint32_t keep) {
        while (batches_retired < batches_issued && !noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
        }
        while (batches_retired < batches_issued &&
               (batches_issued - batches_retired > keep || ncrisc_noc_nonposted_write_with_transaction_id_flushed(
                                                               noc_index, 1u + (batches_retired % kChainDepth)))) {
            while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(
                noc_index, 1u + (batches_retired % kChainDepth))) {
            }
            noc_semaphore_inc(head_arr[batch_head[batches_retired % kChainDepth]], 1);
            ++batches_retired;
        }
    };

    // Prefer writing local head first (west feeder 0 -> head 0 first; east feeder 1 -> head 1 first).
    const uint32_t preferred_head = feeder_index & 1u;

    for (uint32_t local_sb = 0; local_sb < feeder_super_blocks; ++local_sb) {
        const uint32_t global_sb = local_sb * num_feeders + feeder_index;
        const uint32_t active_row_tiles = sub_block_row_tiles(schedule, global_sb / nsb);
        ASSERT(active_row_tiles >= 1 && active_row_tiles <= xr);
        // Poll TRID retirements while waiting for tilizer to finish sb_cb.
        while (!cb_pages_available_at_front(sb_cb, sb_tiles)) {
            chain_retire(kChainDepth);
        }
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
                if (required_blocks <= *head_freed[head] + x_slots) {
                    chain_retire(kChainDepth - 1u);
                    const uint32_t slot = batches_issued % kChainDepth;
                    const uint32_t trid = 1u + slot;
                    const uint32_t dst_xy = head_xy[head];
                    for (uint32_t k = 0; k < blocks_per_super_block; ++k) {
                        const uint32_t dst = ring + ((global_sb * blocks_per_super_block + k) % x_slots) * blk_bytes;
                        for (uint32_t m = 0; m < active_row_tiles; ++m) {
                            noc_async_write_one_packet_with_trid(
                                src + (m * sbt + k * kblk) * tb,
                                get_noc_addr(dst_xy >> 16, dst_xy & 0xFFFF, dst + m * piece),
                                piece,
                                trid,
                                write_cmd_buf,
                                noc_index,
                                flat_options::x_vc);
                        }
                    }
                    batch_head[slot] = static_cast<uint8_t>(head);
                    ++batches_issued;
                    pending_heads &= ~(1u << head);
                    progress = true;
                }
            }
            chain_retire(kChainDepth);
            if (!progress) {
                invalidate_l1_cache();
            }
        }
        // Only need data read out of local L1 before releasing sb_cb back to tilizer.
        noc_async_writes_flushed();
        cb_pop_front(sb_cb, sb_tiles);
    }

    chain_retire(0);
    noc_async_write_set_trid(0);
    noc_async_write_barrier();
    // leave no NoC transaction in flight (the next launch reuses this RISC's command buffer)
    noc_async_full_barrier();
}
