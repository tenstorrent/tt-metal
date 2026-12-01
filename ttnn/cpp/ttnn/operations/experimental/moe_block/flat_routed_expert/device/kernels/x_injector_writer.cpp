// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// x_injector_writer: feeds a gate/up rectangle's x snake from the primary relay's landing rings
// Runs on: x primary relays (p.relays[0..NR-1], one kernel per primary), RISCV_1 (NCRISC), NoC 0
// Responsibilities:
//  - reads the helpers' tilized super-blocks from its own L1 landing rings (written by x_injector_helper_writer)
//  - unicasts each x block as XR pieces into the snake head's x ring (a gate/up core), transaction-id tracked,
//    kChainDepth batches in flight; bumps the head's XARR as batches are acked
//  - waits on helper arrivals (sems 4 / 7), on the head's freed word (bumped by gate_up_x_forwarder), and returns
//    freed landing slots to the helper (flat_options::x_credit_sem there)

// Flat expert x injector writer (an x primary relay's NCRISC). Its source is the helpers' tilized super-blocks (XR row
// tiles x super_block_tiles K tiles, row tile major) in its landing rings (x read once by the helper relays:
// super-block b from helper b % kXnh, x_injector_helper_writer.cpp): each of a super-block's x blocks ([XR x KBLK]
// tiles, row tile major in the gate/up cores' x ring) goes out as XR unicast pieces into the rectangle's snake head,
// once the whole super-block's ring slots are free there (the head's freed word); the gate/up cores forward it along
// the snake (gate_up_core_reader.cpp / gate_up_x_forwarder.cpp). The head's XARR moves by a batch's pieces once its
// writes are acknowledged. Named CT args (flat_options): XR = x_row_tiles (an x block's row tiles), TILE_BYTES =
// x_tile_bytes, X_SLOTS = x_ring_xblocks, XARR_SEM = x_arrived_sem, KBLK = x_block_k_tiles, NUM_E = local_experts, NSB
// = super_blocks_per_sub_block RT: 0 x ring address, 1 snake head xy, 2 the head's freed word address (here), 3 helper
// 0 xy, 4 landing rings
//     address, 5 landing slots, 6 helper 1 xy, 7.. the expert_schedule.hpp args
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <stdint.h>
constexpr uint32_t kXnh = 2;  // the helper relays feeding a primary
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "flat_options.hpp"
#include "expert_schedule.hpp"

void kernel_main() {
    if constexpr (flat_options::preload_only) {  // (a preload launch only reads weights: gate_up_x_forwarder /
                                                 // down_weight_reader)
        return;
    }
    moe_block_args::load();  // (this core's args from the DRAM table, or the runtime args: moe_block_args.hpp)
    constexpr uint32_t xr = flat_options::x_row_tiles;
    constexpr uint32_t tb = flat_options::x_tile_bytes;
    constexpr uint32_t x_slots = flat_options::x_ring_xblocks;
    constexpr uint32_t xarr_sem = flat_options::x_arrived_sem;
    constexpr uint32_t kblk = flat_options::x_block_k_tiles;
    constexpr uint32_t num_e = flat_options::local_experts, nsb = flat_options::super_blocks_per_sub_block;
    constexpr uint32_t sbt = flat_options::super_block_tiles;
    constexpr uint32_t per_sb = sbt / kblk;
    constexpr uint32_t sb_tiles = xr * sbt;
    static_assert(sbt % kblk == 0);
    constexpr uint32_t blk_bytes = xr * kblk * tb, piece = kblk * tb;
    const uint32_t ring = moe_block_args::arg(0);
    const uint32_t hxy = moe_block_args::arg(1);
    const uint64_t head_xarr = get_noc_addr(hxy >> 16, hxy & 0xFFFF, get_semaphore(xarr_sem));
    volatile tt_l1_ptr uint32_t* freed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(moe_block_args::arg(2));
    // the freed word restarts every launch: zeroed here (the head only bumps it after consuming x this relay sent in
    // this launch), so no host write is needed between launches
    *freed = 0;
    const uint32_t land = moe_block_args::arg(4), land_slots = moe_block_args::arg(5);
    const uint32_t helper_xy[kXnh] = {moe_block_args::arg(3), moe_block_args::arg(6)};
    // The schedule: the super-blocks follow from the active experts' sub-blocks (RT 7.. are the expert_schedule.hpp
    // args, CB 7's upper half this RISC's scratch)
    constexpr uint32_t schedule_args = 7;
    ExpertSchedule schedule;
    load_schedule<num_e>(schedule, schedule_args, schedule_scratch(ScratchOwner::Ncrisc));
    to_x_schedule(schedule);
    const uint32_t num_sb = schedule.total_sub_blocks * nsb;
    uint32_t sent = 0;
    constexpr uint32_t kChainDepth = 4;  // batches of head writes in flight (transaction ids 1..kChainDepth)
    // Batch b's head writes carry transaction id 1 + b % DEPTH; once they are acknowledged the head's XARR moves by
    // that batch's pieces, in batch order (the head counts a contiguous prefix).
    uint32_t cb_iss = 0, cb_done = 0;
    auto chain_retire = [&](uint32_t keep) {  // retire acknowledged batches; block while more than `keep` are out
        // (the write command buffer drained first: an id's outstanding count only covers requests the NIU has taken -
        // right after issuing, the last write can still sit in the command buffer and the id reads "done" early)
        while (cb_done < cb_iss && !noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
        }
        while (cb_done < cb_iss && (cb_iss - cb_done > keep || ncrisc_noc_nonposted_write_with_transaction_id_flushed(
                                                                   noc_index, 1 + cb_done % kChainDepth))) {
            while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, 1 + cb_done % kChainDepth)) {
            }
            noc_semaphore_inc(head_xarr, per_sb * flat_options::x_chain_pieces);
            ++cb_done;
        }
    };
    for (uint32_t b = 0; b < num_sb; ++b) {
        // Super-block b was read and tilized by helper h = b % kXnh (x_injector_helper_writer.cpp) into landing ring h
        // here (ring h follows ring h - 1); DATA sem help_sem[h] here counts arrivals, the CREDIT sem x_credit_sem on
        // the helper counts freed slots.
        const uint32_t hh = b % kXnh, hb = b / kXnh;
        constexpr uint32_t help_sem[kXnh] = {4, 7};
        while (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(help_sem[hh])) < hb + 1) {
            invalidate_l1_cache();
            chain_retire(kChainDepth);  // (waiting: count acknowledged batches into the head's XARR)
        }
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(help_sem[hh])), hb + 1);
        const uint32_t src = land + (hh * land_slots + hb % land_slots) * sb_tiles * tb;
        // The whole super-block goes out as one batch once its last block's ring slot is free. Batches in flight are
        // counted into the head's XARR only when retired, so every wait retires the acknowledged ones: otherwise the
        // compute could be waiting on blocks that have landed but are not yet counted, never free a ring slot, and
        // this wait for a free slot would never end (deadlock).
        invalidate_l1_cache();
        while (sent + per_sb > *freed + x_slots) {
            chain_retire(kChainDepth);
            invalidate_l1_cache();
        }
        // the batch's pieces into the snake head (unicast, under the batch's transaction id); the head forwards them
        // along the snake, gate_up_core_reader.cpp
        chain_retire(kChainDepth - 1);  // (room for this batch's id)
        // (a short last sub-block: only its row tiles holding tokens go; the head's XARR still counts every piece)
        const uint32_t lr = sub_block_row_tiles(schedule, b / nsb);
        ASSERT(lr >= 1 && lr <= xr);  // (the pieces stay within the block's ring slot)
        for (uint32_t k = 0; k < per_sb; ++k) {
            const uint32_t dst = ring + ((sent + k) % x_slots) * blk_bytes;
            for (uint32_t m = 0; m < lr; ++m) {
                noc_async_write_one_packet_with_trid(
                    src + (m * sbt + k * kblk) * tb,
                    get_noc_addr(hxy >> 16, hxy & 0xFFFF, dst + m * piece),
                    piece,
                    1 + cb_iss % kChainDepth,
                    write_cmd_buf,
                    noc_index,
                    flat_options::x_vc);
            }
        }
        ++cb_iss;
        chain_retire(kChainDepth);
        sent += per_sb;
        noc_async_writes_flushed();
        noc_semaphore_inc(
            get_noc_addr(helper_xy[hh] >> 16, helper_xy[hh] & 0xFFFF, get_semaphore(flat_options::x_credit_sem)),
            1);  // slot free
    }
    chain_retire(0);
    noc_async_write_set_trid(0);
    noc_async_write_barrier();
    // leave no NoC transaction in flight (reads, writes, atomics, posted writes): the next program starts clean
    noc_async_full_barrier();
}
