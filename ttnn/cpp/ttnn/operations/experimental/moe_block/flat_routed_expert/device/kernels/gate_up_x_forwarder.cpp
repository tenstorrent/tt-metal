// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Each gate/up core uses its NCRISC on NoC 0 for both X forwarding and gate/up weight reads.
// The BRISC consumes X locally and grants landing slots for the weights.
//
// A snake head merges the four feeders' super-block counts in round-robin order. It publishes
// only the contiguous prefix as a piece count (XARR). Other cores get XARR from their predecessor.
// Forward each piece by unicast when the successor has space (SFREE). Advance its XARR only
// after the write is acknowledged. Multicast can stall alongside weight reads on NoC 0.
//
// Return a block only after local consumption (XCONS) and forwarding both finish. A snake head
// reports the same freed block count to all four feeders, which share its ring. Other cores
// report to their predecessor. XEND gives the final block count plus one.
//
// Runtime args: 0 X ring address, 1 predecessor xy (0 at head), 2 predecessor's free semaphore ID,
// 3 successor xy (0 at tail), 4 snake index, 5 onward gate_up_weight_read.hpp arguments.
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "expert_schedule.hpp"
#include "flat_options.hpp"
#include <type_traits>
#include "gate_up_weight_read.hpp"
#include "gate_up_svc_read.hpp"

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table, or the runtime args: moe_block_args.hpp)
    // (XR: row tiles a block; NB: x blocks a sub-block)
    constexpr uint32_t xr = flat_options::x_row_tiles;  // (x blocks: the receiver lists the x sub-blocks)
    constexpr uint32_t x_slots = flat_options::x_ring_xblocks;
    constexpr uint32_t x_bytes = xr * flat_options::x_block_k_tiles * flat_options::x_tile_bytes;
    constexpr uint32_t xp = flat_options::x_chain_pieces, xarr_id = flat_options::x_arrived_sem;
    constexpr uint32_t sfree_id = flat_options::x_slot_free_sem, xcons_id = flat_options::x_consumed_sem;
    constexpr uint32_t xend_id = flat_options::x_end_sem;
    // DEPTH: the transaction ids (pieces in flight at most); pieces in flight while forwarding a schedule entry (an
    // expert, or a pinned expert's share) of fewer than DEEP_ROWS row tiles: SHALLOW (deep forwarding slows the
    // weight reads beside it for short entries)
    constexpr uint32_t depth = get_named_compile_time_arg_val("x_forward_depth");
    constexpr uint32_t shallow = get_named_compile_time_arg_val("x_forward_depth_shallow");
    constexpr uint32_t deep_rows = get_named_compile_time_arg_val("x_forward_deep_row_tiles");
    static_assert(shallow >= 1 && shallow <= depth);
    constexpr uint32_t nb =
        flat_options::super_blocks_per_sub_block * flat_options::super_block_tiles / flat_options::x_block_k_tiles;
    // (ids 1 .. depth: below the weight reads' on this RISC, gate_up_weight_read.hpp)
    static_assert(depth >= 1 && (0u != 0 ? depth <= 15 : depth < kGateUpReadFirstTrid));
    constexpr uint32_t piece = x_bytes / xp;
    const uint32_t x_ring = moe_block_args::arg(0);
    const uint32_t pxy = moe_block_args::arg(1), sxy = moe_block_args::arg(3);
    const uint64_t pred_free = get_noc_addr(pxy >> 16, pxy & 0xFFFF, get_semaphore(moe_block_args::arg(2)));
    const uint32_t snake_index = moe_block_args::arg(4);  // (0 or 1 on snake heads when pxy == 0)
    const uint32_t credit_sem_addr =
        get_semaphore(snake_index == 0 ? flat_options::x_head0_freed_sem : flat_options::x_head1_freed_sem);
    const uint64_t feeder_credit_addr[4] = {
        get_noc_addr(flat_options::x_feeder0_xy >> 16, flat_options::x_feeder0_xy & 0xFFFF, credit_sem_addr),
        get_noc_addr(flat_options::x_feeder1_xy >> 16, flat_options::x_feeder1_xy & 0xFFFF, credit_sem_addr),
        get_noc_addr(flat_options::x_feeder2_xy >> 16, flat_options::x_feeder2_xy & 0xFFFF, credit_sem_addr),
        get_noc_addr(flat_options::x_feeder3_xy >> 16, flat_options::x_feeder3_xy & 0xFFFF, credit_sem_addr),
    };
    volatile tt_l1_ptr uint32_t* feeder_arrivals[4] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(flat_options::x_feeder0_arr_sem)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(flat_options::x_feeder1_arr_sem)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(flat_options::x_feeder2_arr_sem)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(flat_options::x_feeder3_arr_sem)),
    };
    constexpr uint32_t blocks_per_super_block = flat_options::super_block_tiles / flat_options::x_block_k_tiles;
    uint32_t contiguous_super_blocks = 0;
    const uint64_t s_ring = get_noc_addr(sxy >> 16, sxy & 0xFFFF, x_ring);
    const uint64_t s_xarr = get_noc_addr(sxy >> 16, sxy & 0xFFFF, get_semaphore(xarr_id));
    auto sem = [](uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)); };
    volatile tt_l1_ptr uint32_t* xarr = sem(xarr_id);
    volatile tt_l1_ptr uint32_t* sfree = sem(sfree_id);
    volatile tt_l1_ptr uint32_t* xcons = sem(xcons_id);
    volatile tt_l1_ptr uint32_t* xend = sem(xend_id);
    uint32_t iss = 0, fwd = 0, reported_blocks = 0;  // pieces issued / acknowledged (+ XARR'd), blocks reported
    // gate/up weights read from here (gate_up_weight_read.hpp, RT 5..), into the landing slots the receiver (BRISC)
    // grants; the loads list comes from the receiver (its mailbox word, then the list in this RISC's half of CB 7)
    constexpr uint32_t svc_mode = get_named_compile_time_arg_val("gate_up_svc");
    using Reads = std::conditional_t<svc_mode == 0, GateUpWeightReads, GateUpSvcReads>;
    Reads gr;
    bool g_done = true;
    volatile tt_l1_ptr uint32_t* mailbox =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(schedule_scratch(ScratchOwner::Ncrisc));
    {
        volatile tt_l1_ptr uint32_t* mailbox_set = sem(flat_options::gate_up_mailbox_sem);
        while (*mailbox_set == 0) {
            invalidate_l1_cache();
        }
        if constexpr (0u == 0 && svc_mode == 0) {
            gr.init(
                5,
                flat_options::gate_up_block_bytes,
                flat_options::gate_up_blocks_per_expert,
                flat_options::gate_up_reads_in_flight,
                mailbox[0],
                mailbox + 1,
                sem(flat_options::gate_up_grant_sem),
                sem(flat_options::gate_up_data_sem));
            g_done = gr.total == 0;
        } else if constexpr (0u == 0) {
            gr.init(
                5,
                get_named_compile_time_arg_val("gate_up_svc_args_at"),
                flat_options::gate_up_block_bytes,
                flat_options::gate_up_blocks_per_expert,
                mailbox[0],
                mailbox,
                sem(flat_options::gate_up_grant_sem),
                sem(flat_options::gate_up_data_sem));
            g_done = gr.total == 0;
        } else {
            g_done = true;
        }
    }
    // a short last sub-block: its blocks' pieces past its row tiles holding tokens carry nothing - counted (XARR), not
    // written. The entries (sub-blocks | last one's row tiles << 16) follow the loads list in the mailbox.
    const volatile tt_l1_ptr uint32_t* xe = mailbox + 1 + mailbox[0];
    const uint32_t n_ent = xe[0];
    // the block cursor's entry / sub-block, its end block, its pieces, the pieces in flight for its expert
    uint32_t ca = 0, cs = 0, cv_end = nb, cnp = xp, cdepth = shallow;
    auto set_np = [&]() {
        const uint32_t subs = ca < n_ent ? (xe[1 + ca] & 0xFFFF) : 1u;
        const uint32_t last = ca < n_ent ? (xe[1 + ca] >> 16) : xr;
        const uint32_t lr = cs + 1 == subs ? last : xr;
        cnp = (lr * xp + xr - 1) / xr;
        cdepth = (subs - 1) * xr + last >= deep_rows ? depth : shallow;
    };
    set_np();
    while (true) {
        invalidate_l1_cache();
        if (pxy == 0) {
            bool advanced = false;
            // For super-block i, wait until feeder i % 4 has published at least i / 4 + 1 super-blocks.
            while (*feeder_arrivals[contiguous_super_blocks & 3u] >= (contiguous_super_blocks >> 2u) + 1u) {
                ++contiguous_super_blocks;
                advanced = true;
            }
            if (advanced) {
                *xarr = contiguous_super_blocks * blocks_per_super_block * xp;
                asm volatile("fence" ::: "memory");
            }
        }
        if (!g_done) {
            g_done = gr.step();
        }
        if (sxy) {
            const uint32_t arrived = *xarr;
            while (iss < arrived && (iss / xp < x_slots || *sfree >= iss / xp + 1 - x_slots)) {
                while (iss / xp >= cv_end) {  // (the cursor onto the block's sub-block)
                    cv_end += nb;
                    if (ca < n_ent && ++cs == (xe[1 + ca] & 0xFFFF)) {
                        cs = 0;
                        ++ca;
                    }
                    set_np();
                }
                // (the depth checked after the cursor moves: a new entry's first piece goes by that entry's depth. The
                // ids are 1 + iss % depth with the full depth, so at most cdepth <= depth in flight keep them unique)
                if (iss - fwd >= cdepth) {
                    break;
                }
                if (iss % xp >= cnp) {  // (an empty piece: nothing to write, its count goes on in order)
                    ++iss;
                    continue;
                }
                const uint32_t off = ((iss / xp) % x_slots) * x_bytes + (iss % xp) * piece;
                for (uint32_t o = 0; o < piece; o += NOC_MAX_BURST_SIZE) {
                    const uint32_t n = piece - o < NOC_MAX_BURST_SIZE ? piece - o : NOC_MAX_BURST_SIZE;
                    noc_async_write_one_packet_with_trid(
                        x_ring + off + o,
                        s_ring + off + o,
                        (flat_options::lab_flags & (1u << 26)) ? 64u : n,  // LABFREE2
                        1 + iss % depth,
                        write_cmd_buf,
                        noc_index,
                        flat_options::x_vc);
                }
                ++iss;
            }
            // (the write command buffer drained first: a transaction id's outstanding count only covers requests the
            // NIU has taken - polled right after issuing, the last write can still sit in the command buffer and the
            // id reads "done" before its data has landed; the read-side twin: FLAT_COMBINE_OVERLAP_WORKLOG.md 6.14)
            while (fwd < iss && !noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
            }
            // (the acknowledged pieces counted into the successor's XARR with one increment)
            const uint32_t fwd0 = fwd;
            while (fwd < iss && ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, 1 + fwd % depth)) {
                ++fwd;
            }
            if (fwd != fwd0) {
                noc_semaphore_inc(s_xarr, fwd - fwd0);
            }
        }
        const uint32_t cons = *xcons;
        const uint32_t freed = sxy && fwd / xp < cons ? fwd / xp : cons;
        if (freed > reported_blocks) {
            if (pxy) {
                noc_semaphore_inc(pred_free, freed - reported_blocks);
                reported_blocks = freed;
            } else {
                const uint32_t newly_freed = freed - reported_blocks;
                for (uint32_t feeder = 0; feeder < 4u; ++feeder) {
                    noc_semaphore_inc(feeder_credit_addr[feeder], newly_freed);
                }
                reported_blocks = freed;
            }
        }
        const uint32_t end = *xend;
        if (g_done && end && reported_blocks == end - 1 && (!sxy || fwd == (end - 1) * xp)) {
            break;
        }
    }
    gr.finish();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    noc_async_write_set_trid(0);
}
