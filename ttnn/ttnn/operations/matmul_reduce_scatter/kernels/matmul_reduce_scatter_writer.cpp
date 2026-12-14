// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core writer (BRISC, NoC1): land_piece + send_piece hand-off + store_piece.
//
// Three cursors advanced by one non-blocking polling loop, so no duty ever waits behind another (the landing of an
// arrival never waits for a hand-off, which a neighbour chip may be waiting on):
//   land_piece   arrival j of direction d landed when the global arrival semaphore of d reached j + 1 (the remote
//                port's last packet to this core carries a fused increment); the slot is then pushed into
//                cb_landing_d as P_land credits (the fabric already wrote the data at slot j). Grouped arrival
//                signal (Refinement 3): only a group leader's increment crosses the fabric, flushed after the whole
//                group's writes; a leader forwards one local increment per landed arrival to its followers.
//   hand-off     finished item i (P_fin pages of cb_finished, slot i % D_fin): FINAL -> its core_m x core_n tiles
//                go to the output (SubblockMajor -> row-major tile ids); SEND -> one increment of this core's
//                mailbox word on the port of the item's direction; the slot is popped once that port acks
//                (program semaphore consumed_d), FIFO order.
//   W multicast  (Perf 2) the W-line multicast of the rounds this core's reader read, issued on NoC1 only once every
//                receiver acked, so it never blocks the cursors above.
//   re-arm       at the end the arrival semaphores are decremented by what landed (trace-safe, no host sync).
//
// Raw-API note: the hand-off is many-to-one with per-producer acks and the landing is a semaphore -> CB credit
// conversion; no kernel_lib helper expresses either.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_common.hpp"
// w_mcast_brisc_noc1: this kernel (BRISC, NoC1) issues the W-line multicast of the rounds its core's reader read
// (NCRISC, NoC0). Raw cursor around the kernel_lib McastArgs sender pipe: the consumer-ready count is peeked first
// so send() never blocks the landing / hand-off duties (the pipe's own send() waits for it); a raw
// ncrisc_noc_nonposted_writes_sent() check frees a W slot without a blocking barrier. Measured justification (Perf 2,
// focus stand-in 640x2048x7168 Linear L2, on top of the A-shared lines): reader-side read + multicast 139.61 us
// fastest -> this hand-off 134.62 us. Do not fold back into the blocking McastArgs send() path.
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t C = get_compile_time_arg_val(0);
    constexpr uint32_t NI = get_compile_time_arg_val(1);
    constexpr uint32_t P_fin = get_compile_time_arg_val(2);
    constexpr uint32_t P_land = get_compile_time_arg_val(3);
    constexpr uint32_t D_fin = get_compile_time_arg_val(4);
    constexpr uint32_t lines_m = get_compile_time_arg_val(5);
    constexpr uint32_t lines_n = get_compile_time_arg_val(6);
    constexpr uint32_t out_row_tiles = get_compile_time_arg_val(7);  // blk_cols: the output is one block
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t sb_limit = get_compile_time_arg_val(9);
    constexpr auto out_args = TensorAccessorArgs<10>();
    constexpr uint32_t pieces_idx = mrs::common::COUNT;
    constexpr uint32_t items_idx = pieces_idx + 2 * C * 2;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(mrs::common::OUT_ADDR);
    const uint32_t mailbox_addr = get_common_arg_val<uint32_t>(mrs::common::MAILBOX_ADDR);
    const uint32_t arr_fwd_addr = get_common_arg_val<uint32_t>(mrs::common::ARR_FWD_SEM);
    const uint32_t arr_bwd_addr = get_common_arg_val<uint32_t>(mrs::common::ARR_BWD_SEM);
    const uint32_t m_idx = get_arg_val<uint32_t>(mrs::mm_rt::M_IDX);
    const uint32_t n_idx = get_arg_val<uint32_t>(mrs::mm_rt::N_IDX);
    const uint32_t half = get_arg_val<uint32_t>(mrs::mm_rt::HALF);
    const uint32_t port_fwd = get_arg_val<uint32_t>(mrs::mm_rt::PORT_FWD_XY);
    const uint32_t port_bwd = get_arg_val<uint32_t>(mrs::mm_rt::PORT_BWD_XY);
    const uint64_t mbox_fwd =
        get_noc_addr(port_fwd & 0xFFFF, port_fwd >> 16, mailbox_addr + get_arg_val<uint32_t>(mrs::mm_rt::MBOX_FWD));
    const uint64_t mbox_bwd =
        get_noc_addr(port_bwd & 0xFFFF, port_bwd >> 16, mailbox_addr + get_arg_val<uint32_t>(mrs::mm_rt::MBOX_BWD));
    const uint32_t n_follow_fwd = get_arg_val<uint32_t>(mrs::mm_rt::N_FOLLOW_FWD);
    const uint32_t n_follow_bwd = get_arg_val<uint32_t>(mrs::mm_rt::N_FOLLOW_BWD);
    constexpr uint32_t follow_fwd_idx = mrs::mm_rt::COUNT;
    const uint32_t follow_bwd_idx = follow_fwd_idx + n_follow_fwd;
    // a landed arrival of a group leader: the fabric flushed the whole group's writes before it, signal the followers
    auto forward = [&](uint32_t first, uint32_t n, uint32_t sem_addr) {
        for (uint32_t f = 0; f < n; ++f) {
            const uint32_t xy = get_arg_val<uint32_t>(first + f);
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, sem_addr), 1);
        }
    };

    {  // one bf16 zero tile for the compute's DEST += arrival + 0 (never popped); zeroed by the NoC, not the RISC
        MaybeDeviceZoneScope("wr_zero_tile");
        Noc noc;
        CircularBuffer zero_buf(mrs::cb::ZERO);
        zero_buf.reserve_back(1);
        noc.async_write_zeros(zero_buf, tile_bytes);
        noc.write_zeros_l1_barrier();
        zero_buf.push_back(1);
    }

    const auto out = TensorAccessor(out_args, out_addr, tile_bytes);
    volatile tt_l1_ptr uint32_t* arr_fwd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arr_fwd_addr);
    volatile tt_l1_ptr uint32_t* arr_bwd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arr_bwd_addr);
    volatile tt_l1_ptr uint32_t* consumed_fwd =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(mrs::sem::CONSUMED_FWD));
    volatile tt_l1_ptr uint32_t* consumed_bwd =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(mrs::sem::CONSUMED_BWD));
    const uint32_t fin_base = get_read_ptr(mrs::cb::FINISHED);  // slot 0 at launch
    uint32_t n_arr_fwd = 0, n_arr_bwd = 0;                      // arrivals of my half this call (D_land = all of them)
    for (uint32_t i = 0; i < NI; ++i) {
        const uint32_t word = get_common_arg_val<uint32_t>(items_idx + half * NI + i);
        n_arr_fwd += (!mrs::ablate::NO_XFER && (word & mrs::item::ARR_FWD)) ? 1 : 0;
        n_arr_bwd += (!mrs::ablate::NO_XFER && (word & mrs::item::ARR_BWD)) ? 1 : 0;
    }

    // store_piece: the item's valid tiles (SubblockMajor in the slot) to their output tile ids
    auto store = [&](uint32_t word, uint32_t slot_addr) {
        const uint32_t ch = mrs::item::chunk(word);
        const uint32_t rot_m = mrs::item::rot_m(word), rot_n = mrs::item::rot_n(word);
        const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
        const uint32_t orig = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2 + 1);
        const uint32_t pr = dims & 0xFFFF, pc = dims >> 16;
        const uint32_t core_m = mrs::line_extent(pr, lines_m, m_idx, rot_m);
        const uint32_t core_n = mrs::line_extent(pc, lines_n, n_idx, rot_n);
        if (core_m == 0 || core_n == 0) {
            return;
        }
        MaybeDeviceZoneScope("wr_store");  // store_piece: issue + write barrier of one final piece
        const uint32_t r0 = (orig & 0xFFFF) + mrs::line_offset(pr, lines_m, m_idx, rot_m);
        const uint32_t c0 = (orig >> 16) + mrs::line_offset(pc, lines_n, n_idx, rot_n);
        const mrs::Subblock sb = mrs::choose_subblock(core_m, core_n, sb_limit);
        for (uint32_t t = 0; t < core_m * core_n; ++t) {
            uint32_t r, c;
            mrs::subblock_major_rc(t, sb, core_n, r, c);
            noc_async_write_page((r0 + r) * out_row_tiles + c0 + c, out, slot_addr + t * tile_bytes);
        }
        noc_async_write_barrier();
    };

    constexpr uint32_t W_CT = get_named_compile_time_arg_val("w_ct_offset");
    constexpr uint32_t W_RT = get_named_compile_time_arg_val("w_rt_offset");
    constexpr auto mc_w = McastArgs<W_CT, W_RT>();
    static_assert(decltype(mc_w)::active, "W multicast channel must be attached to the writer");
    constexpr uint32_t WMC_RING = MRS_WMC_RING;
    constexpr uint32_t WMC_LAST = 1u << 31;
    Noc wnoc;
    const bool w_sender = mc_w.can_send();
    auto w_tx = mc_w.optional_sender(wnoc);
    volatile tt_l1_ptr uint32_t* wmc_ring = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(MRS_WMC_CB));
    volatile tt_l1_ptr uint32_t* wmc_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(MRS_WMC_SEM_READY));
    volatile tt_l1_ptr uint32_t* wmc_freed =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(MRS_WMC_SEM_FREED));
    constexpr uint32_t W_CR_SEM = detail::positional_mcast_semaphore<W_CT, mcast_wire::CONSUMER_READY>();
    volatile tt_l1_ptr uint32_t* w_consumer_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_CR_SEM));
    uint32_t w_acks = 0;
    if (w_sender) {
        constexpr uint32_t ct_acks = decltype(mc_w)::ack_count;
        if constexpr (ct_acks != ACK_EQUALS_FANOUT) {
            w_acks = ct_acks;
        } else {
            w_acks = get_arg_val<uint32_t>(W_RT + decltype(mc_w)::runtime_layout.ack);
        }
    }
#if MRS_SPLIT_W
    // split feed: a core is the sender of at most one W family ("w" or "w2", half a line apart); the cursor below
    // multicasts whichever one this core sends
    constexpr uint32_t W2_CT = get_named_compile_time_arg_val("w2_ct_offset");
    constexpr uint32_t W2_RT = get_named_compile_time_arg_val("w2_rt_offset");
    constexpr auto mc_w2 = McastArgs<W2_CT, W2_RT>();
    const bool w2_sender = mc_w2.can_send();
    auto w2_tx = mc_w2.optional_sender(wnoc);
    if (w2_sender) {
        constexpr uint32_t ct_acks = decltype(mc_w2)::ack_count;
        if constexpr (ct_acks != ACK_EQUALS_FANOUT) {
            w_acks = ct_acks;
        } else {
            w_acks = get_arg_val<uint32_t>(W2_RT + decltype(mc_w2)::runtime_layout.ack);
        }
        constexpr uint32_t W2_CR_SEM = detail::positional_mcast_semaphore<W2_CT, mcast_wire::CONSUMER_READY>();
        w_consumer_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W2_CR_SEM));
    }
#else
    constexpr bool w2_sender = false;
#endif
    auto w_send = [&](uint32_t addr, uint32_t bytes) {
#if MRS_SPLIT_W
        if (w2_sender) {
            w2_tx->template send<SourceL1Guard::CallerManaged>(addr, addr, bytes);
            return;
        }
#endif
        w_tx->template send<SourceL1Guard::CallerManaged>(addr, addr, bytes);
    };
    bool w_done = !(w_sender || w2_sender);
    uint32_t w_taken = 0, w_win_issued = 0, w_win_freed = 0;
    uint32_t landed_fwd = 0, landed_bwd = 0;  // arrivals pushed into cb_landing_*
    uint32_t sig = 0, popped = 0;             // items handed off / stored, items popped
    uint32_t acked_fwd = 0, acked_bwd = 0;
    // Exit only when every item is popped AND every arrival has landed: the compute's landing waits run on its
    // UNPACK thread while its cb_finished pads are pushed by its PACK thread, so an empty item's slot can appear
    // (and be popped) before that item's arrival landed. Leaving early would strand the unpacker on cb_landing_*.
    MaybeDeviceZoneScope("wr_loop");  // land / hand-off / store / pop polling loop (whole call)
    while (popped < NI || landed_fwd < n_arr_fwd || landed_bwd < n_arr_bwd || !w_done) {
        invalidate_l1_cache();
        // land_piece (D_land = every arrival of the call: the reserve never blocks)
        if (landed_fwd < n_arr_fwd && *arr_fwd >= landed_fwd + 1) {
            cb_reserve_back(mrs::cb::LANDING_FWD, P_land);
            cb_push_back(mrs::cb::LANDING_FWD, P_land);
            forward(follow_fwd_idx, n_follow_fwd, arr_fwd_addr);
            ++landed_fwd;
        }
        if (landed_bwd < n_arr_bwd && *arr_bwd >= landed_bwd + 1) {
            cb_reserve_back(mrs::cb::LANDING_BWD, P_land);
            cb_push_back(mrs::cb::LANDING_BWD, P_land);
            forward(follow_bwd_idx, n_follow_bwd, arr_bwd_addr);
            ++landed_bwd;
        }
        // W multicast cursor: the next posted round goes out once every receiver acked (never blocks)
        if (!w_done && w_taken < *wmc_ready) {
            const uint32_t e = w_taken % WMC_RING;
            const uint32_t addr = wmc_ring[2 * e];
            const uint32_t word = wmc_ring[2 * e + 1];
            const uint32_t bytes = word & ~WMC_LAST;
            if (bytes == 0) {
                w_done = true;  // sentinel
                ++w_taken;
            } else if (*w_consumer_ready >= w_acks) {
                w_send(addr, bytes);
                ++w_taken;
                w_win_issued += (word & WMC_LAST) ? 1 : 0;
            }
        }
        // a window's multicast has left L1 once every issued non-posted NoC1 write was sent: free its slot
        if (w_win_freed < w_win_issued && ncrisc_noc_nonposted_writes_sent(noc_index)) {
            w_win_freed = w_win_issued;
            *wmc_freed = w_win_freed;
        }
        // hand-off / store of the next finished item
        if (sig < NI && sig - popped < D_fin &&
            cb_pages_available_at_front(mrs::cb::FINISHED, (sig - popped + 1) * P_fin)) {
            const uint32_t word = get_common_arg_val<uint32_t>(items_idx + half * NI + sig);
            if (word & mrs::item::FINAL) {
                store(word, fin_base + (sig % D_fin) * P_fin * tile_bytes);
            } else if constexpr (!mrs::ablate::NO_XFER) {
                noc_semaphore_inc((word & mrs::item::OUT_FWD) ? mbox_fwd : mbox_bwd, 1);
            }
            ++sig;
        }
        // pop the oldest slot once it is stored or its port pulled it
        if (popped < sig) {
            const uint32_t word = get_common_arg_val<uint32_t>(items_idx + half * NI + popped);
            bool done = true;
            if (mrs::ablate::NO_XFER) {
                // stage ablation: nothing is handed to a port
            } else if (word & mrs::item::OUT_FWD) {
                done = *consumed_fwd >= acked_fwd + 1;
                acked_fwd += done ? 1 : 0;
            } else if (word & mrs::item::OUT_BWD) {
                done = *consumed_bwd >= acked_bwd + 1;
                acked_bwd += done ? 1 : 0;
            }
            if (done) {
                cb_pop_front(mrs::cb::FINISHED, P_fin);
                ++popped;
            }
        }
    }
    if (w_sender || w2_sender) {
        noc_async_write_barrier();  // every W multicast completed
        *wmc_ready = 0;  // re-arm the hand-off counters (the reader posted its sentinel: it is done with them)
        *wmc_freed = 0;
    }
    // re-arm the arrival counters (every arrival of this call landed: the compute consumed them all)
    if (n_arr_fwd > 0) {
        noc_semaphore_inc(get_noc_addr(arr_fwd_addr), 0u - n_arr_fwd);
    }
    if (n_arr_bwd > 0) {
        noc_semaphore_inc(get_noc_addr(arr_bwd_addr), 0u - n_arr_bwd);
    }
    noc_async_atomic_barrier();
}
