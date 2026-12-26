// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core writer (BRISC, NoC1): land, hand_off, store_out, credit.
//
// Follows the compute's op sequence (op_order on the host: MM_LEAD matmuls ahead of the adds):
//   matmul of a chain-start step -> hand_off(dir)
//   add of a relay step          -> land(dir), then hand_off(dir)
//   add of the final step        -> land(fwd), land(bwd), then store_out
// land(d):     the d-th arrival counter (global semaphore) covers this arrival -> push one piece of cb_land_d (the
//              fabric already wrote it). A group leader got the fabric's flushed increment for its whole group and
//              forwards one local increment to each member.
// hand_off(d): the piece is at cb_send's front -> one increment of this core's mailbox word on port (d, link); the
//              slot is popped once that port acked the pull (consumed_d), lazily, only when cb_send would be full.
// store_out:   the final piece's valid tiles -> the output tensor.
// credit:      after a round's final piece every landing of the round is consumed; if the upstream port still has
//              rounds >= D_ROUND to send, report it to the local port that sends upstream (it forwards one fabric
//              credit per round once every core of its link reported).
//
// Raw-API note: semaphore / mailbox signalling and a fabric-written CB have no kernel_lib helper; the output store is a
// TensorAccessor loop over the piece's valid tiles.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/w_read_spread/kernels_remap/matmul_reduce_scatter_common.hpp"

void kernel_main() {
    constexpr uint32_t bm = get_compile_time_arg_val(2);
    constexpr uint32_t bn = get_compile_time_arg_val(3);
    constexpr uint32_t gx = get_compile_time_arg_val(4);
    constexpr uint32_t gy = get_compile_time_arg_val(5);
    constexpr uint32_t sb_h = get_compile_time_arg_val(6);
    constexpr uint32_t sb_w = get_compile_time_arg_val(7);
    constexpr uint32_t lead = get_compile_time_arg_val(8);
    constexpr uint32_t o_tile = get_compile_time_arg_val(9);
    constexpr uint32_t MBOX_STRIDE = get_compile_time_arg_val(10);
    constexpr uint32_t FLUSH_GROUP = get_compile_time_arg_val(11);
    constexpr auto o_args = TensorAccessorArgs<12>();
    constexpr uint32_t P = bm * bn;
    constexpr uint32_t cb_send = mrs::cb::SEND, cb_out = mrs::cb::OUT;
    constexpr uint32_t cb_land[2] = {mrs::cb::LAND_FWD, mrs::cb::LAND_BWD};

    // per core
    const uint32_t cx = get_arg_val<uint32_t>(0);
    const uint32_t cy = get_arg_val<uint32_t>(1);
    const uint32_t port_xy[2] = {get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3)};
    const uint32_t mbox_idx = get_arg_val<uint32_t>(4);
    const bool leader = get_arg_val<uint32_t>(5) != 0;
    const uint32_t n_members = get_arg_val<uint32_t>(6);
    constexpr uint32_t members_idx = 7;

    // common
    const uint32_t out_addr = get_common_arg_val<uint32_t>(mrs::common::OUT_ADDR);
    const uint32_t Mt = get_common_arg_val<uint32_t>(mrs::common::MT);
    const uint32_t Nt = get_common_arg_val<uint32_t>(mrs::common::NT);
    const uint32_t Ms = get_common_arg_val<uint32_t>(mrs::common::MS);
    const uint32_t Ns = get_common_arg_val<uint32_t>(mrs::common::NS);
    const bool scatter_m = get_common_arg_val<uint32_t>(mrs::common::SCATTER_M) != 0;
    const uint32_t Rm = get_common_arg_val<uint32_t>(mrs::common::RM);
    const uint32_t Rn = get_common_arg_val<uint32_t>(mrs::common::RN);
    const uint32_t n_steps = get_common_arg_val<uint32_t>(mrs::common::N_STEPS);
    uint32_t ci = mrs::common::STEPS + n_steps;
    const uint32_t d_round = get_common_arg_val<uint32_t>(ci++);
    const uint32_t d_send = get_common_arg_val<uint32_t>(ci++);  // cb_send capacity in pieces (group-wide)
    ci++;                                                        // this chip's sends per round (ports only)
    const uint32_t arr_addr[2] = {get_common_arg_val<uint32_t>(ci), get_common_arg_val<uint32_t>(ci + 1)};
    ci += 2;
    const uint32_t mbox_addr = get_common_arg_val<uint32_t>(ci++);
    const uint32_t consumed_addr[2] = {
        get_semaphore(get_common_arg_val<uint32_t>(ci)), get_semaphore(get_common_arg_val<uint32_t>(ci + 1))};
    ci += 2;
    const uint32_t credit_in_addr = get_semaphore(get_common_arg_val<uint32_t>(ci++));
    const uint32_t n_arr[2] = {get_common_arg_val<uint32_t>(ci), get_common_arg_val<uint32_t>(ci + 1)};
    const uint32_t R = Rm * Rn;
    (void)Mt;
    (void)Nt;

    const auto out_acc = TensorAccessor(o_args, out_addr, o_tile);
    const uint32_t No = scatter_m ? Nt : Ns;  // output row length in tiles

    auto port_noc = [&](uint32_t d, uint32_t addr) {
        return get_noc_addr(port_xy[d] & 0xFFFF, port_xy[d] >> 16, addr);
    };

    // ---- hand_off bookkeeping ----
    uint32_t pushed = 0, popped = 0;  // cb_send pieces signalled / popped this call
    uint32_t popped_d[2] = {0, 0};    // per direction
    uint8_t pend_dir[16];             // direction of each signalled, unpopped piece (d_send <= 16)
    auto pop_one = [&]() {
        const uint32_t d = pend_dir[popped % d_send];
        const uint32_t need = ++popped_d[d];
        {
            MaybeDeviceZoneScope("wr_consumed_wait");
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(consumed_addr[d]), need);
        }
        cb_pop_front(cb_send, P);
        ++popped;
    };
    auto hand_off = [&](uint32_t d) {
        while (pushed - popped >= d_send) {
            pop_one();
        }
        {
            MaybeDeviceZoneScope("wr_send_wait");
            cb_wait_front(cb_send, (pushed - popped + 1) * P);
        }
        noc_semaphore_inc(port_noc(d, mbox_addr + mbox_idx * MBOX_STRIDE), 1);
        pend_dir[pushed % d_send] = d;
        ++pushed;
    };

    // ---- land ----
    uint32_t arrived[2] = {0, 0};
    auto land = [&](uint32_t d) {
        const uint32_t need = ++arrived[d];
        {
            MaybeDeviceZoneScope("wr_arrival_wait");
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arr_addr[d]), need);
        }
        if (leader) {
            for (uint32_t m = 0; m < n_members; ++m) {
                const uint32_t xy = get_arg_val<uint32_t>(members_idx + m);
                noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, arr_addr[d]), 1);
            }
        }
        cb_reserve_back(cb_land[d], P);
        cb_push_back(cb_land[d], P);
    };

    // ---- store_out ----
    auto store_out = [&](uint32_t rm, uint32_t rn) {
        const uint32_t r_in = rm * gy * bm + cy * bm;
        const uint32_t c_in = rn * gx * bn + cx * bn;
        {
            MaybeDeviceZoneScope("wr_out_wait");
            cb_wait_front(cb_out, P);
        }
        const uint32_t rp = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < P; ++i) {
            uint32_t r, c;
            mrs::piece_tile_rc(i, sb_h, sb_w, bn, r, c);
            if (r_in + r < Ms && c_in + c < Ns) {
                noc_async_write(
                    rp + i * o_tile,
                    out_acc.get_noc_addr((r_in + r) * No + mrs::mrs_colmap_any(c_in, c, bn, Ns)),
                    o_tile);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, P);
    };

    for (uint32_t rm = 0; rm < Rm; ++rm) {
        for (uint32_t rn = 0; rn < Rn; ++rn) {
            const uint32_t r = rm * Rn + rn;
            uint32_t issued = 0;
            for (uint32_t s = 0; s < n_steps; ++s) {
                while (issued < n_steps && issued <= s + lead) {
                    const uint32_t w = get_common_arg_val<uint32_t>(mrs::common::STEPS + issued);
                    if (mrs::step::kind(w) == mrs::step::SEND_RAW) {
                        hand_off(mrs::step::dir(w));
                    }
                    ++issued;
                }
                const uint32_t w = get_common_arg_val<uint32_t>(mrs::common::STEPS + s);
                const uint32_t kind = mrs::step::kind(w);
                if (kind == mrs::step::SEND_RELAY) {
                    land(mrs::step::dir(w));
                    hand_off(mrs::step::dir(w));
                } else if (kind == mrs::step::FINAL) {
                    if (mrs::step::has_f(w)) {
                        land(0);
                    }
                    if (mrs::step::has_b(w)) {
                        land(1);
                    }
                    store_out(rm, rn);
                }
            }
            // credit: the round's landings are consumed (the final add was the round's last op)
            if (r + d_round < R) {
                for (uint32_t d = 0; d < 2; ++d) {
                    if (n_arr[d] > 0) {
                        noc_semaphore_inc(port_noc(1 - d, credit_in_addr), 1);
                    }
                }
            }
        }
    }
    while (popped < pushed) {
        pop_one();
    }
    // re-arm the arrival counters (persistent global semaphores): every arrival of this call has been waited for
    for (uint32_t d = 0; d < 2; ++d) {
        if (arrived[d] > 0) {
            noc_semaphore_inc(get_noc_addr(arr_addr[d]), 0u - arrived[d]);
        }
    }
    noc_async_atomic_barrier();
}
