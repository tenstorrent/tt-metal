// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core reader (NCRISC, NoC0): load_operands.
//
// Per round, per matmul (step order), per K-block of kb tiles: one A block (bm x kb, row stride kb) and one W block
// (kb x bn, row stride bn). The first core of each grid row reads the row's A block from DRAM and multicasts it
// along the row; the first core of each grid column reads its W block and multicasts it down the column (kernel_lib
// Mcast, handshake). Every core pushes NOMINAL-size blocks (tiles past the slice edge are left unread: they only
// feed outputs that are never stored or summed), so every core's CB write pointer agrees with its sender's.
// Resident operand (A for column stripes / W for row bands, when it fits): read and multicast for the round's first
// matmul only; later matmuls of the round re-push the same slots credit-only (the CB holds exactly nkb blocks, so the
// FIFO wraps onto the data the first matmul left there).
//
// Raw-API note: the DRAM read of a line's block is a TensorAccessor loop (no helper reads a 2D tile block with a
// clipped edge); the multicast is the kernel_lib McastArgs pipe.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_common.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t kb = get_compile_time_arg_val(0);
    constexpr uint32_t nkb = get_compile_time_arg_val(1);
    constexpr uint32_t bm = get_compile_time_arg_val(2);
    constexpr uint32_t bn = get_compile_time_arg_val(3);
    constexpr uint32_t gx = get_compile_time_arg_val(4);
    constexpr uint32_t gy = get_compile_time_arg_val(5);
    // 6, 7: subblock h, w; 8: MM lead (compute / writer)
    constexpr uint32_t a_tile = get_compile_time_arg_val(9);
    constexpr uint32_t w_tile = get_compile_time_arg_val(10);
    constexpr bool a_res = get_compile_time_arg_val(11) != 0;
    constexpr bool w_res = get_compile_time_arg_val(12) != 0;
    constexpr auto a_args = TensorAccessorArgs<13>();
    constexpr auto w_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr uint32_t a_block = bm * kb;
    constexpr uint32_t w_block = kb * bn;
    constexpr uint32_t cb_act = mrs::cb::ACT;
    constexpr uint32_t cb_wgt = mrs::cb::WGT;

    const uint32_t cx = get_arg_val<uint32_t>(0);
    const uint32_t cy = get_arg_val<uint32_t>(1);
    const uint32_t a_addr = get_common_arg_val<uint32_t>(mrs::common::A_ADDR);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(mrs::common::W_ADDR);
    const uint32_t Kt = kb * nkb;
    const uint32_t Mt = get_common_arg_val<uint32_t>(mrs::common::MT);
    const uint32_t Nt = get_common_arg_val<uint32_t>(mrs::common::NT);
    const uint32_t Ms = get_common_arg_val<uint32_t>(mrs::common::MS);
    const uint32_t Ns = get_common_arg_val<uint32_t>(mrs::common::NS);
    const bool scatter_m = get_common_arg_val<uint32_t>(mrs::common::SCATTER_M) != 0;
    const uint32_t Rm = get_common_arg_val<uint32_t>(mrs::common::RM);
    const uint32_t Rn = get_common_arg_val<uint32_t>(mrs::common::RN);
    const uint32_t n_steps = get_common_arg_val<uint32_t>(mrs::common::N_STEPS);
    (void)Mt;

    const auto a_acc = TensorAccessor(a_args, a_addr, a_tile);
    const auto w_acc = TensorAccessor(w_args, w_addr, w_tile);

    constexpr auto mc_a =
        McastArgs<get_named_compile_time_arg_val("a_ct_offset"), get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr auto mc_w =
        McastArgs<get_named_compile_time_arg_val("w_ct_offset"), get_named_compile_time_arg_val("w_rt_offset")>();
    Noc noc;
    auto a_tx = mc_a.optional_sender(noc);
    auto a_rx = mc_a.optional_receiver(noc);
    auto w_tx = mc_w.optional_sender(noc);
    auto w_rx = mc_w.optional_receiver(noc);
    const bool a_sender = cx == 0;
    const bool w_sender = cy == 0;

    // matmul_floor / kernels_pf: software-pipelined sender. After block i's reads land, the DRAM reads of block i+1
    // are issued into the next CB slot BEFORE block i is multicast, so the next block's DRAM latency hides behind
    // this block's multicast + handshake (raw dataflow API: kernel_lib Mcast has no read-ahead; the read loop was
    // already raw). A prefetch reserves two blocks, so it is used only when the CB holds >= 2 blocks; with a
    // streamed operand it needs >= 3 slots (D_STREAM=3) not to wait on this core's own compute before the multicast.
    auto& ia = get_local_cb_interface(cb_act);
    auto& iw = get_local_cb_interface(cb_wgt);
    const bool a_pf_ok = ia.fifo_size >= 2 * a_block * a_tile;
    const bool w_pf_ok = iw.fifo_size >= 2 * w_block * w_tile;
    auto next_a = [&](uint32_t wp) {
        uint32_t n = wp + a_block * a_tile;
        return n >= ia.fifo_limit ? n - ia.fifo_size : n;
    };
    auto next_w = [&](uint32_t wp) {
        uint32_t n = wp + w_block * w_tile;
        return n >= iw.fifo_limit ? n - iw.fifo_size : n;
    };

    for (uint32_t rm = 0; rm < Rm; ++rm) {
        for (uint32_t rn = 0; rn < Rn; ++rn) {
            // this core's piece origin inside every slice (rows / cols in tiles), and its valid extent
            const uint32_t r_in = rm * gy * bm + cy * bm;
            const uint32_t c_in = rn * gx * bn + cx * bn;
            const uint32_t rows = r_in >= Ms ? 0 : (Ms - r_in < bm ? Ms - r_in : bm);
            const uint32_t cols = c_in >= Ns ? 0 : (Ns - c_in < bn ? Ns - c_in : bn);
            auto read_a = [&](uint32_t s, uint32_t b, uint32_t wp) {
                const uint32_t j = mrs::step::slice(get_common_arg_val<uint32_t>(mrs::common::STEPS + s));
                const uint32_t row0 = scatter_m ? j * Ms + r_in : r_in;
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t base = (row0 + r) * Kt + b * kb;
                    for (uint32_t k = 0; k < kb; ++k) {
                        noc_async_read(a_acc.get_noc_addr(base + k), wp + (r * kb + k) * a_tile, a_tile);
                    }
                }
            };
            auto read_w = [&](uint32_t s, uint32_t b, uint32_t wp) {
                const uint32_t j = mrs::step::slice(get_common_arg_val<uint32_t>(mrs::common::STEPS + s));
                const uint32_t col0 = scatter_m ? c_in : j * Ns + c_in;
                for (uint32_t k = 0; k < kb; ++k) {
                    const uint32_t base = (b * kb + k) * Nt + col0;
                    for (uint32_t c = 0; c < cols; ++c) {
                        noc_async_read(w_acc.get_noc_addr(base + c), wp + (k * bn + c) * w_tile, w_tile);
                    }
                }
            };
            const uint32_t N = n_steps * nkb;
            bool pre_a = false, pre_w = false;  // block i's reads were issued as the previous block's prefetch
            for (uint32_t i = 0; i < N; ++i) {
                MaybeDeviceZoneScope("rd_mm");
                const uint32_t s = i / nkb, b = i % nkb;
                const bool a_load = !a_res || s == 0;
                const bool w_load = !w_res || s == 0;
                const bool a_read = a_load && a_sender;
                const bool w_read = w_load && w_sender;
                cb_reserve_back(cb_act, a_block);
                cb_reserve_back(cb_wgt, w_block);
                const uint32_t a_wp = get_write_ptr(cb_act);
                const uint32_t w_wp = get_write_ptr(cb_wgt);
                if (a_read && !pre_a) {
                    read_a(s, b, a_wp);
                }
                if (w_read && !pre_w) {
                    read_w(s, b, w_wp);
                }
                if (a_read || w_read) {
                    noc_async_read_barrier();
                }
                pre_a = pre_w = false;
                if (i + 1 < N) {
                    const uint32_t s1 = (i + 1) / nkb, b1 = (i + 1) % nkb;
                    if (a_sender && a_pf_ok && (!a_res || s1 == 0)) {
                        cb_reserve_back(cb_act, 2 * a_block);
                        read_a(s1, b1, next_a(a_wp));
                        pre_a = true;
                    }
                    if (w_sender && w_pf_ok && (!w_res || s1 == 0)) {
                        cb_reserve_back(cb_wgt, 2 * w_block);
                        read_w(s1, b1, next_w(w_wp));
                        pre_w = true;
                    }
                }
                if (a_load) {
                    if (a_sender) {
                        a_tx->send(a_wp, a_wp, a_block * a_tile);
                    } else {
                        a_rx->receive();
                    }
                }
                if (w_load) {
                    if (w_sender) {
                        w_tx->send(w_wp, w_wp, w_block * w_tile);
                    } else {
                        w_rx->receive();
                    }
                }
                cb_push_back(cb_act, a_block);
                cb_push_back(cb_wgt, w_block);
            }
        }
    }
}
