// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core reader (NCRISC, NoC0): load_resident_operand + stream_operand_block.
//
// Per item of this core's half (transport order) and per K-block of kb tiles, one window of each operand:
//   A window: nom_m x kb tiles (m-major, the core's core_m rows valid at the front)
//   W window: kb x nom_n tiles (k-major, row stride nom_n, the core's core_n columns valid)
// Every window is pushed at its NOMINAL size, so every core of the rectangle walks the same push sequence, the CB
// FIFO wraps exactly (streamed: D_stream windows; resident: the exact slab set) and a line's senders and receivers
// always sit at the same write pointer (the multicast destination is the sender's own write pointer).
//   LOAD   (item flag): the line's sender reads the window from DRAM and multicasts it along its line; receivers
//          receive. A line whose extent in this piece is 0 skips the round (every member agrees).
//   REUSE: credit-only re-push of a resident slab (no NoC traffic): the CB capacity is exactly the slab set, so
//          the FIFO wraps onto the data a previous LOAD left there (op_design "Resident operand reuse").
//
// Design deviation (recorded in the commit): both operand families are produced by this kernel. op_design puts the
// resident operand on the writer; there it would interleave blocking multicast rounds with the writer's landing /
// hand-off duties, whose progress other chips wait on. The reference ttnn op (matmul_reduce_scatter_prefill reader)
// keeps both families on the reader for the same reason.
//
// Raw-API note: no helper expresses "read the line's tile set then multicast it"; the multicast half is the
// kernel_lib McastArgs pipe, the read is a TensorAccessor loop with one barrier per window.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_common.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t kb = get_compile_time_arg_val(1);
    constexpr uint32_t nkb = get_compile_time_arg_val(2);
    constexpr uint32_t nom_m = get_compile_time_arg_val(3);
    constexpr uint32_t nom_n = get_compile_time_arg_val(4);
    constexpr uint32_t lines_m = get_compile_time_arg_val(5);
    constexpr uint32_t lines_n = get_compile_time_arg_val(6);
    constexpr uint32_t blk_rows = get_compile_time_arg_val(7);
    constexpr uint32_t blk_cols = get_compile_time_arg_val(8);
    constexpr uint32_t Nt = get_compile_time_arg_val(9);
    constexpr bool scatter_rows = get_compile_time_arg_val(10) != 0;
    constexpr uint32_t C = get_compile_time_arg_val(11);
    constexpr uint32_t NI = get_compile_time_arg_val(12);
    constexpr uint32_t a_tile_bytes = get_compile_time_arg_val(13);
    constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(14);
    constexpr auto a_args = TensorAccessorArgs<15>();
    constexpr auto w_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    static_assert(nkb * kb == Kt, "K-blocks must tile Kt");

    constexpr auto mc_a =
        McastArgs<get_named_compile_time_arg_val("a_ct_offset"), get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr auto mc_w =
        McastArgs<get_named_compile_time_arg_val("w_ct_offset"), get_named_compile_time_arg_val("w_rt_offset")>();

    constexpr uint32_t a_push = nom_m * kb;  // pages per A window
    constexpr uint32_t w_push = kb * nom_n;  // pages per W window
    constexpr uint32_t pieces_idx = mrs::common::COUNT;
    constexpr uint32_t items_idx = pieces_idx + 2 * C * 2;

    const uint32_t a_addr = get_common_arg_val<uint32_t>(mrs::common::A_ADDR);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(mrs::common::W_ADDR);
    const uint32_t m_idx = get_arg_val<uint32_t>(mrs::mm_rt::M_IDX);
    const uint32_t n_idx = get_arg_val<uint32_t>(mrs::mm_rt::N_IDX);
    const uint32_t half = get_arg_val<uint32_t>(mrs::mm_rt::HALF);

    const auto a_acc = TensorAccessor(a_args, a_addr, a_tile_bytes);
    const auto w_acc = TensorAccessor(w_args, w_addr, w_tile_bytes);

    Noc noc;
    CircularBuffer a_buf(mrs::cb::ACT_WINDOW), w_buf(mrs::cb::WEIGHT_WINDOW);
    auto a_tx = mc_a.optional_sender(noc);
    auto a_rx = mc_a.optional_receiver(noc);
    auto w_tx = mc_w.optional_sender(noc);
    auto w_rx = mc_w.optional_receiver(noc);
    const bool a_sender = mc_a.can_send();
    const bool w_sender = mc_w.can_send();

    for (uint32_t i = 0; i < NI; ++i) {
        const uint32_t word = get_common_arg_val<uint32_t>(items_idx + half * NI + i);
        const uint32_t o = mrs::item::owner(word);
        const uint32_t ch = mrs::item::chunk(word);
        const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
        const uint32_t orig = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2 + 1);
        const uint32_t pr = dims & 0xFFFF, pc = dims >> 16;
        const uint32_t core_m = mrs::line_extent(pr, lines_m, m_idx);
        const uint32_t core_n = mrs::line_extent(pc, lines_n, n_idx);
        // global A row / W column of this core's first tile in the piece
        const uint32_t row0 =
            (scatter_rows ? o * blk_rows : 0) + (orig & 0xFFFF) + mrs::line_offset(pr, lines_m, m_idx);
        const uint32_t col0 = (scatter_rows ? 0 : o * blk_cols) + (orig >> 16) + mrs::line_offset(pc, lines_n, n_idx);
        const bool load_a = !mrs::ablate::NO_READ && (word & mrs::item::LOAD_A) && core_m > 0;
        const bool load_w = !mrs::ablate::NO_READ && (word & mrs::item::LOAD_W) && core_n > 0;

        for (uint32_t b = 0; b < nkb; ++b) {
            const uint32_t k0 = b * kb;
            // ---- A window (A-line multicast) ----
            a_buf.reserve_back(a_push);
            if (load_a) {
                const uint32_t dst = a_buf.get_write_ptr();
                if (a_sender) {
                    for (uint32_t m = 0; m < core_m; ++m) {
                        for (uint32_t k = 0; k < kb; ++k) {
                            noc_async_read_page((row0 + m) * Kt + k0 + k, a_acc, dst + (m * kb + k) * a_tile_bytes);
                        }
                    }
                    noc_async_read_barrier();
                    if constexpr (mc_a.active) {
                        a_tx->send(dst, dst, core_m * kb * a_tile_bytes);
                    }
                } else {
                    if constexpr (mc_a.active) {
                        a_rx->receive();
                    }
                }
            }
            a_buf.push_back(a_push);
            // ---- W window (W-line multicast) ----
            w_buf.reserve_back(w_push);
            if (load_w) {
                const uint32_t dst = w_buf.get_write_ptr();
                if (w_sender) {
                    for (uint32_t k = 0; k < kb; ++k) {
                        for (uint32_t n = 0; n < core_n; ++n) {
                            noc_async_read_page((k0 + k) * Nt + col0 + n, w_acc, dst + (k * nom_n + n) * w_tile_bytes);
                        }
                    }
                    noc_async_read_barrier();
                    if constexpr (mc_w.active) {
                        w_tx->send(dst, dst, w_push * w_tile_bytes);
                    }
                } else {
                    if constexpr (mc_w.active) {
                        w_rx->receive();
                    }
                }
            }
            w_buf.push_back(w_push);
        }
    }
}
