// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// The Q nope matmul tail variants (raw LLK, as the op's q_compute.cpp, which bypasses ckl::matmul_block):
//   QV 0: every K-block packer-L1-accumulates fp32 partials into cb_interm, then one fp32 -> bf8 copy pass per row
//         group (the op today).
//   QV 1: blocks 0 .. nkb-2 as QV 0; the last K-block reloads each row's fp32 partials into DEST (unpack-to-dest,
//         exact), accumulates on top and packs bf8 straight to cb_out (no separate pass).
//   QV 2: QV 1 with `rows` rows per reload (C * rows <= the DEST half: one copy / matmul re-init per row pair).
//   QV 3: QV 1 without the reload (wrong output; times the re-inits alone).
//   QV 5: QV 1 with the reload through SrcA (host: no UnpackToDestFp32 on cb_interm).
//   QV 9: no compute, the whole block published at once (q writes alone).
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "qtail_split.hpp"

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in1 = get_compile_time_arg_val(1);
    constexpr uint32_t cb_interm = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t Rb = get_compile_time_arg_val(4);
    constexpr uint32_t C = get_compile_time_arg_val(5);
    constexpr uint32_t kb_q = get_compile_time_arg_val(6);
    constexpr uint32_t num_k_blocks = get_compile_time_arg_val(7);
    constexpr uint32_t sb_h = get_compile_time_arg_val(8);
    constexpr uint32_t sb_w = get_compile_time_arg_val(9);
    constexpr uint32_t QV = get_compile_time_arg_val(10);
    constexpr uint32_t rows = get_compile_time_arg_val(11);
    constexpr uint32_t cb_out2 = get_compile_time_arg_val(12);
    constexpr uint32_t num0 = get_compile_time_arg_val(13);
    constexpr uint32_t den = get_compile_time_arg_val(14);
    // the bf8 output of tile (r, c): CB and index past the pushed rows (qtail_split.hpp)
    auto cb_of = [](uint32_t r, uint32_t c) { return qtail::on_noc0<C, num0, den>(r, c) ? cb_out2 : cb_out; };
    auto idx_of = [](uint32_t pushed, uint32_t r, uint32_t c) {
        const bool z = qtail::on_noc0<C, num0, den>(r, c);
        uint32_t n = qtail::count<C, num0, den>(z, pushed, r);
        for (uint32_t j = 0; j < c; ++j) {
            n += qtail::on_noc0<C, num0, den>(r, j) == z;
        }
        return n;
    };
    auto push_rows = [](uint32_t r0, uint32_t r1) {
        const uint32_t n1 = qtail::count<C, num0, den>(false, r0, r1);
        const uint32_t n0 = qtail::count<C, num0, den>(true, r0, r1);
        if (n1) {
            cb_push_back(cb_out, n1);
        }
        if (n0) {
            cb_push_back(cb_out2, n0);
        }
    };

    constexpr uint32_t out_tiles = Rb * C;
    static_assert(QV != 0 || den == 0, "the split needs the fused last block");
    if constexpr (QV == 9) {
        push_rows(0, Rb);
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    constexpr uint32_t group_tiles = sb_h * C;
    constexpr bool fuse = QV != 0 && num_k_blocks > 1;
    constexpr uint32_t mm_blocks = fuse ? num_k_blocks - 1 : num_k_blocks;
    matmul_block_init<true>(cb_in0, cb_in1, 0, C, 1, kb_q);
    const uint32_t acc_cb = num_k_blocks > 1 ? cb_interm : cb_out;
    cb_reserve_back(acc_cb, out_tiles);
    PACK((pack_reconfig_data_format(acc_cb)));
    for (uint32_t kb = 0; kb < mm_blocks; ++kb) {
        if (kb == 1) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        cb_wait_front(cb_in0, Rb * kb_q);
        cb_wait_front(cb_in1, kb_q * C);
        for (uint32_t r = 0; r < Rb; ++r) {
            tile_regs_acquire();
            matmul_block_k<true>(cb_in0, cb_in1, r * kb_q, 0, 0, 0, C, 1, kb_q, kb_q, C);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < C; ++c) {
                const uint32_t sb = (r / sb_h) * (C / sb_w) + c / sb_w;
                const uint32_t sbm = sb * sb_h * sb_w + (r % sb_h) * sb_w + c % sb_w;
                pack_tile<true>(c, acc_cb, num_k_blocks > 1 ? r * C + c : sbm);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_in0, Rb * kb_q);
        cb_pop_front(cb_in1, kb_q * C);
    }
    if constexpr (num_k_blocks == 1) {
        cb_push_back(cb_out, out_tiles);
        return;
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_push_back(cb_interm, out_tiles);
    cb_wait_front(cb_interm, out_tiles);
    if constexpr (fuse) {
        static_assert(sb_w == C, "cb_out row-major within and across row groups");
        PACK((pack_reconfig_data_format(cb_out)));
        cb_wait_front(cb_in0, Rb * kb_q);
        cb_wait_front(cb_in1, kb_q * C);
        cb_reserve_back(cb_out, out_tiles);
        if constexpr (den != 0) {
            cb_reserve_back(cb_out2, out_tiles);
        }
        uint32_t pushed = 0;
        for (uint32_t r0 = 0; r0 < Rb; r0 += rows) {
            const uint32_t nr = r0 + rows <= Rb ? rows : Rb - r0;
            tile_regs_acquire();
            reconfig_data_format_srca(cb_in1, cb_interm);
            copy_init(cb_interm);
            if constexpr (QV != 3) {
                copy_block(cb_interm, r0 * C, 0, nr * C);
            }
            reconfig_data_format_srca(cb_interm, cb_in1);
            matmul_block_init<true>(cb_in0, cb_in1, 0, C, 1, kb_q);
            for (uint32_t j = 0; j < nr; ++j) {
                matmul_block_k<true>(cb_in0, cb_in1, (r0 + j) * kb_q, 0, j * C, 0, C, 1, kb_q, kb_q, C);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < nr * C; ++t) {
                const uint32_t r = r0 + t / C, c = t % C;
                pack_tile<true>(t, cb_of(r, c), idx_of(pushed, r, c));
            }
            tile_regs_release();
            const uint32_t ready = (r0 + nr) / sb_h * sb_h;
            if (ready > pushed) {
                push_rows(pushed, ready);
                pushed = ready;
            }
        }
        cb_pop_front(cb_in0, Rb * kb_q);
        cb_pop_front(cb_in1, kb_q * C);
    } else {
        reconfig_data_format_srca(cb_in1, cb_interm);
        copy_init(cb_interm);
        PACK((pack_reconfig_data_format(cb_out)));
        for (uint32_t r0 = 0; r0 < Rb; r0 += sb_h) {
            cb_reserve_back(cb_out, group_tiles);
            for (uint32_t r = r0; r < r0 + sb_h; ++r) {
                tile_regs_acquire();
                copy_block(cb_interm, r * C, 0, C);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < C; ++c) {
                    const uint32_t sb = (c / sb_w);
                    pack_tile<true>(c, cb_out, sb * sb_h * sb_w + (r - r0) * sb_w + c % sb_w);
                }
                tile_regs_release();
            }
            cb_push_back(cb_out, group_tiles);
        }
    }
    cb_pop_front(cb_interm, out_tiles);
}
