// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// hy4opt: fused sparse-attention column-merge scale (replaces ~25 small ttnn programs of Hy4PFAttention._pf_merge_scale, same fp32 math):
//   for each head tile c: ms_s = m_s * SCALE; mx = max(max_s ms_s, sl); w_s = l_s * exp(ms_s - mx); den = sum_s w_s + exp(sl - mx);
//   own = (sum_s w_s * onehot_s) / den   (= the column's own pre-scaled weight), packed bf16 [token tile-row, head tile c].
// CT: 0 cb_m(bf16) 1 cb_l(bf16) 2 cb_sl(fp32) 3 cb_oh(fp32) 4 cb_mx(fp32) 5 cb_w(fp32 x8) 6 cb_r(fp32) 7 cb_out(bf16 x2) 8 SCALE bits.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_m = get_compile_time_arg_val(0);
    constexpr uint32_t cb_l = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sl = get_compile_time_arg_val(2);
    constexpr uint32_t cb_oh = get_compile_time_arg_val(3);
    constexpr uint32_t cb_mx = get_compile_time_arg_val(4);
    constexpr uint32_t cb_w = get_compile_time_arg_val(5);
    constexpr uint32_t cb_r = get_compile_time_arg_val(6);
    constexpr uint32_t cb_out = get_compile_time_arg_val(7);
    constexpr uint32_t SCALE = get_compile_time_arg_val(8);
    compute_kernel_hw_startup(cb_m, cb_sl, cb_out);
    CircularBuffer m(cb_m), l(cb_l), sl(cb_sl), oh(cb_oh), mx(cb_mx), w(cb_w), r(cb_r), out(cb_out);
    m.wait_front(16);
    l.wait_front(16);
    sl.wait_front(2);
    oh.wait_front(8);
    for (uint32_t c = 0; c < 2; ++c) {
        // ---- mx = max(sl, max_s m_s * SCALE)
        tile_regs_acquire();
        reconfig_data_format_srca(cb_sl);
        copy_tile_to_dst_init_short(cb_sl);
        copy_tile(cb_sl, c, 0);
        for (uint32_t s = 0; s < 8; ++s) {
            reconfig_data_format_srca(cb_m);
            copy_tile_to_dst_init_short(cb_m);
            copy_tile(cb_m, c * 8 + s, 1);
            binop_with_scalar_tile_init();
            mul_unary_tile(1, SCALE);
            binary_max_tile_init();
            binary_max_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        mx.reserve_back(1);
        pack_reconfig_data_format(cb_mx);
        pack_tile(0, cb_mx);
        mx.push_back(1);
        tile_regs_release();
        mx.wait_front(1);
        // ---- w_s = l_s * exp(m_s * SCALE - mx)
        for (uint32_t s = 0; s < 8; ++s) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_m);
            copy_tile_to_dst_init_short(cb_m);
            copy_tile(cb_m, c * 8 + s, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, SCALE);
            reconfig_data_format_srca(cb_mx);
            copy_tile_to_dst_init_short(cb_mx);
            copy_tile(cb_mx, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            exp_tile_init();
            exp_tile(0);
            reconfig_data_format_srca(cb_l);
            copy_tile_to_dst_init_short(cb_l);
            copy_tile(cb_l, c * 8 + s, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            w.reserve_back(1);
            pack_reconfig_data_format(cb_w);
            pack_tile(0, cb_w);
            w.push_back(1);
            tile_regs_release();
        }
        w.wait_front(8);
        // ---- r = 1 / ((((w_0 + w_1) + w_2) + ... + w_7) + exp(sl - mx))   (association as ttnn.add(ttnn.sum(w, dim 0), exp(sl - mx)): bit-equal to the stock chain)
        tile_regs_acquire();
        reconfig_data_format_srca(cb_w);
        copy_tile_to_dst_init_short(cb_w);
        copy_tile(cb_w, 0, 0);
        for (uint32_t s = 1; s < 8; ++s) {
            copy_tile_to_dst_init_short(cb_w);
            copy_tile(cb_w, s, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        reconfig_data_format_srca(cb_sl);
        copy_tile_to_dst_init_short(cb_sl);
        copy_tile(cb_sl, c, 1);
        reconfig_data_format_srca(cb_mx);
        copy_tile_to_dst_init_short(cb_mx);
        copy_tile(cb_mx, 0, 2);
        sub_binary_tile_init();
        sub_binary_tile(1, 2, 1);
        exp_tile_init();
        exp_tile(1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        recip_tile_init();
        recip_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        r.reserve_back(1);
        pack_reconfig_data_format(cb_r);
        pack_tile(0, cb_r);
        r.push_back(1);
        tile_regs_release();
        r.wait_front(1);
        // ---- own = r * sum_s w_s * onehot_s  -> bf16
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(0, 0.0f);
        for (uint32_t s = 0; s < 8; ++s) {
            reconfig_data_format_srca(cb_w);
            copy_tile_to_dst_init_short(cb_w);
            copy_tile(cb_w, s, 1);
            reconfig_data_format_srca(cb_oh);
            copy_tile_to_dst_init_short(cb_oh);
            copy_tile(cb_oh, s, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        reconfig_data_format_srca(cb_r);
        copy_tile_to_dst_init_short(cb_r);
        copy_tile(cb_r, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        out.reserve_back(1);
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        out.push_back(1);
        tile_regs_release();
        w.pop_front(8);
        mx.pop_front(1);
        r.pop_front(1);
    }
    m.pop_front(16);
    l.pop_front(16);
    sl.pop_front(2);
    oh.pop_front(8);
}
