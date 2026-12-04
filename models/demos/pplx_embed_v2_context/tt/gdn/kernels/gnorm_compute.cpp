// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN fused gated norm, compute, per work item (Vt tiles of one head, 32 tokens):
//   out = o * rsqrt(mean_V(o^2) + eps) * w * silu(z)
// mean_V through a matmul with a 1/V tile (every column of the result holds the row mean), so the inverse rms
// tile is row-constant and multiplies each o tile elementwise.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    constexpr uint32_t Vt = get_compile_time_arg_val(0);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(1);
    const uint32_t wi_count = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_o = 0, cb_z = 1, cb_w = 2, cb_c = 3, cb_sq = 4, cb_inv = 5, cb_gz = 6, cb_t = 7;
    constexpr uint32_t cb_out = 16;

    compute_kernel_hw_startup(cb_o, cb_o, cb_out);
    cb_wait_front(cb_w, Vt);
    cb_wait_front(cb_c, 1);

    for (uint32_t i = 0; i < wi_count; i++) {
        cb_wait_front(cb_o, Vt);
        cb_wait_front(cb_z, Vt);

        // sq = o * o
        cb_reserve_back(cb_sq, Vt);
        reconfig_data_format(cb_o, cb_o);
        pack_reconfig_data_format(cb_sq);
        mul_init(cb_o, cb_o, false);
        for (uint32_t vt = 0; vt < Vt; vt++) {
            tile_regs_acquire();
            mul_tiles(cb_o, cb_o, vt, vt, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sq, vt);
            tile_regs_release();
        }
        cb_push_back(cb_sq, Vt);

        // inv = rsqrt(sq @ (1/V) + eps)
        cb_wait_front(cb_sq, Vt);
        cb_reserve_back(cb_inv, 1);
        reconfig_data_format(cb_c, cb_sq);  // matmul(in0=sq, in1=c): in1->srcA, in0->srcB
        pack_reconfig_data_format(cb_inv);
        matmul_init(cb_sq, cb_c);
        tile_regs_acquire();
        for (uint32_t vt = 0; vt < Vt; vt++) {
            matmul_tiles(cb_sq, cb_c, vt, 0, 0);
        }
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_inv, 0);
        tile_regs_release();
        cb_push_back(cb_inv, 1);
        cb_pop_front(cb_sq, Vt);

        // gz = silu(z) * w
        cb_reserve_back(cb_gz, Vt);
        pack_reconfig_data_format(cb_gz);
        for (uint32_t vt = 0; vt < Vt; vt++) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_z);
            copy_init(cb_z);
            copy_tile(cb_z, vt, 0);
            silu_tile_init();
            silu_tile(0);
            reconfig_data_format_srca(cb_w);
            copy_init(cb_w);
            copy_tile(cb_w, vt, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_gz, vt);
            tile_regs_release();
        }
        cb_push_back(cb_gz, Vt);
        cb_pop_front(cb_z, Vt);

        // t = o * inv  (inv is row-constant)
        cb_wait_front(cb_inv, 1);
        cb_reserve_back(cb_t, Vt);
        reconfig_data_format(cb_o, cb_inv);
        pack_reconfig_data_format(cb_t);
        mul_init(cb_o, cb_inv, false);
        for (uint32_t vt = 0; vt < Vt; vt++) {
            tile_regs_acquire();
            mul_tiles(cb_o, cb_inv, vt, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_t, vt);
            tile_regs_release();
        }
        cb_push_back(cb_t, Vt);
        cb_pop_front(cb_o, Vt);
        cb_pop_front(cb_inv, 1);

        // out = t * gz
        cb_wait_front(cb_t, Vt);
        cb_wait_front(cb_gz, Vt);
        cb_reserve_back(cb_out, Vt);
        reconfig_data_format(cb_t, cb_gz);
        pack_reconfig_data_format(cb_out);
        mul_init(cb_t, cb_gz, false);
        for (uint32_t vt = 0; vt < Vt; vt++) {
            tile_regs_acquire();
            mul_tiles(cb_t, cb_gz, vt, vt, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out, vt);
            tile_regs_release();
        }
        cb_push_back(cb_out, Vt);
        cb_pop_front(cb_t, Vt);
        cb_pop_front(cb_gz, Vt);
    }
}
