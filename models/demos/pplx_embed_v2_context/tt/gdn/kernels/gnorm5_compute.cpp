// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN fused gated norm, compute v5: gnorm2's math with GNORM_K work items per pass, so the per-pass
// LLK inits / reconfigs (mul, copy, silu, matmul) run once per K items instead of once per item (gnorm2..4 all sit at
// ~0.42 ms at 32x512 whatever the bytes, SFPU placement or pipelining). CBs o, z, sq, s, out hold K items, inv K tiles.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/eltwise_mul_scalar.h"

#ifndef GNORM_SILU32
#define GNORM_SILU32 0
#endif
#ifndef GNORM_K
#define GNORM_K 2
#endif

void kernel_main() {
    constexpr uint32_t Vt = get_compile_time_arg_val(0);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(1);
    const uint32_t wi_count = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_o = 0, cb_z = 1, cb_w = 2, cb_c = 3, cb_sq = 4, cb_inv = 5, cb_s = 6;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t K = GNORM_K;
    static_assert(Vt <= 4, "one fp32 dest half per item");

    compute_kernel_hw_startup(cb_o, cb_o, cb_out);
    cb_wait_front(cb_w, Vt);
    cb_wait_front(cb_c, 1);
    for (uint32_t i = 0; i < wi_count; i += K) {
        const uint32_t k = (wi_count - i < K) ? (wi_count - i) : K;
        const uint32_t kv = k * Vt;
        cb_wait_front(cb_o, kv);
        cb_wait_front(cb_z, kv);

        // sq = o * o, k items, one init
        cb_reserve_back(cb_sq, kv);
        reconfig_data_format(cb_o, cb_o);
        pack_reconfig_data_format(cb_sq);
        mul_init(cb_o, cb_o, false);
        for (uint32_t j = 0; j < k; j++) {
            tile_regs_acquire();
            for (uint32_t vt = 0; vt < Vt; vt++) {
                mul_tiles(cb_o, cb_o, j * Vt + vt, j * Vt + vt, vt);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t vt = 0; vt < Vt; vt++) {
                pack_tile(vt, cb_sq);
            }
            tile_regs_release();
        }
        cb_push_back(cb_sq, kv);

        // s = silu(z), k items, one copy init + one silu init
        cb_reserve_back(cb_s, kv);
        reconfig_data_format_srca(cb_z);
        pack_reconfig_data_format(cb_s);
        copy_init(cb_z);
        silu_tile_init();
        for (uint32_t j = 0; j < k; j++) {
            tile_regs_acquire();
            for (uint32_t vt = 0; vt < Vt; vt++) {
                copy_tile(cb_z, j * Vt + vt, vt);
            }
            for (uint32_t vt = 0; vt < Vt; vt++) {
                silu_tile<GNORM_SILU32 != 0>(vt);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t vt = 0; vt < Vt; vt++) {
                pack_tile(vt, cb_s);
            }
            tile_regs_release();
        }
        cb_push_back(cb_s, kv);
        cb_pop_front(cb_z, kv);

        // inv = rsqrt(sq @ (1/V) + eps), k tiles, one matmul init
        cb_wait_front(cb_sq, kv);
        cb_reserve_back(cb_inv, k);
        reconfig_data_format(cb_c, cb_sq);  // matmul(in0=sq, in1=c): in1->srcA, in0->srcB
        pack_reconfig_data_format(cb_inv);
        for (uint32_t j = 0; j < k; j++) {
            matmul_init(cb_sq, cb_c);
            tile_regs_acquire();
            for (uint32_t vt = 0; vt < Vt; vt++) {
                matmul_tiles(cb_sq, cb_c, j * Vt + vt, 0, 0);
            }
            binop_with_scalar_tile_init();
            add_unary_tile(0, eps_bits);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_inv);
            tile_regs_release();
        }
        cb_push_back(cb_inv, k);
        cb_pop_front(cb_sq, kv);

        // out = ((o * inv) * w) * s
        cb_wait_front(cb_inv, k);
        cb_wait_front(cb_s, kv);
        cb_reserve_back(cb_out, kv);
        pack_reconfig_data_format(cb_out);
        for (uint32_t j = 0; j < k; j++) {
            reconfig_data_format(cb_o, cb_inv);
            mul_init(cb_o, cb_inv, false);
            tile_regs_acquire();
            for (uint32_t vt = 0; vt < Vt; vt++) {
                mul_tiles(cb_o, cb_inv, j * Vt + vt, j, vt);
            }
            reconfig_data_format(cb_w, cb_w);
            deepseek_binary_dest_reuse_tiles_init(cb_w);
            for (uint32_t vt = 0; vt < Vt; vt++) {
                deepseek_binary_dest_reuse_tiles<true>(cb_w, vt, vt);
            }
            reconfig_data_format(cb_s, cb_s);
            deepseek_binary_dest_reuse_tiles_init(cb_s);
            for (uint32_t vt = 0; vt < Vt; vt++) {
                deepseek_binary_dest_reuse_tiles<true>(cb_s, j * Vt + vt, vt);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t vt = 0; vt < Vt; vt++) {
                pack_tile(vt, cb_out);
            }
            tile_regs_release();
        }
        cb_push_back(cb_out, kv);
        cb_pop_front(cb_o, kv);
        cb_pop_front(cb_inv, k);
        cb_pop_front(cb_s, kv);
    }
}
