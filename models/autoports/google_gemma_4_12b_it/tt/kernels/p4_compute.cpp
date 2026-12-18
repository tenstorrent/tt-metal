// SPDX-License-Identifier: Apache-2.0
// Post-attention worker compute (TRISC), one of NW workers; this worker owns output columns col0..col0+4 of the
// hidden dim (O and down) and gate/up column pairs 10w..10w+9 of the intermediate dim.
//   O:     out = attn[32, KTO] x Wo[:, cols]                     -> cb_out (partial, all-reduced by dataflow)
//   AR1:   o = out + remote; sumsq(o) partial                     -> cb_psum (summed over workers on the reducer)
//   norm:  x1 = x + o * rinv1 * g_pa ; x1 (bf16) for the all-gather, x1*s kept, sumsq(x1) partial
//   GU:    g, u = x1_all[32, 120] x Wg/Wu[:, pair] ; h = gelu_tanh(g*rinv2) * (u*rinv2) -> cb_h (all-to-all)
//   D:     out = h_all[32, 240] x Wd[:, cols]                     -> cb_out (partial, all-reduced)
//   AR2:   d = out + remote; sumsq(d) partial
//   final: x_out = x1*s + d * rinv3 * (g_pf*s)                     -> cb_xo (fp32), cb_xob (bf16)
// Weight tiles come from one ring (cb_w) in exactly this consumption order.
// FULL=0 stops after the norm (x1 with s=1 is the output; used to test the first half).
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/geglu_tanh.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t cb_a = get_compile_time_arg_val(0);
constexpr uint32_t cb_w = get_compile_time_arg_val(1);
constexpr uint32_t cb_x = get_compile_time_arg_val(2);
constexpr uint32_t cb_out = get_compile_time_arg_val(3);
constexpr uint32_t cb_rem = get_compile_time_arg_val(4);
constexpr uint32_t cb_xres = get_compile_time_arg_val(5);
constexpr uint32_t cb_gam = get_compile_time_arg_val(6);
constexpr uint32_t cb_o = get_compile_time_arg_val(7);
constexpr uint32_t cb_sq = get_compile_time_arg_val(8);
constexpr uint32_t cb_psum = get_compile_time_arg_val(9);
constexpr uint32_t cb_rinv = get_compile_time_arg_val(10);
constexpr uint32_t cb_x1s = get_compile_time_arg_val(11);
constexpr uint32_t cb_x1b = get_compile_time_arg_val(12);
constexpr uint32_t cb_gu = get_compile_time_arg_val(13);
constexpr uint32_t cb_h = get_compile_time_arg_val(14);
constexpr uint32_t cb_xo = get_compile_time_arg_val(15);
constexpr uint32_t cb_xob = get_compile_time_arg_val(16);
constexpr uint32_t cb_ones = get_compile_time_arg_val(17);
constexpr uint32_t KTO = get_compile_time_arg_val(18);
constexpr uint32_t BT = get_compile_time_arg_val(19);  // ring block tiles
constexpr uint32_t FULL = get_compile_time_arg_val(20);
constexpr uint32_t S_BITS = get_compile_time_arg_val(21);  // layer_scalar (fp32 bits)

constexpr uint32_t NC = get_compile_time_arg_val(22);  // output columns per worker (O and down)
constexpr uint32_t NP = get_compile_time_arg_val(23);  // gate/up pairs per worker
constexpr uint32_t KTX = 120;  // hidden tiles
constexpr uint32_t KTH = 240;  // intermediate tiles per chip

static uint32_t ri = 0;
static bool have = false;

FORCE_INLINE uint32_t wtile() {
    if (!have || ri == BT) {
        if (have) {
            cb_pop_front(cb_w, BT);
        }
        cb_wait_front(cb_w, BT);
        ri = 0;
        have = true;
    }
    return ri++;
}
FORCE_INLINE void ring_flush() {
    if (have && ri == BT) {
        cb_pop_front(cb_w, BT);
        have = false;
    }
}

FORCE_INLINE void mm_cols(uint32_t cb_in0, uint32_t kt) {
    reconfig_data_format<SrcOrder::Reverse>(cb_in0, cb_w);
    pack_reconfig_data_format(cb_out);
    matmul_init(cb_in0, cb_w);
    cb_wait_front(cb_in0, kt);
    for (uint32_t n = 0; n < NC; ++n) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < kt; ++k) {
            matmul_tiles(cb_in0, cb_w, k, wtile(), 0);
        }
        tile_regs_commit();
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
    ring_flush();
}

// o = cb_out + cb_rem -> cb_o (fp32); squares -> cb_sq; row sums via matmul with a ones tile -> cb_psum
FORCE_INLINE void ar_add_sumsq() {
    cb_wait_front(cb_out, NC);
    cb_wait_front(cb_rem, NC);
    reconfig_data_format(cb_out, cb_rem);
    pack_reconfig_data_format(cb_o);
    add_init(cb_out, cb_rem);
    for (uint32_t i = 0; i < NC; ++i) {
        tile_regs_acquire();
        add_tiles(cb_out, cb_rem, i, i, 0);
        tile_regs_commit();
        cb_reserve_back(cb_o, 1);
        tile_regs_wait();
        pack_tile(0, cb_o);
        tile_regs_release();
        cb_push_back(cb_o, 1);
    }
    cb_pop_front(cb_out, NC);
    cb_pop_front(cb_rem, NC);

    cb_wait_front(cb_o, NC);
    reconfig_data_format_srca(cb_o);
    pack_reconfig_data_format(cb_sq);
    copy_init(cb_o);
    square_tile_init();
    for (uint32_t i = 0; i < NC; ++i) {
        tile_regs_acquire();
        copy_tile(cb_o, i, 0);
        square_tile(0);
        tile_regs_commit();
        cb_reserve_back(cb_sq, 1);
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, 1);
    }
}

FORCE_INLINE void sumsq_from_sq() {
    reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_ones);
    pack_reconfig_data_format(cb_psum);
    matmul_init(cb_sq, cb_ones);
    cb_wait_front(cb_sq, NC);
    tile_regs_acquire();
    for (uint32_t i = 0; i < NC; ++i) {
        matmul_tiles(cb_sq, cb_ones, i, 0, 0);
    }
    tile_regs_commit();
    cb_reserve_back(cb_psum, 1);
    tile_regs_wait();
    pack_tile(0, cb_psum);
    tile_regs_release();
    cb_push_back(cb_psum, 1);
    cb_pop_front(cb_sq, NC);
}

// dst0 = cb_o[i] * rinv * cb_gam[gi] + cb_add[i]   (rinv tiles hold each row's value in every column:
// the sums of squares come from a matmul with a ones tile, so no broadcast is needed, for any tile height)
FORCE_INLINE void norm_res(uint32_t i, uint32_t gi, uint32_t cb_add) {
    reconfig_data_format(cb_o, cb_rinv);
    mul_init(cb_o, cb_rinv);
    mul_tiles(cb_o, cb_rinv, i, 0, 0);
    reconfig_data_format_srcb(cb_gam);
    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gam);
    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gam, gi, 0);
    reconfig_data_format_srcb(cb_add);
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_add);
    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_add, i, 0);
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_w, cb_out);

    // ---- O projection
    {
        DeviceZoneScopedN("P4-O");
        mm_cols(cb_a, KTO);
    }
    cb_pop_front(cb_a, KTO);
    cb_wait_front(cb_a, KTH - KTO);  // filler: realign cb_a to its base for the down stage
    cb_pop_front(cb_a, KTH - KTO);

    // ---- all-reduce 1, post-attn norm, residual
    {
        DeviceZoneScopedN("P4-AR1");
        ar_add_sumsq();
    }
    sumsq_from_sq();
    {
        DeviceZoneScopedN("P4-RINV1");
        cb_wait_front(cb_rinv, 1);
    }
    cb_wait_front(cb_xres, NC);
    cb_wait_front(cb_gam, 2 * NC);
    for (uint32_t i = 0; i < NC; ++i) {
        tile_regs_acquire();
        norm_res(i, i, cb_xres);  // dst0 = x1
        copy_dest_values_init();
        copy_dest_values(0, 1);
        copy_dest_values(0, 2);
        square_tile_init();
        square_tile(1);
        binop_with_scalar_tile_init();
        mul_unary_tile(2, S_BITS);
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (FULL) {
            pack_reconfig_data_format(cb_x1b);
            cb_reserve_back(cb_x1b, 1);
            pack_tile(0, cb_x1b);
            cb_push_back(cb_x1b, 1);
            pack_reconfig_data_format(cb_sq);
            cb_reserve_back(cb_sq, 1);
            pack_tile(1, cb_sq);
            cb_push_back(cb_sq, 1);
        }
        pack_reconfig_data_format(cb_x1s);
        cb_reserve_back(cb_x1s, 1);
        pack_tile(2, cb_x1s);
        cb_push_back(cb_x1s, 1);
        tile_regs_release();
    }
    cb_pop_front(cb_rinv, 1);
    cb_pop_front(cb_o, NC);
    cb_pop_front(cb_xres, NC);
    if constexpr (!FULL) {
        cb_pop_front(cb_gam, 2 * NC);
        return;
    }
    sumsq_from_sq();

    // ---- gate/up + gelu
    {
        DeviceZoneScopedN("P4-WX");
        cb_wait_front(cb_x, KTX);
    }
    {
        DeviceZoneScopedN("P4-GU");
        for (uint32_t p = 0; p < NP; ++p) {
            reconfig_data_format<SrcOrder::Reverse>(cb_x, cb_w);
            pack_reconfig_data_format(cb_gu);
            matmul_init(cb_x, cb_w);
            tile_regs_acquire();
            for (uint32_t k = 0; k < KTX; ++k) {
                matmul_tiles(cb_x, cb_w, k, wtile(), 0);
            }
            for (uint32_t k = 0; k < KTX; ++k) {
                matmul_tiles(cb_x, cb_w, k, wtile(), 1);
            }
            tile_regs_commit();
#ifdef P4_ABL_GUMM  // timing ablation only: h = g straight from DEST (no cb_gu round trip, no eltwise)
            pack_reconfig_data_format(cb_h);
            cb_reserve_back(cb_h, 1);
            tile_regs_wait();
            pack_tile(0, cb_h);
            tile_regs_release();
            cb_push_back(cb_h, 1);
            continue;
#endif
            cb_reserve_back(cb_gu, 2);
            tile_regs_wait();
            pack_tile(0, cb_gu);
            pack_tile(1, cb_gu);
            tile_regs_release();
            cb_push_back(cb_gu, 2);
            if (p == 0) {
                cb_wait_front(cb_rinv, 1);
            }
            cb_wait_front(cb_gu, 2);
#ifdef P4_ABL_GELU  // timing ablation only: h = g (no rinv scale, no gelu)
            tile_regs_acquire();
            reconfig_data_format_srca(cb_gu);
            copy_init(cb_gu);
            copy_tile(cb_gu, 0, 2);
#else
            tile_regs_acquire();
            reconfig_data_format(cb_gu, cb_rinv);
            mul_init(cb_gu, cb_rinv);
            mul_tiles(cb_gu, cb_rinv, 0, 0, 0);
            mul_tiles(cb_gu, cb_rinv, 1, 0, 1);
            geglu_tanh_tile_init<true>();
            geglu_tanh_tile<true>(0, 1, 2);
#endif
            tile_regs_commit();
            pack_reconfig_data_format(cb_h);
            cb_reserve_back(cb_h, 1);
            tile_regs_wait();
            pack_tile(2, cb_h);
            tile_regs_release();
            cb_push_back(cb_h, 1);
            cb_pop_front(cb_gu, 2);
        }
        ring_flush();
#ifdef P4_ABL_GUMM
        cb_wait_front(cb_rinv, 1);
#endif
        cb_pop_front(cb_rinv, 1);
        cb_pop_front(cb_x, KTX);
    }

    // ---- down
    {
        DeviceZoneScopedN("P4-WH");
        cb_wait_front(cb_a, 1);
    }
    {
        DeviceZoneScopedN("P4-D");
        mm_cols(cb_a, KTH);
    }
    cb_pop_front(cb_a, KTH);

    // ---- all-reduce 2, post-ff norm, residual, layer scalar
    {
        DeviceZoneScopedN("P4-AR2");
        ar_add_sumsq();
    }
    sumsq_from_sq();
    {
        DeviceZoneScopedN("P4-RINV2");
        cb_wait_front(cb_rinv, 1);
    }
    cb_wait_front(cb_x1s, NC);
    for (uint32_t i = 0; i < NC; ++i) {
        tile_regs_acquire();
        norm_res(i, NC + i, cb_x1s);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_xo);
        cb_reserve_back(cb_xo, 1);
        pack_tile(0, cb_xo);
        cb_push_back(cb_xo, 1);
        pack_reconfig_data_format(cb_xob);
        cb_reserve_back(cb_xob, 1);
        pack_tile(0, cb_xob);
        cb_push_back(cb_xob, 1);
        tile_regs_release();
    }
    cb_pop_front(cb_rinv, 1);
    cb_pop_front(cb_o, NC);
    cb_pop_front(cb_x1s, NC);
    cb_pop_front(cb_gam, 2 * NC);
}
