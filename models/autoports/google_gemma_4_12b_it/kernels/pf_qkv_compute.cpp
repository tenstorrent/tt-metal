// SPDX-License-Identifier: Apache-2.0
// Prefill q/k/v epilogue, compute (see pf_qkv_common.hpp). Per unit (one head of one tile row), in fp32:
//   s = rsqrt(sum(x^2) / hd + eps)  per row (squares on the SFPU, row sums by a matmul with a ones tile)
//   n = x * s [* g]                 (q: q_norm, k: k_norm, v: none)
//   q, k: out_j = n_j * cos_j - n_{j+H} * sin_j (j < H), n_j * cos_j + n_{j-H} * sin_j (j >= H), H = HDT / 2
//   v:    out = n
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "pf_qkv_common.hpp"

using namespace pfq;

constexpr uint32_t HDT = get_named_compile_time_arg_val("hdt");
constexpr uint32_t NQ = get_named_compile_time_arg_val("nq");
constexpr uint32_t NKV = get_named_compile_time_arg_val("nkv");
constexpr uint32_t INV_HD = get_named_compile_time_arg_val("inv_hd_bits");
constexpr uint32_t EPS_B = get_named_compile_time_arg_val("eps_bits");
constexpr uint32_t S = NQ + 2 * NKV;
constexpr uint32_t H = HDT / 2;
constexpr uint32_t CH = 4;            // tiles per DST round
constexpr uint32_t D_T = 6, D_S = 7;  // DST slots: temporary, row scale

static inline void copy_in(uint32_t cb, uint32_t t, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, t, d);
}

// CB_S <- rsqrt(sum_j rowsum(x_j^2) / hd + eps)
static void row_scale() {
    pack_reconfig_data_format<true>(CB_SQ);
    cb_reserve_back(CB_SQ, HDT);
    for (uint32_t c0 = 0; c0 < HDT; c0 += CH) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < CH; ++i) {
            copy_in(CB_X, c0 + i, i);
        }
        mul_binary_tile_init();
        for (uint32_t i = 0; i < CH; ++i) {
            mul_binary_tile(i, i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < CH; ++i) {
            pack_tile(i, CB_SQ);
        }
        tile_regs_release();
    }
    cb_push_back(CB_SQ, HDT);

    cb_wait_front(CB_SQ, HDT);
    reconfig_full_operand<SrcOrder::Reverse>(CB_SQ, CB_ONES);
    pack_reconfig_data_format<true>(CB_PART);
    matmul_block_init(CB_SQ, CB_ONES, 0, 1, 1, 1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < HDT; ++t) {
        matmul_block(CB_SQ, CB_ONES, t, 0, 0, false, 1, 1, 1);
    }
    tile_regs_commit();
    cb_reserve_back(CB_PART, 1);
    tile_regs_wait();
    pack_tile(0, CB_PART);
    tile_regs_release();
    cb_push_back(CB_PART, 1);
    cb_pop_front(CB_SQ, HDT);

    cb_wait_front(CB_PART, 1);
    pack_reconfig_data_format<true>(CB_S);
    tile_regs_acquire();
    copy_in(CB_PART, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_HD);
    add_unary_tile(0, EPS_B);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_reserve_back(CB_S, 1);
    tile_regs_wait();
    pack_tile(0, CB_S);
    tile_regs_release();
    cb_push_back(CB_S, 1);
    cb_pop_front(CB_PART, 1);
}

// out[j] = x[j] * s [* g[j]]  (HDT tiles)
static void apply(uint32_t g, uint32_t out) {
    cb_wait_front(CB_S, 1);
    pack_reconfig_data_format<true>(out);
    cb_reserve_back(out, HDT);
    for (uint32_t c0 = 0; c0 < HDT; c0 += CH) {
        tile_regs_acquire();
        copy_in(CB_S, 0, D_S);
        for (uint32_t i = 0; i < CH; ++i) {
            copy_in(CB_X, c0 + i, i);
            mul_binary_tile_init();
            mul_binary_tile(i, D_S, i);
            if (g != 0xFFFFFFFFu) {
                copy_in(g, c0 + i, D_T);
                mul_binary_tile_init();
                mul_binary_tile(i, D_T, i);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < CH; ++i) {
            pack_tile(i, out);
        }
        tile_regs_release();
    }
    cb_push_back(out, HDT);
    cb_pop_front(CB_S, 1);
}

// CB_OUT[j] = n_j * cos_j -/+ n_pair(j) * sin_j
static void rope() {
    cb_wait_front(CB_N, HDT);
    pack_reconfig_data_format<true>(CB_OUT);
    cb_reserve_back(CB_OUT, HDT);
    for (uint32_t j = 0; j < HDT; j += 2) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 2; ++i) {
            const uint32_t t = j + i, d = 4 * i;
            const uint32_t pair = t < H ? t + H : t - H;
            copy_in(CB_N, t, d);
            copy_in(CB_COS, t, d + 1);
            copy_in(CB_N, pair, d + 2);
            copy_in(CB_SIN, t, d + 3);
            mul_binary_tile_init();
            mul_binary_tile(d, d + 1, d);
            mul_binary_tile(d + 2, d + 3, d + 2);
            if (t < H) {
                sub_binary_tile_init();
                sub_binary_tile(d, d + 2, d);
            } else {
                add_binary_tile_init();
                add_binary_tile(d, d + 2, d);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        pack_tile(4, CB_OUT);
        tile_regs_release();
    }
    cb_push_back(CB_OUT, HDT);
    cb_pop_front(CB_N, HDT);
}

void kernel_main() {
    static_assert(HDT % CH == 0 && HDT % 2 == 0, "head tiles");
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t u1 = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_SQ, CB_ONES, CB_PART);
    cb_wait_front(CB_ONES, 1);
    cb_wait_front(CB_GQ, HDT);
    cb_wait_front(CB_GK, HDT);
    uint32_t cur_row = 0xFFFFFFFFu;
    for (uint32_t u = u0; u < u1; ++u) {
        const uint32_t r = u / S;
        const Slot sl = slot_of<NQ, NKV>(u % S);
        if (sl.kind != 2 && r != cur_row) {
            if (cur_row != 0xFFFFFFFFu) {
                cb_pop_front(CB_COS, HDT);
                cb_pop_front(CB_SIN, HDT);
            }
            cb_wait_front(CB_COS, HDT);
            cb_wait_front(CB_SIN, HDT);
            cur_row = r;
        }
        cb_wait_front(CB_X, HDT);
        row_scale();
        if (sl.kind == 2) {
            apply(0xFFFFFFFFu, CB_OUT);
        } else {
            apply(sl.kind == 0 ? CB_GQ : CB_GK, CB_N);
            rope();
        }
        cb_pop_front(CB_X, HDT);
    }
    if (cur_row != 0xFFFFFFFFu) {
        cb_pop_front(CB_COS, HDT);
        cb_pop_front(CB_SIN, HDT);
    }
}
