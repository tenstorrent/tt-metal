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
constexpr uint32_t D_S = 7;           // DST slot of the row scale

static inline void copy_in(uint32_t cb, uint32_t t, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, t, d);
}

// n tiles cb[t0 ..] -> DST d0 .. (one unpack reconfig and copy init)
static inline void copy_run(uint32_t cb, uint32_t t0, uint32_t n, uint32_t d0) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    for (uint32_t i = 0; i < n; ++i) {
        copy_tile(cb, t0 + i, d0 + i);
    }
}

// CB_S <- rsqrt(sum_j rowsum(x_j^2) / hd + eps)
static void row_scale() {
    pack_reconfig_data_format<true>(CB_SQ);
    cb_reserve_back(CB_SQ, HDT);
    for (uint32_t c0 = 0; c0 < HDT; c0 += CH) {
        tile_regs_acquire();
        copy_run(CB_X, c0, CH, 0);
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

// out[j] = x[j] * s [* g[j]]  (HDT tiles; 4 per DST round: x in 0..3, s then g in 4..7)
static void apply(uint32_t g, uint32_t out) {
    cb_wait_front(CB_S, 1);
    pack_reconfig_data_format<true>(out);
    cb_reserve_back(out, HDT);
    for (uint32_t c0 = 0; c0 < HDT; c0 += CH) {
        tile_regs_acquire();
        copy_run(CB_S, 0, 1, D_S);
        copy_run(CB_X, c0, CH, 0);
        mul_binary_tile_init();
        for (uint32_t i = 0; i < CH; ++i) {
            mul_binary_tile(i, D_S, i);
        }
        if (g != 0xFFFFFFFFu) {
            copy_run(g, c0, CH, CH);
            mul_binary_tile_init();
            for (uint32_t i = 0; i < CH; ++i) {
                mul_binary_tile(i, CH + i, i);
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

// CB_OUT[j] = n_j * cos_j -/+ n_pair(j) * sin_j; 2 tiles per DST round (j, j + 1 on the same side of H):
// n in 0, 1; n_pair in 2, 3; cos in 4, 5; sin in 6, 7
static void rope() {
    cb_wait_front(CB_N, HDT);
    pack_reconfig_data_format<true>(CB_OUT);
    cb_reserve_back(CB_OUT, HDT);
    for (uint32_t j = 0; j < HDT; j += 2) {
        const uint32_t pair = j < H ? j + H : j - H;
        tile_regs_acquire();
        reconfig_data_format_srca(CB_N);
        copy_init(CB_N);
        copy_tile(CB_N, j, 0);
        copy_tile(CB_N, j + 1, 1);
        copy_tile(CB_N, pair, 2);
        copy_tile(CB_N, pair + 1, 3);
        copy_run(CB_COS, j, 2, 4);
        copy_run(CB_SIN, j, 2, 6);
        mul_binary_tile_init();
        for (uint32_t i = 0; i < 4; ++i) {
            mul_binary_tile(i, 4 + i, i);
        }
        if (j < H) {
            sub_binary_tile_init();
            sub_binary_tile(0, 2, 0);
            sub_binary_tile(1, 3, 1);
        } else {
            add_binary_tile_init();
            add_binary_tile(0, 2, 0);
            add_binary_tile(1, 3, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        pack_tile(1, CB_OUT);
        tile_regs_release();
    }
    cb_push_back(CB_OUT, HDT);
    cb_pop_front(CB_N, HDT);
}

void kernel_main() {
    static_assert(HDT % CH == 0 && H % 2 == 0, "head tiles");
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
