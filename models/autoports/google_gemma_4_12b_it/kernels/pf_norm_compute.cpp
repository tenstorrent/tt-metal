// SPDX-License-Identifier: Apache-2.0
// Prefill row-local RMSNorm, compute (see pf_norm_common.hpp).
// Plain:    out = a * rsqrt(mean(a^2) + eps) [* g]
// Residual: r = (x + a * rsqrt(mean(a^2) + eps) * g) * scalar  (fp32, written out)
//           out = r * rsqrt(mean(r^2) + eps)                    (if want_n)
// Element-wise work runs on the SFPU in fp32 (operands unpacked straight to DST), so it is exact fp32 arithmetic.
// Row sums of squares are a matmul with a ones tile (fp32 accumulation, operands as the FPU reads them), one tile per
// part; the part tiles are summed left to right on the SFPU.
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "pf_norm_common.hpp"

using namespace pfn;

constexpr uint32_t MODE = get_named_compile_time_arg_val("mode");
constexpr uint32_t HAS_G = get_named_compile_time_arg_val("has_g");
constexpr uint32_t WANT_N = get_named_compile_time_arg_val("want_n");
constexpr uint32_t T = get_named_compile_time_arg_val("t");
constexpr uint32_t K = get_named_compile_time_arg_val("k");
constexpr uint32_t P = get_named_compile_time_arg_val("p");
constexpr uint32_t SCALAR = get_named_compile_time_arg_val("scalar_bits");
constexpr uint32_t INV_W = get_named_compile_time_arg_val("inv_w_bits");
constexpr uint32_t EPS_B = get_named_compile_time_arg_val("eps_bits");
constexpr uint32_t NT = K * T;
constexpr uint32_t CH = 4;            // tiles per DST round
constexpr uint32_t D_T = 6, D_S = 7;  // DST slots: temporary, row scale

static inline void copy_in(uint32_t cb, uint32_t t, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, t, d);
}

// K part sums of the NT tiles of cb (pushed progressively, not popped) -> CB_PART
static void part_sums(uint32_t cb) {
    for (uint32_t j = 0; j < K; ++j) {
        cb_wait_front(cb, (j + 1) * T);
        pack_reconfig_data_format<true>(CB_SQ);
        cb_reserve_back(CB_SQ, T);
        for (uint32_t c0 = 0; c0 < T; c0 += CH) {
            const uint32_t m = T - c0 < CH ? T - c0 : CH;
            tile_regs_acquire();
            for (uint32_t i = 0; i < m; ++i) {
                copy_in(cb, j * T + c0 + i, i);
            }
            mul_binary_tile_init();
            for (uint32_t i = 0; i < m; ++i) {
                mul_binary_tile(i, i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < m; ++i) {
                pack_tile(i, CB_SQ);
            }
            tile_regs_release();
        }
        cb_push_back(CB_SQ, T);

        cb_wait_front(CB_SQ, T);
        reconfig_full_operand<SrcOrder::Reverse>(CB_SQ, CB_ONES);
        pack_reconfig_data_format<true>(CB_PART);
        matmul_block_init(CB_SQ, CB_ONES, 0, 1, 1, 1);
        tile_regs_acquire();
        for (uint32_t t = 0; t < T; ++t) {
            matmul_block(CB_SQ, CB_ONES, t, 0, 0, false, 1, 1, 1);
        }
        tile_regs_commit();
        cb_reserve_back(CB_PART, 1);
        tile_regs_wait();
        pack_tile(0, CB_PART);
        tile_regs_release();
        cb_push_back(CB_PART, 1);
        cb_pop_front(CB_SQ, T);
    }
}

// CB_S <- rsqrt((parts[0] + ... + parts[P-1]) * inv_w + eps)
static void row_scale(uint32_t parts) {
    cb_wait_front(parts, P);
    pack_reconfig_data_format<true>(CB_S);
    tile_regs_acquire();
    copy_in(parts, 0, 0);
    for (uint32_t i = 1; i < P; ++i) {
        copy_in(parts, i, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_W);
    add_unary_tile(0, EPS_B);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_reserve_back(CB_S, 1);
    tile_regs_wait();
    pack_tile(0, CB_S);
    tile_regs_release();
    cb_push_back(CB_S, 1);
    cb_pop_front(parts, P);
}

// out[t] = src[t] * s [* g[t]] [+ x[t]] [* scalar], streamed per part into `out` (T tiles per push)
template <bool GAMMA, bool RESID>
static void apply(uint32_t src, uint32_t out) {
    cb_wait_front(CB_S, 1);
    pack_reconfig_data_format<true>(out);
    for (uint32_t j = 0; j < K; ++j) {
        if constexpr (GAMMA) {
            cb_wait_front(CB_G, T);
        }
        if constexpr (RESID) {
            cb_wait_front(CB_X, T);
        }
        cb_reserve_back(out, T);
        for (uint32_t c0 = 0; c0 < T; c0 += CH) {
            const uint32_t m = T - c0 < CH ? T - c0 : CH;
            tile_regs_acquire();
            copy_in(CB_S, 0, D_S);
            for (uint32_t i = 0; i < m; ++i) {
                copy_in(src, j * T + c0 + i, i);
                mul_binary_tile_init();
                mul_binary_tile(i, D_S, i);
                if constexpr (GAMMA) {
                    copy_in(CB_G, c0 + i, D_T);
                    mul_binary_tile_init();
                    mul_binary_tile(i, D_T, i);
                }
                if constexpr (RESID) {
                    copy_in(CB_X, c0 + i, D_T);
                    add_binary_tile_init();
                    add_binary_tile(D_T, i, i);
                    if constexpr (SCALAR != 0x3F800000u) {
                        binop_with_scalar_tile_init();
                        mul_unary_tile(i, SCALAR);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < m; ++i) {
                pack_tile(i, out);
            }
            tile_regs_release();
        }
        cb_push_back(out, T);
        if constexpr (GAMMA) {
            cb_pop_front(CB_G, T);
        }
        if constexpr (RESID) {
            cb_pop_front(CB_X, T);
        }
    }
    cb_pop_front(CB_S, 1);
}

void kernel_main() {
    const uint32_t n_units = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_SQ, CB_ONES, CB_PART);
    cb_wait_front(CB_ONES, 1);
    for (uint32_t u = 0; u < n_units; ++u) {
        part_sums(CB_A);
        row_scale(CB_PARTS);
        if constexpr (MODE == 0) {
            apply<HAS_G != 0, false>(CB_A, CB_OUT);
            cb_pop_front(CB_A, NT);
        } else {
            apply<true, true>(CB_A, CB_R);
            cb_pop_front(CB_A, NT);
            if constexpr (WANT_N) {
                part_sums(CB_R);
                row_scale(CB_PARTS2);
                apply<false, false>(CB_R, CB_OUT);
            }
            cb_wait_front(CB_SYNC, 1);
            cb_pop_front(CB_SYNC, 1);
            cb_pop_front(CB_R, NT);
        }
    }
}
