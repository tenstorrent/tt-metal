// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Accumulate weighted dot and both squared norms in FP32. The writer turns each
// column into an SFPU vector with one lane per token, then routes the reduced
// triples to the root, which applies the signed square root and sigmoid.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "plan.hpp"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "ckernel_sfpu_sqrt.h"
#include "ckernel_sfpu_sigmoid.h"
#endif

constexpr uint32_t n_streams = engram::streams;
#ifdef TRISC_MATH
namespace engram_sfpu {

using namespace sfpi;
constexpr int T = 32;

template <bool FIRST>
void accumulate() {
#pragma GCC unroll 8
    for (int v = 0; v < T; ++v) {
        const vFloat h = dst_reg[3 * T + v];
        const vFloat k = dst_reg[4 * T + v];
        const vFloat w = dst_reg[5 * T + v];
        const vFloat hw = h * w;
        if constexpr (FIRST) {
            dst_reg[v] = hw * k;
            dst_reg[T + v] = h * h;
            dst_reg[2 * T + v] = k * k;
        } else {
            dst_reg[v] = hw * k + vFloat(dst_reg[v]);
            dst_reg[T + v] = h * h + vFloat(dst_reg[T + v]);
            dst_reg[2 * T + v] = k * k + vFloat(dst_reg[2 * T + v]);
        }
    }
}

// DEST tiles 0..2: slot 0 <- the sum of slots 0..31 (column order), lane-wise.
void totals3() {
#pragma GCC unroll 1
    for (int t = 0; t < 3; ++t) {
        vFloat s = dst_reg[t * T];
#pragma GCC unroll 31
        for (int k = 1; k < T; ++k) {
            s = s + vFloat(dst_reg[t * T + k]);
        }
        dst_reg[t * T] = s;
    }
}

void add01() {
#pragma GCC unroll 8
    for (int v = 0; v < T; ++v) {
        dst_reg[v] = vFloat(dst_reg[v]) + vFloat(dst_reg[T + v]);
    }
}

constexpr float G_INV_C = 1.0f / 5120.0f;
constexpr float G_EPS = __builtin_bit_cast(float, static_cast<uint32_t>(get_compile_time_arg_val(0)));
constexpr float G_INV_SQRT_C = 0.013975424859373685f;
constexpr float G_FLOOR = 1e-6f;
// DEST tile 0 vectors: i dot, n + i sum h^2, 2n + i sum k^2, 3n + i the gate; scratch vectors from 4n (n <= 4: < 32)
constexpr int SCR = 4 * static_cast<int>(n_streams);

// Phase 1 (sqrt constants): s_i = copysign(sqrt(max(|d_i|, floor)), d_i) -> vector 3n + i. Every op-chain step is
// its own fp32 rounding: products and sums go through a DEST store between steps, so no multiply-add is fused.
// one stream's s_i (I constant: every DEST index a constant)
template <int I>
inline void gate_sqrt_one() {
    constexpr int n = static_cast<int>(n_streams);
    // ms = ss * (1 / C); t = ms + eps; r = rsqrt(t)   (sums of h^2 -> SCR + 1, of k^2 -> SCR + 2)
    dst_reg[SCR + 1] = vFloat(dst_reg[n + I]) * G_INV_C;
    dst_reg[SCR + 1] = vFloat(dst_reg[SCR + 1]) + G_EPS;
    dst_reg[SCR + 1] = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(dst_reg[SCR + 1]);
    dst_reg[SCR + 2] = vFloat(dst_reg[2 * n + I]) * G_INV_C;
    dst_reg[SCR + 2] = vFloat(dst_reg[SCR + 2]) + G_EPS;
    dst_reg[SCR + 2] = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(dst_reg[SCR + 2]);
    dst_reg[SCR] = vFloat(dst_reg[SCR + 1]) * vFloat(dst_reg[SCR + 2]);  // rsqrt_h rsqrt_k
    dst_reg[SCR] = vFloat(dst_reg[I]) * vFloat(dst_reg[SCR]);            // d0 = dot r2
    dst_reg[SCR] = vFloat(dst_reg[SCR]) * G_INV_SQRT_C;                  // d = d0 C^-0.5
    vFloat a = sfpi::abs(vFloat(dst_reg[SCR]));
    v_if(a < G_FLOOR) { a = G_FLOOR; }  // maximum(|d|, 1e-6)
    v_endif;
    dst_reg[3 * n + I] = ckernel::sfpu::_calculate_sqrt_body_<false, false, false>(a);
    v_if(vFloat(dst_reg[SCR]) < 0.0f) { dst_reg[3 * n + I] = -vFloat(dst_reg[3 * n + I]); }  // where(ltz(d), -s, s)
    v_endif;
}

// Phase 1 (sqrt constants): s_i = copysign(sqrt(max(|d_i|, floor)), d_i) -> vector 3n + i. Every op-chain step is
// its own fp32 rounding: products and sums go through a DEST store between steps, so no multiply-add is fused.
void gate_sqrt() {
    sfpi::vConstIntPrgm0 = 0x5f1110a0;  // ckernel::sfpu::sqrt_init<false>()
    sfpi::vConstFloatPrgm1 = 2.2825186f;
    sfpi::vConstFloatPrgm2 = 2.2533049f;
    gate_sqrt_one<0>();
    if constexpr (n_streams > 1) {
        gate_sqrt_one<1>();
    }
    if constexpr (n_streams > 2) {
        gate_sqrt_one<2>();
    }
    if constexpr (n_streams > 3) {
        gate_sqrt_one<3>();
    }
#pragma GCC unroll 3
    for (int k = 0; k < 3; ++k) {  // the scratch columns back to the row's zeros
        dst_reg[SCR + k] = vFloat(0.0f);
    }
}

// Phase 2 (reciprocal constant): g_i = sigmoid(s_i), the stock fp32 sigmoid body (exact exp, 2 Newton steps)
void gate_sigmoid() {
    ckernel::sfpu::sfpu_reciprocal_init<false>();
    constexpr int v0 = 3 * static_cast<int>(n_streams);
#pragma GCC unroll 4
    for (int i = 0; i < static_cast<int>(n_streams); ++i) {
        dst_reg[v0 + i] = ckernel::sfpu::_sfpu_sigmoid_<true>(dst_reg[v0 + i]);
    }
}

}  // namespace engram_sfpu
#endif

using namespace ckernel;

ALWI void sfpu_init() { MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>())); }

#define ENGRAM_SFPU(fn)                                                        \
    do {                                                                       \
        sfpu_init();                                                           \
        MATH((_llk_math_eltwise_unary_sfpu_params_(fn, 0, VectorMode::None))); \
    } while (0)

void kernel_main() {
    using namespace engram;
    const uint32_t part = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_h, cb_acc);
    cb_wait_front(cb_h, block);
    cb_wait_front(cb_k, block);
    cb_wait_front(cb_w, block);
    cb_reserve_back(cb_acc, 3);
    tile_regs_acquire();
    for (uint32_t c = 0; c < block; ++c) {
        reconfig_data_format_srca(cb_h);
        copy_init(cb_h);
        copy_tile(cb_h, c, 3);
        if constexpr (get_named_compile_time_arg_val("bf16_streams")) {
            reconfig_data_format_srca(cb_w);
        }
        copy_init(cb_w);
        copy_tile(cb_w, c, 5);
        reconfig_data_format_srca(cb_k);
        copy_init(cb_k);
        copy_tile(cb_k, c, 4);
        if (c == 0) {
            ENGRAM_SFPU(engram_sfpu::accumulate<true>);
        } else {
            ENGRAM_SFPU(engram_sfpu::accumulate<false>);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < 3; ++t) {
        pack_tile(t, cb_acc);
    }
    tile_regs_release();
    cb_push_back(cb_acc, 3);
    cb_pop_front(cb_h, block);
    cb_pop_front(cb_k, block);
    cb_pop_front(cb_w, block);
    cb_wait_front(cb_soa, 3);
    cb_reserve_back(cb_soa_out, 3);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_soa);
    copy_init(cb_soa);
    for (uint32_t t = 0; t < 3; ++t) {
        copy_tile(cb_soa, t, t);
    }
    ENGRAM_SFPU(engram_sfpu::totals3);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < 3; ++t) {
        pack_tile(t, cb_soa_out);
    }
    tile_regs_release();
    cb_push_back(cb_soa_out, 3);
    cb_pop_front(cb_soa, 3);
    if (part == 0) {
        cb_reserve_back(cb_fin, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_part);
        copy_init(cb_part);
        cb_wait_front(cb_part, parts);
        copy_tile(cb_part, 0, 0);
        for (uint32_t b = 1; b < parts; ++b) {
            copy_tile(cb_part, b, 1);
            ENGRAM_SFPU(engram_sfpu::add01);
        }
        cb_pop_front(cb_part, parts);
        ENGRAM_SFPU(engram_sfpu::gate_sqrt);
        ENGRAM_SFPU(engram_sfpu::gate_sigmoid);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_fin);
        tile_regs_release();
        cb_push_back(cb_fin, 1);
    }
}
