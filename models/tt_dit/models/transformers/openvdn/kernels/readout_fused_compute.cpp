// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OpenVDN linear-branch readout from the raw q rows, one launch. Per unit (frame f, head, 32 q rows):
//
//     s   = silu(q)                          (q bf16, exact in fp32 DST; fp32 SiLU, vdn_sfpu.h)
//     q^  = bf16(s / sqrt(sum_c s^2 + eps^2)) (the features' L2 norm, as `F.normalize`, rounded as the reference)
//     x   = q^ state^T                       (state as bf16 hi + lo, B-transposed in the matmul; fp32 DST)
//     out = x / sqrt(mean_c x^2 + 1e-6) * w   (RMSNorm over the head's 128 channels, fp32)
//
// and, gated, out = bf16(out * gate). The gate comes as bf16 tiles (GATE 1) or is computed here from the gate_down
// rows (GATE 2): gate = bf16(sigmoid(bf16(gate_down @ Wg + bias))), the reference's bf16 linear and sigmoid.
//
// The state comes as fp32 tiles, split here at each (frame, head) group's first unit on this core (hi = bf16(x),
// lo = x - hi, packed bf16), or already split by state_gather (PRE_SPLIT).
// Row sums are on the SFPU: lanewise sums of squares over a 4-row group's 16 column chunks (4 tiles x 2 faces x
// even/odd columns), then an 8-lane butterfly (subvec_shflror1), so every lane holds its row's sum.
//
// DST full-sync, fp32: 8 tiles. Slots 0..3 the unit's 4 column tiles; slot 4 the w face (see the reader) in the
// readout, then the gate in 4..7; slots 4..7 the lo parts in the split; the gate's bias rows in 4..7 in the gate.
//
// Compile-time args: GATE (0 none, 1 gate tiles, 2 gate computed from gate_down), PRE_SPLIT, VDN_SFPU_TAG (cache key
// for vdn_sfpu.h). Runtime args: number of units, first unit, RT, heads.

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

// Profiler zones only when built with VDN_ZONES (OPENVDN_READOUT_PROFILE=1): in-loop zones slow the kernel in the block.
#ifdef VDN_ZONES
#define VDN_ZONE(name) DeviceZoneScopedN(name)
#else
#define VDN_ZONE(name)
#endif

#ifdef TRISC_MATH
#include "ckernel_sfpu_rsqrt.h"
#include "experimental/llk_sfpu/ckernel_sfpu_row_common.h"
#include "vdn_sfpu.h"  // with every change, bump VDN_SFPU_TAG (kernels_openvdn.py)
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel::sfpu {

constexpr int TILE_VECS = 32;  // SFPU vectors (4 rows x 8 even or odd columns) a 32x32 fp32 tile
constexpr int FACE_VECS = 8;
constexpr int W_SLOT = 4;

// Vector of column chunk (tile t, face column fc, parity p) in half h (rows 16 h ..), relative to the current
// row group (the loops below advance dst_reg by one row group, 2 vectors, per step).
constexpr int vec(int t, int h, int fc, int p) { return t * TILE_VECS + (2 * h + fc) * FACE_VECS + p; }

// Sum over a row of the 4 tiles' squares, every lane of the row holding it.
template <int H>
sfpi_inline sfpi::vFloat row_sum_squares() {
    sfpi::vFloat a = 0.0f, b = 0.0f;
#pragma GCC unroll 4
    for (int t = 0; t < 4; ++t) {
#pragma GCC unroll 2
        for (int fc = 0; fc < 2; ++fc) {
            const sfpi::vFloat x0 = sfpi::dst_reg[vec(t, H, fc, 0)];
            const sfpi::vFloat x1 = sfpi::dst_reg[vec(t, H, fc, 1)];
            a = x0 * x0 + a;
            b = x1 * x1 + b;
        }
    }
    return row_common::subvec_sum(a + b);
}

// L2 (RMS = false): s * rsqrt(sum s^2 + 1e-12), rounded to bf16. RMS: x * rsqrt(sum x^2 / 128 + 1e-6) * w, with
// row group g's w at vector 4 t + 2 fc + p of DST tile W_SLOT (the same for every row group).
template <bool RMS, int H>
sfpi_inline void norm_rows(const int g) {
    sfpi::vFloat sum = row_sum_squares<H>();
    if constexpr (RMS) {
        sum = sum * (1.0f / 128.0f) + 1e-6f;
    } else {
        sum = sum + 1e-12f;
    }
    const sfpi::vFloat inv = _calculate_sqrt_body_<false, true, true>(sum);
#pragma GCC unroll 4
    for (int t = 0; t < 4; ++t) {
#pragma GCC unroll 2
        for (int fc = 0; fc < 2; ++fc) {
#pragma GCC unroll 2
            for (int p = 0; p < 2; ++p) {
                sfpi::vFloat x = sfpi::dst_reg[vec(t, H, fc, p)] * inv;
                if constexpr (RMS) {
                    // dst_reg is advanced by 2 g vectors: undo it for the w face.
                    x = x * sfpi::dst_reg[W_SLOT * TILE_VECS + 4 * t + 2 * fc + p - 2 * g];
                } else {
                    x = vdn::round_bf16(x);
                }
                sfpi::dst_reg[vec(t, H, fc, p)] = x;
            }
        }
    }
}

// Per-row norm of DST tiles 0..3 in place (sqrt_init's constants must be loaded). Row group g covers rows
// 4 g .. 4 g + 3 (faces 0, 1) and 16 + 4 g .. (faces 2, 3).
template <bool RMS>
__attribute__((noinline)) void vdn_row_norm() {
    norm_rows<RMS, 0>(0);
    norm_rows<RMS, 1>(0);
    sfpi::dst_reg += 2;
    norm_rows<RMS, 0>(1);
    norm_rows<RMS, 1>(1);
    sfpi::dst_reg += 2;
    norm_rows<RMS, 0>(2);
    norm_rows<RMS, 1>(2);
    sfpi::dst_reg += 2;
    norm_rows<RMS, 0>(3);
    norm_rows<RMS, 1>(3);
}

inline void vdn_silu4() { vdn::silu_fast_tiles<4>(); }
inline void vdn_gate_mul4() { vdn::mul_round_tiles<4, 4>(); }
inline void vdn_bias_sigmoid4() { vdn::bias_sigmoid_tiles<4, 4>(); }

// DST tiles 0..3 -> hi in place, lo in tiles 4..7.
__attribute__((noinline)) void vdn_split_bf16() {
#pragma GCC unroll 1
    for (int v = 0; v < TILE_VECS; ++v) {
#pragma GCC unroll 4
        for (int t = 0; t < 4; ++t) {
            const sfpi::vFloat x = sfpi::dst_reg[t * TILE_VECS];
            const sfpi::vFloat hi = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[t * TILE_VECS] = hi;
            sfpi::dst_reg[(t + 4) * TILE_VECS] = x - hi;
        }
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace {
constexpr uint32_t HEAD_TILES = 4;
constexpr uint32_t STATE_TILES = 16;
constexpr uint32_t STATE_PUSH = 4;
constexpr uint32_t cb_q = 0;     // raw q rows, bf16
constexpr uint32_t cb_s = 1;     // state, fp32 (unpacked to DST)
constexpr uint32_t cb_w = 2;     // w face, fp32 (unpacked to DST)
constexpr uint32_t cb_hi = 3;    // state hi, bf16
constexpr uint32_t cb_lo = 4;    // state lo, bf16
constexpr uint32_t cb_qn = 5;    // q features, bf16
constexpr uint32_t cb_g = 7;     // gate, bf16
constexpr uint32_t cb_d = 10;    // gate_down rows, bf16
constexpr uint32_t cb_wg = 11;   // gate_up weight for this device's heads [128, h 128], bf16
constexpr uint32_t cb_bg = 12;   // gate_up bias tiles (the bias in row 0), bf16
constexpr uint32_t cb_out = 16;  // fp32, or bf16 gated

FORCE_INLINE void copy_init_for(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}

FORCE_INLINE void pack_tiles(uint32_t first_dst, uint32_t n, uint32_t cb) {
    cb_reserve_back(cb, n);
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(first_dst + i, cb);
    }
    cb_push_back(cb, n);
}

// The fp32 state of one (frame, head) group to bf16 hi / lo in cb_hi / cb_lo, 4 tiles per DST pass.
FORCE_INLINE void split_state() {
    for (uint32_t t0 = 0; t0 < STATE_TILES; t0 += STATE_PUSH) {
        cb_wait_front(cb_s, STATE_PUSH);
        tile_regs_acquire();
        copy_init_for(cb_s);
        for (uint32_t t = 0; t < STATE_PUSH; ++t) {
            copy_tile(cb_s, t, t);
        }
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_split_bf16, 0, VectorMode::RC_custom)));
        tile_regs_commit();
        cb_pop_front(cb_s, STATE_PUSH);
        tile_regs_wait();
        pack_tiles(0, STATE_PUSH, cb_hi);
        pack_tiles(STATE_PUSH, STATE_PUSH, cb_lo);
        tile_regs_release();
    }
}

// GATE 2: this unit's gate tiles into cb_g, bf16, in one DST pass: the gate_up product (FPU, HiFi4, fp32 DST) in
// tiles 0..3, the bias row broadcast to 4..7 by the unpacker; on the SFPU the bias add, the bf16 rounding of
// gate_up's output and the sigmoid, rounded to bf16 (vdn_sfpu.h bias_sigmoid_tiles).
FORCE_INLINE void gate_tiles(uint32_t head) {
    cb_wait_front(cb_d, HEAD_TILES);
    tile_regs_acquire();
    reconfig_data_format<SrcOrder::Reverse>(cb_d, cb_wg);
    matmul_init(cb_d, cb_wg, 0);
    for (uint32_t c = 0; c < HEAD_TILES; ++c) {
        for (uint32_t k = 0; k < HEAD_TILES; ++k) {
            matmul_tiles(cb_d, cb_wg, k, k * 2 * HEAD_TILES + head * HEAD_TILES + c, c);
        }
    }
    reconfig_data_format(cb_bg, cb_bg);
    unary_bcast_init<BroadcastType::ROW>(cb_bg);
    for (uint32_t c = 0; c < HEAD_TILES; ++c) {
        unary_bcast<BroadcastType::ROW>(cb_bg, head * HEAD_TILES + c, 4 + c);
    }
    unary_bcast_uninit<BroadcastType::ROW>(cb_bg);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((ckernel::sfpu::vdn::exp2_init()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_bias_sigmoid4, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    cb_pop_front(cb_d, HEAD_TILES);
    tile_regs_wait();
    pack_tiles(0, HEAD_TILES, cb_g);
    tile_regs_release();
}
}  // namespace

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t rt_count = get_arg_val<uint32_t>(2);
    const uint32_t heads = get_arg_val<uint32_t>(3);
    constexpr uint32_t GATE = get_compile_time_arg_val(0);
    constexpr bool PRE_SPLIT = get_compile_time_arg_val(1) != 0;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_qn, cb_hi, cb_out);
    cb_wait_front(cb_w, 1);
    if constexpr (GATE == 2) {
        cb_wait_front(cb_wg, 2 * HEAD_TILES * HEAD_TILES);
        cb_wait_front(cb_bg, 2 * HEAD_TILES);
    }

    for (uint32_t u = first; u < first + count; ++u) {
        if (u == first || u % rt_count == 0) {
            VDN_ZONE("C-SPLIT");
            if constexpr (!PRE_SPLIT) {
                split_state();
            }
            cb_wait_front(cb_hi, STATE_TILES);
            cb_wait_front(cb_lo, STATE_TILES);
        }
        if constexpr (GATE == 2) {
            VDN_ZONE("C-GATE");
            gate_tiles((u / rt_count) % heads);
        }

        // q features: SiLU, L2 norm, bf16.
        {
            VDN_ZONE("C-A");
            cb_wait_front(cb_q, HEAD_TILES);
            tile_regs_acquire();
            copy_init_for(cb_q);
            for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                copy_tile(cb_q, c, c);
            }
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((ckernel::sfpu::vdn::exp2_init()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_silu4, 0, VectorMode::RC_custom)));
            MATH((ckernel::sfpu::sqrt_init<false>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_row_norm<false>, 0, VectorMode::RC_custom)));
            tile_regs_commit();
            cb_pop_front(cb_q, HEAD_TILES);
            tile_regs_wait();
            pack_tiles(0, HEAD_TILES, cb_qn);
            tile_regs_release();
        }

        // q^ state^T (hi and lo products), RMSNorm, w, and the gate.
        VDN_ZONE("C-B");
        cb_wait_front(cb_qn, HEAD_TILES);
        tile_regs_acquire();
        reconfig_data_format<SrcOrder::Reverse>(cb_qn, cb_hi);
        matmul_init(cb_qn, cb_hi, 1);
        for (uint32_t c = 0; c < HEAD_TILES; ++c) {
            for (uint32_t k = 0; k < HEAD_TILES; ++k) {
                matmul_tiles(cb_qn, cb_hi, k, c * HEAD_TILES + k, c);
            }
        }
        for (uint32_t c = 0; c < HEAD_TILES; ++c) {
            for (uint32_t k = 0; k < HEAD_TILES; ++k) {
                matmul_tiles(cb_qn, cb_lo, k, c * HEAD_TILES + k, c);
            }
        }
        // The w face goes to DST after the matmuls: unpacked to DST before them in the same acquire, it left output
        // tile 0 with only its last k term.
        copy_init_for(cb_w);
        copy_tile(cb_w, 0, 4);
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_row_norm<true>, 0, VectorMode::RC_custom)));
        if constexpr (GATE != 0) {
            // The gate tiles overwrite the w face: wait for the SFPU's RMSNorm first. Then bf16(out * gate).
            MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
            cb_wait_front(cb_g, HEAD_TILES);
            copy_init_for(cb_g);
            for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                copy_tile(cb_g, c, 4 + c);
            }
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_gate_mul4, 0, VectorMode::RC_custom)));
        }
        tile_regs_commit();
        cb_pop_front(cb_qn, HEAD_TILES);
        if constexpr (GATE != 0) {
            cb_pop_front(cb_g, HEAD_TILES);
        }
        tile_regs_wait();
        pack_tiles(0, HEAD_TILES, cb_out);
        tile_regs_release();

        if (u + 1 == first + count || (u + 1) % rt_count == 0) {
            cb_pop_front(cb_hi, STATE_TILES);
            cb_pop_front(cb_lo, STATE_TILES);
        }
    }
}
