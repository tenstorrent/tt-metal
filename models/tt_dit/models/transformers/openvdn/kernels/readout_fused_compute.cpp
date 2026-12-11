// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OpenVDN linear-branch readout from the raw q rows, one launch. Per unit (frame f, head, 32 q rows):
//
//     s   = silu(q)                          (q bf16, exact in fp32 DST; accurate fp32 SiLU)
//     q^  = bf16(s / sqrt(sum_c s^2 + eps^2)) (the features' L2 norm, as `F.normalize`, rounded as the reference)
//     x   = q^ state^T                       (state as bf16 hi + lo, B-transposed in the matmul; fp32 DST)
//     out = x / sqrt(mean_c x^2 + 1e-6) * w   (RMSNorm over the head's 128 channels, fp32)
//
// At each (frame, head) group's first unit on this core the fp32 state tiles are split in DST on the SFPU
// (hi = bf16(x) by SFPSTOCHRND round to nearest, lo = x - hi) and packed as bf16 hi / lo, 16 tiles each.
// Row sums are on the SFPU: lanewise sums of squares over a 4-row group's 16 column chunks (4 tiles x 2 faces x
// even/odd columns), then an 8-lane butterfly (subvec_shflror1), so every lane holds its row's sum.
//
// DST full-sync, fp32: 8 tiles. Slots 0..3 the unit's 4 column tiles; slot 4 the w face (see the reader) in
// phase B; slots 4..7 the lo parts in the split.
//
// Compile-time args: LOFI_LO (the lo matmuls at one fidelity phase), SKIP (timing probes, see kernel_main),
// GATE (times the output gate, bf16 out: see vdn_rms_gate_tile).
// Runtime args: number of units, first unit, RT.

#include <cstdint>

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

#ifdef TRISC_MATH
#include "ckernel_sfpu_rsqrt.h"
#include "experimental/llk_sfpu/ckernel_sfpu_row_common.h"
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
                    x = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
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

// GATE: the readout times the output gate, rounded to bf16 (the rounding points of the unfused path: the RMSNorm
// in fp32, times the bf16 gate in fp32, then bf16). DST: x in tiles 0..3, the w face in faces 0, 1 of tile
// W_SLOT, the per-row 1 / rms in its faces 2, 3 (vector INV_VEC + 2 g + h), the gate tiles in the slots after it.
constexpr int INV_VEC = W_SLOT * TILE_VECS + 2 * FACE_VECS;

template <int H>
sfpi_inline void rms_inv_rows() {
    sfpi::vFloat sum = row_sum_squares<H>();
    sum = sum * (1.0f / 128.0f) + 1e-6f;
    sfpi::dst_reg[INV_VEC + H] = _calculate_sqrt_body_<false, true, true>(sum);
}

// 1 / rms per row of DST tiles 0..3, into INV_VEC .. (sqrt_init's constants must be loaded).
__attribute__((noinline)) void vdn_rms_inv() {
    rms_inv_rows<0>();
    rms_inv_rows<1>();
    sfpi::dst_reg += 2;
    rms_inv_rows<0>();
    rms_inv_rows<1>();
    sfpi::dst_reg += 2;
    rms_inv_rows<0>();
    rms_inv_rows<1>();
    sfpi::dst_reg += 2;
    rms_inv_rows<0>();
    rms_inv_rows<1>();
}

template <int T, int G_SLOT, int H, bool NO_GATE>
sfpi_inline void gate_rows(const int g) {
    const sfpi::vFloat inv = sfpi::dst_reg[INV_VEC + H];
#pragma GCC unroll 2
    for (int fc = 0; fc < 2; ++fc) {
#pragma GCC unroll 2
        for (int p = 0; p < 2; ++p) {
            sfpi::vFloat x = sfpi::dst_reg[vec(T, H, fc, p)] * inv;
            x = x * sfpi::dst_reg[W_SLOT * TILE_VECS + 4 * T + 2 * fc + p - 2 * g];
            if constexpr (!NO_GATE) {
                x = x * sfpi::dst_reg[vec(G_SLOT, H, fc, p)];
            }
            sfpi::dst_reg[vec(T, H, fc, p)] = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
        }
    }
}

// bf16(x * (1 / rms) * w * gate) for DST tile T, its gate tile in G_SLOT.
template <int T, int G_SLOT, bool NO_GATE = false>
__attribute__((noinline)) void vdn_rms_gate_tile() {
    gate_rows<T, G_SLOT, 0, NO_GATE>(0);
    gate_rows<T, G_SLOT, 1, NO_GATE>(0);
    sfpi::dst_reg += 2;
    gate_rows<T, G_SLOT, 0, NO_GATE>(1);
    gate_rows<T, G_SLOT, 1, NO_GATE>(1);
    sfpi::dst_reg += 2;
    gate_rows<T, G_SLOT, 0, NO_GATE>(2);
    gate_rows<T, G_SLOT, 1, NO_GATE>(2);
    sfpi::dst_reg += 2;
    gate_rows<T, G_SLOT, 0, NO_GATE>(3);
    gate_rows<T, G_SLOT, 1, NO_GATE>(3);
}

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
// bf16
constexpr uint32_t cb_q = 0;
constexpr uint32_t cb_hi = 3;
constexpr uint32_t cb_lo = 4;
constexpr uint32_t cb_qn = 5;
constexpr uint32_t cb_g = 7;
// fp32, unpacked to DST
constexpr uint32_t cb_s = 1;
constexpr uint32_t cb_w = 2;
constexpr uint32_t cb_out = 16;

FORCE_INLINE void copy_to(uint32_t cb, uint32_t tile, uint32_t dst) { copy_tile(cb, tile, dst); }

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

FORCE_INLINE void sqrt_consts() { MATH((ckernel::sfpu::sqrt_init<false>())); }

template <bool SKIP_SFPU>
FORCE_INLINE void split_state() {
    for (uint32_t t0 = 0; t0 < STATE_TILES; t0 += STATE_PUSH) {
        cb_wait_front(cb_s, STATE_PUSH);
        tile_regs_acquire();
        copy_init_for(cb_s);
        for (uint32_t t = 0; t < STATE_PUSH; ++t) {
            copy_to(cb_s, t, t);
        }
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        if constexpr (!SKIP_SFPU) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_split_bf16, 0, VectorMode::RC_custom)));
        }
        tile_regs_commit();
        cb_pop_front(cb_s, STATE_PUSH);
        tile_regs_wait();
        pack_tiles(0, STATE_PUSH, cb_hi);
        pack_tiles(STATE_PUSH, STATE_PUSH, cb_lo);
        tile_regs_release();
    }
}
}  // namespace

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t rt_count = get_arg_val<uint32_t>(2);
    constexpr bool LOFI_LO = get_compile_time_arg_val(0) != 0;
    // Timing probes only (wrong results): skip the SiLU (1), both norms (2), the matmuls (4), the split's SFPU (8).
    constexpr uint32_t SKIP = get_compile_time_arg_val(1);
    constexpr bool GATE = get_compile_time_arg_val(2) != 0;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_qn, cb_hi, cb_out);
    cb_wait_front(cb_w, 1);

    for (uint32_t u = first; u < first + count; ++u) {
        if (u == first || u % rt_count == 0) {
            DeviceZoneScopedN("C-SPLIT");
            split_state<(SKIP & 8) != 0>();
            cb_wait_front(cb_hi, STATE_TILES);
            cb_wait_front(cb_lo, STATE_TILES);
        }

        // Phase A: q features.
        {
            DeviceZoneScopedN("C-QWAIT");
            cb_wait_front(cb_q, HEAD_TILES);
        }
        {
        DeviceZoneScopedN("C-A");
        {
            DeviceZoneScopedN("M-ACQ-A");
            tile_regs_acquire();
        }
        copy_init_for(cb_q);
        for (uint32_t c = 0; c < HEAD_TILES; ++c) {
            copy_to(cb_q, c, c);
        }
        if constexpr (!(SKIP & 1)) {
            DeviceZoneScopedN("M-SILU");
            silu_tile_init();
            for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                silu_tile(c);
            }
        }
        sqrt_consts();
        if constexpr (!(SKIP & 2)) {
            DeviceZoneScopedN("M-L2");
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_row_norm<false>, 0, VectorMode::RC_custom)));
        }
        {
            DeviceZoneScopedN("M-COMMIT-A");
            tile_regs_commit();
        }
        cb_pop_front(cb_q, HEAD_TILES);
        tile_regs_wait();
        pack_tiles(0, HEAD_TILES, cb_qn);
        tile_regs_release();
        }

        // Phase B: q^ state^T, RMSNorm, w.
        DeviceZoneScopedN("C-B");
        cb_wait_front(cb_qn, HEAD_TILES);
        {
            DeviceZoneScopedN("M-ACQ-B");
            tile_regs_acquire();
        }
        if constexpr (GATE && (SKIP & 256)) {  // probe: the gate copies before the matmuls
            cb_wait_front(cb_g, HEAD_TILES);
            copy_init_for(cb_g);
            for (uint32_t c = 0; c < 3; ++c) {
                copy_to(cb_g, c, 5 + c);
            }
        }
        reconfig_data_format<SrcOrder::Reverse>(cb_qn, cb_hi);
        matmul_init(cb_qn, cb_hi, 1);
        {
        DeviceZoneScopedN("M-MM");
        for (uint32_t c = 0; c < HEAD_TILES && !(SKIP & 4); ++c) {
            for (uint32_t k = 0; k < HEAD_TILES; ++k) {
                matmul_tiles(cb_qn, cb_hi, k, c * HEAD_TILES + k, c);
            }
        }
        if constexpr (LOFI_LO) {
            // The lo products are 2^-8 of the hi ones: one fidelity phase keeps them to ~2^-13 of x.
            MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE>(cb_qn, cb_lo, 1)));
        }
        for (uint32_t c = 0; c < HEAD_TILES && !(SKIP & 4); ++c) {
            for (uint32_t k = 0; k < HEAD_TILES; ++k) {
                if constexpr (LOFI_LO) {
                    UNPACK((llk_unpack_AB_matmul(cb_qn, cb_lo, k, c * HEAD_TILES + k)));
                    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE>(c)));
                } else {
                    matmul_tiles(cb_qn, cb_lo, k, c * HEAD_TILES + k, c);
                }
            }
        }
        }
        // The w face goes to DST after the matmuls: unpacked to DST before them in the same acquire, it left output
        // tile 0 with only its last k term (job 271632/271676).
        if constexpr (GATE && !(SKIP & (16 | 128 | 256))) {
            // Gate tiles 0..2 before the w face (bf16, through SrcA); tile 3 once the first three are done.
            cb_wait_front(cb_g, HEAD_TILES);
            copy_init_for(cb_g);
            for (uint32_t c = 0; c < 3; ++c) {
                copy_to(cb_g, c, 5 + c);
            }
        }
        copy_init_for(cb_w);
        copy_to(cb_w, 0, 4);
        if constexpr (GATE && (SKIP & 16)) {  // ordering experiment: the gate copies after the w face
            cb_wait_front(cb_g, HEAD_TILES);
            copy_init_for(cb_g);
            for (uint32_t c = 0; c < 3; ++c) {
                copy_to(cb_g, c, 5 + c);
            }
        }
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        constexpr bool NO_GATE = (SKIP & 32) != 0;  // probe: the gate tiles copied but not applied
        if constexpr (GATE && (SKIP & 64)) {
            // probe: output the gate tiles as copied to DST (slots 5, 6, 7, 7)
            cb_pop_front(cb_g, HEAD_TILES);
        } else if constexpr (GATE) {
            DeviceZoneScopedN("M-RMS");
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_rms_inv, 0, VectorMode::RC_custom)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::vdn_rms_gate_tile<0, 5, NO_GATE>, 0, VectorMode::RC_custom)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::vdn_rms_gate_tile<1, 6, NO_GATE>, 0, VectorMode::RC_custom)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::vdn_rms_gate_tile<2, 7, NO_GATE>, 0, VectorMode::RC_custom)));
            // Slot 5 is reused for gate tile 3: wait for the SFPU's reads of gate tile 0 first.
            MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
            if constexpr (!(SKIP & 128)) {
                copy_init_for(cb_g);
                copy_to(cb_g, 3, 5);
            } else {
                cb_wait_front(cb_g, HEAD_TILES);
            }
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::vdn_rms_gate_tile<3, 5, NO_GATE>, 0, VectorMode::RC_custom)));
            cb_pop_front(cb_g, HEAD_TILES);
        } else if constexpr (!(SKIP & 2)) {
            DeviceZoneScopedN("M-RMS");
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_row_norm<true>, 0, VectorMode::RC_custom)));
        }
        {
            DeviceZoneScopedN("M-COMMIT-B");
            tile_regs_commit();
        }
        cb_pop_front(cb_qn, HEAD_TILES);
        tile_regs_wait();
        if constexpr (GATE && (SKIP & 64)) {
            cb_reserve_back(cb_out, HEAD_TILES);
            pack_reconfig_data_format(cb_out);
            pack_tile(5, cb_out);
            pack_tile(6, cb_out);
            pack_tile(7, cb_out);
            pack_tile(7, cb_out);
            cb_push_back(cb_out, HEAD_TILES);
        } else {
            pack_tiles(0, HEAD_TILES, cb_out);
        }
        tile_regs_release();

        if (u + 1 == first + count || (u + 1) % rt_count == 0) {
            cb_pop_front(cb_hi, STATE_TILES);
            cb_pop_front(cb_lo, STATE_TILES);
        }
    }
}
