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
// GATE (times the output gate, bf16 out: 1 in a pass of its own, 2 folded into phase B).
// Runtime args: number of units, first unit, RT.

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/typecast.h"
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
                    x = vdn::round_bf16(x);  // gaps first: a rounding right behind the MAD read a stale value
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

// LITE (arg 6, low-precision configuration only): see vdn_sfpu.h.
constexpr int VDN_LITE = get_compile_time_arg_val(6);
inline void vdn_silu4() { vdn::silu_fast_tiles<4, VDN_LITE>(); }
inline void vdn_sigmoid4() { vdn::sigmoid_fast_tiles<4, true, VDN_LITE>(); }
inline void vdn_gate_mul4() { vdn::mul_round_tiles<4, 4>(); }
inline void vdn_gate_mul4_unrounded() { vdn::mul_round_tiles<4, 4, false>(); }
inline void vdn_bias_sigmoid4() { vdn::bias_sigmoid_tiles<4, 4, VDN_LITE>(); }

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
constexpr uint32_t cb_d = 10;    // gate_down rows, bf16
constexpr uint32_t cb_wg = 11;   // gate_up weight for this device's heads [128, h 128], bf16
constexpr uint32_t cb_bg = 12;   // gate_up bias tiles, bf16
constexpr uint32_t cb_up = 13;   // gate_up product, fp32 (through SrcA, as minimal_matmul's intermediate)
constexpr uint32_t cb_upb = 14;  // gate_up output, bf16
constexpr uint32_t cb_x = 8;   // fp32, unpacked to DST
constexpr uint32_t cb_gf = 9;  // fp32, unpacked to DST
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
// GATE 4: this unit's gate tiles into cb_g, bf16, as the TTNN chain computes them: gate_up = minimal_matmul (bf16
// operands, HiFi4, fp32 DST, the product packed fp32), plus the bias by a row-broadcast add (the fp32 product
// through SrcA, as minimal_matmul's add_bias_block), packed bf16; then ttnn.sigmoid on the bf16 values (its
// 16-bit-DST arithmetic: sigmoid_tile with is_fp32_dest_acc_en false), packed bf16.
template <bool FAST>
FORCE_INLINE void gate_chain(uint32_t head) {
    if constexpr (FAST) {
        // One pass: the product (FPU) in DST tiles 0..3, the bias row broadcast to 4..7 by the unpacker, the bias
        // add, the bf16 rounding of gate_up's output and the sigmoid on the SFPU (vdn_sfpu.h).
        VDN_ZONE("G-FAST");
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
        MATH((ckernel::sfpu::vdn::exp2_init<ckernel::sfpu::VDN_LITE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_bias_sigmoid4, 0, VectorMode::RC_custom)));
        tile_regs_commit();
        cb_pop_front(cb_d, HEAD_TILES);
        tile_regs_wait();
        pack_tiles(0, HEAD_TILES, cb_g);
        tile_regs_release();
        return;
    }
    {
    VDN_ZONE("G-MM");
    cb_wait_front(cb_d, HEAD_TILES);
    tile_regs_acquire();
    reconfig_data_format<SrcOrder::Reverse>(cb_d, cb_wg);
    matmul_init(cb_d, cb_wg, 0);
    for (uint32_t c = 0; c < HEAD_TILES; ++c) {
        for (uint32_t k = 0; k < HEAD_TILES; ++k) {
            matmul_tiles(cb_d, cb_wg, k, k * 2 * HEAD_TILES + head * HEAD_TILES + c, c);
        }
    }
    tile_regs_commit();
    cb_pop_front(cb_d, HEAD_TILES);
    tile_regs_wait();
    pack_tiles(0, HEAD_TILES, cb_up);
    tile_regs_release();
    }
    VDN_ZONE("G-BIAS-SIG");

    cb_wait_front(cb_up, HEAD_TILES);
    tile_regs_acquire();
    reconfig_data_format(cb_up, cb_bg);
    add_bcast_rows_init(cb_up, cb_bg);
    for (uint32_t c = 0; c < HEAD_TILES; ++c) {
        add_tiles_bcast<BroadcastType::ROW>(cb_up, cb_bg, c, head * HEAD_TILES + c, c);
    }
    tile_regs_commit();
    cb_pop_front(cb_up, HEAD_TILES);
    tile_regs_wait();
    pack_tiles(0, HEAD_TILES, cb_upb);
    tile_regs_release();

    cb_wait_front(cb_upb, HEAD_TILES);
    tile_regs_acquire();
    copy_init_for(cb_upb);
    for (uint32_t c = 0; c < HEAD_TILES; ++c) {
        copy_to(cb_upb, c, c);
    }
    {
        VDN_ZONE("G-SIG");
        if constexpr (FAST) {
            // 1 / (1 + 2^t), t = -x log2(e) (vdn_sfpu.h), rounded to bf16 as ttnn.sigmoid's output.
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((ckernel::sfpu::vdn::exp2_init<ckernel::sfpu::VDN_LITE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_sigmoid4, 0, VectorMode::RC_custom)));
        } else {
            sigmoid_tile_init<false>();
            for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                sigmoid_tile<VectorMode::RC, false, false>(c);
            }
        }
    }
    tile_regs_commit();
    cb_pop_front(cb_upb, HEAD_TILES);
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
    const uint32_t frames = get_arg_val<uint32_t>(4);
    const uint32_t head_major = get_arg_val<uint32_t>(5);
    constexpr bool LOFI_LO = get_compile_time_arg_val(0) != 0;
    // Timing probes only (wrong results): skip the SiLU (1), both norms (2), the matmuls (4), the split's SFPU (8).
    constexpr uint32_t SKIP = get_compile_time_arg_val(1);
    // 0: no gate; 1: the gate multiply in its own pass (phase C); 2: folded into phase B, the gate to fp32 through
    // phase A; 3: folded into phase B, the gate copied (SrcA) straight to DST; 4: as 3, the gate computed here
    // from the gate_down rows (see gate_chain).
    constexpr uint32_t GATE = get_compile_time_arg_val(2);
    // PRE_SPLIT: the reader brings the state as bf16 hi / lo (state_gather's split): no split here.
    constexpr bool PRE_SPLIT = get_compile_time_arg_val(3) != 0;
    // FAST: SiLU, sigmoid and the gate multiply from vdn_sfpu.h instead of the library's (arg 5: VDN_SFPU_TAG).
    constexpr bool FAST = get_compile_time_arg_val(4) != 0;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_qn, cb_hi, cb_out);
    cb_wait_front(cb_w, 1);

    for (uint32_t u = first; u < first + count; ++u) {
        if (u == first || u % rt_count == 0) {
            VDN_ZONE("C-SPLIT");
            if constexpr (!PRE_SPLIT) {
                split_state<(SKIP & 8) != 0>();
            }
            cb_wait_front(cb_hi, STATE_TILES);
            cb_wait_front(cb_lo, STATE_TILES);
        }

        if constexpr (GATE == 4) {
            VDN_ZONE("C-GATE");
            if (u == first) {
                cb_wait_front(cb_wg, 2 * HEAD_TILES * HEAD_TILES);
                cb_wait_front(cb_bg, 2 * HEAD_TILES);
            }
            const uint32_t g = u / rt_count;
            gate_chain<FAST>(head_major ? g / frames : g % heads);
        }

        // Phase A: q features.
        {
            VDN_ZONE("C-QWAIT");
            cb_wait_front(cb_q, HEAD_TILES);
        }
        {
        VDN_ZONE("C-A");
        {
            VDN_ZONE("M-ACQ-A");
            tile_regs_acquire();
        }
        copy_init_for(cb_q);
        for (uint32_t c = 0; c < HEAD_TILES; ++c) {
            copy_to(cb_q, c, c);
        }
        if constexpr (GATE == 2) {
            // The gate to fp32 on the way: copied (SrcA) to the spare DST tiles 4..7, packed fp32 with the features.
            cb_wait_front(cb_g, HEAD_TILES);
            copy_init_for(cb_g);
            for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                copy_to(cb_g, c, 4 + c);
            }
        }
        if constexpr (!(SKIP & 1)) {
            VDN_ZONE("M-SILU");
            if constexpr (FAST) {
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                MATH((ckernel::sfpu::vdn::exp2_init<ckernel::sfpu::VDN_LITE>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_silu4, 0, VectorMode::RC_custom)));
            } else {
                silu_tile_init();
                for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                    silu_tile(c);
                }
            }
        }
        sqrt_consts();
        if constexpr (!(SKIP & 2)) {
            VDN_ZONE("M-L2");
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_row_norm<false>, 0, VectorMode::RC_custom)));
        }
        {
            VDN_ZONE("M-COMMIT-A");
            tile_regs_commit();
        }
        cb_pop_front(cb_q, HEAD_TILES);
        if constexpr (GATE == 2) {
            cb_pop_front(cb_g, HEAD_TILES);
        }
        tile_regs_wait();
        pack_tiles(0, HEAD_TILES, cb_qn);
        if constexpr (GATE == 2) {
            pack_tiles(4, HEAD_TILES, cb_gf);
        }
        tile_regs_release();
        }

        // Phase B: q^ state^T, RMSNorm, w.
        VDN_ZONE("C-B");
        cb_wait_front(cb_qn, HEAD_TILES);
        {
            VDN_ZONE("M-ACQ-B");
            tile_regs_acquire();
        }
        reconfig_data_format<SrcOrder::Reverse>(cb_qn, cb_hi);
        matmul_init(cb_qn, cb_hi, 1);
        {
        VDN_ZONE("M-MM");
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
        copy_init_for(cb_w);
        copy_to(cb_w, 0, 4);
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        if constexpr (!(SKIP & 2)) {
            VDN_ZONE("M-RMS");
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_row_norm<true>, 0, VectorMode::RC_custom)));
        }
        if constexpr (GATE >= 3) {
            // The FPU copies overwrite the w face: wait for the SFPU's RMSNorm first.
            MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
            cb_wait_front(cb_g, HEAD_TILES);
            copy_init_for(cb_g);
            for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                copy_to(cb_g, c, 4 + c);
            }
        }
        if constexpr (GATE >= 2) {
            // Times the gate (fp32, unpacked to DST tiles 4..7 over the w face), rounded to bf16 once: the stock
            // mul_binary_tile and typecast_tile (ttnn.typecast's rounding), as the unfused path.
            VDN_ZONE("M-GATE");
            if constexpr (GATE == 2) {
                cb_wait_front(cb_gf, HEAD_TILES);
                copy_init_for(cb_gf);
                for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                    copy_to(cb_gf, c, 4 + c);
                }
            }
            if constexpr (FAST && !(SKIP & 16)) {
                // One pass: the fp32 product rounded to bf16 (vdn_sfpu.h mul_round_tiles).
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_gate_mul4, 0, VectorMode::RC_custom)));
            } else if constexpr (FAST) {
                // pack_round: the fp32 product, rounded by the packer.
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ckernel::sfpu::vdn_gate_mul4_unrounded, 0, VectorMode::RC_custom)));
            } else {
                mul_binary_tile_init();
                for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                    mul_binary_tile(c, 4 + c, c);
                }
                if constexpr (!(SKIP & 16)) {  // 16 (pack_round): the packer's fp32 -> bf16 instead
                    typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
                    for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                        typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(c);
                    }
                }
            }
        }
        {
            VDN_ZONE("M-COMMIT-B");
            tile_regs_commit();
        }
        cb_pop_front(cb_qn, HEAD_TILES);
        if constexpr (GATE == 2) {
            cb_pop_front(cb_gf, HEAD_TILES);
        } else if constexpr (GATE >= 3) {
            cb_pop_front(cb_g, HEAD_TILES);
        }
        tile_regs_wait();
        pack_tiles(0, HEAD_TILES, GATE == 1 ? cb_x : cb_out);
        tile_regs_release();

        if constexpr (GATE == 1) {
            // Phase C: times the output gate, bf16. The gate to fp32 in L1, then two tiles at a time.
            VDN_ZONE("C-GATE");
            cb_wait_front(cb_g, HEAD_TILES);
            tile_regs_acquire();
            copy_init_for(cb_g);
            for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                copy_to(cb_g, c, c);
            }
            tile_regs_commit();
            cb_pop_front(cb_g, HEAD_TILES);
            tile_regs_wait();
            pack_tiles(0, HEAD_TILES, cb_gf);
            tile_regs_release();
            cb_wait_front(cb_x, HEAD_TILES);
            cb_wait_front(cb_gf, HEAD_TILES);
            for (uint32_t c0 = 0; c0 < HEAD_TILES; c0 += 2) {
                tile_regs_acquire();
                copy_init_for(cb_x);
                copy_to(cb_x, c0, 0);
                copy_to(cb_x, c0 + 1, 1);
                copy_init_for(cb_gf);
                copy_to(cb_gf, c0, 2);
                copy_to(cb_gf, c0 + 1, 3);
                // The stock ops: mul_binary_tile in fp32, then typecast_tile to bf16 (ttnn.typecast's rounding).
                mul_binary_tile_init();
                mul_binary_tile(0, 2, 0);
                mul_binary_tile(1, 3, 1);
                typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
                typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0);
                typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(1);
                tile_regs_commit();
                tile_regs_wait();
                pack_tiles(0, 2, cb_out);
                tile_regs_release();
            }
            cb_pop_front(cb_x, HEAD_TILES);
            cb_pop_front(cb_gf, HEAD_TILES);
        }

        if (u + 1 == first + count || (u + 1) % rt_count == 0) {
            cb_pop_front(cb_hi, STATE_TILES);
            cb_pop_front(cb_lo, STATE_TILES);
        }
    }
}
