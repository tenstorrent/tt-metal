// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/matmul.h"
#include "api/compute/experimental/matmul_custom.h"
#if defined(ARCH_BLACKHOLE) && (defined(TRISC_UNPACK) || defined(TRISC_MATH))
#include "experimental/llk_matmul_specialized_api.h"
#endif

namespace ckernel::experimental {

#if defined(ARCH_BLACKHOLE) && (defined(TRISC_UNPACK) || defined(TRISC_MATH))
template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim,
    bool transpose,
    bool row_mop,
    bool k_gt_1,
    int throttle,
    bool runtime_shapes = true,
    bool has_fidelity_override = false,
    MathFidelity override_fidelity = MathFidelity::LoFi>
constexpr ckernel::MatmulConfig make_bh_matmul_cfg() {
#ifdef TRISC_MATH
    constexpr MathFidelity eff_fidelity = has_fidelity_override ? override_fidelity : MATH_FIDELITY;
#else
    // MATH_FIDELITY is not emitted for TRISC_UNPACK; LoFi is conservative for the ct==1, rt>1 CFGSHIFTMASK guard.
    constexpr MathFidelity eff_fidelity = has_fidelity_override ? override_fidelity : MathFidelity::LoFi;
#endif
    return ckernel::MatmulConfig{
        .ct_dim = ct_dim,
        .rt_dim = rt_dim,
        .kt_dim = kt_dim,
        .fidelity = eff_fidelity,
        .dst_sync = DST_SYNC_MODE,
        .throttle = throttle,
        .row_mop = row_mop,
        .k_gt_1 = k_gt_1,
        .transpose = transpose,
        .runtime_transpose = false,
        .runtime_shapes = runtime_shapes,
        .dst_fmt = DST_ACCUM_MODE ? ::DataFormat::Float32 : ::DataFormat::Float16_b,
    };
}
#endif

#if defined(ARCH_BLACKHOLE) && defined(TRISC_MATH)
template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim,
    bool transpose = false,
    bool row_mop = false,
    bool k_gt_1 = true>
ALWI void matmul_block_math_dynamic_throttle_static(
    std::uint32_t in0_cb_id, std::uint32_t in1_cb_id, std::uint32_t idst, std::uint32_t k_steps = 1) {
    LLK_SAN_FUNCTION();
    constexpr auto unthrottled_cfg =
        make_bh_matmul_cfg<ct_dim, rt_dim, kt_dim, transpose, row_mop, k_gt_1, MM_THROTTLE>();
    constexpr auto throttled_cfg =
        make_bh_matmul_cfg<ct_dim, rt_dim, kt_dim, transpose, false, k_gt_1, MM_THROTTLE_MAX>();
    volatile std::uint32_t mm_throttle_en = *(throttle_ptr) % 2;
    if (mm_throttle_en) {
        if (throttled_mop_status != 1) {
            MATH((llk_math_matmul_block_init<throttled_cfg>(in0_cb_id, in1_cb_id, transpose ? 1u : 0u)));
            throttled_mop_status = 1;
        }
        MATH((llk_math_matmul_block<throttled_cfg>(idst, k_steps)));
    } else {
        if (throttled_mop_status != 0) {
            MATH((llk_math_matmul_block_init<unthrottled_cfg>(in0_cb_id, in1_cb_id, transpose ? 1u : 0u)));
            throttled_mop_status = 0;
        }
        MATH((llk_math_matmul_block<unthrottled_cfg>(idst, k_steps)));
    }
}
#endif

/**
 * Experimental compile-time specialized matmul_block_init.
 * On Blackhole, resolves reuse_a, linear-Dest stepping, CFGSHIFTMASK, transpose, and 1x1 delegation at compile time.
 * On non-Blackhole architectures, forwards directly to ckernel::matmul_block_init.
 */
template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim = 0,
    bool transpose = false,
    bool row_mop = false,
    bool k_gt_1 = true>
ALWI void matmul_block_init(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t runtime_kt_dim = kt_dim,
    std::uint32_t call_line = __builtin_LINE()) {
#ifdef ARCH_BLACKHOLE
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
    constexpr auto cfg = make_bh_matmul_cfg<ct_dim, rt_dim, kt_dim, transpose, row_mop, k_gt_1, MM_THROTTLE>();
    UNPACK((llk_unpack_AB_matmul_block_init<cfg>(in0_cb_id, in1_cb_id, transpose ? 1u : 0u, runtime_kt_dim)));
    MATH((llk_math_matmul_block_init<cfg>(in0_cb_id, in1_cb_id, transpose ? 1u : 0u)));
    MATH((throttled_mop_status = 0));
#endif
#else
    ckernel::matmul_block_init<false>(
        in0_cb_id, in1_cb_id, transpose ? 1u : 0u, ct_dim, rt_dim, (kt_dim != 0) ? kt_dim : runtime_kt_dim, call_line);
#endif
}

/**
 * Experimental compile-time specialized single-k matmul_block.
 */
template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim = 0,
    bool transpose = false,
    bool row_mop = false,
    bool k_gt_1 = true>
ALWI void matmul_block(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t in0_tile_index,
    std::uint32_t in1_tile_index,
    std::uint32_t idst,
    std::uint32_t runtime_kt_dim = kt_dim,
    std::uint32_t call_line = __builtin_LINE()) {
#ifdef ARCH_BLACKHOLE
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
    constexpr auto cfg = make_bh_matmul_cfg<ct_dim, rt_dim, kt_dim, transpose, row_mop, k_gt_1, MM_THROTTLE>();
    UNPACK((llk_unpack_AB_matmul_block<cfg>(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, runtime_kt_dim)));
    MATH((matmul_block_math_dynamic_throttle_static<ct_dim, rt_dim, kt_dim, transpose, row_mop, k_gt_1>(
        in0_cb_id, in1_cb_id, idst, 1u)));
#endif
#else
    ckernel::matmul_block<false>(
        in0_cb_id,
        in1_cb_id,
        in0_tile_index,
        in1_tile_index,
        idst,
        transpose ? 1u : 0u,
        ct_dim,
        rt_dim,
        (kt_dim != 0) ? kt_dim : runtime_kt_dim,
        call_line);
#endif
}

/**
 * Experimental compile-time specialized fused multi-K-step matmul_block_k.
 * Hoists unpack CB/bank/tile-size/TMP_LO setup and math throttle check across all k_steps.
 */
template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim = 0,
    bool transpose = false,
    bool row_mop = false,
    bool k_gt_1 = true>
ALWI void matmul_block_k(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t in0_tile_index,
    std::uint32_t in1_tile_index,
    std::uint32_t idst,
    std::uint32_t k_steps,
    std::uint32_t in1_k_stride,
    std::uint32_t in0_k_stride = 1,
    std::uint32_t runtime_kt_dim = kt_dim,
    std::uint32_t call_line = __builtin_LINE()) {
#ifdef ARCH_BLACKHOLE
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
    constexpr auto cfg = make_bh_matmul_cfg<ct_dim, rt_dim, kt_dim, transpose, row_mop, k_gt_1, MM_THROTTLE>();
    UNPACK((llk_unpack_AB_matmul_block_k<cfg>(
        in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, k_steps, in1_k_stride, in0_k_stride, runtime_kt_dim)));
    MATH((matmul_block_math_dynamic_throttle_static<ct_dim, rt_dim, kt_dim, transpose, row_mop, k_gt_1>(
        in0_cb_id, in1_cb_id, idst, k_steps)));
#endif
#else
    ckernel::matmul_block_k<false>(
        in0_cb_id,
        in1_cb_id,
        in0_tile_index,
        in1_tile_index,
        idst,
        transpose ? 1u : 0u,
        ct_dim,
        rt_dim,
        (kt_dim != 0) ? kt_dim : runtime_kt_dim,
        k_steps,
        in1_k_stride,
        in0_k_stride,
        call_line);
#endif
}

/**
 * Dedicated 1x1 single-tile matmul init/execute (direct UNPACR + single-tile replay, no MOP).
 */
template <bool transpose = false>
ALWI void matmul_1x1_init(
    std::uint32_t in0_cb_id, std::uint32_t in1_cb_id, std::uint32_t call_line = __builtin_LINE()) {
#ifdef ARCH_BLACKHOLE
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
    UNPACK((llk_unpack_AB_matmul_1x1_init(in0_cb_id, in1_cb_id, transpose ? 1u : 0u)));
    MATH((llk_math_matmul_1x1_init<MATH_FIDELITY, MM_THROTTLE>(in0_cb_id, in1_cb_id, transpose ? 1u : 0u)));
#else
    ckernel::matmul_init(in0_cb_id, in1_cb_id, transpose ? 1u : 0u, call_line);
#endif
}

ALWI void matmul_1x1_tiles(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t in0_tile_index,
    std::uint32_t in1_tile_index,
    std::uint32_t idst) {
#ifdef ARCH_BLACKHOLE
    LLK_SAN_FUNCTION();
    UNPACK((llk_unpack_AB_matmul_1x1(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index)));
    MATH((llk_math_matmul_1x1<MATH_FIDELITY, MM_THROTTLE>(idst)));
#else
    ckernel::matmul_tiles(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, idst);
#endif
}

/**
 * Experimental compile-time specialized no-MOP matmul init / reinit / fused-K execute.
 * Uses lightweight unpack reinit and compile-time immediate replay lengths on Blackhole (full 32x32 tiles).
 */
template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim = 0,
    bool transpose = false,
    bool k_gt_1 = true,
    bool has_fidelity_override = false,
    MathFidelity override_fidelity = MathFidelity::LoFi>
ALWI void mm_no_mop_init_static(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t runtime_kt_dim = kt_dim,
    std::uint32_t call_line = __builtin_LINE()) {
#ifdef ARCH_BLACKHOLE
    if constexpr (MM_THROTTLE == 0) {
        LLK_SAN_FUNCTION();
        state_configure(in1_cb_id, in0_cb_id, call_line);
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
        constexpr auto cfg = make_bh_matmul_cfg<
            ct_dim,
            rt_dim,
            kt_dim,
            transpose,
            false,
            k_gt_1,
            0,
            false,
            has_fidelity_override,
            override_fidelity>();
        UNPACK((llk_unpack_AB_matmul_block_init<cfg>(in0_cb_id, in1_cb_id, transpose ? 1u : 0u, runtime_kt_dim)));
        MATH((llk_math_matmul_init_no_mop_static<cfg>(transpose ? 1u : 0u)));
#endif
    } else {
        if constexpr (has_fidelity_override) {
            ckernel::mm_no_mop_init_short_fidelity<override_fidelity>(
                in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, (kt_dim != 0) ? kt_dim : runtime_kt_dim);
        } else {
            ckernel::mm_no_mop_init_short(
                in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, (kt_dim != 0) ? kt_dim : runtime_kt_dim);
        }
    }
#else
    (void)call_line;
    if constexpr (has_fidelity_override) {
        ckernel::mm_no_mop_init_short_fidelity<override_fidelity>(
            in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, (kt_dim != 0) ? kt_dim : runtime_kt_dim);
    } else {
        ckernel::mm_no_mop_init_short(
            in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, (kt_dim != 0) ? kt_dim : runtime_kt_dim);
    }
#endif
}

template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim = 0,
    bool transpose = false,
    bool k_gt_1 = true,
    bool has_fidelity_override = false,
    MathFidelity override_fidelity = MathFidelity::LoFi>
ALWI void mm_no_mop_reinit_static(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t runtime_kt_dim = kt_dim,
    std::uint32_t call_line = __builtin_LINE()) {
#ifdef ARCH_BLACKHOLE
    if constexpr (MM_THROTTLE == 0) {
        LLK_SAN_FUNCTION();
        state_configure(in1_cb_id, in0_cb_id, call_line);
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
        constexpr auto cfg = make_bh_matmul_cfg<
            ct_dim,
            rt_dim,
            kt_dim,
            transpose,
            false,
            k_gt_1,
            0,
            false,
            has_fidelity_override,
            override_fidelity>();
        UNPACK((llk_unpack_AB_matmul_block_init<cfg>(in0_cb_id, in1_cb_id, transpose ? 1u : 0u, runtime_kt_dim)));
        MATH((llk_math_matmul_reinit_no_mop_static<cfg>(transpose ? 1u : 0u)));
#endif
    } else {
        if constexpr (has_fidelity_override) {
            ckernel::mm_no_mop_reinit_short_fidelity<override_fidelity>(
                in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, (kt_dim != 0) ? kt_dim : runtime_kt_dim);
        } else {
            ckernel::mm_no_mop_reinit_short(
                in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, (kt_dim != 0) ? kt_dim : runtime_kt_dim);
        }
    }
#else
    (void)call_line;
    if constexpr (has_fidelity_override) {
        ckernel::mm_no_mop_reinit_short_fidelity<override_fidelity>(
            in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, (kt_dim != 0) ? kt_dim : runtime_kt_dim);
    } else {
        ckernel::mm_no_mop_reinit_short(
            in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, (kt_dim != 0) ? kt_dim : runtime_kt_dim);
    }
#endif
}

template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim = 0,
    bool transpose = false,
    bool k_gt_1 = true,
    bool has_fidelity_override = false,
    MathFidelity override_fidelity = MathFidelity::LoFi>
ALWI void matmul_block_no_mop_k_static(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t in0_tile_index,
    std::uint32_t in1_tile_index,
    std::uint32_t idst,
    std::uint32_t k_steps,
    std::uint32_t in1_k_stride,
    std::uint32_t in0_k_stride = 1,
    std::uint32_t runtime_kt_dim = kt_dim,
    std::uint32_t call_line = __builtin_LINE()) {
#ifdef ARCH_BLACKHOLE
    if constexpr (MM_THROTTLE == 0) {
        LLK_SAN_FUNCTION();
        state_configure(in1_cb_id, in0_cb_id, call_line);
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
        constexpr auto cfg = make_bh_matmul_cfg<
            ct_dim,
            rt_dim,
            kt_dim,
            transpose,
            false,
            k_gt_1,
            0,
            false,
            has_fidelity_override,
            override_fidelity>();
        UNPACK((llk_unpack_AB_matmul_block_k<cfg>(
            in0_cb_id,
            in1_cb_id,
            in0_tile_index,
            in1_tile_index,
            k_steps,
            in1_k_stride,
            in0_k_stride,
            runtime_kt_dim)));
        MATH((llk_math_matmul_no_mop_static<cfg>(idst, k_steps)));
#endif
    } else {
        for (std::uint32_t k = 0; k < k_steps; ++k) {
            if constexpr (has_fidelity_override) {
                ckernel::matmul_block_no_mop_fidelity<override_fidelity>(
                    in0_cb_id,
                    in1_cb_id,
                    in0_tile_index + k * in0_k_stride,
                    in1_tile_index + k * in1_k_stride,
                    idst,
                    transpose,
                    ct_dim,
                    rt_dim,
                    (kt_dim != 0) ? kt_dim : runtime_kt_dim);
            } else {
                ckernel::matmul_block_no_mop(
                    in0_cb_id,
                    in1_cb_id,
                    in0_tile_index + k * in0_k_stride,
                    in1_tile_index + k * in1_k_stride,
                    idst,
                    transpose,
                    ct_dim,
                    rt_dim,
                    (kt_dim != 0) ? kt_dim : runtime_kt_dim);
            }
        }
    }
#else
    (void)call_line;
    for (std::uint32_t k = 0; k < k_steps; ++k) {
        if constexpr (has_fidelity_override) {
            ckernel::matmul_block_no_mop_fidelity<override_fidelity>(
                in0_cb_id,
                in1_cb_id,
                in0_tile_index + k * in0_k_stride,
                in1_tile_index + k * in1_k_stride,
                idst,
                transpose,
                ct_dim,
                rt_dim,
                (kt_dim != 0) ? kt_dim : runtime_kt_dim);
        } else {
            ckernel::matmul_block_no_mop(
                in0_cb_id,
                in1_cb_id,
                in0_tile_index + k * in0_k_stride,
                in1_tile_index + k * in1_k_stride,
                idst,
                transpose,
                ct_dim,
                rt_dim,
                (kt_dim != 0) ? kt_dim : runtime_kt_dim);
        }
    }
#endif
}

}  // namespace ckernel::experimental
