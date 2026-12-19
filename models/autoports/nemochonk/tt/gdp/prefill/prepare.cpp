// SPDX-License-Identifier: Apache-2.0
#include "common.hpp"
#ifdef NEMO_GDP_CONTROL
#include "../control.hpp"
#endif
#ifdef NEMO_CONV_SUM
#include "../../kernels/four_sum.hpp"
#endif
namespace {
constexpr uint32_t payload = 22, taps = 24, raw = 25, activations = 26, vectors = 27, control = 28;
constexpr uint32_t secondary = 40;
constexpr uint32_t masks = 29, scaler = 30, sq = 31, stat = 32, unit = 33, power = 34, inverse = 35;
constexpr uint32_t decays = 36, rates = 37, coeff = 38, beta = 39;

#ifdef NEMO_REUSE_TAIL
constexpr uint32_t rate_tiles = 1, tails = 58, tail_start = 0;
#else
constexpr uint32_t rate_tiles = 2, tails = decays, tail_start = 2;
#endif

#ifdef NEMO_ACTIVE_PREP
#ifdef TRISC_MATH
// The scatter reads elements 0..703 and 708..771. In the last face
// that is row zero, columns 0..3. Keep both column parities live.
inline void active_silu() {
#pragma GCC unroll 0
    for (int face = 0; face < 3; ++face) {
        sfpu::calculate_silu<DST_ACCUM_MODE, 8>();
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
    sfpu::calculate_silu<DST_ACCUM_MODE, 2>();
    _llk_math_eltwise_sfpu_inc_dst_face_addr_();
}

// Only faces 0 and 3 intersect the identity in solve(). The other
// control lanes are +0, so leave +0 instead of sigmoid(0) times +0.
inline void diagonal_beta() {
#pragma GCC unroll 0
    for (int face = 0; face < 4; ++face) {
        if (face == 0 || face == 3) {
            sfpu::calculate_sigmoid<false, DST_ACCUM_MODE, 8>();
        }
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
}
#endif
// Half decay expands eight rows into 32 after exp. Four vectors
// cover those eight rows on each upper face before expansion.
constexpr int rate_steps = 4;
#else
constexpr int rate_steps = 8;
#endif

ALWI void conv() {
    cb_wait_front(raw, 11);
#ifndef NEMO_OVERLAP_PREPARE
    cb_reserve_back(activations, 8);
#endif
#if NEMO_GDP_HALF == 3
    // HiFi4 truncates the first operand. BF16 taps, unlike the
    // binary16 projected heads, fit exactly on that side.
    reconfig_data_format(taps, raw);
    mul_init(taps, raw);
#else
    reconfig_data_format(raw, taps);
    mul_init(raw, taps);
#endif
    for (uint32_t t = 0; t < 8; ++t) {
#ifdef NEMO_OVERLAP_PREPARE
        cb_reserve_back(activations, 1);
#endif
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) {
#if NEMO_GDP_HALF == 3
            mul_tiles(taps, raw, i, t + i, i);
#else
            mul_tiles(raw, taps, t + i, i, i);
#endif
        }
#ifdef NEMO_CONV_SUM
        four_sum();
#else
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
#endif
#ifdef NEMO_GDP_HALF
        // W1 is scaled by 2^6 and all four taps by 2^15.
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x35000000);  // 2^-21, before SiLU
#endif
        silu_tile_init();
#ifdef NEMO_ACTIVE_PREP
        MATH((_llk_math_eltwise_unary_sfpu_params_(active_silu, 0, VectorMode::None)));
#else
        silu_tile(0);
#endif
        round_source(0);
        emit<true>(activations, 1);
#ifdef NEMO_OVERLAP_PREPARE
        cb_push_back(activations, 1);
#endif
    }
#ifndef NEMO_OVERLAP_PREPARE
    cb_push_back(activations, 8);
#endif
    cb_pop_front(raw, 11);
}

#if defined(NEMO_HALF_DECAY) && defined(TRISC_MATH)
// One SFPU register covers four face rows and eight columns. Transpose
// four copies of each column band so each source row fills its own band.
// Process rows 4..7 first because rows 0..3 overwrite both source bands.
template <int src, int dst>
ALWI void expand_decay_band() {
    sfpi::vFloat a = sfpi::dst_reg[src], b = a, c = a, d = a;
    sfpi::vFloat e = sfpi::dst_reg[src + 1], f = e, g = e, h = e;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    sfpi::dst_reg[dst] = a;
    sfpi::dst_reg[dst + 1] = e;
    sfpi::dst_reg[dst + 2] = b;
    sfpi::dst_reg[dst + 3] = f;
    sfpi::dst_reg[dst + 4] = c;
    sfpi::dst_reg[dst + 5] = g;
    sfpi::dst_reg[dst + 6] = d;
    sfpi::dst_reg[dst + 7] = h;
}

inline void expand_decay_faces() {
    // The same face program runs on the left and right 16 columns.
    expand_decay_band<2, 16>();
    expand_decay_band<0, 0>();
    expand_decay_band<34, 48>();
    expand_decay_band<32, 32>();
}
#endif

ALWI void decay() {
#ifdef NEMO_HALF_DECAY
    static_assert(rate_tiles == 1);
    constexpr VectorMode rate_mode = VectorMode::R;
#else
    constexpr VectorMode rate_mode = VectorMode::RC;
#endif
    cb_wait_front(control, 5);
    cb_reserve_back(beta, 1);
    tile_regs_acquire();
#ifdef NEMO_GDP_HALF
    // Both convolution inputs were binary16. Restore BF16 for the controls.
    reconfig_data_format(control, control);
#else
    reconfig_data_format_srca(control);
#endif
    copy_init(control);
    copy_tile(control, 0, 0);
#ifdef NEMO_GDP_CONTROL
    gdp_control::restore(0);
#endif
    sigmoid_tile_init<false>();
#ifdef NEMO_ACTIVE_PREP
    MATH((_llk_math_eltwise_unary_sfpu_params_(diagonal_beta, 0, VectorMode::None)));
#else
    sigmoid_tile<VectorMode::RC, false>(0);
#endif
    round_source(0);
    emit<true>(beta, 1);
    cb_push_back(beta, 1);

    cb_reserve_back(rates, rate_tiles);
    tile_regs_acquire();
    unary_bcast_init<BroadcastType::SCALAR>(control);
    unary_bcast<BroadcastType::SCALAR>(control, 3, 2);
    unary_bcast<BroadcastType::SCALAR>(control, 4, 3);
    copy_init(control);
    for (uint32_t i = 0; i < rate_tiles; ++i) {
        copy_tile(control, 1 + i, i);
#ifdef NEMO_GDP_CONTROL
        gdp_control::restore<rate_steps>(i, rate_mode);
#endif
    }
    add_binary_tile_init();
    for (uint32_t i = 0; i < rate_tiles; ++i) {
        add_binary_tile(i, 3, i);
    }
    softplus_tile_init();
    for (uint32_t i = 0; i < rate_tiles; ++i) {
#ifdef NEMO_HALF_DECAY
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_softplus,
            (APPROX, DST_ACCUM_MODE, rate_steps),
            i,
            rate_mode,
            0x3f800000,
            0x3f800000,
            0x41a00000));
#else
        softplus_tile(i, 0x3f800000, 0x3f800000, 0x41a00000);
#endif
    }
    exp_tile_init<false>();
    exp_tile<false, false, InputClamping::ClampToNegative, rate_steps>(2, rate_mode);
    binop_with_scalar_tile_init();
    mul_unary_tile(2, 0xbf800000);
    mul_binary_tile_init();
    for (uint32_t i = 0; i < rate_tiles; ++i) {
        mul_binary_tile(i, 2, i);
    }
    emit<true>(rates, rate_tiles);
    cb_push_back(rates, rate_tiles);
    cb_pop_front(control, 5);
    cb_wait_front(rates, rate_tiles);
    // Intervals from source to destination, prefix to destination, source
    // to end, and prefix to end, respectively.
#ifdef NEMO_REUSE_TAIL
    cb_reserve_back(57, 2);
#endif
    cb_reserve_back(decays, 2 * rate_tiles);
    tile_regs_acquire();
    reconfig_data_format<SrcOrder::Reverse>(rates, masks);
    matmul_init(rates, masks);
    for (uint32_t j = 0; j < 2 * rate_tiles; ++j) {
        matmul_tiles(rates, masks, j / 2, 2 + j % 2, j);
    }
    exp_tile_init<false>();
    for (uint32_t j = 0; j < 2 * rate_tiles; ++j) {
        exp_tile<false, false, InputClamping::ClampToNegative, rate_steps>(j, rate_mode);
    }
    binop_with_scalar_tile_init();
#ifdef NEMO_HALF_DECAY
    MATH((_llk_math_eltwise_unary_sfpu_params_(expand_decay_faces, 0, VectorMode::R)));
#endif
    mul_unary_tile(1, 0xbf800000);
    emit(decays, 2 * rate_tiles);
    cb_push_back(decays, 2 * rate_tiles);
#ifdef NEMO_REUSE_TAIL
    cb_push_back(57, 2);
#endif
    cb_pop_front(rates, rate_tiles);
}

ALWI void normalize() {
    cb_wait_front(vectors, 8);
    inverse_norm<false, sq, stat, scaler>(vectors, 0);
    cb_reserve_back(unit, 4);
    tile_regs_acquire();
    reconfig_data_format(vectors, stat);
    mul_bcast_cols_init(vectors, stat);
    for (uint32_t i = 0; i < 4; ++i) {
        mul_tiles_bcast_cols(vectors, stat, i, 0, i);
    }
    for (uint32_t i = 0; i < 4; ++i) {
        round_source(i);
    }
    emit<true>(unit, 4);
    cb_push_back(unit, 4);
    cb_pop_front(stat, 1);
    cb_wait_front(unit, 4);
}

ALWI void solve() {
    cb_wait_front(beta, 1);
    cb_reserve_back(power, 1);
    cb_reserve_back(inverse, 1);
    tile_regs_acquire();
    reconfig_data_format<SrcOrder::Reverse>(unit, unit);
    matmul_init(unit, unit, 1);
    for (uint32_t i = 0; i < 4; ++i) {
        matmul_tiles(unit, unit, i, i, 0);
    }
    reconfig_data_format_srca(masks);
    copy_init(masks);
    copy_tile(masks, 1, 2);
    reconfig_data_format_srca(beta);
    copy_init(beta);
    copy_tile(beta, 0, 3);
    mul_binary_tile_init();
    mul_binary_tile(2, 3, 2);
    round_source(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(power);
    round_pack_source();
    pack_tile(0, power);
    pack_tile(2, inverse);
    tile_regs_release();
    cb_push_back(power, 1);
    cb_push_back(inverse, 1);
    cb_pop_front(beta, 1);
    // T = (diag(beta)^(-1) + strict_lower(Gram))^(-1), skipping query
    // columns. Double independent block widths from 1 to 32 using the
    // block triangular inverse. Each update is T22 * (-Gram21 * T11).
    // This avoids forming large powers of Gram on correlated keys.
    cb_wait_front(power, 1);
#ifdef NEMO_BATCH_MASKS
    // Gram and the five masks are independent of the evolving inverse.
    // Keep all five coefficients resident, packed in the original order.
    cb_reserve_back(coeff, 5);
    reconfig_data_format(power, masks);
    mul_init(power, masks);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; ++i) {
        mul_tiles(power, masks, 0, 5 + i, i);
    }
    emit(coeff, 4);
    tile_regs_acquire();
    mul_tiles(power, masks, 0, 9, 0);
    emit(coeff, 1);
    cb_push_back(coeff, 5);
    cb_wait_front(coeff, 5);
#endif
    for (uint32_t i = 0; i < 5; ++i) {
#ifdef NEMO_BATCH_MASKS
        const uint32_t slot = i;
#else
        constexpr uint32_t slot = 0;
        cb_reserve_back(coeff, 1);
        tile_regs_acquire();
        reconfig_data_format(power, masks);
        mul_init(power, masks);
        mul_tiles(power, masks, 0, 5 + i, 0);
        emit(coeff, 1);
        cb_push_back(coeff, 1);
        cb_wait_front(coeff, 1);
#endif
        cb_wait_front(inverse, 1);
        cb_reserve_back(secondary, 1);
        tile_regs_acquire();
        reconfig_data_format<SrcOrder::Reverse>(coeff, inverse);
        matmul_init(coeff, inverse);
        matmul_tiles(coeff, inverse, slot, 0, 0);
        round_source(0);
        emit<true>(secondary, 1);
        cb_push_back(secondary, 1);
#ifndef NEMO_BATCH_MASKS
        cb_pop_front(coeff, 1);
#endif

        cb_wait_front(secondary, 1);
        cb_reserve_back(inverse, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(inverse);
        copy_init(inverse);
        copy_tile(inverse, 0, 0);
        reconfig_data_format<SrcOrder::Reverse>(inverse, secondary);
        matmul_init(inverse, secondary);
        matmul_tiles(inverse, secondary, 0, 0, 0);
        round_source(0);
        emit<true>(inverse, 1);
        cb_pop_front(secondary, 1);
        cb_pop_front(inverse, 1);
        cb_push_back(inverse, 1);
    }
#ifdef NEMO_BATCH_MASKS
    cb_pop_front(coeff, 5);
#endif
    cb_pop_front(power, 1);
    cb_wait_front(inverse, 1);
}

// Send W (4), K^T (4), P (2), SiLU(gate) (2), chunk decay (1).
ALWI void pack_affine() {
    cb_wait_front(decays, 2 * rate_tiles);
    cb_reserve_back(payload, 13);
    // Round only the two matrix operands W and K^T. The additive
    // term P and state decay below use full-precision destination loads.
    for (uint32_t i = 0; i < 4; i += 2) {
        tile_regs_acquire();
        reconfig_data_format<SrcOrder::Reverse>(inverse, unit);
        matmul_init(inverse, unit);
        matmul_tiles(inverse, unit, 0, i, 0);
        matmul_tiles(inverse, unit, 0, i + 1, 1);
        reconfig_data_format_srca(decays);
        copy_init(decays);
        copy_tile(decays, 1, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        emit<true>(payload, 2);
    }

#ifdef NEMO_REUSE_TAIL
    cb_wait_front(tails, 2);
#endif
    // Form scaled K^T one pair at a time, clearing every fourth row of A
    // (the queries) by masking the corresponding columns after transposition.
    for (uint32_t i = 0; i < 4; i += 2) {
        tile_regs_acquire();
        reconfig_data_format_srca(unit);
        transpose_init(unit);
        transpose_tile(unit, i, 0);
        transpose_tile(unit, i + 1, 1);
        reconfig_data_format_srca(tails);
        copy_init(tails);
        copy_tile(tails, tail_start, 2);
        reconfig_data_format_srca(masks);
        copy_init(masks);
        copy_tile(masks, 4, 3);
        mul_binary_tile_init();
        mul_binary_tile(2, 3, 2);
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        emit<true>(payload, 2);
    }
#ifdef NEMO_BATCH_MASKS
    // The single Gram slot is free once solve() has consumed its masks.
    constexpr uint32_t weighted = power;
#else
    constexpr uint32_t weighted = coeff;
#endif
    cb_pop_front(unit, 4);
    cb_reserve_back(weighted, 1);
    tile_regs_acquire();
    reconfig_data_format_srca(inverse);
    copy_init(inverse);
    copy_tile(inverse, 0, 0);
    reconfig_data_format_srca(decays);
    copy_init(decays);
    copy_tile(decays, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    round_source(0);
    emit<true>(weighted, 1);
    cb_push_back(weighted, 1);
    cb_pop_front(inverse, 1);
    cb_wait_front(weighted, 1);
    tile_regs_acquire();
    reconfig_data_format<SrcOrder::Reverse>(weighted, vectors);
    matmul_init(weighted, vectors);
    matmul_tiles(weighted, vectors, 0, 4, 0);
    matmul_tiles(weighted, vectors, 0, 5, 1);
    reconfig_data_format_srca(vectors);
    copy_init(vectors);
    copy_tile(vectors, 6, 2);
    copy_tile(vectors, 7, 3);
    emit(payload, 4);
    cb_pop_front(weighted, 1);
    cb_pop_front(vectors, 8);
    tile_regs_acquire();
    reconfig_data_format_srca(tails);
    copy_init(tails);
    copy_tile(tails, tail_start + 1, 0);
#ifdef NEMO_REUSE_TAIL
    // The query prefix has the opposite sign from the carry decay.
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0xbf800000);
#endif
    emit(payload, 1);
#ifdef NEMO_REUSE_TAIL
    cb_pop_front(tails, 2);
#endif
    cb_pop_front(decays, 2 * rate_tiles);
    cb_push_back(payload, 13);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(raw, taps, activations);
    cb_wait_front(taps, 4);
    cb_wait_front(scaler, 1);
    cb_wait_front(masks, 10);
    const uint32_t count = get_arg_val<uint32_t>(0);
    for (uint32_t i = 0; i < count; ++i) {
        conv();
        decay();
        normalize();
        solve();
        pack_affine();
    }
    cb_pop_front(taps, 4);
    cb_pop_front(scaler, 1);
    cb_pop_front(masks, 10);
}
