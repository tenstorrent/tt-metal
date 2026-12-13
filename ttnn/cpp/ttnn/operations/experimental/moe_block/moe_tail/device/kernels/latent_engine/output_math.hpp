// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/tail_named_args.hpp"

// (fp32 bit patterns: 1 / latent_dim and the rmsnorm's eps)
constexpr uint32_t inverse_latent_dim_bits = get_named_compile_time_arg_val(moe_tail_named_args::kInverseLatentDimBits);
constexpr uint32_t norm_eps_bits = get_named_compile_time_arg_val(moe_tail_named_args::kNormEpsBits);
// the output step's DEST: 0 the scale, 1 .. my finished columns (at most exchange_tiles - 1 = 3), 4 the partner's sum
// of squares then the shared expert's tiles, 5 .. the partner's partials
// For a two-tile group the shared expert fits in tiles 3 and 4 after forming the mean.
constexpr uint32_t dest_shared_pair = 3;
constexpr uint32_t dest_scale = 0, dest_mine = 1, dest_partner_sum = 4, dest_shared_expert = 4, dest_partner = 5;

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// The all-ones reduction repeats each row sum across all 32 columns.
// On Blackhole adjacent SFPU vectors cover the even and odd columns
// of the same four rows. VectorMode::C visits the two left faces.
// Reuse each scale for both parities and the matching right face.
#ifdef ARCH_BLACKHOLE
constexpr uint32_t vectors_per_scale = 2;
#else
constexpr uint32_t vectors_per_scale = 1;
#endif

template <uint32_t Count, bool Grouped, bool AddShared = false>
inline void tail_scale() {
    constexpr uint32_t stride = Grouped ? vectors_per_scale : 1;
#pragma GCC unroll 8
    for (uint32_t offset = 0; offset < 8; offset += stride) {
        const sfpi::vFloat value = sfpi::dst_reg[offset];
        sfpi::vFloat scale = value;
#ifdef ARCH_BLACKHOLE
        if constexpr (Grouped) {
            const sfpi::vFloat eps = __builtin_bit_cast(float, norm_eps_bits);
            scale = _calculate_sqrt_body_<APPROX, true, false>(value + eps);
        }
#endif
#pragma GCC unroll 3
        for (uint32_t i = 0; i < Count; ++i) {
#pragma GCC unroll 2
            for (uint32_t face = 0; face < 2; ++face) {
#pragma GCC unroll 2
                for (uint32_t parity = 0; parity < stride; ++parity) {
                    const uint32_t index = offset + face * 8 + parity;
                    const sfpi::vFloat mine = sfpi::dst_reg[(dest_mine + i) * 32 + index];
                    const sfpi::vFloat other = sfpi::dst_reg[(dest_partner + i) * 32 + index];
#ifdef ARCH_BLACKHOLE
                    if constexpr (AddShared) {
                        static_assert(Grouped && Count == 2);
                        // Round the product before adding the shared expert, as in the separate passes.
                        const sfpi::vFloat sum = mine + other;
                        sfpi::vFloat product;
                        product = __builtin_rvtt_sfpmul(sum.get(), scale.get(), SFPMAD_MOD1_OFFSET_NONE);
                        const sfpi::vFloat shared = sfpi::dst_reg[(dest_shared_pair + i) * 32 + index];
                        const sfpi::vFloat one = 1.0f;
                        sfpi::vFloat result;
                        result = __builtin_rvtt_sfpmad(product.get(), one.get(), shared.get(), SFPMAD_MOD1_OFFSET_NONE);
                        sfpi::dst_reg[(dest_mine + i) * 32 + index] = result;
                    } else
#endif
                    {
                        sfpi::dst_reg[(dest_mine + i) * 32 + index] = (mine + other) * scale;
                    }
                }
            }
        }
    }
}

// The grouped path uses one mean per pair of vectors in each left face.
// Keep this FP32 store separate from the epsilon addition in tail_scale.
inline void tail_mean() {
    const sfpi::vFloat inv = __builtin_bit_cast(float, inverse_latent_dim_bits);
#pragma GCC unroll 8
    for (uint32_t offset = 0; offset < 8; offset += vectors_per_scale) {
        const sfpi::vFloat a = sfpi::dst_reg[offset];
        const sfpi::vFloat b = sfpi::dst_reg[dest_partner_sum * 32 + offset];
        sfpi::dst_reg[offset] = (a + b) * inv;
    }
}

template <uint32_t Count>
inline void tail_residual() {
#pragma GCC unroll 8
    for (int row = 0; row < 8; ++row) {
#pragma GCC unroll 3
        for (uint32_t i = 0; i < Count; ++i) {
            const sfpi::vFloat a = sfpi::dst_reg[(dest_mine + i) * 32];
            const sfpi::vFloat b = sfpi::dst_reg[(dest_shared_expert + i) * 32];
            sfpi::dst_reg[(dest_mine + i) * 32] = a + b;
        }
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

template <uint32_t Count, bool Grouped, bool AddShared = false>
ALWI void tail_scale_tile() {
    if constexpr (Grouped) {
        rsqrt_tile_init();
    } else {
        MATH((SFPU_UNARY_INIT(unused)));
    }
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, tail_scale, (Count, Grouped, AddShared), 0, VectorMode::C)));
}

ALWI void tail_mean_tile() {
    binop_with_scalar_tile_init();
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, tail_mean, 0, VectorMode::C)));
}

template <uint32_t Count>
ALWI void tail_residual_tile() {
    MATH((SFPU_UNARY_INIT(unused)));
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, tail_residual, (Count), 0, VectorMode::RC)));
}

#if defined(ARCH_BLACKHOLE) && !defined(DISABLE_SFPLOADMACRO)
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// One macro sequence has a byte per SFPU subunit. Use only the MAD and
// store bytes. The template index is encoded as 4 + slot. Each new
// sequence is installed after the preceding vector work has drained.
template <uint32_t Slot, uint32_t Mad, uint32_t Store = 0>
inline void tail_macro() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, Mad << 8);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, Store << 8);
    TTI_SFPCONFIG(0, 4 + Slot, 0);
}

inline void init_add_macros() {
    // The load selects VC and VD. Add the preceding shared expert
    // load one cycle later and store the sum back three cycles later.
    TTI_SFPMAD(0, p_sfpu::LCONST_1, 0, 12, 0);
    TTI_SFPMAD(1, p_sfpu::LCONST_1, 0, 13, 0);
    constexpr uint32_t store = (2 << 3) | 3;
    tail_macro<0, 4, store>();
    tail_macro<1, 5, store>();
    TTI_SFPCONFIG(0x330, 8, 1);  // Count instructions and store in the same format as the load.
}

template <uint32_t Count>
inline void add_vectors() {
#pragma GCC unroll 8
    for (uint32_t row = 0; row < 8; ++row) {
#pragma GCC unroll 3
        for (uint32_t i = 0; i < Count; ++i) {
            // Alternate across row boundaries even for a two-tile output.
            const uint32_t reg = (row * Count + i) & 1;
            TTI_SFPLOAD(reg, InstrModLoadStore::DEFAULT, ADDR_MOD_7, (dest_shared_expert + i) * 64);
            TTI_SFPLOADMACRO(
                (reg << 2) | (2 + reg),
                InstrModLoadStore::DEFAULT,
                i + 1 == Count ? ADDR_MOD_6 : ADDR_MOD_7,
                (dest_mine + i) * 64);
        }
    }
    // Drain the last scheduled store before returning to the LLK.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// One template per register pair. After loading the local partial,
// add its partner two issues later, then store six issues after the
// load. Both units count SFPU instructions so an issue gap cannot
// move the store ahead of the intervening scale multiplication.
inline void init_scale_macros() {
    TTI_SFPMAD(3, p_sfpu::LCONST_1, 0, 12, 0);
    TTI_SFPMAD(4, p_sfpu::LCONST_1, 0, 13, 0);
    TTI_SFPMAD(5, p_sfpu::LCONST_1, 0, 14, 0);
    constexpr uint32_t store = (5 << 3) | 3;
    tail_macro<0, 8 | 4, store>();
    tail_macro<1, 8 | 5, store>();
    tail_macro<2, 8 | 6, store>();
    TTI_SFPCONFIG(0xB70, 8, 1);  // Instruction delays and matching formats for slots 0..2.
}

// The left faces hold one mean square per group of four rows.
// Use the original rsqrt and reuse each result for both faces.
inline void inv_vectors() {
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 4; ++i) {
        const sfpi::vFloat eps = __builtin_bit_cast(float, norm_eps_bits);
        const sfpi::vFloat value = sfpi::dst_reg[2 * i];
        sfpi::dst_reg[2 * i] = _calculate_sqrt_body_<APPROX, true, false>(value + eps);
    }
}

// Each group issues the partner load, the local load and the
// multiplication of the previous sum by the shared scale in L6.
// Three pairs of registers keep the sum live through the store.
template <uint32_t Count>
inline void scale_vectors() {
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 4; ++i) {
        TTI_SFPLOAD(6, InstrModLoadStore::DEFAULT, ADDR_MOD_7, i * 4);
#pragma GCC unroll 12
        for (uint32_t j = 0; j < 4 * Count; ++j) {
            const uint32_t t = j / 4;
            const uint32_t sub = 4 * i + (j & 1) * 2 + (j & 2) * 8;
            const uint32_t reg = j % 3;
            TTI_SFPLOAD(3 + reg, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 64 * (dest_partner + t) + sub);
            TTI_SFPLOADMACRO(5 * reg, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 64 * (dest_mine + t) + sub);
            if (j) {
                TTI_SFPMUL((j + 2) % 3, 6, p_sfpu::LCONST_0, (j + 2) % 3, 0);
            } else {
                TTI_SFPNOP;
            }
        }
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPMUL((4 * Count - 1) % 3, 6, p_sfpu::LCONST_0, (4 * Count - 1) % 3, 0);
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
}

}  // namespace ckernel::sfpu
#endif
#endif

template <uint32_t Count, bool Grouped, bool Scheduled>
ALWI void scaled_tile(bool reuse_scale = false) {
#if defined(ARCH_BLACKHOLE) && !defined(DISABLE_SFPLOADMACRO)
    if constexpr (Scheduled) {
        if (reuse_scale) {
            MATH((SFPU_UNARY_INIT(unused)));
        } else {
            rsqrt_tile_init();
            MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, inv_vectors, 0, VectorMode::C)));
        }
        MATH((ckernel::sfpu::init_scale_macros()));
        MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, scale_vectors, (Count), 0, VectorMode::C)));
        return;
    }
#endif
    tail_scale_tile<Count, Grouped>();
}

template <uint32_t Count, bool Scheduled>
ALWI void add_residual_tile() {
#if defined(ARCH_BLACKHOLE) && !defined(DISABLE_SFPLOADMACRO)
    if constexpr (Scheduled && (Count == 2 || Count == 3)) {
        MATH((SFPU_UNARY_INIT(unused)));
        MATH((ckernel::sfpu::init_add_macros()));
        MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, add_vectors, (Count), 0, VectorMode::RC)));
        return;
    }
#endif
    tail_residual_tile<Count>();
}
