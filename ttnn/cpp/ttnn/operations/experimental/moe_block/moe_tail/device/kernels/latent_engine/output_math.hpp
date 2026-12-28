// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/config.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/tail_named_args.hpp"

// FP32 bit patterns supplied by the host.
constexpr uint32_t inverse_latent_dim_bits = get_named_compile_time_arg_val(moe_tail_named_args::kInverseLatentDimBits);
constexpr uint32_t norm_eps_bits = get_named_compile_time_arg_val(moe_tail_named_args::kNormEpsBits);
// Full DEST layout on dedicated finish workers. The partner sum and
// shared-expert tiles use slot 4 at different times.
constexpr uint32_t dest_scale = 0, dest_mine = 1, dest_partner_sum = 4, dest_shared_expert = 4, dest_partner = 5;

#ifdef TRISC_PACK
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "ckernel_sfpu_rsqrt.h"
#endif

#if defined(TRISC_MATH) || defined(TRISC_PACK)
namespace ckernel::sfpu {
// Projection workers have half DEST and both sums in slot 0, then a local
// partial, a peer partial and the residual. Dedicated finish workers have
// full DEST and load the residual after scaling two or three tile pairs.
template <uint32_t Count, bool HalfDest>
inline void normalize_projection() {
    constexpr uint32_t vectors_per_face = 8;
    constexpr uint32_t vectors_per_tile = 4 * vectors_per_face;
    constexpr uint32_t other_sum = HalfDest ? vectors_per_face : dest_partner_sum * vectors_per_tile;
    constexpr uint32_t other = HalfDest ? 2 : dest_partner;
    const sfpi::vFloat inv = __builtin_bit_cast(float, inverse_latent_dim_bits);
    const sfpi::vFloat eps = __builtin_bit_cast(float, norm_eps_bits);
    // The reduction repeats each sum across the row. Reuse its scale for
    // both column parities and both faces. Store the FP32 mean before adding eps.
#pragma GCC unroll 4
    for (uint32_t i = 0; i < vectors_per_face; i += 2) {
        const sfpi::vFloat a = sfpi::dst_reg[i];
        const sfpi::vFloat b = sfpi::dst_reg[other_sum + i];
        sfpi::dst_reg[i] = (a + b) * inv;
    }
#pragma GCC unroll 4
    for (uint32_t i = 0; i < vectors_per_face; i += 2) {
        const sfpi::vFloat mean = sfpi::dst_reg[i];
        const sfpi::vFloat scale = _calculate_sqrt_body_<APPROX, true, false>(mean + eps);
#pragma GCC unroll 3
        for (uint32_t tile = 0; tile < Count; ++tile) {
#pragma GCC unroll 4
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t k = i + (j / 2) * vectors_per_face + j % 2;
                const uint32_t mine = (dest_mine + tile) * vectors_per_tile + k;
                const sfpi::vFloat a = sfpi::dst_reg[mine];
                const sfpi::vFloat b = sfpi::dst_reg[(other + tile) * vectors_per_tile + k];
                sfpi::dst_reg[mine] = (a + b) * scale;
            }
        }
    }
    if constexpr (HalfDest) {
        // Keep the FP32 multiplication separate from the residual addition.
#pragma GCC unroll 16
        for (uint32_t k = 0; k < 2 * vectors_per_face; ++k) {
            const sfpi::vFloat projected = sfpi::dst_reg[vectors_per_tile + k];
            const sfpi::vFloat residual = sfpi::dst_reg[3 * vectors_per_tile + k];
            sfpi::dst_reg[vectors_per_tile + k] = projected + residual;
        }
    }
}
}  // namespace ckernel::sfpu
#endif

ALWI void finish_output_tile(bool first) {
    if (first) {
        PACK((SFPU_UNARY_INIT_FN(rsqrt, sfpu::rsqrt_init, (APPROX))));
    }
    PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, normalize_projection, (1, true), 0, VectorMode::C)));
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
}

template <uint32_t Count>
ALWI void tail_scale_tile() {
    rsqrt_tile_init();
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, normalize_projection, (Count, false), 0, VectorMode::C)));
}

// The dedicated finish workers get two or three tiles and have all of DEST.
ALWI void finish_group(uint32_t count) {
    if (count == 3) {
        tail_scale_tile<3>();
    } else {
        tail_scale_tile<2>();
    }
    reconfig_data_format_srca(engine_cb::CB_SHARED_EXPERT);
    copy_init(engine_cb::CB_SHARED_EXPERT);
    for (uint32_t j = 0; j < count; ++j) {
        copy_tile(engine_cb::CB_SHARED_EXPERT, j, dest_shared_expert + j);
    }
    add_binary_tile_init();
    for (uint32_t j = 0; j < count; ++j) {
        add_binary_tile(dest_mine + j, dest_shared_expert + j, dest_mine + j);
    }
}
