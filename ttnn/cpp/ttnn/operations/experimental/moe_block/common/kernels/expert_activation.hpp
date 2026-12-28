// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The experts' activation, shared by the shared expert (moe_head shared_expert_compute.cpp) and the
// routed experts (flat_routed_expert gate_up_compute.cpp). It runs on the PACK thread's SFPU, between the matmul and
// the pack, over a (gate, up) pair of DEST tiles: DEST gate_tile <- act(gate, up), up at gate_tile + 1.
//
// The host (common/moe_block_config.hpp) gives a kernel:
//   * the activation's kind as the named compile-time arg "expert_activation" (expert_activation_code: the Kind
//     values below);
//   * its constants as named compile-time args, each the bit pattern of an fp32 (expert_activation_constant_args):
//
//       named arg                            | constant                 | used by
//       -------------------------------------+--------------------------+------------------------
//       expert_activation_beta_bits          | beta (the gate's)        | Situ
//       expert_activation_linear_beta_bits   | linear_beta (the up's)   | Situ
//       expert_activation_limit_bits         | limit                    | SwigluOai, ClampedSilu
//       expert_activation_alpha_bits         | alpha                    | SwigluOai
//
//     e.g. alpha 1.702: expert_activation_alpha_bits 0x3FD9DB23.
//
// Ungated experts use one DEST tile per output. The gate_tile argument addresses that tile.
// The activations:
//   Relu2Softcap relu(16 tanh(up / 16)) squared
//   Silu         silu(gate) x up
//   SwigluOai    (clamp(up, +-limit) + 1) x g sigmoid(alpha g), g = min(gate, limit) (GPT-OSS, MiniMax M3)
//   Situ         beta tanh(gate / beta) sigmoid(gate) x linear_beta tanh(up / linear_beta) (Kimi K3)
//   ClampedSilu  silu(min(gate, limit)) x clamp(up, +-limit) (DeepSeek V4, GLM-5.3)
//
// The SFPU functions come from the LLK's SFPU headers directly: the public compute API's situ_glu_tile /
// clamped_silu_glu_tile (api/compute/situ_glu.h, clamped_silu_glu.h) run on the MATH thread with their constants fixed
// at Kimi K3's / DeepSeek V4's, and there is no public SwiGLU-OAI; the experts run the activation on the PACK thread
// (the MATH thread is busy with the next matmul) with the model's constants.
#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "expert_activation_names.hpp"

#ifdef TRISC_PACK
#include "ckernel_sfpu_binary.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#ifdef ARCH_BLACKHOLE  // SiTU-GLU and the clamped SiLU-GLU build on softcap: Blackhole only
#include "ckernel_sfpu_situ_glu.h"
#include "ckernel_sfpu_clamped_silu_glu.h"
#endif
#include "ttnn/cpp/ttnn/operations/experimental/ccl/moe_gpt/device/kernels/swiglu_sfpu.h"
namespace ckernel::sfpu {
// The model's activation constants (the named compile-time args above, as floats), in the fields the SFPU functions
// read
struct ExpertActivationConstants {
    static constexpr float beta_gate =
        __builtin_bit_cast(float, get_named_compile_time_arg_val(moe_block_expert_activation_names::kBetaBits));
    static constexpr float beta_up =
        __builtin_bit_cast(float, get_named_compile_time_arg_val(moe_block_expert_activation_names::kLinearBetaBits));
    static constexpr float limit =
        __builtin_bit_cast(float, get_named_compile_time_arg_val(moe_block_expert_activation_names::kLimitBits));
    static constexpr float clamp_limit = limit;
    static constexpr float alpha =
        __builtin_bit_cast(float, get_named_compile_time_arg_val(moe_block_expert_activation_names::kAlphaBits));
};
#ifdef ARCH_BLACKHOLE
// A whole up tile is independent of the adjacent tile. Preserve the same
// FP32 softcap arithmetic and final DEST rounding as the SiTU path above.
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_relu2_softcap(const uint src_tile, const uint /*unused*/, const uint out_tile) {
    constexpr uint tile_rows = 32;
    for (int row = 0; row < ITERATIONS; ++row) {
        const sfpi::vFloat up = sfpi::dst_reg[src_tile * tile_rows];
        constexpr float limit = ExpertActivationConstants::limit;
        const sfpi::vFloat capped = _sfpu_softcap_(sfpi::max(up, 0.0f), limit, 1.0f / limit);
        sfpi::vFloat result = capped * capped;
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[out_tile * tile_rows] = result;
        sfpi::dst_reg++;
    }
}

#endif
}  // namespace ckernel::sfpu
#endif

namespace expert_activation {

// The activation's kind: the named compile-time arg "expert_activation" (host: expert_activation_code)
enum class Kind : uint32_t {
    Silu = 0,
    SwigluOai = 1,
    Situ = 2,
    ClampedSilu = 3,
    Relu2Softcap = 4,
};

// SiTU-GLU and the clamped SiLU-GLU build on softcap, whose SFPU functions exist on Blackhole only; SiLU and SwiGLU-OAI
// build on every arch
template <Kind kind>
constexpr bool supported() {
#ifdef ARCH_BLACKHOLE
    return true;
#else
    return kind != Kind::Relu2Softcap && kind != Kind::Situ && kind != Kind::ClampedSilu;
#endif
}

// The activation's SFPU init (on the PACK thread)
template <Kind kind>
ALWI void init() {
    static_assert(supported<kind>(), "SiTU-GLU and the clamped SiLU-GLU are Blackhole only");
#ifdef ARCH_BLACKHOLE
    if constexpr (kind == Kind::Situ || kind == Kind::Relu2Softcap) {
        PACK((SFPU_BINARY_INIT_FN_NO_ARGS(situ_glu, sfpu::situ_glu_init)));
        return;
    }
    if constexpr (kind == Kind::ClampedSilu) {
        PACK((SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::clamped_silu_glu_init)));
        return;
    }
#endif
    if constexpr (kind == Kind::SwigluOai) {
        PACK((SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::swiglu_init)));
    } else {
        silu_tile_init_pack();
        PACK((SFPU_BINARY_INIT_FN(unused, sfpu::sfpu_binary_init, (APPROX, ckernel::BinaryOp::MUL))));
    }
}

// The activation of one (gate, up) DEST tile pair, in place: DEST gate_tile <- act(gate, up), up at gate_tile + 1
template <Kind kind>
ALWI void tile_pair(uint32_t gate_tile) {
#ifdef ARCH_BLACKHOLE
    if constexpr (kind == Kind::Relu2Softcap) {
        PACK((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_relu2_softcap,
            (DST_ACCUM_MODE, 8),
            gate_tile,
            gate_tile,
            gate_tile,
            VectorMode::RC)));
        return;
    }
#endif
    static_assert(supported<kind>(), "SiTU-GLU and the clamped SiLU-GLU are Blackhole only");
#ifdef ARCH_BLACKHOLE
    if constexpr (kind == Kind::Situ) {
        PACK((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_situ_glu,
            (DST_ACCUM_MODE, 8, sfpu::ExpertActivationConstants),
            gate_tile,
            gate_tile + 1,
            gate_tile,
            VectorMode::RC)));
        return;
    }
    if constexpr (kind == Kind::ClampedSilu) {
        PACK((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_clamped_silu_glu,
            (DST_ACCUM_MODE, 8, sfpu::ExpertActivationConstants),
            gate_tile,
            gate_tile + 1,
            gate_tile,
            VectorMode::RC)));
        return;
    }
#endif
    if constexpr (kind == Kind::SwigluOai) {
        PACK((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_swiglu,
            (DST_ACCUM_MODE, 8, sfpu::ExpertActivationConstants, true),
            gate_tile,
            gate_tile + 1,
            gate_tile,
            VectorMode::RC)));
    } else {
        silu_tile_pack(gate_tile);
        PACK((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary_mul,
            (APPROX, ckernel::BinaryOp::MUL, 8, DST_ACCUM_MODE),
            gate_tile,
            gate_tile + 1,
            gate_tile,
            VectorMode::RC)));
    }
}

// The activation of rows x pair_columns (gate, up) DEST tiles (rows row_tiles apart) on the PACK thread's SFPU, in
// the DEST half the packer holds; the packer waits for it
template <Kind kind>
ALWI void tile_pairs_in_packer_half(uint32_t rows, uint32_t row_tiles, uint32_t pair_columns) {
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t column = 0; column < pair_columns; column += (kind == Kind::Relu2Softcap ? 1 : 2)) {
            tile_pair<kind>(row * row_tiles + column);
        }
    }
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
}

}  // namespace expert_activation
