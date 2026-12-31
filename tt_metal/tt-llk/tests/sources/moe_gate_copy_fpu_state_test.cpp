// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Regression test for the COPY path of the MoE gate eltwise LLKs: it must not disturb the 16-bit DEST
// accumulations that run after it. Each repetition runs an fp32 DEST multiply, the gate's copy + add,
// then a 16-bit DEST multiply-accumulate, and packs only the last one. Repetition 0 skips the gate, so
// it is the reference for the others.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "llk_fp32_dest_acc.h"
#include "params.h"

using namespace ckernel;

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

// Tiles of buffer_A and buffer_B, one per step.
constexpr std::uint32_t FP32_TILE       = 0;
constexpr std::uint32_t GATE_TILE       = 1;
constexpr std::uint32_t ACCUMULATE_TILE = 2;

constexpr std::uint32_t FP32_MULTIPLIES = 8;
constexpr std::uint32_t ACCUMULATIONS   = 4;

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_AB.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    const auto tensor_shape = make_tensor_shape_from_legacy(FACE_R_DIM, params.num_faces);
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, tensor_shape, tensor_shape);
    _llk_unpack_AB_init_<BroadcastType::NONE>(tensor_shape, Transpose::None);

    const auto unpack = [&params](const std::uint32_t tile)
    { _llk_unpack_AB_<BroadcastType::NONE>(L1_ADDRESS(params.buffer_A[tile]), L1_ADDRESS(params.buffer_B[tile])); };

    for (std::uint32_t repetition = 0; repetition < params.TILE_CNT; ++repetition)
    {
        _llk_set_fp32_dest_acc_<ThreadId::UnpackThreadId>(true /* enable */);
        for (std::uint32_t i = 0; i < FP32_MULTIPLIES; ++i)
        {
            unpack(FP32_TILE);
        }
        _llk_set_fp32_dest_acc_<ThreadId::UnpackThreadId>(false /* enable */);

        if (repetition != 0)
        {
            unpack(GATE_TILE);
        }
        for (std::uint32_t i = 0; i < ACCUMULATIONS; ++i)
        {
            unpack(ACCUMULATE_TILE);
        }
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_math_common.h"
#include "llk_math_eltwise_binary.h"

#if defined(MOE_GATE_LLK_GENERALIZED)
#include "experimental/llk_math_generalized_moe_gate_eltwise_binary.h"
#elif defined(MOE_GATE_LLK_TTNN_DEEPSEEK)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "deepseek/moe/deepseek_moe_gate/device/kernel_includes/tt_llk/tt_llk_blackhole/llk_lib/llk_math_deepseek_moe_gate_eltwise_binary.h"
#pragma GCC diagnostic pop
#else
#include "experimental/llk_math_deepseek_moe_gate_eltwise_binary.h"
#endif

static inline void run_gate_copy(const std::uint32_t num_faces)
{
#if defined(MOE_GATE_LLK_GENERALIZED)
    _llk_math_generalized_moe_gate_eltwise_binary_init_<EltwiseBinaryType::ELWADD, GeneralizedMoeGateEltwiseBinaryMode::COPY, MATH_FIDELITY>(
        num_faces, 0 /* acc_to_dest */);
    _llk_math_generalized_moe_gate_eltwise_binary_<EltwiseBinaryType::ELWADD, dest_sync, is_fp32_dest_acc_en, MATH_FIDELITY>(num_faces, 0 /* dst_index */);
#else
    _llk_math_deepseek_moe_gate_eltwise_binary_init_<EltwiseBinaryType::ELWADD, DeepseekMoeGateEltwiseBinaryMode::COPY, MATH_FIDELITY>(
        num_faces, 0 /* acc_to_dest */);
    _llk_math_deepseek_moe_gate_eltwise_binary_<EltwiseBinaryType::ELWADD, dest_sync, is_fp32_dest_acc_en, MATH_FIDELITY>(
        num_faces, 0 /* dst_index */, false /* clear_fp32_dst_acc */);
#endif
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    const auto tensor_shape = make_tensor_shape_from_legacy(FACE_R_DIM, params.num_faces);
    _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);

    const auto multiply_init = [&tensor_shape]()
    { _llk_math_eltwise_binary_init_<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MATH_FIDELITY>(tensor_shape, 0 /* acc_to_dest */); };
    const auto clear_dest = []()
    {
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH);
        TTI_ZEROACC(p_zeroacc::CLR_ALL, 0, 0, ADDR_MOD_1, 0);
    };

    for (std::uint32_t repetition = 0; repetition < params.TILE_CNT; ++repetition)
    {
        _llk_math_wait_for_dest_available_<dest_sync>();

        _llk_set_fp32_dest_acc_<ThreadId::MathThreadId>(true /* enable */);
        multiply_init();
        for (std::uint32_t i = 0; i < FP32_MULTIPLIES; ++i)
        {
            _llk_math_eltwise_binary_<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, dest_sync, true /* is_fp32_dest_acc_en */, MATH_FIDELITY>(
                tensor_shape, 0 /* dst_index */);
        }
        _llk_set_fp32_dest_acc_<ThreadId::MathThreadId>(false /* enable */);

        if (repetition != 0)
        {
            // Wait for both operands, so that nothing but the LLK itself separates its copy from its add.
            TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::SRCA_VLD | p_stall::SRCB_VLD);
            run_gate_copy(params.num_faces);
        }
        clear_dest();

        multiply_init();
        for (std::uint32_t i = 0; i < ACCUMULATIONS; ++i)
        {
            _llk_math_eltwise_binary_<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, dest_sync, is_fp32_dest_acc_en, MATH_FIDELITY>(
                tensor_shape, 0 /* dst_index */);
        }
        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    const auto tensor_shape = make_tensor_shape_from_legacy(FACE_R_DIM, params.num_faces);
    _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, params.TILE_SIZE_PACK, tensor_shape);
    _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(formats.pack_dst, tensor_shape);
    _llk_pack_dest_init_wrapper_<dest_sync, is_fp32_dest_acc_en, PackMode::Default>();

    for (std::uint32_t repetition = 0; repetition < params.TILE_CNT; ++repetition)
    {
        _llk_set_fp32_dest_acc_<ThreadId::PackThreadId>(true /* enable */);
        _llk_set_fp32_dest_acc_<ThreadId::PackThreadId>(false /* enable */);

        _llk_packer_wait_for_math_done_();
        _llk_pack_<dest_sync, is_fp32_dest_acc_en, PackMode::Default>(0 /* tile_index */, L1_ADDRESS(params.buffer_Res[repetition]));
        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
}

#endif
