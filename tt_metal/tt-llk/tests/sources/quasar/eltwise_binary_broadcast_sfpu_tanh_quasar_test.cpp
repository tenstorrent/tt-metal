// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// A HiFi3 Float32 Elwmul broadcast tile loop with tanh on the math thread: one broadcast init and one tanh init, then for each
// tile the multiply followed by tanh. The fuser runs its SFPU stages on the SFPU thread, whose replay recording never reaches
// the math thread's replay buffer, so this kernel is where the overlap is covered. tanh records its body into bank-0 replay
// slots 0 to 2 on every call, and the non-accumulating first phase of the broadcast multiply replays from its own slots: a
// schedule recorded from slot 0 has the second tile's multiply replay tanh's body instead.
//
// Each tile is its own Dest section (FPU sets its dvalid, then SFPU, then PACK takes the section), so the multiply of tile 1 is issued
// after the tanh of tile 0 and before any new broadcast init.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "quasar_test_common.h"
#include "sfpu_stub.h"

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "llk_unpack_binary_broadcast_operands.h"
#include "llk_unpack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    // SrcA and SrcB unpack are not dest-dvalid clients.
    set_up_zero_dest_dvalid_handshake_for_unpack();

    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(ckernel::DEFAULT_TENSOR_SHAPE, L1_ADDRESS(params.buffer_A[0]), formats.unpack_A_src);
    constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(ckernel::DEFAULT_TENSOR_SHAPE, L1_ADDRESS(params.buffer_B[0]), formats.unpack_B_src);
    constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;
    _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_B_dst));
    _llk_unpack_binary_broadcast_operands_init_<BROADCAST_TYPE>(
        bfd_a, bfd_b, ckernel::DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/, static_cast<DataFormat>(formats.unpack_B_src));

    for (std::uint32_t tile = 0; tile < params.TILE_CNT; ++tile)
    {
        _llk_unpack_binary_broadcast_operands_(tile /*start_l1_tile_idx_0*/, tile /*start_l1_tile_idx_1*/, ckernel::DEFAULT_TENSOR_SHAPE);
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "cfg_defines.h"
#include "cmath_common.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_binary_broadcast.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "llk_sfpu_common.h"
#include "params.h"
#include "sfpu_operations_quasar.h"

using namespace ckernel;
using namespace ckernel::math;
using namespace ckernel::sfpu;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    set_up_fpu_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
    set_up_fpu_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::SFPU>();

    const DataFormat math_format = static_cast<DataFormat>(formats.math);
    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
    _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();

    // The broadcast init first, then the tanh init, as the fused case lists them. Neither records into the replay buffer here:
    // the broadcast init loads its schedule, tanh records on every calculate.
    _llk_math_eltwise_binary_broadcast_init_<EltwiseBinaryType::ELWMUL, BROADCAST_TYPE, MATH_FIDELITY>(math_format, math_format, ckernel::DEFAULT_TENSOR_SHAPE);
    _llk_math_eltwise_sfpu_init_();
    test_utils::init_unary_sfpu_operation_quasar<SfpuType::tanh, is_fp32_dest_acc_en, APPROX_MODE>();

    for (std::uint32_t tile = 0; tile < params.TILE_CNT; ++tile)
    {
        _llk_math_eltwise_binary_broadcast_(0 /*dest tile of the section*/);
        _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
        test_utils::call_unary_sfpu_operation_quasar<SfpuType::tanh, dest_sync, is_fp32_dest_acc_en, APPROX_MODE>(0 /*dst_index*/, DataFormat::Float32);
        _llk_math_set_dvalid_<p_cleardvalid::SFPU, dest_sync>();
    }

    // Drain every execution unit driven by T1 before PACK takes over.
    wait_sfpu_idle();
    wait_fpu_idle();
    wait_mop_idle();
}

#endif

#ifdef LLK_TRISC_PACK

#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    set_up_fpu_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();

    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(ckernel::DEFAULT_TENSOR_SHAPE, L1_ADDRESS(params.buffer_Res[0]), formats.pack_dst);
    constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
    _llk_pack_init_(bfd_pack, ckernel::DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/);

    for (std::uint32_t tile = 0; tile < params.TILE_CNT; ++tile)
    {
        _llk_pack_(0 /*start_math_dest_tile_idx*/, tile /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
        _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
}

#endif
