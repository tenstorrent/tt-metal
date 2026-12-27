// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// The parked-scalar broadcast (sfpu_bcast_scalar_load + sfpu_mul_bcast_scalar) through the same Quasar llk_sfpu
// entry points and SFPU_BINARY_CALL form the Compute API uses. The column-broadcast forms and the normalisations
// are covered by sfpu_binary_bcast_quasar_test.cpp.
//
// Buffer layout: the TILE_CNT tiles of buffer_A are unpacked to Dest[0 .. TILE_CNT - 1] (unpack_to_dest, fp32
// Dest). Operand tiles T0..T2 (SFPU_BCAST_T0..2): data = T0 and T2 (in place; the scalar is parked once and the
// common SFPU init runs between the two multiplies), scalar tile = T1; the fourth staged tile is filler. PACK writes
// T0 to result tile 0 and T2 to result tile 1.

#include <cstdint>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "perf.h"
#include "profiler.h"
#include "quasar_test_common.h"
#include "sfpu_stub.h"

#ifdef LLK_TRISC_UNPACK

#include "cfg_defines.h"
#include "ckernel_buf_desc.h"
#include "llk_math_common.h"
#include "llk_unpack_common.h"
#include "llk_unpack_unary_operand_to_dest.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
    const Operand& buffer_A             = params.buffer_A;
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
#endif
    static_assert(unpack_to_dest, "the scalar broadcast stages its fp32 operands with unpack_to_dest");
    static_assert(PERF_RUN_TYPE == PerfRunType::L1_TO_L1, "functional test only");

    {
        START_PERF_MEASURE("INIT")
        set_up_unpack_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::UNPACK>();
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
            ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        _llk_unpack_configure_unary_<UNPACKER_ENGINE_SEL>(static_cast<DataFormat>(formats.unpack_A_dst));
        _llk_unpack_dest_init_();
        _llk_unpack_unary_operand_to_dest_init_(ckernel::trisc::BFD_ID_UNP0);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        _llk_unpack_unary_operand_to_dest_block_(0 /*l1_tile_idx*/, 0 /*dst_tile_idx*/, TILE_CNT);
        _llk_unpack_dest_dvalid_section_done_<dest_sync>();
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_UNPACK

#ifdef LLK_TRISC_MATH

#include "cfg_defines.h"
#include "cmath_common.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_sfpu/ckernel_sfpu_bcast_scalar.h"
#include "llk_sfpu/llk_math_eltwise_binary_sfpu_macros.h"
#include "llk_sfpu_common.h"
#include "params.h"

using namespace ckernel;
using namespace ckernel::math;
using namespace ckernel::sfpu;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    static_assert(is_fp32_dest_acc_en, "the scalar broadcast is fp32 Dest only");
    constexpr std::uint32_t T0 = SFPU_BCAST_T0;
    constexpr std::uint32_t T1 = SFPU_BCAST_T1;
    constexpr std::uint32_t T2   = SFPU_BCAST_T2;
    const DataFormat math_format = static_cast<DataFormat>(formats.math);

    {
        START_PERF_MEASURE("INIT")
        set_up_unpack_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::SFPU>();
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
        _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();
        _llk_math_eltwise_sfpu_init_();
        _sfpu_bcast_scalar_init_();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        // sfpu_bcast_scalar_load(T1), then sfpu_mul_bcast_scalar<ITERATIONS>(T0 / T2, vector_mode): the
        // second tile reuses the scalar parked by the one load.
        SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(dest_sync, is_fp32_dest_acc_en, _sfpu_bcast_scalar_load_, T1, T1, T1, VectorMode::None);
        SFPU_BINARY_CALL(
            dest_sync, is_fp32_dest_acc_en, _calculate_mul_bcast_scalar_, (SFPU_BCAST_SCALAR_ITERATIONS), T0, T0, T0, VectorMode::None, SFPU_BCAST_VECTOR_MODE);
        // An SFPU init between the two multiplies, as another op's init would run in a compute kernel: the
        // common SFPU init must leave the parked LREG14 alone.
        _llk_math_eltwise_sfpu_init_();
        SFPU_BINARY_CALL(
            dest_sync, is_fp32_dest_acc_en, _calculate_mul_bcast_scalar_, (SFPU_BCAST_SCALAR_ITERATIONS), T2, T2, T2, VectorMode::None, SFPU_BCAST_VECTOR_MODE);
        _llk_math_set_dvalid_<p_cleardvalid::SFPU, dest_sync>();
        wait_sfpu_idle();
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_MATH

#ifdef LLK_TRISC_PACK

#include "cfg_defines.h"
#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
    const Operand& buffer_Res           = params.buffer_Res;
#endif
    {
        START_PERF_MEASURE("INIT")
        set_up_unpack_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
            ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(ckernel::trisc::BFD_ID_PACK0, ckernel::DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        _llk_pack_(SFPU_BCAST_T0, 0 /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
        _llk_pack_(SFPU_BCAST_T2, 1 /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
        _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
        PROFILER_SYNC();
    }
}
#endif // LLK_TRISC_PACK
