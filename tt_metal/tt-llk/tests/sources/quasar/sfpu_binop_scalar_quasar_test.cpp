// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "perf.h"
#include "profiler.h"
#include "quasar_test_common.h"

#ifdef LLK_TRISC_UNPACK

#include "cfg_defines.h"
#include "ckernel_buf_desc.h"
#include "llk_math_common.h"
#include "llk_unpack_common.h"
#include "llk_unpack_unary_operand.h"
#include "llk_unpack_unary_operand_to_dest.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
    const Operand& buffer_A             = params.buffer_A;
#endif
    const std::uint32_t section_tiles = tiles_per_dest_section<dest_sync, is_fp32_dest_acc_en>(TILE_CNT);
    const std::uint32_t num_sections  = dest_section_count(TILE_CNT, section_tiles);

    {
        START_PERF_MEASURE("INIT")
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
            ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        constexpr std::uint8_t bfd_unpack = ckernel::trisc::BFD_ID_UNP0;

        if constexpr (is_fp32_dest_acc_en && !unpack_to_dest)
        {
            _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
                static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_A_dst));
        }
        else
        {
            _llk_unpack_configure_unary_<UNPACKER_ENGINE_SEL>(static_cast<DataFormat>(formats.unpack_A_dst));
        }

        if constexpr (unpack_to_dest)
        {
            // The to-dest placers carry no synchronization: the dest-dvalid handshake brackets them, and the DEST
            // bank offset reset to 0 keeps every section at DEST tile 0.
            _llk_unpack_dest_init_();
            _llk_unpack_unary_operand_to_dest_init_(bfd_unpack);
        }
        else
        {
            _llk_unpack_unary_operand_init_<UNPACKER_ENGINE_SEL, false /*transpose*/, is_fp32_dest_acc_en>(
                bfd_unpack, ckernel::DEFAULT_TENSOR_SHAPE, section_tiles);
        }

        // Program dest-dvalid CFG after HW configure so wait masks are the last
        // writes before TILE_LOOP. UNPACK is only a dest client on UNP_DEST.
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            if constexpr (unpack_to_dest)
            {
                set_up_unpack_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::UNPACK>();
            }
            else
            {
                // SrcA unpack is not a dest-dvalid client; do not inherit an
                // UNP_DEST wait mask from a prior kernel on this device.
                set_up_zero_dest_dvalid_handshake_for_unpack();
            }
        }
        else
        {
            // CFG wait masks persist across run types on the same device.
            // Isolated/congested UNPACK must not inherit the L1_TO_L1 chain.
            set_up_zero_dest_dvalid_handshake_for_unpack();
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            if constexpr (!unpack_to_dest)
            {
                // Quasar's 32-bit A2D datacopy is ELWADD and consumes SrcA
                // plus the dummy SrcB dvalid emitted by the unpack MOP.
                _perf_unpack_loop_set_valid<true /*set_a*/, is_fp32_dest_acc_en>(LOOP_FACTOR * TILE_CNT);
            }
        }
        else if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE && PERF_RUN_TYPE != PerfRunType::SFPU_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t section = 0; section < num_sections; ++section)
                {
                    const std::uint32_t l1_tile_idx = section * section_tiles;
                    if constexpr (unpack_to_dest)
                    {
                        _llk_unpack_unary_operand_to_dest_block_(l1_tile_idx, 0 /*dst_tile_idx*/, section_tiles);
                    }
                    else
                    {
                        _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(l1_tile_idx, ckernel::DEFAULT_TENSOR_SHAPE);
                    }
                    if constexpr (unpack_to_dest && PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_unpack_dest_dvalid_section_done_<dest_sync>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "cfg_defines.h"
#include "cmath_common.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "params.h"

using namespace ckernel;
using namespace ckernel::math;

// The math thread only stages the tiles in Dest (FPU datacopy); the SFPU op runs on the SFPU thread.
void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
    const std::uint32_t DST_INDEX       = params.DST_INDEX;
#endif
    const ckernel::TensorShape tensor_shape = ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces);
    const std::uint32_t section_tiles       = tiles_per_dest_section<dest_sync, is_fp32_dest_acc_en>(TILE_CNT);
    const std::uint32_t num_sections        = dest_section_count(TILE_CNT, section_tiles);

    {
        START_PERF_MEASURE("INIT")

        if constexpr (!unpack_to_dest)
        {
            const DataFormat src_format = static_cast<DataFormat>(formats.math);
            _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);
            _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, is_fp32_dest_acc_en>(tensor_shape);
        }

        // Program dest-dvalid CFG after HW configure so wait masks are the last
        // writes before TILE_LOOP. The chain must match UNPACK, SFPU and PACK exactly.
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 && !unpack_to_dest)
        {
            set_up_fpu_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        }
        else
        {
            // CFG wait masks persist across run types; MATH_ISOLATE has no pack consumer and UNPACK_ISOLATE only
            // mocks Src handshakes, so neither may inherit the FPU→SFPU→PACK chain.
            set_up_zero_dest_dvalid_handshake_for_math();
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            if constexpr (!unpack_to_dest)
            {
                _perf_math_loop_clear_valid<true /*clear_a*/, is_fp32_dest_acc_en>(LOOP_FACTOR * TILE_CNT);
            }
        }
        else if constexpr ((PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE) && !unpack_to_dest)
        {
            for (std::uint32_t pass = 0; pass < LOOP_FACTOR * num_sections; ++pass)
            {
                for (std::uint32_t i = 0; i < section_tiles; ++i)
                {
                    _llk_math_eltwise_unary_datacopy_(DST_INDEX + i);
                }
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
                }
            }
            // Drain every execution unit driven by T1 before PACK takes over.
            wait_fpu_idle();
            wait_mop_idle();
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_ISOLATE_SFPU

#include "cfg_defines.h"
#include "cmath_common.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_sfpu/ckernel_sfpu_binop_with_unary.h"
#include "llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h"
#include "llk_sfpu_common.h"
#include "params.h"

using namespace ckernel;
using namespace ckernel::math;
using namespace ckernel::sfpu;

// SFPU_BINOP_MODE 0..4 is the kernel's BINOP_MODE (ADD, SUB, MUL, DIV, RSUB). The harness adds two selectors past
// that range for the int32 kernels, which take no mode.
constexpr int ADD_INT32_MODE = 5;
constexpr int SUB_INT32_MODE = 6;

/**
 * @brief Run the scalar binop SFPU_BINOP_MODE selects on one Dest tile.
 *
 * SFPU_COMPUTE_API_KERNELS (set by the test, and by every perf id) runs the kernels the Compute API's
 * add/sub/mul/div/rsub_unary_tile and add/sub_unary_tile_int32 call by name. Without it the op runs through its Dest
 * op type, dest_op_t<op::BinopWithScalar<mode>, layout>: I32 for the int32 selectors, F32 on a 32-bit Dest and the
 * HW-implied layout on a 16-bit one.
 */
inline void call_binop_with_scalar(const std::uint32_t dst_index)
{
#ifndef SFPU_COMPUTE_API_KERNELS
    constexpr bool is_int32_mode      = SFPU_BINOP_MODE == ADD_INT32_MODE || SFPU_BINOP_MODE == SUB_INT32_MODE;
    constexpr int mode                = SFPU_BINOP_MODE == ADD_INT32_MODE ? ADD : SFPU_BINOP_MODE == SUB_INT32_MODE ? SUB : SFPU_BINOP_MODE;
    constexpr sfpi::DataLayout layout = is_int32_mode ? sfpi::DataLayout::I32 : is_fp32_dest_acc_en ? sfpi::DataLayout::F32 : sfpi::DataLayout::Default;
    dest_op_t<op::BinopWithScalar<mode>, layout, SFPU_ITERATIONS>::template run<dest_sync, is_fp32_dest_acc_en>(dst_index, VectorMode::RC, SFPU_UNARY_SCALAR);
#else
    if constexpr (SFPU_BINOP_MODE == ADD_INT32_MODE)
    {
        SFPU_UNARY_CALL(dest_sync, is_fp32_dest_acc_en, calculate_add_int32, (APPROX_MODE, SFPU_ITERATIONS), dst_index, VectorMode::RC, SFPU_UNARY_SCALAR);
    }
    else if constexpr (SFPU_BINOP_MODE == SUB_INT32_MODE)
    {
        SFPU_UNARY_CALL(dest_sync, is_fp32_dest_acc_en, calculate_sub_int32, (APPROX_MODE, SFPU_ITERATIONS), dst_index, VectorMode::RC, SFPU_UNARY_SCALAR);
    }
    else
    {
        SFPU_UNARY_CALL(
            dest_sync,
            is_fp32_dest_acc_en,
            calculate_binop_with_scalar,
            (APPROX_MODE, SFPU_BINOP_MODE, SFPU_ITERATIONS, is_fp32_dest_acc_en),
            dst_index,
            VectorMode::RC,
            SFPU_UNARY_SCALAR);
    }
#endif
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT  = params.TILE_CNT;
    const std::uint32_t DST_INDEX = params.DST_INDEX;
#endif
    const std::uint32_t section_tiles = tiles_per_dest_section<dest_sync, is_fp32_dest_acc_en>(TILE_CNT);
    const std::uint32_t num_sections  = dest_section_count(TILE_CNT, section_tiles);

    {
        START_PERF_MEASURE("INIT")

        if constexpr (unpack_to_dest)
        {
            // No FPU stage: the math thread configures nothing, so the Dest formats are set here.
            const DataFormat src_format = static_cast<DataFormat>(formats.math);
            _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);
        }
        _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();

        // The scalar binops need no init of their own: binop_with_scalar_tile_init is SFPU_UNARY_INIT(unused).
        _llk_math_eltwise_sfpu_init_();

        // Program dest-dvalid CFG after HW configure so wait masks are the last
        // writes before TILE_LOOP.
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            if constexpr (unpack_to_dest)
            {
                set_up_unpack_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::SFPU>();
            }
            else
            {
                set_up_fpu_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::SFPU>();
            }
        }
        else
        {
            // CFG wait masks persist across run types; SFPU_ISOLATE has no producer and no pack consumer.
            set_up_zero_dest_dvalid_handshake_for_sfpu();
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::SFPU_ISOLATE)
        {
            for (std::uint32_t pass = 0; pass < LOOP_FACTOR * num_sections; ++pass)
            {
                for (std::uint32_t i = 0; i < section_tiles; ++i)
                {
                    call_binop_with_scalar(DST_INDEX + i);
                }
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_set_dvalid_<p_cleardvalid::SFPU, dest_sync>();
                }
            }
            // Drain the SFPU before PACK takes over.
            wait_sfpu_idle();
        }
        PROFILER_SYNC();
    }
}

#endif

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
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
    const std::uint32_t DST_INDEX       = params.DST_INDEX;
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
    const Operand& buffer_Res           = params.buffer_Res;
#endif
    const std::uint32_t section_tiles = tiles_per_dest_section<dest_sync, is_fp32_dest_acc_en>(TILE_CNT);
    const std::uint32_t num_sections  = dest_section_count(TILE_CNT, section_tiles);

    {
        START_PERF_MEASURE("INIT")
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
            ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;

        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, ckernel::DEFAULT_TENSOR_SHAPE, section_tiles);

        // Program dest-dvalid CFG after HW configure so wait masks are the last
        // writes before TILE_LOOP.
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            // Declare the same dvalid client chain that UNPACK and MATH use.
            if constexpr (unpack_to_dest)
            {
                set_up_unpack_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
            }
            else
            {
                set_up_fpu_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
            }
        }
        else
        {
            // PACK_ISOLATE packs independently. UNPACK_ISOLATE /
            // MATH_ISOLATE do not pack. None may inherit the L1_TO_L1 wait mask.
            set_up_zero_dest_dvalid_handshake_for_pack();
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t pass = 0; pass < LOOP_FACTOR * num_sections; ++pass)
            {
                _llk_pack_(DST_INDEX, (pass % num_sections) * section_tiles /*tile index*/, ckernel::DEFAULT_TENSOR_SHAPE);
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    // Drain this bank's pack before the next: queuing all LOOP_FACTOR packs into one tensix_sync
                    // makes the TILE_LOOP ZONE_END wall-clock read return 0 on long SFPU ops.
                    ckernel::wait_pack_idle();
                }
            }
        }
        PROFILER_SYNC();
    }
}
#endif
