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

// Must stay last: build.h uses types declared above.
#include "params.h"

// ema_tile writes its result to dst + EMA_OUTPUT_TILE_DELTA (1), so each Ema input tile takes two Dest tiles and the
// output tile is the one packed.
constexpr bool EMA_LAYOUT               = (SFPU_UNARY_OPERATION == SfpuType::ema);
constexpr std::uint32_t DST_TILE_STRIDE = EMA_LAYOUT ? 2 : 1;
constexpr std::uint32_t OUT_TILE_OFFSET = EMA_LAYOUT ? 1 : 0;

#ifdef LLK_TRISC_UNPACK

#include "cfg_defines.h"
#include "ckernel_buf_desc.h"
#include "llk_dest_borrow.h"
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
    const std::uint32_t section_tiles       = tiles_per_dest_section<dest_sync, is_fp32_dest_acc_en>(TILE_CNT * DST_TILE_STRIDE) / DST_TILE_STRIDE;
    const std::uint32_t num_sections        = dest_section_count(TILE_CNT, section_tiles);
    const ckernel::TensorShape tensor_shape = ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces);

    {
        START_PERF_MEASURE("INIT")
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        constexpr std::uint8_t bfd_unpack = ckernel::trisc::BFD_ID_UNP0;

        // compute_kernel_hw_startup configures both unpackers; copy_init then inits a one-tile unpack.
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
            static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_A_dst));

        if constexpr (unpack_to_dest)
        {
            // The to-dest placers carry no synchronization: in L1_TO_L1 a Dest loan from math brackets them and
            // sets the section base, so every section starts at DEST tile 0.
            _llk_unpack_dest_init_();
            _llk_unpack_unary_operand_to_dest_init_(bfd_unpack, tensor_shape);
        }
        else
        {
            _llk_unpack_unary_operand_init_<UNPACKER_ENGINE_SEL, false /*transpose*/, is_fp32_dest_acc_en>(bfd_unpack, tensor_shape, 1 /*num_tiles*/);
        }

        if constexpr (PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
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
                    if constexpr (unpack_to_dest && PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                    }
                    // copy_tile unpacks one tile per call.
                    for (std::uint32_t tile = 0; tile < section_tiles; ++tile)
                    {
                        if constexpr (unpack_to_dest)
                        {
                            _llk_unpack_unary_operand_to_dest_tile_(l1_tile_idx + tile, DST_TILE_STRIDE * tile /*dst_tile_idx*/, tensor_shape);
                        }
                        else
                        {
                            _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(l1_tile_idx + tile, tensor_shape);
                        }
                    }
                    if constexpr (unpack_to_dest && PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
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
#include "llk_dest_borrow.h"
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
    const std::uint32_t section_tiles       = tiles_per_dest_section<dest_sync, is_fp32_dest_acc_en>(TILE_CNT * DST_TILE_STRIDE) / DST_TILE_STRIDE;
    const std::uint32_t num_sections        = dest_section_count(TILE_CNT, section_tiles);
    constexpr bool sfpu_pass                = !test_utils::is_unary_sfpu_no_op(SFPU_UNARY_OPERATION, TYPECAST_IN_FORMAT, TYPECAST_OUT_FORMAT);

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        _llk_math_pack_sync_init_<dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")

        if constexpr (!unpack_to_dest)
        {
            const DataFormat src_format = static_cast<DataFormat>(formats.math);
            _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);
            // copy_init's datacopy init: the ALU config, then the datacopy MOP.
            _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(src_format, src_format);
            _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, is_fp32_dest_acc_en>(tensor_shape);
        }

        if constexpr (PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
        {
            // CFG wait masks persist across run types. MATH_ISOLATE runs without
            // a pack consumer; UNPACK_ISOLATE only mocks Src
            // handshakes. Neither may inherit the FPU→SFPU→PACK chain.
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
        else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE && !unpack_to_dest))
        {
            for (std::uint32_t pass = 0; pass < LOOP_FACTOR * num_sections; ++pass)
            {
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_wait_for_dest_available_();
                }
                if constexpr (!unpack_to_dest)
                {
                    for (std::uint32_t i = 0; i < section_tiles; ++i)
                    {
                        _llk_math_eltwise_unary_datacopy_(DST_INDEX + DST_TILE_STRIDE * i);
                    }
                }
                else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                }
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    if constexpr (sfpu_pass)
                    {
                        // The SFPU op runs on the SFPU thread: lend it the section.
                        _llk_tile_regs_borrow_<DstClient::MATH, DstClient::SFPU>();
                        _llk_tile_regs_return_<DstClient::MATH, DstClient::SFPU>();
                    }
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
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
#include "llk_dest_borrow.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_sfpu.h"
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
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT  = params.TILE_CNT;
    const std::uint32_t DST_INDEX = params.DST_INDEX;
    const Operand& buffer_B       = params.buffer_B;
#endif
    const std::uint32_t section_tiles = tiles_per_dest_section<dest_sync, is_fp32_dest_acc_en>(TILE_CNT * DST_TILE_STRIDE) / DST_TILE_STRIDE;
    const std::uint32_t num_sections  = dest_section_count(TILE_CNT, section_tiles);
    constexpr bool sfpu_pass          = !test_utils::is_unary_sfpu_no_op(SFPU_UNARY_OPERATION, TYPECAST_IN_FORMAT, TYPECAST_OUT_FORMAT);

    const DataFormat sfpu_in_format = static_cast<DataFormat>(formats.sfpu_src);

    {
        START_PERF_MEASURE("INIT")

        if constexpr (unpack_to_dest)
        {
            // No FPU stage: the math thread configures nothing, so the Dest formats are set here.
            const DataFormat src_format = static_cast<DataFormat>(formats.math);
            _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);
            // copy_init's datacopy init without the MOP: the ALU config.
            _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(src_format, src_format);
        }

        _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();

        if constexpr (sfpu_pass)
        {
            if constexpr (!test_utils::unary_sfpu_init_runs_sfpu_init(SFPU_UNARY_OPERATION))
            {
                _llk_math_eltwise_sfpu_init_();
            }
            test_utils::init_unary_sfpu_operation_quasar<SFPU_UNARY_OPERATION, is_fp32_dest_acc_en, APPROX_MODE, OUT_TILE_OFFSET>();
        }

        if constexpr (PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
        {
            // CFG wait masks persist across run types: SFPU_ISOLATE runs without a producer or a pack consumer.
            set_up_zero_dest_dvalid_handshake_for_sfpu();
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr ((PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::SFPU_ISOLATE) && sfpu_pass)
        {
            for (std::uint32_t pass = 0; pass < LOOP_FACTOR * num_sections; ++pass)
            {
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    // The math thread owns the Dest section and lends it for the op.
                    _llk_tile_regs_borrow_<DstClient::MATH, DstClient::SFPU>();
                }
                for (std::uint32_t i = 0; i < section_tiles; ++i)
                {
                    if constexpr (SFPU_UNARY_OPERATION == SfpuType::reshuffle_rows)
                    {
                        // (input, accumulator) tile pairs; the kernel skips a 16-byte header before the mask.
                        if (i % 2 == 0)
                        {
                            test_utils::call_unary_sfpu_operation_quasar<SFPU_UNARY_OPERATION, dest_sync, is_fp32_dest_acc_en, APPROX_MODE>(
                                DST_INDEX + DST_TILE_STRIDE * i /*dst_index*/,
                                sfpu_in_format,
                                true /*first*/,
                                5.0f /*fill_const_value*/,
                                buffer_B[0] - RESHUFFLE_MASK_HEADER_BYTES /*idx_addr*/);
                        }
                    }
                    else
                    {
                        test_utils::call_unary_sfpu_operation_quasar<
                            SFPU_UNARY_OPERATION,
                            dest_sync,
                            is_fp32_dest_acc_en,
                            APPROX_MODE,
                            SFPU_TEST_ITERATIONS,
                            TYPECAST_IN_FORMAT,
                            TYPECAST_OUT_FORMAT>(DST_INDEX + DST_TILE_STRIDE * i, sfpu_in_format);
                    }
                }
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::SFPU>();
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
    const std::uint32_t section_tiles = tiles_per_dest_section<dest_sync, is_fp32_dest_acc_en>(TILE_CNT * DST_TILE_STRIDE) / DST_TILE_STRIDE;
    const std::uint32_t num_sections  = dest_section_count(TILE_CNT, section_tiles);

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
            ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;

        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, ckernel::DEFAULT_TENSOR_SHAPE, EMA_LAYOUT ? 1 : section_tiles);

        if constexpr (PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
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
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_packer_wait_for_math_done_();
                }
                if constexpr (EMA_LAYOUT)
                {
                    // Outputs sit between the inputs in Dest, so one tile per pack.
                    for (std::uint32_t i = 0; i < section_tiles; ++i)
                    {
                        _llk_pack_(
                            DST_INDEX + DST_TILE_STRIDE * i + OUT_TILE_OFFSET,
                            (pass % num_sections) * section_tiles + i /*tile index*/,
                            ckernel::DEFAULT_TENSOR_SHAPE);
                    }
                }
                else
                {
                    _llk_pack_(DST_INDEX, (pass % num_sections) * section_tiles /*tile index*/, ckernel::DEFAULT_TENSOR_SHAPE);
                }
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}
#endif
