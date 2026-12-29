// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// Drives the ternary SFPU kernels addcmul, addcdiv, lerp, mac and snake_beta (SFPU_TERNARY_OPERATION) the way the
// Compute API does. buffer_A holds TILE_CNT operand triples, one Dest section each: staged into Dest tiles 0, 1 and 2,
// result over tile 0, packed into the section's tile of buffer_Res. TILE_CNT counts result tiles, so perf normalizes
// per result tile as the Wormhole/Blackhole ternary test does.
//
// The op's init runs per section, immediately before the kernel, as mac_tile_init does: mac_init's recording
// starts at replay slot 0, which the bank-0 FPU recordings (eltwise binary, matmul, reduce, transpose_dest)
// and sfpi's own replay also use. The other ops keep the same order, so the measured loop pays each op's init per tile.
//
// Two staging paths, selected by `unpack_to_dest`:
//   * unpack_to_dest=true  — UNPACK writes Dest; SFPU reads/writes Dest; PACK reads Dest.
//   * unpack_to_dest=false — UNPACK -> SrcA -> FPU datacopy -> Dest; SFPU; PACK.
//
// Perf run types: L1_TO_L1 is the functional run LOOP_FACTOR times. UNPACK_ISOLATE runs the unpack loop with a math
// stand-in that clears the source dvalids; MATH_ISOLATE runs the math loop (datacopy, init, kernel) behind an unpack
// stand-in that posts them; PACK_ISOLATE runs the pack loop alone. Only L1_TO_L1 signals Dest sections.

#include <cstdint>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "perf.h"
#include "profiler.h"
#include "quasar_test_common.h"
#include "sfpu_stub.h"

// Operand tiles per Dest section; mac's recorded body fixes them, the other ops take them as arguments.
constexpr std::uint32_t TERNARY_OPERAND_TILES = 3;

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

    {
        START_PERF_MEASURE("INIT")
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
            ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        constexpr std::uint8_t bfd_unpack = ckernel::trisc::BFD_ID_UNP0;

        if constexpr (is_fp32_dest_acc_en && !unpack_to_dest)
        {
            // If Dst is 32b and MATH uses FPU datacopy (MOVA2D → ELWADD fallback), we need both SrcA and SrcB formats configured.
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
                bfd_unpack, ckernel::DEFAULT_TENSOR_SHAPE, TERNARY_OPERAND_TILES);
        }

        // Dest-dvalid CFG after HW configure, so the wait masks are the last writes before TILE_LOOP. UNPACK is a
        // Dest client only on the to-dest path, and only when pack consumes its sections.
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 && unpack_to_dest)
        {
            set_up_unpack_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::UNPACK>();
        }
        else
        {
            // SrcA unpack is not a Dest client, and an isolate must not inherit the L1_TO_L1 chain: wait masks persist
            // across kernels on the device.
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
                // One SrcA dvalid per operand tile; Quasar's 32-bit A2D datacopy is ELWADD and also consumes the dummy
                // SrcB dvalid the unpack MOP posts.
                _perf_unpack_loop_set_valid<true /*set_a*/, is_fp32_dest_acc_en>(LOOP_FACTOR * TILE_CNT * TERNARY_OPERAND_TILES);
            }
        }
        else if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t section = 0; section < TILE_CNT; ++section)
                {
                    const std::uint32_t l1_tile_idx = section * TERNARY_OPERAND_TILES;
                    if constexpr (unpack_to_dest)
                    {
                        _llk_unpack_unary_operand_to_dest_block_(l1_tile_idx, 0 /*dst_tile_idx*/, TERNARY_OPERAND_TILES);
                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                        {
                            _llk_unpack_dest_dvalid_section_done_<dest_sync>();
                        }
                    }
                    else
                    {
                        _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(l1_tile_idx, ckernel::DEFAULT_TENSOR_SHAPE);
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
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
    const std::uint32_t DST_INDEX       = params.DST_INDEX;
#endif
    LLK_ASSERT(DST_INDEX == 0, "mac's recorded body reads tiles 0, 1, 2 and writes tile 0");
    // APPROX_MODE, VECTOR_MODE and SFPU_WHERE_OUT_TILE are where's knobs, set because these perf rows share its schema.
    static_assert(SFPU_WHERE_OUT_TILE == 0, "PACK reads the result from tile 0 of the section");

    {
        START_PERF_MEASURE("INIT")
        const DataFormat src_format = static_cast<DataFormat>(formats.math);
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);
        _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();

        if constexpr (!unpack_to_dest)
        {
            _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, is_fp32_dest_acc_en>(ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces));
        }

        // Dest-dvalid CFG after HW configure, so the wait masks are the last writes before TILE_LOOP. The chain must
        // match UNPACK exactly; on the FPU path T1 is both the datacopy producer and the SFPU producer.
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            if constexpr (unpack_to_dest)
            {
                set_up_unpack_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::SFPU>();
            }
            else
            {
                set_up_fpu_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
                set_up_fpu_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::SFPU>();
            }
        }
        else
        {
            // Wait masks persist across kernels: MATH_ISOLATE runs without a pack consumer and UNPACK_ISOLATE only
            // clears source dvalids, so neither may inherit the L1_TO_L1 chain.
            set_up_zero_dest_dvalid_handshake_for_math();
            set_up_zero_dest_dvalid_handshake_for_sfpu();
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            if constexpr (!unpack_to_dest)
            {
                _perf_math_loop_clear_valid<true /*clear_a*/, is_fp32_dest_acc_en>(LOOP_FACTOR * TILE_CNT * TERNARY_OPERAND_TILES);
            }
        }
        else if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t section = 0; section < TILE_CNT; ++section)
                {
                    if constexpr (!unpack_to_dest)
                    {
                        for (std::uint32_t i = 0; i < TERNARY_OPERAND_TILES; ++i)
                        {
                            _llk_math_eltwise_unary_datacopy_(DST_INDEX + i);
                        }
                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                        {
                            _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
                        }
                    }

                    // Init (see the header comment), then the kernel over all four faces: operands in tiles 0, 1, 2,
                    // result over tile 0.
                    test_utils::init_ternary_sfpu_operation_quasar<SFPU_TERNARY_OPERATION, is_fp32_dest_acc_en, APPROX_MODE>();
                    test_utils::call_ternary_sfpu_operation_quasar<
                        SFPU_TERNARY_OPERATION,
                        dest_sync,
                        is_fp32_dest_acc_en,
                        APPROX_MODE,
                        SFPU_ITERATIONS,
                        ckernel::trisc::DstTileShape::Tile32x32,
                        VECTOR_MODE>(
                        DST_INDEX + 0u /*src0_tile*/,
                        DST_INDEX + 1u /*src1_tile*/,
                        DST_INDEX + 2u /*src2_tile*/,
                        DST_INDEX + SFPU_WHERE_OUT_TILE /*dst_tile*/,
                        DataFormat::Float32 /*math_format*/,
                        SFPU_TERNARY_SCALAR /*value*/);

                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_set_dvalid_<p_cleardvalid::SFPU, dest_sync>();
                    }
                }
            }
            // Drain every execution unit driven by T1 before PACK takes over.
            wait_sfpu_idle();
            wait_fpu_idle();
            wait_mop_idle();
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

    {
        START_PERF_MEASURE("INIT")
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
            ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;

        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, ckernel::DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/);

        // Dest-dvalid CFG after HW configure, so the wait masks are the last writes before TILE_LOOP.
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
            // PACK_ISOLATE packs without a producer; the other isolates do not pack. None may inherit the L1_TO_L1
            // wait mask.
            set_up_zero_dest_dvalid_handshake_for_pack();
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t section = 0; section < TILE_CNT; ++section)
                {
                    _llk_pack_(DST_INDEX, section /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
                        // Drain this bank's dest-waited pack before issuing the next.
                        ckernel::wait_pack_idle();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
