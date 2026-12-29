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
#include "sfpu_stub.h"

using namespace ckernel;
#include "params.h" // POOL_TYPE, REDUCE_DIM, BLOCK_CT_DIM, BLOCK_RT_DIM, is_fp32_dest_acc_en

// A column or scalar reduce keeps tiles independent, so a long run is split into full Dest sections;
// a row reduce needs its whole block in Dest at once and runs as a single section.
inline std::uint32_t reduce_section_tiles(const std::uint32_t tile_cnt)
{
    if constexpr (REDUCE_DIM == ckernel::ReduceDim::REDUCE_COL || REDUCE_DIM == ckernel::ReduceDim::REDUCE_SCALAR)
    {
        return tiles_per_dest_section<dest_sync, is_fp32_dest_acc_en>(tile_cnt);
    }
    return tile_cnt;
}

// SFPU reduce on Quasar: collapse a Dest block along one axis with SUM, AVG, MAX or MIN, or a whole
// tile with PROD (REDUCE_SCALAR).
//
// Three programs in one file, one per thread:
//   T0 unpack: load every tile of buffer_A from L1 into Dest. Float32 and Float16_b go through SrcA
//              (_llk_unpack_unary_operand_ per tile) and the math thread's A2D datacopy, as the host test
//              kernel's copy_block does. Int32 goes straight to Dest with one
//              _llk_unpack_unary_operand_to_dest_block_ call: the host picks UnpackToDestEn for Int32 only.
//   T1 math:   run calculate_reduce over Dest. REDUCE_COL and REDUCE_SCALAR are called once per
//              tile, since a column or a whole-tile product sits inside one tile. REDUCE_ROW is
//              called once for the whole block, since a row spans every tile of its tile row.
//   T2 pack:   write the reduced tiles back out to buffer_Res in L1.
//
// The reduce only writes what it collapses onto - row 0 for REDUCE_COL, column 0 for REDUCE_ROW,
// element [0][0] for REDUCE_SCALAR - and leaves the rest of each tile holding leftovers. The
// Python side compares just that part.
//
// Perf run types. In L1_TO_L1 math owns each Dest section and hands it to pack through the MATH_PACK
// semaphore, as the compute API does. On the unpack-to-dest route (Int32) math also lends the section to
// the unpack-to-dest copy first. There is no SrcA/SrcB handshake on that route, so MATH_ISOLATE simply
// leaves the unpack thread idle and UNPACK_ISOLATE leaves the math thread idle. On the SrcA route the
// isolates mock the Src valids the other thread would exchange: MATH_ISOLATE sets SrcA valid,
// UNPACK_ISOLATE clears it.
//
// Isolates zero their own dest-dvalid wait mask last in INIT, so no run type inherits a chain from
// a previous kernel on the same device.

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
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
    const Operand& buffer_A             = params.buffer_A;
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
#endif
    const std::uint32_t section_tiles = reduce_section_tiles(TILE_CNT);
    const std::uint32_t num_sections  = dest_section_count(TILE_CNT, section_tiles);

    {
        START_PERF_MEASURE("INIT")

        // Where to read from: buffer_A in L1, holding unpack_A_src, with the harness's face geometry.
        // unpack_A_dst below is what it converts to on the way into Dest.
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
            ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        constexpr std::uint8_t bfd_unpack = ckernel::trisc::BFD_ID_UNP0;

        // Configure the unpacker; the tile loop pulls the whole bank in, into Dest (Int32) or SrcA (floats).
        // The SrcA route configures both unpackers, as compute_kernel_hw_startup does.
        if constexpr (!unpack_to_dest)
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
            _llk_unpack_dest_init_();
            _llk_unpack_unary_operand_to_dest_init_(bfd_unpack);
        }
        else
        {
            // One-tile MOP, as copy_init programs it; the tile loop unpacks tile by tile.
            _llk_unpack_unary_operand_init_<UNPACKER_ENGINE_SEL, false /*transpose*/, is_fp32_dest_acc_en>(bfd_unpack, DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/);
        }

        if constexpr (PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
        {
            set_up_zero_dest_dvalid_handshake_for_unpack();
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Unpack-to-dest has nothing to mock. On the SrcA route math consumes SrcA plus the dummy SrcB
            // valid the unpack MOP emits (the 32-bit A2D datacopy is ELWADD).
            if constexpr (!unpack_to_dest)
            {
                _perf_unpack_loop_set_valid<true /*set_a*/, is_fp32_dest_acc_en>(LOOP_FACTOR * TILE_CNT);
            }
        }
        else if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t pass = 0; pass < LOOP_FACTOR * num_sections; ++pass)
            {
                const std::uint32_t l1_tile_idx = (pass % num_sections) * section_tiles;
                if constexpr (unpack_to_dest)
                {
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
                    {
                        _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                    }
                    _llk_unpack_unary_operand_to_dest_block_(l1_tile_idx, 0 /*dst_tile_idx*/, section_tiles);
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
                    {
                        _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                    }
                }
                else
                {
                    for (std::uint32_t i = 0; i < section_tiles; ++i)
                    {
                        _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(l1_tile_idx + i, ckernel::DEFAULT_TENSOR_SHAPE);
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
#include "llk_sfpu/ckernel_sfpu_reduce.h"
#include "llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h"
#include "llk_sfpu_common.h"
#include "params.h"

using namespace ckernel;
using namespace ckernel::math;
using namespace ckernel::sfpu;

// The reduce bakes its SFPLOAD/SFPSTORE mode into the instruction words, so the format has to be
// known at compile time. TestConfig's compile_time_formats is what makes SFPU_IN a constant this
// kernel can pass straight to calculate_reduce as a template argument. It is the Dest format the
// SFPU reads, which on the SrcA route differs from MATH_FORMAT (the Src register format, Tf32 for Float32).
constexpr DataFormat REDUCE_DEST_FORMAT = static_cast<DataFormat>(SFPU_IN);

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
#endif
    const std::uint32_t section_tiles = reduce_section_tiles(TILE_CNT);
    const std::uint32_t num_sections  = dest_section_count(TILE_CNT, section_tiles);

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (
        PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE && unpack_to_dest))
    {
        _llk_math_pack_sync_init_<dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")

        const DataFormat math_format = static_cast<DataFormat>(formats.math);
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
        _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();

        // The SrcA route copies each tile into Dest with the A2D datacopy MOP, as copy_init programs it.
        if constexpr (!unpack_to_dest)
        {
            _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, is_fp32_dest_acc_en>(ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces));
        }
        _llk_math_eltwise_sfpu_init_();
        ckernel::sfpu::init_reduce<POOL_TYPE, REDUCE_DEST_FORMAT, is_fp32_dest_acc_en>();

        if constexpr (PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
        {
            if constexpr (!unpack_to_dest)
            {
                set_up_zero_dest_dvalid_handshake_for_math();
            }
            set_up_zero_dest_dvalid_handshake_for_sfpu();
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            if constexpr (unpack_to_dest)
            {
                // Stand-in lender: unpack takes each section's DEST bank through the loan, as in production.
                for (std::uint32_t pass = 0; pass < LOOP_FACTOR * num_sections; ++pass)
                {
                    _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    // Pack is idle, so math takes MATH_PACK back.
                    ckernel::trisc::t6_semaphore_get(ckernel::trisc::semaphore::MATH_PACK);
                }
            }
            else
            {
                // The SrcA route lends no Dest: release the SrcA valids the unpack thread posts.
                _perf_math_loop_clear_valid<true /*clear_a*/, is_fp32_dest_acc_en>(LOOP_FACTOR * TILE_CNT);
            }
        }
        else if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE)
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
                        _llk_math_eltwise_unary_datacopy_(DST_INDEX + i);
                    }
                }
                else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                }
                if constexpr (REDUCE_DIM == ckernel::ReduceDim::REDUCE_COL || REDUCE_DIM == ckernel::ReduceDim::REDUCE_SCALAR)
                {
                    // A column or a scalar PROD lives inside one tile, so each tile reduces on its own:
                    // onto its row 0 (REDUCE_COL) or its element [0][0] (REDUCE_SCALAR).
                    for (std::uint32_t tile = 0; tile < section_tiles; ++tile)
                    {
                        SFPU_UNARY_CALL(
                            dest_sync,
                            is_fp32_dest_acc_en,
                            calculate_reduce,
                            (POOL_TYPE, REDUCE_DIM, REDUCE_DEST_FORMAT, is_fp32_dest_acc_en, dest_sync),
                            DST_INDEX + tile,
                            VectorMode::RC_custom,
                            1 /*block_ct_dim: unused by the column and scalar reduces*/,
                            1 /*block_rt_dim: unused by the column and scalar reduces*/);
                    }
                }
                else
                {
                    // A row spans the whole tile row, so one call handles the entire block, walking
                    // Dest itself from the tile-0 base.
                    SFPU_UNARY_CALL(
                        dest_sync,
                        is_fp32_dest_acc_en,
                        calculate_reduce,
                        (POOL_TYPE, REDUCE_DIM, REDUCE_DEST_FORMAT, is_fp32_dest_acc_en, dest_sync),
                        DST_INDEX,
                        VectorMode::RC_custom,
                        BLOCK_CT_DIM,
                        BLOCK_RT_DIM);
                }

                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
                {
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
                if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
                {
                    // Stands in for the idle pack's release, so MATH_PACK never fills up.
                    ckernel::trisc::t6_semaphore_get(ckernel::trisc::semaphore::MATH_PACK);
                }
            }

            // Let every queue drain before this thread returns.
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
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
    const Operand& buffer_Res           = params.buffer_Res;
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
    const std::uint32_t DST_INDEX       = params.DST_INDEX;
#endif
    const std::uint32_t section_tiles = reduce_section_tiles(TILE_CNT);
    const std::uint32_t num_sections  = dest_section_count(TILE_CNT, section_tiles);

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
    {
        _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")

        // Where to write to: buffer_Res in L1, holding pack_dst, with the harness's face geometry.
        // pack_src below is the Dest-side format the packer reads.
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
            ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;

        // Configure pack engine 0 and set it up for one section of tiles.
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, ckernel::DEFAULT_TENSOR_SHAPE, section_tiles);

        if constexpr (PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
        {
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
                _llk_pack_(DST_INDEX, (pass % num_sections) * section_tiles /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
                if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
                {
                    // Stands in for the idle math's post, so the section done's SEMGET never underflows.
                    ckernel::trisc::t6_semaphore_post(ckernel::trisc::semaphore::MATH_PACK);
                }
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
                {
                    _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}
#endif
