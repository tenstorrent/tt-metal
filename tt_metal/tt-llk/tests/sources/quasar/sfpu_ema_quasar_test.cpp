// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// One EMA chain over TILE_CNT tiles via the entry. SyncFull: one Dest section for all tiles. SyncHalf:
// one section per tile, as ema_compute.cpp; MATH_TRANSPOSE_FACES adds transpose_dest between tiles.
// Perf repeats the chain LOOP_FACTOR times; the carry runs on across repeats.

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
#include "params.h" // dest_sync, MATH_TRANSPOSE_FACES

// Mirrors sfpu::EMA_OUTPUT_TILE_DELTA (static_assert on the math thread).
constexpr std::uint32_t EMA_OUT_TILE_OFFSET = 1;
constexpr std::uint32_t EMA_DST_STRIDE      = EMA_OUT_TILE_OFFSET + 1;
constexpr std::uint32_t EMA_SECTION_IN_TILE = 0;

constexpr bool EMA_TILE_PER_SECTION = (dest_sync == ckernel::DstSync::SyncHalf);
static_assert(EMA_TILE_PER_SECTION || !MATH_TRANSPOSE_FACES, "the transpose_dest interleave runs with one tile per section");

#ifdef LLK_TRISC_UNPACK

#include "cfg_defines.h"
#include "ckernel_buf_desc.h"
#include "llk_math_common.h"
#include "llk_unpack_common.h"
#include "llk_unpack_unary_operand.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR     = params.LOOP_FACTOR;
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

        if constexpr (is_fp32_dest_acc_en)
        {
            // 32-bit A2D datacopy is ELWADD, so SrcB's format must be configured too.
            _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
                static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_A_dst));
        }
        else
        {
            _llk_unpack_configure_unary_<UNPACKER_ENGINE_SEL>(static_cast<DataFormat>(formats.unpack_A_dst));
        }

        // SrcA unpack is not a dest-dvalid client; do not inherit an UNP_DEST wait mask.
        set_up_zero_dest_dvalid_handshake_for_unpack();

        _llk_unpack_unary_operand_init_<UNPACKER_ENGINE_SEL, false /*transpose*/, is_fp32_dest_acc_en>(
            bfd_unpack, ckernel::DEFAULT_TENSOR_SHAPE, EMA_TILE_PER_SECTION ? 1 : TILE_CNT /*num_tiles*/);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // One SrcA dvalid per tile (plus the dummy SrcB a 32-bit ELWADD datacopy consumes), then the
            // SrcB transpose_dest consumes.
            for (std::uint32_t i = 0; i < LOOP_FACTOR * TILE_CNT; ++i)
            {
                _perf_unpack_loop_set_valid<true /*set_a*/, is_fp32_dest_acc_en /*set_b*/>(1 /*iterations*/);
                if constexpr (MATH_TRANSPOSE_FACES)
                {
                    _perf_unpack_loop_set_valid<false /*set_a*/, true /*set_b*/>(1 /*iterations*/);
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                if constexpr (EMA_TILE_PER_SECTION)
                {
                    for (std::uint32_t t = 0; t < TILE_CNT; ++t)
                    {
                        _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(t /*l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
                        if constexpr (MATH_TRANSPOSE_FACES)
                        {
                            // transpose_dest's MOVD2B reads stall on SrcB validity.
                            _llk_unpack_set_srcB_dummy_valid_();
                        }
                    }
                }
                else
                {
                    _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(0 /*l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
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
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_math_transpose_dest.h"
#include "llk_sfpu_common.h"
#include "params.h"

// The entry reads the compute kernel's DST_SYNC_MODE / DST_ACCUM_MODE.
constexpr ckernel::DstSync DST_SYNC_MODE = dest_sync;
constexpr bool DST_ACCUM_MODE            = is_fp32_dest_acc_en;

#include "llk_sfpu/llk_math_ema_sfpu_entry.h"

using namespace ckernel;
using namespace ckernel::math;

static_assert(EMA_OUT_TILE_OFFSET == sfpu::EMA_OUTPUT_TILE_DELTA, "the test's output offset must match the entry's");

// One pass of the chain; MATH_ISOLATE runs it without the Dest handoffs to SFPU and pack.
template <bool set_dvalid>
inline void run_ema_chain(const DataFormat src_format, const std::uint32_t num_rows, const std::uint32_t tile_cnt)
{
    constexpr bool interleave_fpu = MATH_TRANSPOSE_FACES;
    if constexpr (EMA_TILE_PER_SECTION)
    {
        for (std::uint32_t t = 0; t < tile_cnt; ++t)
        {
            if constexpr (interleave_fpu)
            {
                // Datacopy and transpose_dest share bank 0's MOP, so each re-inits before running.
                // EMA's bank-1 body, weights and carry survive both: no EMA re-init.
                _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(src_format, src_format);
                _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, is_fp32_dest_acc_en>(num_rows, 1 /*num_matrices*/);
            }
            _llk_math_eltwise_unary_datacopy_(EMA_SECTION_IN_TILE);
            if constexpr (interleave_fpu)
            {
                _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, is_fp32_dest_acc_en>(src_format, src_format);
                _llk_math_transpose_dest_init_<true /*TRANSPOSE_OF_FACES*/, is_fp32_dest_acc_en>();
                _llk_math_transpose_dest_(EMA_SECTION_IN_TILE);
            }
            if constexpr (set_dvalid)
            {
                _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
            }

            llk_math_ema_sfpu_tile(EMA_SECTION_IN_TILE);
            if constexpr (set_dvalid)
            {
                _llk_math_set_dvalid_<p_cleardvalid::SFPU, dest_sync>();
            }
        }
    }
    else
    {
        for (std::uint32_t t = 0; t < tile_cnt; ++t)
        {
            _llk_math_eltwise_unary_datacopy_(EMA_DST_STRIDE * t);
        }
        if constexpr (set_dvalid)
        {
            _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
        }

        for (std::uint32_t t = 0; t < tile_cnt; ++t)
        {
            llk_math_ema_sfpu_tile(EMA_DST_STRIDE * t);
        }
        if constexpr (set_dvalid)
        {
            _llk_math_set_dvalid_<p_cleardvalid::SFPU, dest_sync>();
        }
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR     = params.LOOP_FACTOR;
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
#endif
    const DataFormat src_format  = static_cast<DataFormat>(formats.math);
    const std::uint32_t num_rows = num_faces * TEST_FACE_R_DIM;

    {
        START_PERF_MEASURE("INIT")
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);

        _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();
        _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, is_fp32_dest_acc_en>(num_rows, 1 /*num_matrices*/);

        llk_math_ema_sfpu_init();
        llk_math_ema_sfpu_load_alpha_beta(EMA_ALPHA_BITS, EMA_BETA_BITS);
        llk_math_ema_sfpu_clear_previous_output();

        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            set_up_fpu_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
            set_up_fpu_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::SFPU>();
        }
        else
        {
            // CFG wait masks persist across run types: no isolate may inherit the FPU->SFPU->PACK chain.
            set_up_zero_dest_dvalid_handshake_for_math();
            set_up_zero_dest_dvalid_handshake_for_sfpu();
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            // Mirrors the MATH_ISOLATE unpack stand-in: per tile, the datacopy sources then the transpose SrcB.
            for (std::uint32_t i = 0; i < LOOP_FACTOR * TILE_CNT; ++i)
            {
                _perf_math_loop_clear_valid<true /*clear_a*/, is_fp32_dest_acc_en /*clear_b*/>(1 /*iterations*/);
                if constexpr (MATH_TRANSPOSE_FACES)
                {
                    _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(1 /*iterations*/);
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                run_ema_chain<PERF_RUN_TYPE == PerfRunType::L1_TO_L1 /*set_dvalid*/>(src_format, num_rows, TILE_CNT);
            }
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

// One pass of the chain's outputs; PACK_ISOLATE runs it without waiting on or releasing Dest sections.
template <bool section_done>
inline void pack_ema_chain(const std::uint32_t tile_cnt)
{
    if constexpr (EMA_TILE_PER_SECTION)
    {
        for (std::uint32_t t = 0; t < tile_cnt; ++t)
        {
            _llk_pack_(EMA_SECTION_IN_TILE + EMA_OUT_TILE_OFFSET /*start_math_dest_tile_idx*/, t /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
            if constexpr (section_done)
            {
                _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
                // Drain this section's pack before releasing the next. PACK_ISOLATE has no section to
                // release, and PROFILER_SYNC drains at zone end.
                ckernel::wait_pack_idle();
            }
        }
    }
    else
    {
        for (std::uint32_t t = 0; t < tile_cnt; ++t)
        {
            _llk_pack_(EMA_DST_STRIDE * t + EMA_OUT_TILE_OFFSET /*start_math_dest_tile_idx*/, t /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
        }
        if constexpr (section_done)
        {
            _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
        }
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR     = params.LOOP_FACTOR;
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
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
        // One tile per pack: outputs are interleaved with inputs in Dest.
        _llk_pack_init_(bfd_pack, ckernel::DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/);

        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            set_up_fpu_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
        }
        else
        {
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
                pack_ema_chain<PERF_RUN_TYPE == PerfRunType::L1_TO_L1 /*section_done*/>(TILE_CNT);
            }
        }
        PROFILER_SYNC();
    }
}

#endif
