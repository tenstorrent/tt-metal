// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "perf.h"
#include "profiler.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_AB_matmul.h"
#include "llk_unpack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    const std::uint32_t CT_DIM             = params.CT_DIM;
    const std::uint32_t RT_DIM             = params.RT_DIM;
    const std::uint32_t KT_DIM             = params.KT_DIM;
    const std::uint32_t TILE_SIZE_UNPACK_A = params.TILE_SIZE_UNPACK_A;
    const std::uint32_t TILE_SIZE_UNPACK_B = params.TILE_SIZE_UNPACK_B;
    const std::uint32_t num_faces_A        = params.num_faces_A;
    const std::uint32_t num_faces_B        = params.num_faces_B;
    const auto& buffer_A                   = params.buffer_A;
    const auto& buffer_B                   = params.buffer_B;
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src,
            formats.unpack_B_src,
            formats.unpack_A_dst,
            formats.unpack_B_dst,
            FACE_R_DIM,
            FACE_R_DIM,
            num_faces_A,
            num_faces_B,
            TILE_SIZE_UNPACK_A,
            TILE_SIZE_UNPACK_B);
        _llk_unpack_AB_matmul_init_<>(UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM, KT_DIM, ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE);
        PROFILER_SYNC();
    }
    {
        // mm_no_mop_reinit_short: SDPA re-arms the matmul per subblock after other ops ran in between.
        START_PERF_MEASURE("REINIT")
        _llk_unpack_AB_matmul_init_<>(UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM, KT_DIM, ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE);
        PROFILER_SYNC();
        // L1_TO_L1 times REINIT up to pack's zone end; hold it until every thread has finished its reinit.
#if defined(LLK_PROFILER)
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            llk_barrier::rendezvous(llk_barrier::is_action_thread());
        }
#endif
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // The mock owns the architecture-specific matmul dvalid pattern.
            _perf_unpack_matmul_mock<PERF_RUN_TYPE>(LOOP_FACTOR, RT_DIM, KT_DIM, CT_DIM);
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t j = 0; j < KT_DIM; j++)
                {
                    _llk_unpack_AB_matmul_<>(
                        L1_ADDRESS(buffer_A[0]),
                        L1_ADDRESS(buffer_B[0]),
                        j,
                        j * CT_DIM,
                        TILE_SIZE_UNPACK_A,
                        TILE_SIZE_UNPACK_B,
                        ckernel::DEFAULT_TENSOR_SHAPE,
                        ckernel::DEFAULT_TENSOR_SHAPE,
                        CT_DIM,
                        RT_DIM,
                        KT_DIM);
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "experimental/llk_math_matmul_custom_no_mop.h"
#include "llk_math_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const std::uint32_t CT_DIM      = params.CT_DIM;
    const std::uint32_t RT_DIM      = params.RT_DIM;
    const std::uint32_t KT_DIM      = params.KT_DIM;
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_math_matmul_init_no_mop_<MATH_FIDELITY, THROTTLE_LEVEL>(
            TILE_R_DIM, TILE_C_DIM, TILE_R_DIM, TILE_C_DIM, false /* partial_face */, UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM);
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        PROFILER_SYNC();
    }
    {
        // Math half of mm_no_mop_reinit_short (llk_math_matmul_reinit_no_mop): restore addrmods and counters
        // without re-recording the replay/MOP. The TILE_LOOP below runs on the reinitialized state.
        // Blackhole's LLK has no matmul_reinit_no_mop, so this copies the body of the Blackhole llk_api
        // llk_math_matmul_reinit_no_mop; keep the two in sync.
        START_PERF_MEASURE("REINIT")
#ifdef ARCH_BLACKHOLE
        matmul_configure_addrmod_reinit<MATH_FIDELITY, THROTTLE_LEVEL>(UNPACK_TRANSPOSE_FACES);
        math::reset_counters(p_setrwc::SET_ABD_F);
#else
        matmul_reinit_no_mop<MATH_FIDELITY, THROTTLE_LEVEL>(UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM);
#endif
        PROFILER_SYNC();
        // Pairs with the unpack and pack rendezvous that hold pack's REINIT end in L1_TO_L1.
#if defined(LLK_PROFILER)
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            llk_barrier::rendezvous(llk_barrier::is_action_thread());
        }
#endif
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            _perf_math_matmul_mock<PERF_RUN_TYPE>(LOOP_FACTOR, RT_DIM, KT_DIM, CT_DIM);
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_wait_for_dest_available_<dest_sync>();
                }
                for (std::uint32_t j = 0; j < KT_DIM; j++)
                {
                    _llk_math_matmul_no_mop_<MATH_FIDELITY, THROTTLE_LEVEL>(0 /* dst_index */, CT_DIM, RT_DIM);
                }
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }

    _llk_math_matmul_uninit_no_mop_();
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR    = params.LOOP_FACTOR;
    const std::uint32_t TILE_CNT       = params.TILE_CNT;
    const std::uint32_t TILE_SIZE_PACK = params.TILE_SIZE_PACK;
    const auto& buffer_Res             = params.buffer_Res;
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, TILE_SIZE_PACK);
        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(formats.pack_dst);
        _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();
        PROFILER_SYNC();
    }
    {
        // Pack has no reinit: it emits an empty REINIT zone so L1_TO_L1 can pair it with unpack, and in
        // L1_TO_L1 the rendezvous holds its end until unpack and math have finished their reinit.
        START_PERF_MEASURE("REINIT")
        PROFILER_SYNC();
#if defined(LLK_PROFILER)
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            llk_barrier::rendezvous(llk_barrier::is_action_thread());
        }
#endif
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_packer_wait_for_math_done_();
                }
                for (std::uint32_t i = 0; i < TILE_CNT; i++)
                {
                    _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(i, L1_ADDRESS(buffer_Res[i]));
                }
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
