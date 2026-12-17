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

// In L1_TO_L1 the REINIT zone runs from unpack's start to pack's end, so hold pack's end until every thread has
// finished its reinit.
template <PerfRunType run_type>
inline void sync_reinit_zone()
{
#if defined(LLK_PROFILER)
    if constexpr (run_type == PerfRunType::L1_TO_L1)
    {
        llk_profiler::sync_threads();
    }
#endif
}

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_AB_matmul.h"
#include "llk_unpack_common.h"
#include "params.h"

#ifdef ARCH_BLACKHOLE
// The cells that run main's unpack, on the CB formats the JIT would give this kernel (every CB format of the kernel): a LoFi half sync kernel of
// Float16_b operands in CBs 0 and 1 whose other CBs are Bfp8_b, where main's unpack read faster than the matmul LLK's. A production kernel
// chooses its unpack with the main_unpack argument of the calls of matmul_custom.h; this test takes the cell's choice from python
// (MATMUL_CUSTOM_MAIN_UNPACK) and checks it against this rule.
template <std::size_t N>
constexpr bool matmul_custom_main_unpack_cell(const MathFidelity fidelity, const bool half_sync, const std::uint8_t (&formats)[N])
{
    if (fidelity != MathFidelity::LoFi || !half_sync || N < 3 || static_cast<DataFormat>(formats[0]) != DataFormat::Float16_b ||
        static_cast<DataFormat>(formats[1]) != DataFormat::Float16_b)
    {
        return false;
    }
    bool out = false;
    for (std::size_t i = 2; i < N; i++)
    {
        const DataFormat f = static_cast<DataFormat>(formats[i]);
        if (f != DataFormat::Invalid && f != DataFormat::Bfp8_b)
        {
            return false;
        }
        out = out || f == DataFormat::Bfp8_b;
    }
    return out;
}

static_assert(
    matmul_custom_main_unpack_cell(MATH_FIDELITY, dest_sync == ckernel::DstSync::SyncHalf, matmul_custom_cb_formats) == MATMUL_CUSTOM_MAIN_UNPACK,
    "MATMUL_CUSTOM_CB_FORMATS must mirror matmul_custom_main_unpack_cell");
#endif
#if defined(ARCH_BLACKHOLE) && MATMUL_CUSTOM_MAIN_UNPACK
#include "llk_unpack_AB_matmul_main_lib.h"
#define MATMUL_CUSTOM_UNPACK mm_main::
#define MATMUL_CUSTOM_UNPACK_ARGS
#elif defined(ARCH_BLACKHOLE)
// max_row_tiles keeps its default (the DEST capacity), as the production wrapper passes it
#define MATMUL_CUSTOM_UNPACK
#define MATMUL_CUSTOM_UNPACK_ARGS \
    0 /* kernel_broadcast_a */, 0 /* kernel_broadcast_b */, false /* auto_ttsync */, \
        get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>() /* dest_max_tiles */, false /* hoist_rows */
#else
#define MATMUL_CUSTOM_UNPACK
#define MATMUL_CUSTOM_UNPACK_ARGS
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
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
        MATMUL_CUSTOM_UNPACK _llk_unpack_AB_matmul_init_<>(
            UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM, KT_DIM, ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE);
        PROFILER_SYNC();
    }
    // Out of line so the REINIT zone cannot change register allocation of the TILE_LOOP below.
    [&]() __attribute__((noinline))
    {
        // mm_no_mop_reinit_short: SDPA re-arms the matmul per subblock after other ops ran in between.
        START_PERF_MEASURE("REINIT")
        MATMUL_CUSTOM_UNPACK _llk_unpack_AB_matmul_init_<>(
            UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM, KT_DIM, ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE);
        PROFILER_SYNC();
        sync_reinit_zone<PERF_RUN_TYPE>();
    }();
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
                    MATMUL_CUSTOM_UNPACK _llk_unpack_AB_matmul_<MATMUL_CUSTOM_UNPACK_ARGS>(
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
#include "llk_lib_math_wrappers.h"
#include "llk_math_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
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
        // without re-recording the replay/MOP.
        START_PERF_MEASURE("REINIT")
        _llk_math_matmul_reinit_no_mop_wrapper_<MATH_FIDELITY, THROTTLE_LEVEL>(UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM);
        PROFILER_SYNC();
        sync_reinit_zone<PERF_RUN_TYPE>();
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

#ifdef ARCH_BLACKHOLE
// The pack traits a production kernel gets from compute/experimental/matmul_custom.h and pack_math_context.h; the 32 bit operand and
// output traits as llk_pack_common_api.h derives them (llk_pack_in32_api, llk_pack_out32_api), checked below against the CB formats.
namespace ckernel::packer
{
template <>
struct llk_pack_matmul_api<3>
{
    static constexpr bool value = true;
};
template <>
struct llk_pack_lofi_api<1>
{
    static constexpr bool value = MATH_FIDELITY == ckernel::MathFidelity::LoFi;
};
#ifdef MATMUL_CUSTOM_IN32
template <>
struct llk_pack_in32_api<1>
{
    static constexpr bool value = true;
};
#endif
#ifdef MATMUL_CUSTOM_OUT32
template <>
struct llk_pack_out32_api<1>
{
    static constexpr bool value = true;
};
#endif
} // namespace ckernel::packer
// llk_pack_common_api.h: in32 is either operand CB being 32 bit, out32 the output CB being 32 bit; the python side passes both as defines.
static_assert(
    ckernel::packer::llk_pack_in32_api<1>::value ==
        (ckernel::packer::llk_pack_out32(matmul_custom_cb_formats[0]) || ckernel::packer::llk_pack_out32(matmul_custom_cb_formats[1])),
    "MATMUL_CUSTOM_PACK32 in32 must follow llk_pack_out32 of the operand CB formats");
static_assert(
    ckernel::packer::llk_pack_out32_api<1>::value == ckernel::packer::llk_pack_out32(matmul_custom_cb_formats[2]),
    "MATMUL_CUSTOM_PACK32 out32 must follow llk_pack_out32 of the output CB format");
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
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
        // Pack has no reinit: the empty zone lets L1_TO_L1 pair it with unpack's REINIT.
        START_PERF_MEASURE("REINIT")
        PROFILER_SYNC();
        sync_reinit_zone<PERF_RUN_TYPE>();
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
