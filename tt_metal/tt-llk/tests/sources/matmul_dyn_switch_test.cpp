// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "counters.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

static constexpr std::uint32_t MAX_TILES_DEST = ckernel::get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, ckernel::DstTileShape::Tile32x32>();
// the operand A buffer (in0) goes through unpacker 1: both operands have one format here, so each strides by its own unpacker's tile size
#define MATMUL_TILE_SIZE_IN0 TILE_SIZE_UNPACK_A
#define MATMUL_TILE_SIZE_IN1 TILE_SIZE_UNPACK_B

// reuse direction of the block (llk_matmul_forms.h matmul_reuse_dir): the default order
constexpr std::uint32_t matmul_reuse_dir_k = 0;

// MATMUL_DYN_SECTIONS: the LOOP_FACTOR sections are a functional run on the real buffers (every section reads the stimuli and packs onto the next result
// tiles), not the perf ring
#ifdef MATMUL_DYN_SECTIONS
[[maybe_unused]] constexpr bool matmul_dyn_sections = true;
#else
[[maybe_unused]] constexpr bool matmul_dyn_sections = false;
#endif

#if defined(ARCH_BLACKHOLE) && defined(MATMUL_PHASE_ELIDE)
#include "llk_matmul_forms.h"
constexpr ckernel::MathFidelity MATMUL_FIDELITY = ckernel::matmul_phase_fidelity<MATH_FIDELITY, MATMUL_IN0_FORMAT, MATMUL_IN1_FORMAT>();
#else
constexpr ckernel::MathFidelity MATMUL_FIDELITY = MATH_FIDELITY;
#endif

#ifndef MATMUL_KEY_IN0
#define MATMUL_KEY_IN0 DataFormat::Invalid
#define MATMUL_KEY_IN1 DataFormat::Invalid
#endif
#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_AB_matmul.h"
#ifdef ARCH_BLACKHOLE
constexpr std::uint32_t matmul_max_row_tiles = get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>();
#endif
constexpr bool matmul_hoist_rows = true;
#line 38
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    const std::uint32_t TILE_SIZE_UNPACK_A = params.TILE_SIZE_UNPACK_A;
    const std::uint32_t TILE_SIZE_UNPACK_B = params.TILE_SIZE_UNPACK_B;
    const std::uint32_t num_faces_A        = params.num_faces_A;
    const std::uint32_t num_faces_B        = params.num_faces_B;

    const std::uint32_t CT_DIM        = params.CT_DIM;
    const std::uint32_t RT_DIM        = params.RT_DIM;
    const std::uint32_t KT_DIM        = params.KT_DIM;
    const bool UNPACK_TRANSPOSE_FACES = params.UNPACK_TRANSPOSE_FACES;
    const Operand& buffer_A           = params.buffer_A;
    const Operand& buffer_B           = params.buffer_B;
#endif

#ifdef ARCH_BLACKHOLE
#ifdef MATMUL_UNPACK_TTSYNC_EXCL
    constexpr std::uint32_t unpack_auto_ttsync = 2;
#elif defined(MATMUL_UNPACK_TTSYNC)
    constexpr std::uint32_t unpack_auto_ttsync = 1;
#else
    constexpr std::uint32_t unpack_auto_ttsync = 0;
#endif
    // the test chooses the 8-bit stream at compile time, as a kernel's compile-time formats do
#ifdef MATMUL_STREAM_NARROW
    constexpr bool stream_narrow = !is_fp32_dest_acc_en;
#else
    constexpr bool stream_narrow = false;
#endif
    constexpr std::uint32_t stream_z = 0;
#define MATMUL_UNPACK_INIT_TEMPLATE_ARGS 0, 0, unpack_auto_ttsync, stream_narrow, stream_z, matmul_reuse_dir_k
#define MATMUL_UNPACK_TEMPLATE_ARGS      0, 0, unpack_auto_ttsync, MAX_TILES_DEST, matmul_hoist_rows, matmul_max_row_tiles, stream_z, matmul_reuse_dir_k
#else
#define MATMUL_UNPACK_INIT_TEMPLATE_ARGS
#define MATMUL_UNPACK_TEMPLATE_ARGS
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
#line 129
        _llk_unpack_AB_matmul_init_<MATMUL_UNPACK_INIT_TEMPLATE_ARGS>(
            UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM, KT_DIM, ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            return;
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            _perf_unpack_matmul_mock<PERF_RUN_TYPE>(LOOP_FACTOR, RT_DIM, KT_DIM, CT_DIM, 1, matmul_reuse_dir_k);
            return;
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t j = 0; j < KT_DIM; j++)
                {
                    // Golden (LOOP_FACTOR==1) reads unique stimuli tiles. Perf
                    // (LOOP_FACTOR>1) programs the PERF_ADDRESS ring base with tile
                    // index 0. That only removes the caller-side offset;
                    // _llk_unpack_AB_matmul_ still MOP-strides the THCON base (A by
                    // kt per extra output row, B by 1 per extra output column). The
                    // sweep keeps that walk inside PERF_RING_TILES.
                    const bool perf_ring       = LOOP_FACTOR > 1 && !matmul_dyn_sections;
                    const std::uint32_t addr_a = perf_ring ? PERF_ADDRESS(PERF_INPUT_A, 0) : L1_ADDRESS(buffer_A[0]);
                    const std::uint32_t addr_b = perf_ring ? PERF_ADDRESS(PERF_INPUT_B, 0) : L1_ADDRESS(buffer_B[0]);
                    const std::uint32_t tile_a = perf_ring ? 0 : j;
                    const std::uint32_t tile_b = perf_ring ? 0 : j * CT_DIM;
                    const std::uint32_t last_a = tile_a + (RT_DIM - 1) * KT_DIM;
                    const std::uint32_t last_b = tile_b + CT_DIM - 1;
                    if (perf_ring)
                    {
#line 195
                        LLK_ASSERT(last_a < PERF_RING_TILES && last_b < PERF_RING_TILES, "unpack MOP walk exceeds the 16-tile PERF_ADDRESS ring");
#line 196
                    }
                    else
                    {
                        LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_A[last_a])), "unpack A real-buffer top address is outside L1");
                        LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_B[last_b])), "unpack B real-buffer top address is outside L1");
                    }
                    _llk_unpack_AB_matmul_<MATMUL_UNPACK_TEMPLATE_ARGS>(
                        addr_a,
                        addr_b,
                        tile_a,
                        tile_b,
                        MATMUL_TILE_SIZE_IN0,
                        MATMUL_TILE_SIZE_IN1,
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

#include "llk_math_common.h"
#include "llk_math_matmul.h"
#ifdef MATMUL_ROW_END_FOLD
constexpr bool matmul_row_end_fold_k = true;
#else
constexpr bool matmul_row_end_fold_k = false;
#endif
// Wormhole and Quasar _llk_math_dest_section_done_ has no next_op_sets_base or main_section_end: they take main's template arguments
#ifdef ARCH_BLACKHOLE
#define MATMUL_DEST_DONE_ARGS dest_sync, is_fp32_dest_acc_en, next_op_sets_base, false /*main_section_end*/
#else
#define MATMUL_DEST_DONE_ARGS dest_sync, is_fp32_dest_acc_en
#endif
#ifdef ARCH_BLACKHOLE
#define MATMUL_MATH_DEFAULT_ARGS MATMUL_FIDELITY, THROTTLE_LEVEL, false, true, matmul_reuse_dir_k, matmul_row_end_fold_k
#define MATMUL_MATH_DEFAULT_INIT_ARGS MATMUL_FIDELITY, THROTTLE_LEVEL, false, true, 0, false, false, matmul_reuse_dir_k, matmul_row_end_fold_k
#else
#define MATMUL_MATH_DEFAULT_ARGS MATMUL_FIDELITY, THROTTLE_LEVEL
#define MATMUL_MATH_DEFAULT_INIT_ARGS MATMUL_FIDELITY, THROTTLE_LEVEL
#endif
#if defined(ARCH_BLACKHOLE) && defined(MATMUL_ROW_MOP)
#define MATMUL_MATH_TEMPLATE_ARGS MATMUL_FIDELITY, THROTTLE_LEVEL, true
#define MATMUL_MATH_INIT_TEMPLATE_ARGS MATMUL_FIDELITY, THROTTLE_LEVEL, true
#else
#define MATMUL_MATH_TEMPLATE_ARGS MATMUL_MATH_DEFAULT_ARGS
#define MATMUL_MATH_INIT_TEMPLATE_ARGS MATMUL_MATH_DEFAULT_INIT_ARGS
#endif

// Dynamic throttle switch: even k steps run the form of the init, odd ones the throttled tile MOP; MATMUL_DYN_SWITCH re-inits through
// _llk_math_matmul_init_switch_, without it every change runs the full init
#ifdef MATMUL_DYN_SWITCH
#define DYN_REINIT _llk_math_matmul_init_switch_
#else
#define DYN_REINIT _llk_math_matmul_init_
#endif
#ifdef MATMUL_ROW_MOP
#define DYN_INIT_ARGS MATMUL_FIDELITY, THROTTLE_LEVEL, true /*row_mop*/, false /*tile_mop*/, 0, false, false, 0, false
#else
#define DYN_INIT_ARGS MATMUL_MATH_INIT_TEMPLATE_ARGS
#endif
// throttle level of the odd steps, which run the throttled tile MOP
constexpr int DYN_THROTTLE = 5;
#define DYN_TINIT_ARGS MATMUL_FIDELITY, DYN_THROTTLE, false /*row_mop*/, true /*tile_mop*/, 0, false, false, matmul_reuse_dir_k, false
#define DYN_TCALL_ARGS MATMUL_FIDELITY, DYN_THROTTLE, false /*row_mop*/, true /*tile_mop*/, matmul_reuse_dir_k
static std::uint32_t dyn_status = 0;
#define DYN_MATMUL(j)                                                                                                                             \
    do                                                                                                                                            \
    {                                                                                                                                             \
        if ((j) & 1)                                                                                                                              \
        {                                                                                                                                         \
            if (dyn_status != 1)                                                                                                                  \
            {                                                                                                                                     \
                DYN_REINIT<DYN_TINIT_ARGS>(ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE, UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM); \
                dyn_status = 1;                                                                                                                   \
            }                                                                                                                                     \
            _llk_math_matmul_<DYN_TCALL_ARGS>(0 /* dest_index */, CT_DIM, RT_DIM);                                                                                 \
        }                                                                                                                                         \
        else                                                                                                                                      \
        {                                                                                                                                         \
            if (dyn_status != 0)                                                                                                                  \
            {                                                                                                                                     \
                DYN_REINIT<DYN_INIT_ARGS>(ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE, UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM);  \
                dyn_status = 0;                                                                                                                   \
            }                                                                                                                                     \
            _llk_math_matmul_<MATMUL_MATH_TEMPLATE_ARGS>(0 /* dest_index */, CT_DIM, RT_DIM);                                                                      \
        }                                                                                                                                         \
    } while (0)

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR   = params.LOOP_FACTOR;
    const std::uint32_t CT_DIM        = params.CT_DIM;
    const std::uint32_t RT_DIM        = params.RT_DIM;
    const std::uint32_t KT_DIM        = params.KT_DIM;
    const bool UNPACK_TRANSPOSE_FACES = params.UNPACK_TRANSPOSE_FACES;
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        _llk_math_matmul_init_<MATMUL_MATH_INIT_TEMPLATE_ARGS>(
            ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE, UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM);
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            _perf_math_matmul_mock<PERF_RUN_TYPE>(LOOP_FACTOR, RT_DIM, KT_DIM, CT_DIM, 1, matmul_reuse_dir_k);
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                LLK_ASSERT(
                    (get_dest_max_matmul_tiles(0, CT_DIM, RT_DIM) < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                    "Block tile index exceeds maximum destination tiles for matmul");

                for (std::uint32_t j = 0; j < KT_DIM; j++)
                {
                    _llk_math_matmul_<MATMUL_MATH_TEMPLATE_ARGS>(/* dest_index */ 0, CT_DIM, RT_DIM);
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                LLK_ASSERT(
                    (get_dest_max_matmul_tiles(0, CT_DIM, RT_DIM) < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                    "Block tile index exceeds maximum destination tiles for matmul");

                _llk_math_wait_for_dest_available_<dest_sync>();
                for (std::uint32_t j = 0; j < KT_DIM; j++)
                {
                    DYN_MATMUL(j);
                }
#ifdef MATMUL_NEXT_OP_BASE
                    // the test forces the flag (0 or 1) whatever the DEST width, to run both section ends
                    [[maybe_unused]] constexpr bool next_op_sets_base = MATMUL_NEXT_OP_BASE != 0;
#else
                    [[maybe_unused]] constexpr bool next_op_sets_base = !is_fp32_dest_acc_en;
#endif
                _llk_math_dest_section_done_<MATMUL_DEST_DONE_ARGS>();
            }
        }
        PROFILER_SYNC();
    }

    _llk_math_matmul_uninit_();
}

#endif

#ifdef LLK_TRISC_PACK
#line 264

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"

#line 271


void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR    = params.LOOP_FACTOR;
    const std::uint32_t TILE_SIZE_PACK = params.TILE_SIZE_PACK;
    const std::uint32_t CT_DIM         = params.CT_DIM;
    const std::uint32_t RT_DIM         = params.RT_DIM;
    const Operand& buffer_Res          = params.buffer_Res;
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, TILE_SIZE_PACK);
        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(formats.pack_dst);
        _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            return;
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t tile = 0; tile < CT_DIM * RT_DIM; tile++)
                {
                    const std::uint32_t tile_index = tile % MAX_TILES_DEST;
                    LLK_ASSERT(
                        (tile_index < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                        "Block tile index exceeds maximum destination tiles for matmul");
                    _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(tile_index, PERF_ADDRESS(PERF_OUTPUT, tile_index));
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                _llk_packer_wait_for_math_done_();
                // Pack dest occupancy (RT×CT).
                for (std::uint32_t i = 0; i < CT_DIM * RT_DIM; i++)
                {
                    LLK_ASSERT((i < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()), "i exceeds max dest tiles");
                    // Golden packs unique result tiles. Perf K=32 dest-fill Float32
                    // places buffer_Res past L1; use the PERF_ADDRESS ring like matmul_perf.
                    // the sections of MATMUL_DYN_SECTIONS pack onto the next result tiles of the real buffer
                    const std::uint32_t res_tile = matmul_dyn_sections ? loop * CT_DIM * RT_DIM + i : i;
                    const std::uint32_t addr     = LOOP_FACTOR > 1 && !matmul_dyn_sections ? PERF_ADDRESS(PERF_OUTPUT, i) : L1_ADDRESS(buffer_Res[res_tile]);
                    if (LOOP_FACTOR == 1 || matmul_dyn_sections)
                    {
                        LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_Res[res_tile])), "pack result real-buffer address is outside L1");
                    }
                    _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(i, addr);
                }
                _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
            }
        }
        PROFILER_SYNC();
    }
}

#endif
