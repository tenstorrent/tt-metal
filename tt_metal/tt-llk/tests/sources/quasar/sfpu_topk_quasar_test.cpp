// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// TopK SFPU Test for Quasar Architecture
//
// Implements the bitonic merge-based iterative topk algorithm using Quasar LLK APIs.
// See tests/sources/topk_test.cpp for the full algorithm description.

#include <cstdint>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "perf.h"
#include "profiler.h"
#include "sfpu_stub.h"

// ============================================================================
// Stage Definitions
// ============================================================================

enum class Stage : int
{
    Values  = 0,
    Indices = 1
};

constexpr int NUM_STAGES                  = 2;
constexpr int NUM_TILES_PER_STAGE         = 2;
constexpr std::uint32_t TOPK_INDEX_FORMAT = ckernel::to_underlying(DataFormat::Int16);

// In iterations >= 1 the unpacker re-reads tiles from buffer_A that the packer wrote
// back during the previous iteration. The math<->pack dest semaphore orders Dest, not
// L1, so without a second semaphore the unpack thread runs ahead and reads stale tiles
// (the same race as tt-llk issue #1344 on BH). trisc::semaphore::PACK_UNPACK_L1 is the
// semaphore reserved for exactly this; see llk_sync.h for the _llk_sync_* wrappers.

// ============================================================================
// UNPACK TRISC
// ============================================================================

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "llk_math_common.h"
#include "llk_sync.h"
#include "llk_unpack_common.h"
#include "llk_unpack_unary_operand.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t FULL_RT_DIM = params.FULL_RT_DIM;
    const std::uint32_t FULL_CT_DIM = params.FULL_CT_DIM;
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const Operand& buffer_A         = params.buffer_A;
#endif
    const int NUM_TOPK_PIPELINE_EXECUTIONS = FULL_RT_DIM;
    const int NUM_VALUE_TILES_PER_ROW      = FULL_CT_DIM / NUM_STAGES;

    const std::uint32_t unpack_src_data_types[NUM_STAGES] = {formats.unpack_A_src, TOPK_INDEX_FORMAT};
    const std::uint32_t unpack_dst_data_types[NUM_STAGES] = {formats.unpack_A_dst, TOPK_INDEX_FORMAT};

    {
        START_PERF_MEASURE("INIT")
        // Dvalid setup: FPU -> SFPU -> PACK
        set_up_dest_dvalid_per_thread<dest_dvalid_client::UNPACK>({dest_dvalid_client::FPU, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});
        PROFILER_SYNC();
    }
    START_PERF_MEASURE("TILE_LOOP")
    for (std::uint32_t pass = 0; pass < LOOP_FACTOR; ++pass)
    {
        // The L1 base is stable; tile offsets are passed to execute.
        // Keep unpack configuration per stage because values use
        // formats.unpack_A_* while indices use TOPK_INDEX_FORMAT
        // (Quasar Int16 transport for the uint16 index payload).
        for (int current_tile_row = 0; current_tile_row < NUM_TOPK_PIPELINE_EXECUTIONS; ++current_tile_row)
        {
            const int tile_row_offset = current_tile_row * FULL_CT_DIM;

            for (std::uint32_t current_iteration = 0; current_iteration < TOPK_NUM_ITERATIONS; ++current_iteration)
            {
                const int distance         = (1 << current_iteration);
                const int num_pairs        = (NUM_VALUE_TILES_PER_ROW / (distance * NUM_TILES_PER_STAGE));
                const bool first_iteration = (current_iteration == 0);

                for (int current_tile_pair_idx = 0; current_tile_pair_idx < num_pairs; ++current_tile_pair_idx)
                {
                    const int tile_pair_offset = current_tile_pair_idx * (distance * NUM_TILES_PER_STAGE);

                    if (!first_iteration)
                    {
                        // Each source tile of this pair was packed back to buffer_A by one
                        // pair of the previous iteration; pack posts PACK_UNPACK_L1 once per
                        // pair. Consume two posts before issuing any UNPACR for this pair.
                        // STALL_SYNC holds the SEMGET, STALL_UNPACK/TDMA hold the unpackers.
                        for (int t = 0; t < NUM_TILES_PER_STAGE; ++t)
                        {
                            _llk_sync_wait_<
                                ckernel::p_stall::STALL_SYNC | ckernel::p_stall::STALL_UNPACK | ckernel::p_stall::STALL_TDMA,
                                ckernel::p_stall::STALL_ON_ZERO>(ckernel::trisc::semaphore::PACK_UNPACK_L1);
                            _llk_sync_get_(ckernel::trisc::semaphore::PACK_UNPACK_L1);
                        }
                    }

                    for (Stage stage : {Stage::Values, Stage::Indices})
                    {
                        const int stage_index                 = to_underlying(stage);
                        const std::uint32_t unpack_src_format = unpack_src_data_types[stage_index];
                        const std::uint32_t unpack_dst_format = unpack_dst_data_types[stage_index];

                        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(ckernel::DEFAULT_TENSOR_SHAPE, L1_ADDRESS(buffer_A[0]), unpack_src_format);
                        constexpr std::uint8_t bfd_unpack = ckernel::trisc::BFD_ID_UNP0;
                        _llk_unpack_configure_unary_<p_unpacr::UNP_A>(static_cast<DataFormat>(unpack_dst_format));

                        if (first_iteration)
                        {
                            _llk_unpack_unary_operand_init_<p_unpacr::UNP_A, true /*transpose*/, is_fp32_dest_acc_en>(
                                bfd_unpack, ckernel::DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/);
                        }
                        else
                        {
                            _llk_unpack_unary_operand_init_<p_unpacr::UNP_A, false /*transpose*/, is_fp32_dest_acc_en>(
                                bfd_unpack, ckernel::DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/);
                        }

                        const int first_tile_index  = tile_row_offset + stage_index * NUM_VALUE_TILES_PER_ROW + tile_pair_offset;
                        const int second_tile_index = first_tile_index + distance;
                        _llk_unpack_unary_operand_<p_unpacr::UNP_A>(first_tile_index, ckernel::DEFAULT_TENSOR_SHAPE);
                        _llk_unpack_unary_operand_<p_unpacr::UNP_A>(second_tile_index, ckernel::DEFAULT_TENSOR_SHAPE);

                    } // Stage loop.
                } // Pipeline loop.
            } // Iteration loop.
        } // current_tile_row loop.
    } // LOOP_FACTOR pass.
    PROFILER_SYNC();
}

#endif // LLK_TRISC_UNPACK

// ============================================================================
// MATH TRISC
// ============================================================================

#ifdef LLK_TRISC_MATH

#include "cfg_defines.h"
#include "ckernel_sfpu.h"
#include "cmath_common.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_sfpu/ckernel_sfpu_topk.h"
#include "llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h"
#include "llk_sfpu_common.h"
#include "params.h"

using namespace ckernel;
using namespace ckernel::math;
using namespace ckernel::sfpu;

// The pipeline feeds back through L1: pack posts PACK_UNPACK_L1 and unpack waits on it, so an
// isolate that drops one of those threads deadlocks instead of measuring. The math ELF is built
// for every run type, so asserting here fails the build of any variant that asks for one.
static_assert(PERF_RUN_TYPE == PerfRunType::L1_TO_L1, "the Quasar TopK test only implements L1_TO_L1");

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t FULL_RT_DIM = params.FULL_RT_DIM;
    const std::uint32_t FULL_CT_DIM = params.FULL_CT_DIM;
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
#endif
    const int NUM_TOPK_PIPELINE_EXECUTIONS = FULL_RT_DIM;
    const int NUM_VALUE_TILES_PER_ROW      = FULL_CT_DIM / NUM_STAGES;

    constexpr bool APPROX             = false;
    constexpr std::uint32_t dst_index = 0;
    const int end_phase               = TOPK_LOGK - 1;

    const std::uint32_t math_data_types[NUM_STAGES] = {formats.math, TOPK_INDEX_FORMAT};
    // The index datacopy intentionally leaves ALU_FORMAT_SPEC_REG set to Int16.
    // Restore the value format before the SFPU network; the TopK value
    // SFPLOAD/SFPSTORE paths also use explicit FP16B as a guard.
    const DataFormat value_math_format = static_cast<DataFormat>(formats.math);

    {
        START_PERF_MEASURE("INIT")
        // Dest dvalid sync chain: FPU (datacopy) -> SFPU (topk) -> PACK. Math thread owns
        // both the FPU and SFPU clients.
        set_up_dest_dvalid_per_thread<dest_dvalid_client::FPU>({dest_dvalid_client::FPU, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});
        set_up_dest_dvalid_per_thread<dest_dvalid_client::SFPU>({dest_dvalid_client::FPU, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});

        // Initialize topk SFPU: base init, ADDR_MOD_6, and the index-tracking LaneConfig bit.
        SFPU_UNARY_INIT_FN(topk_local_sort, sfpu::topk_init, (APPROX));

        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(value_math_format, value_math_format);
        _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();
        PROFILER_SYNC();
    }
    START_PERF_MEASURE("TILE_LOOP")
    for (std::uint32_t pass = 0; pass < LOOP_FACTOR; ++pass)
    {
        for (int current_tile_row = 0; current_tile_row < NUM_TOPK_PIPELINE_EXECUTIONS; ++current_tile_row)
        {
            for (std::uint32_t current_iteration = 0; current_iteration < TOPK_NUM_ITERATIONS; ++current_iteration)
            {
                const int distance    = (1 << current_iteration);
                const int num_pairs   = (NUM_VALUE_TILES_PER_ROW / (distance * NUM_TILES_PER_STAGE));
                const bool last_iter  = (current_iteration == (TOPK_NUM_ITERATIONS - 1));
                const bool first_iter = (current_iteration == 0);

                for (int current_tile_pair_idx = 0; current_tile_pair_idx < num_pairs; ++current_tile_pair_idx)
                {
                    // The datacopy addrmod/MOP depend only on the constant row count, not on
                    // the per-stage format, so configure once per pair. The SFPU topk ops below may
                    // reprogram bank0, so this stays inside the pipeline loop.
                    _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, is_fp32_dest_acc_en>(4 * FACE_R_DIM /*num_rows_per_matrix*/, 1 /*num_matrices*/);

                    for (Stage stage : {Stage::Values, Stage::Indices})
                    {
                        const int stage_index        = static_cast<int>(stage);
                        const DataFormat math_format = static_cast<DataFormat>(math_data_types[stage_index]);

                        _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(math_format, math_format);

                        const int first_tile_in_pair_idx  = stage_index * NUM_TILES_PER_STAGE;
                        const int second_tile_in_pair_idx = first_tile_in_pair_idx + 1;

                        _llk_math_eltwise_unary_datacopy_(first_tile_in_pair_idx);
                        _llk_math_eltwise_unary_datacopy_(second_tile_in_pair_idx);
                    }

                    // All 4 tiles are in dest: release the FPU dvalid to the SFPU client.
                    _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();

                    _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(value_math_format, value_math_format);

                    // Run the topk stages. RC_custom issues one SFPU call per tile (no per-face walk).
                    if (first_iter)
                    {
                        // The local sort as one call, or as two split at TOPK_SPLIT_PHASE: phases
                        // [0, TOPK_SPLIT_PHASE) then [TOPK_SPLIT_PHASE, end_phase]. K is 32 here,
                        // so one call always asks for phases 0..4 and calculate_bitonic_topk_phases_steps
                        // always runs its full fused phase 0..3 body; splitting is the only way the
                        // sweep reaches the other two. The first call ends early, as the DeepSeek
                        // grouped gate does when it passes log_topk_groups as i_end_phase. The
                        // second resumes at a non-zero i_start_phase, which the topk_local_sort API
                        // takes but no in-tree caller passes today.
                        //
                        // The result must not depend on the split: the phases of a (face, col)
                        // sub-region stay in order either way, and sub-regions are independent, so
                        // the sweep checks the split runs against the same golden as the unsplit one.
                        static_assert(TOPK_SPLIT_PHASE2 == 0, "the Quasar TopK test implements a single split");
                        static_assert(
                            TOPK_SPLIT_PHASE == 0 || !TOPK_SPLIT_REINIT,
                            "Quasar records no replay windows, so a re-init between the split calls has nothing to rebuild");

                        const auto local_sort = [&](const int sort_end_phase, const int sort_start_phase)
                        {
                            SFPU_UNARY_CALL(
                                dest_sync,
                                is_fp32_dest_acc_en,
                                calculate_bitonic_topk_phases_steps,
                                (APPROX, is_fp32_dest_acc_en, TOPK_STABLE_SORT),
                                dst_index,
                                VectorMode::RC_custom,
                                TOPK_SORT_DIRECTION,
                                sort_end_phase,
                                sort_start_phase,
                                0 /*end_step*/,
                                0 /*start_step*/);
                        };

                        if constexpr (TOPK_SPLIT_PHASE > 0)
                        {
                            local_sort(TOPK_SPLIT_PHASE - 1, 0 /*start_phase*/);
                            local_sort(end_phase, TOPK_SPLIT_PHASE /*start_phase*/);
                        }
                        else
                        {
                            local_sort(end_phase, 0 /*start_phase*/);
                        }
                    }
                    else
                    {
                        SFPU_UNARY_CALL(
                            dest_sync,
                            is_fp32_dest_acc_en,
                            calculate_bitonic_topk_rebuild,
                            (APPROX, is_fp32_dest_acc_en, TOPK_STABLE_SORT),
                            dst_index,
                            VectorMode::RC_custom,
                            TOPK_SORT_DIRECTION,
                            current_iteration,
                            TOPK_K,
                            TOPK_LOGK,
                            0 /* skip_second */);
                    }

                    // Always merge
                    SFPU_UNARY_CALL(
                        dest_sync,
                        is_fp32_dest_acc_en,
                        calculate_bitonic_topk_merge,
                        (APPROX, is_fp32_dest_acc_en, TOPK_SORT_DIRECTION, TOPK_STABLE_SORT),
                        dst_index,
                        VectorMode::RC_custom,
                        current_iteration,
                        TOPK_K);

                    // Final iteration: extra rebuild
                    if (last_iter)
                    {
                        SFPU_UNARY_CALL(
                            dest_sync,
                            is_fp32_dest_acc_en,
                            calculate_bitonic_topk_rebuild,
                            (APPROX, is_fp32_dest_acc_en, TOPK_STABLE_SORT),
                            dst_index,
                            VectorMode::RC_custom,
                            TOPK_SORT_DIRECTION,
                            current_iteration,
                            TOPK_K,
                            TOPK_LOGK,
                            1 /* skip_second */);
                    }

                    // Release the SFPU dvalid to the PACK client.
                    wait_sfpu_idle();
                    _llk_math_set_dvalid_<p_cleardvalid::SFPU, dest_sync>();
                } // Pipeline loop.
            } // Iteration loop.
        } // current_tile_row loop.
    } // LOOP_FACTOR pass.
    PROFILER_SYNC();
}

#endif // LLK_TRISC_MATH

// ============================================================================
// PACK TRISC
// ============================================================================

#ifdef LLK_TRISC_PACK

#include "cfg_defines.h"
#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#include "llk_sync.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t FULL_RT_DIM = params.FULL_RT_DIM;
    const std::uint32_t FULL_CT_DIM = params.FULL_CT_DIM;
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const Operand& buffer_A         = params.buffer_A;
    const Operand& buffer_Res       = params.buffer_Res;
#endif
    const int NUM_TOPK_PIPELINE_EXECUTIONS       = FULL_RT_DIM;
    const int NUM_VALUE_TILES_PER_ROW            = FULL_CT_DIM / NUM_STAGES;
    const int NUM_TILES_IN_RESULT_BUFFER_PER_ROW = (TOPK_K / ckernel::trisc::TILE_C_DIM) * NUM_STAGES;

    {
        START_PERF_MEASURE("INIT")
        // Dest dvalid sync chain: FPU (datacopy) -> SFPU (topk) -> PACK.
        set_up_dest_dvalid_per_thread<dest_dvalid_client::PACK>({dest_dvalid_client::FPU, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});

        // Max pending posts = pairs in one iteration (<= 8 for [32,1024]); 15 is the HW max.
        _llk_sync_init_(ckernel::trisc::semaphore::PACK_UNPACK_L1, 15 /*max*/, 0 /*init*/);

        PROFILER_SYNC();
    }

    const std::uint32_t pack_src_data_types[NUM_STAGES] = {formats.pack_src, TOPK_INDEX_FORMAT};
    const std::uint32_t pack_dst_data_types[NUM_STAGES] = {formats.pack_dst, TOPK_INDEX_FORMAT};

    START_PERF_MEASURE("TILE_LOOP")
    for (std::uint32_t pass = 0; pass < LOOP_FACTOR; ++pass)
    {
        // Tile dims are stable; only the format and L1 address change per stage,
        // so program a fresh descriptor per stage inside the loop.
        for (int current_tile_row = 0; current_tile_row < NUM_TOPK_PIPELINE_EXECUTIONS; ++current_tile_row)
        {
            for (std::uint32_t current_iteration = 0; current_iteration < TOPK_NUM_ITERATIONS; ++current_iteration)
            {
                const int distance   = (1 << current_iteration);
                const int num_pairs  = (NUM_VALUE_TILES_PER_ROW / (distance * NUM_TILES_PER_STAGE));
                const bool last_iter = (current_iteration == (TOPK_NUM_ITERATIONS - 1));

                for (int current_tile_pair_idx = 0; current_tile_pair_idx < num_pairs; ++current_tile_pair_idx)
                {
                    // PACR stalls on the SFPU dvalid; no explicit math-done wait needed.
                    for (Stage stage : {Stage::Values, Stage::Indices})
                    {
                        const int stage_index               = static_cast<int>(stage);
                        const std::uint32_t pack_src_format = pack_src_data_types[stage_index];
                        const std::uint32_t pack_dst_format = pack_dst_data_types[stage_index];

                        // Configure the per-stage format and L1 address for packing.
                        std::uint32_t l1_addr_16B;
                        if (last_iter)
                        {
                            const int tile_L1_offset = current_tile_row * NUM_TILES_IN_RESULT_BUFFER_PER_ROW + stage_index;
                            l1_addr_16B              = buffer_Res[tile_L1_offset] / 16;
                        }
                        else
                        {
                            const int tile_row_offset  = current_tile_row * FULL_CT_DIM;
                            const int tile_pair_offset = current_tile_pair_idx * (distance * NUM_TILES_PER_STAGE);
                            const int tile_L1_offset   = tile_row_offset + stage_index * NUM_VALUE_TILES_PER_ROW + tile_pair_offset;
                            l1_addr_16B                = buffer_A[tile_L1_offset] / 16;
                        }

                        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(ckernel::DEFAULT_TENSOR_SHAPE, l1_addr_16B, pack_dst_format);
                        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
                        _llk_pack_init_(bfd_pack, ckernel::DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/);

                        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(pack_src_format), ckernel::ReluConfig::none());
                        _llk_pack_(stage_index * NUM_TILES_PER_STAGE, 0 /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);

                    } // Stage loop.

                    // Clear the PACK dvalid, zero the consumed bank, and flip the packer dest bank.
                    _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();

                    if (!last_iter)
                    {
                        // Both tiles of this pair (value + index) are now committed to L1
                        // (section_done stalls on PACK). Release the unpack thread to re-read them.
                        _llk_sync_post_<p_stall::PACK>(ckernel::trisc::semaphore::PACK_UNPACK_L1);
                    }
                } // Pipeline loop.
            } // Iteration loop.
        } // current_tile_row loop.
    } // LOOP_FACTOR pass.
    PROFILER_SYNC();
}

#endif // LLK_TRISC_PACK
