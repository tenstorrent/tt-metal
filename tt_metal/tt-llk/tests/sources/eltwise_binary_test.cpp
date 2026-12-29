
// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

/* Shared functional/performance elementwise-binary kernel.
   Supports broadcast, transpose, destination reuse, and variable tile dimensions. */
#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "perf.h"
#include "profiler.h"
#include "tensor_shape.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#include "params.h"

#if defined(PER_TILE_RECONFIG) && defined(EN_DEST_REUSE)
#error "PER_TILE_RECONFIG reconfigures around the two-operand unpack; the dest-reuse fold unpacks one operand"
#endif

// Source hand-off of the two-operand unpack and math, as api/compute/eltwise_binary.h picks it. PER_FACE_HANDOFF forces the
// per-face program, the reference the per-tile one is compared with.
#if defined(ARCH_BLACKHOLE) && !defined(PER_FACE_HANDOFF)
constexpr ckernel::SrcDvalid SRC_DVALID =
    (BROADCAST_TYPE == ckernel::BroadcastType::NONE && !is_fp32_dest_acc_en) ? ckernel::SrcDvalid::PerTile : ckernel::SrcDvalid::PerFace;
#else
constexpr ckernel::SrcDvalid SRC_DVALID = ckernel::SrcDvalid::PerFace;
#endif

template <bool Produce, ckernel::BroadcastType BType, PerfRunType RUN_TYPE, ckernel::SrcDvalid Dvalid = SRC_DVALID>
inline void perf_binary_mock(
    const std::uint32_t loop_factor,
    const std::uint32_t num_tiles,
    const std::uint32_t num_faces_r,
    const std::uint32_t num_faces_c,
    [[maybe_unused]] const std::uint32_t face_r_dim)
{
    if constexpr (Dvalid == ckernel::SrcDvalid::PerTile)
    {
        if (face_r_dim == ckernel::FACE_R_DIM) // one hand-off per tile, as for a one-face tile
        {
            return perf_binary_mock<Produce, BType, RUN_TYPE, ckernel::SrcDvalid::PerFace>(loop_factor, num_tiles, 1, 1, face_r_dim);
        }
    }

    const std::uint32_t num_faces = num_faces_r * num_faces_c;

    if constexpr (perf_mock_mop<RUN_TYPE>()) // Isolate mocks: the handshakes below as one MOP stream (perf.h)
    {
        return _perf_mock_binary_<Produce, BType>(loop_factor * num_tiles, num_faces_r, num_faces_c);
    }
    for (std::uint32_t loop = 0; loop < loop_factor; ++loop)
    {
        for (std::uint32_t tile = 0; tile < num_tiles; ++tile)
        {
            if constexpr (BType == ckernel::BroadcastType::COL)
            {
                // The COL MOP loads B once per face row, then consumes A once per face column while retaining B until the row completes.
                for (std::uint32_t face_r = 0; face_r < num_faces_r; ++face_r)
                {
                    if constexpr (Produce)
                    {
                        _perf_unpack_loop_set_valid<false /*set_a*/, true /*set_b*/>(1);
                        _perf_unpack_loop_set_valid<true /*set_a*/, false /*set_b*/>(num_faces_c);
                    }
                    else
                    {
                        _perf_math_loop_clear_valid<true /*clear_a*/, false /*clear_b*/>(num_faces_c);
                        _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(1);
                    }
                }
            }
            else if constexpr (BType == ckernel::BroadcastType::SCALAR) // Scalar B remains valid while all A faces are consumed.
            {
                if constexpr (Produce)
                {
                    _perf_unpack_loop_set_valid<false /*set_a*/, true /*set_b*/>(1);
                    _perf_unpack_loop_set_valid<true /*set_a*/, false /*set_b*/>(num_faces);
                }
                else
                {
                    _perf_math_loop_clear_valid<true /*clear_a*/, false /*clear_b*/>(num_faces);
                    _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(1);
                }
            }
            else // NONE and ROW load and clear both sources once per face.
            {
                if constexpr (Produce)
                {
                    _perf_unpack_loop_set_valid<true /*set_a*/, true /*set_b*/>(num_faces);
                }
                else
                {
                    _perf_math_loop_clear_valid<true /*clear_a*/, true /*clear_b*/>(num_faces);
                }
            }
        }
    }
}

#ifdef EN_DEST_REUSE
// The seed tiles go through the two-operand unpack and math; the fold tiles always hand over one face at a time.
template <bool Produce, PerfRunType RUN_TYPE>
inline void perf_dest_reuse_mock(
    const std::uint32_t loop_factor, const std::uint32_t num_input_tiles, const std::uint32_t num_seed_tiles, const ckernel::TensorShape tensor_shape)
{
    const auto mock = [&]<ckernel::SrcDvalid Dvalid>(const std::uint32_t num_tiles)
    {
        perf_binary_mock<Produce, BROADCAST_TYPE, RUN_TYPE, Dvalid>(
            loop_factor, num_tiles, tensor_shape.num_faces_r_dim, tensor_shape.num_faces_c_dim, tensor_shape.face_r_dim);
    };
    if constexpr (SRC_DVALID == ckernel::SrcDvalid::PerTile)
    {
        mock.template operator()<ckernel::SrcDvalid::PerTile>(num_seed_tiles);
        mock.template operator()<ckernel::SrcDvalid::PerFace>(num_input_tiles - num_seed_tiles);
    }
    else
    {
        mock.template operator()<ckernel::SrcDvalid::PerFace>(num_input_tiles);
    }
}
#endif

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_A.h"
#include "llk_unpack_AB.h"
#include "llk_unpack_common.h"
#include "params.h"

inline void unpack_AB_init(const ckernel::TensorShape tensor_shape, const ckernel::TensorShape tensor_shape_b, const ckernel::Transpose transpose)
{
#if defined(ARCH_BLACKHOLE)
    _llk_unpack_AB_init_<BROADCAST_TYPE, SRC_DVALID>(tensor_shape, tensor_shape_b, transpose);
#else
    _llk_unpack_AB_init_<BROADCAST_TYPE>(tensor_shape, tensor_shape_b, transpose);
#endif
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifdef SPEED_OF_LIGHT
    constexpr ckernel::TensorShape tensor_shape = {
        static_cast<std::uint8_t>(TEST_FACE_R_DIM),
        static_cast<std::uint8_t>(TEST_FACE_C_DIM),
        static_cast<std::uint8_t>(num_faces_r_dim_A),
        static_cast<std::uint8_t>(num_faces_c_dim_A)};
    constexpr ckernel::TensorShape tensor_shape_b = {
        static_cast<std::uint8_t>(in1_face_r_dim),
        static_cast<std::uint8_t>(in1_face_c_dim),
        static_cast<std::uint8_t>(num_faces_r_dim_B),
        static_cast<std::uint8_t>(num_faces_c_dim_B)};
    constexpr ckernel::Transpose transpose  = UNPACK_TRANSPOSE_FACES ? (UNPACK_TRANSPOSE_WITHIN_FACE ? ckernel::Transpose::Both : ckernel::Transpose::InterFace)
                                                                     : (UNPACK_TRANSPOSE_WITHIN_FACE ? ckernel::Transpose::IntraFace : ckernel::Transpose::None);
    constexpr std::uint32_t num_total_tiles = INPUT_NUM_TILES_IN_BLOCK * INPUT_NUM_BLOCKS;
#ifdef EN_DEST_REUSE
    constexpr std::uint32_t output_tiles_in_block = OUTPUT_NUM_TILES_IN_BLOCK;
#endif
#else
#ifdef RUNTIME_FORMATS
    const FormatConfig& formats = params.formats;
#endif
    const std::uint32_t TEST_FACE_R_DIM          = params.TEST_FACE_R_DIM;
    const std::uint32_t TEST_FACE_C_DIM          = params.TEST_FACE_C_DIM;
    const int num_faces_r_dim_A                  = params.num_faces_r_dim_A;
    const int num_faces_c_dim_A                  = params.num_faces_c_dim_A;
    const int in1_face_r_dim                     = params.in1_face_r_dim;
    const int in1_face_c_dim                     = params.in1_face_c_dim;
    const int num_faces_r_dim_B                  = params.num_faces_r_dim_B;
    const int num_faces_c_dim_B                  = params.num_faces_c_dim_B;
    const bool UNPACK_TRANSPOSE_FACES            = params.UNPACK_TRANSPOSE_FACES;
    const bool UNPACK_TRANSPOSE_WITHIN_FACE      = params.UNPACK_TRANSPOSE_WITHIN_FACE;
    const std::uint32_t INPUT_NUM_TILES_IN_BLOCK = params.INPUT_NUM_TILES_IN_BLOCK;
    const int INPUT_NUM_BLOCKS                   = params.INPUT_NUM_BLOCKS;
    const std::uint32_t TILE_SIZE_UNPACK_A       = params.TILE_SIZE_UNPACK_A;
    const std::uint32_t TILE_SIZE_UNPACK_B       = params.TILE_SIZE_UNPACK_B;
    const Operand& buffer_A                      = params.buffer_A;
    const Operand& buffer_B                      = params.buffer_B;
    // Cache volatile values to local variables first
    const ckernel::TensorShape tensor_shape = {
        static_cast<std::uint8_t>(TEST_FACE_R_DIM),
        static_cast<std::uint8_t>(TEST_FACE_C_DIM),
        static_cast<std::uint8_t>(num_faces_r_dim_A),
        static_cast<std::uint8_t>(num_faces_c_dim_A)};
    const ckernel::TensorShape tensor_shape_b = {
        static_cast<std::uint8_t>(in1_face_r_dim),
        static_cast<std::uint8_t>(in1_face_c_dim),
        static_cast<std::uint8_t>(num_faces_r_dim_B),
        static_cast<std::uint8_t>(num_faces_c_dim_B)};
    const ckernel::Transpose transpose  = UNPACK_TRANSPOSE_FACES ? (UNPACK_TRANSPOSE_WITHIN_FACE ? ckernel::Transpose::Both : ckernel::Transpose::InterFace)
                                                                 : (UNPACK_TRANSPOSE_WITHIN_FACE ? ckernel::Transpose::IntraFace : ckernel::Transpose::None);
    const std::uint32_t num_total_tiles = INPUT_NUM_TILES_IN_BLOCK * INPUT_NUM_BLOCKS;
#ifdef EN_DEST_REUSE
    const std::uint32_t output_tiles_in_block = params.OUTPUT_NUM_TILES_IN_BLOCK;
#endif
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src,
            formats.unpack_B_src,
            formats.unpack_A_dst,
            formats.unpack_B_dst,
            tensor_shape,
            tensor_shape_b,
            TILE_SIZE_UNPACK_A,
            TILE_SIZE_UNPACK_B);

        // Must follow HW configure, which overwrites the ALU stoch-rnd bits.
        _llk_unpack_configure_stoch_rnd_<StochRndType::None>();
        unpack_AB_init(tensor_shape, tensor_shape_b, transpose);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
#ifdef EN_DEST_REUSE
            perf_dest_reuse_mock<true, PERF_RUN_TYPE>(LOOP_FACTOR, num_total_tiles, output_tiles_in_block * INPUT_NUM_BLOCKS, tensor_shape);
#else
            perf_binary_mock<true, BROADCAST_TYPE, PERF_RUN_TYPE>(
                LOOP_FACTOR, num_total_tiles, tensor_shape.num_faces_r_dim, tensor_shape.num_faces_c_dim, tensor_shape.face_r_dim);
#endif
        }
#ifdef EN_DEST_REUSE
        else
        {
            // Mirror binary_reuse_dest_tiles: each block seeds its output tiles with a two-operand unpack, then
            // folds the remaining tiles by unpacking one operand with acc_to_dest while the other source comes from Dest.
            // DEST_TO_SRCA keeps B in L1 and DEST_TO_SRCB keeps A.
            static_assert(BROADCAST_TYPE == BroadcastType::NONE, "The dest-reuse fold unpacks without broadcast");
            LLK_ASSERT(transpose == ckernel::Transpose::None, "The dest-reuse fold unpacks without transpose");
            constexpr bool acc_to_dest               = true;
            const std::uint32_t input_tiles_in_block = INPUT_NUM_TILES_IN_BLOCK;
            const std::uint32_t num_input_blocks     = INPUT_NUM_BLOCKS;
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t block = 0; block < num_input_blocks; ++block)
                {
                    const std::uint32_t first = block * input_tiles_in_block;
                    unpack_AB_init(tensor_shape, tensor_shape_b, transpose);
                    for (std::uint32_t tile = 0; tile < output_tiles_in_block; ++tile)
                    {
                        _llk_unpack_AB_<BROADCAST_TYPE>(L1_ADDRESS(buffer_A[first + tile]), L1_ADDRESS(buffer_B[first + tile]));
                    }
                    // DEST_TO_SRCA folds operand B, so it unpacks with B's formats and shape.
                    constexpr bool fold_is_b = REUSE_DEST_TYPE == EltwiseBinaryReuseDestType::DEST_TO_SRCA;
                    const auto fold_src      = fold_is_b ? formats.unpack_B_src : formats.unpack_A_src;
                    const auto fold_dst      = fold_is_b ? formats.unpack_B_dst : formats.unpack_A_dst;
                    _llk_unpack_A_init_<BroadcastType::NONE, acc_to_dest, REUSE_DEST_TYPE>(
                        false /* transpose_of_faces */, false /* transpose_within_face */, fold_is_b ? tensor_shape_b : tensor_shape, fold_src, fold_dst);
                    for (std::uint32_t tile = output_tiles_in_block; tile < input_tiles_in_block; ++tile)
                    {
                        const std::uint32_t address = L1_ADDRESS(fold_is_b ? buffer_B[first + tile] : buffer_A[first + tile]);
                        _llk_unpack_A_<BroadcastType::NONE, acc_to_dest, REUSE_DEST_TYPE>(address, fold_src, fold_dst);
                    }
                }
            }
        }
#else
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t i = 0; i < num_total_tiles; ++i)
                {
#ifdef PER_TILE_RECONFIG
                    // Production's unconditional reconfig_data_format(srca, srcb) between ops: both unpackers are
                    // rewritten with each operand's formats, whether or not they changed.
                    _llk_unpack_reconfig_data_format_srca_impl_<is_fp32_dest_acc_en, p_dim_stride_target::IGNORE>(
                        formats.unpack_A_src, formats.unpack_A_dst, TILE_SIZE_UNPACK_A, tensor_shape.face_r_dim, tensor_shape.total_num_faces());
                    _llk_unpack_reconfig_data_format_srcb_impl_<is_fp32_dest_acc_en, p_dim_stride_target::IGNORE>(
                        formats.unpack_B_src, formats.unpack_B_dst, TILE_SIZE_UNPACK_B, tensor_shape_b.face_r_dim, tensor_shape_b.total_num_faces());
#endif
                    _llk_unpack_AB_<BROADCAST_TYPE>(L1_ADDRESS(buffer_A[i]), L1_ADDRESS(buffer_B[i]));
                }
            }
        }
#endif
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_math_common.h"
#include "llk_math_eltwise_binary.h"
#include "params.h"

using namespace ckernel;

inline void math_binary_init(const TensorShape tensor_shape)
{
#if defined(ARCH_BLACKHOLE)
    _llk_math_eltwise_binary_init_<ELTWISE_BINARY_OP, BROADCAST_TYPE, MATH_FIDELITY, EltwiseBinaryReuseDestType::NONE, SRC_DVALID>(tensor_shape, ACC_TO_DEST);
#else
    _llk_math_eltwise_binary_init_<ELTWISE_BINARY_OP, BROADCAST_TYPE, MATH_FIDELITY, EltwiseBinaryReuseDestType::NONE>(tensor_shape, ACC_TO_DEST);
#endif
}

inline void math_binary(const TensorShape tensor_shape, const std::uint32_t tile)
{
#if defined(ARCH_BLACKHOLE)
    _llk_math_eltwise_binary_<ELTWISE_BINARY_OP, BROADCAST_TYPE, dest_sync, is_fp32_dest_acc_en, MATH_FIDELITY, EltwiseBinaryReuseDestType::NONE, SRC_DVALID>(
        tensor_shape, tile, false /* clear_fp32_dst_acc */);
#else
    _llk_math_eltwise_binary_<ELTWISE_BINARY_OP, BROADCAST_TYPE, dest_sync, is_fp32_dest_acc_en, MATH_FIDELITY, EltwiseBinaryReuseDestType::NONE>(
        tensor_shape, tile, false /* clear_fp32_dst_acc */);
#endif
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifdef SPEED_OF_LIGHT
    constexpr TensorShape tensor_shape = {
        static_cast<std::uint8_t>(TEST_FACE_R_DIM),
        static_cast<std::uint8_t>(TEST_FACE_C_DIM),
        static_cast<std::uint8_t>(num_faces_r_dim_A),
        static_cast<std::uint8_t>(num_faces_c_dim_A)};
    constexpr std::uint32_t input_tiles_in_block   = INPUT_NUM_TILES_IN_BLOCK;
    constexpr std::uint32_t output_tiles_in_block  = OUTPUT_NUM_TILES_IN_BLOCK;
    constexpr std::uint32_t num_blocks             = INPUT_NUM_BLOCKS;
    constexpr std::uint32_t num_input_tiles        = input_tiles_in_block * num_blocks;
    constexpr std::uint32_t tiles_per_accumulation = input_tiles_in_block / output_tiles_in_block;
#else
#ifdef RUNTIME_FORMATS
    const FormatConfig& formats = params.formats;
#endif
    const std::uint32_t TEST_FACE_R_DIM           = params.TEST_FACE_R_DIM;
    const std::uint32_t TEST_FACE_C_DIM           = params.TEST_FACE_C_DIM;
    const int num_faces_r_dim_A                   = params.num_faces_r_dim_A;
    const int num_faces_c_dim_A                   = params.num_faces_c_dim_A;
    const std::uint32_t INPUT_NUM_TILES_IN_BLOCK  = params.INPUT_NUM_TILES_IN_BLOCK;
    const std::uint32_t OUTPUT_NUM_TILES_IN_BLOCK = params.OUTPUT_NUM_TILES_IN_BLOCK;
    const int INPUT_NUM_BLOCKS                    = params.INPUT_NUM_BLOCKS;
    // Cache volatile values to local variables first
    const TensorShape tensor_shape = {
        static_cast<std::uint8_t>(TEST_FACE_R_DIM),
        static_cast<std::uint8_t>(TEST_FACE_C_DIM),
        static_cast<std::uint8_t>(num_faces_r_dim_A),
        static_cast<std::uint8_t>(num_faces_c_dim_A)};
    const std::uint32_t input_tiles_in_block   = INPUT_NUM_TILES_IN_BLOCK;
    const std::uint32_t output_tiles_in_block  = OUTPUT_NUM_TILES_IN_BLOCK;
    const std::uint32_t num_blocks             = INPUT_NUM_BLOCKS;
    const std::uint32_t num_input_tiles        = input_tiles_in_block * num_blocks;
    const std::uint32_t tiles_per_accumulation = input_tiles_in_block / output_tiles_in_block;
#endif

#ifdef PER_OPERAND_SRC_FORMATS
    // Mixed operands: SrcA and SrcB formats come from each operand's unpacker output, as in production.
    const std::uint32_t srca_format = formats.unpack_A_dst;
    const std::uint32_t srcb_format = formats.unpack_B_dst;
#else
    // One operand format: both sources take the shared math format.
    const std::uint32_t srca_format = formats.math;
    const std::uint32_t srcb_format = formats.math;
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(srca_format, srcb_format);
#ifndef EN_DEST_REUSE
        math_binary_init(tensor_shape);
#endif
        PROFILER_SYNC();
    }

    {
        START_PERF_MEASURE("TILE_LOOP")
#ifdef EN_DEST_REUSE
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            perf_dest_reuse_mock<false, PERF_RUN_TYPE>(LOOP_FACTOR, num_input_tiles, output_tiles_in_block * num_blocks, tensor_shape);
        }
        else
        {
            // Seed each accumulation group without reuse, then fold the
            // remaining input tiles through the selected destination source.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t block = 0; block < num_blocks; ++block)
                {
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_wait_for_dest_available_<dest_sync>();
                    }

                    math_binary_init(tensor_shape);
                    for (std::uint32_t tile = 0; tile < output_tiles_in_block; ++tile)
                    {
                        LLK_ASSERT(
                            (tile < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                            "Block tile index exceeds maximum destination tiles");
                        math_binary(tensor_shape, tile);
                    }

                    _llk_math_eltwise_binary_init_<ELTWISE_BINARY_OP, BROADCAST_TYPE, MATH_FIDELITY, REUSE_DEST_TYPE>(tensor_shape, ACC_TO_DEST);
                    for (std::uint32_t n = 1; n < tiles_per_accumulation; ++n)
                    {
                        for (std::uint32_t tile = 0; tile < output_tiles_in_block; ++tile)
                        {
                            LLK_ASSERT(
                                (tile < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                                "Block tile index exceeds maximum destination tiles");
                            _llk_math_eltwise_binary_<ELTWISE_BINARY_OP, BROADCAST_TYPE, dest_sync, is_fp32_dest_acc_en, MATH_FIDELITY, REUSE_DEST_TYPE>(
                                tensor_shape, tile, true /* clear_fp32_dst_acc */);
                        }
                    }

                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
#else
        LLK_ASSERT(output_tiles_in_block > 0, "Output block must contain at least one tile");
        LLK_ASSERT(input_tiles_in_block % output_tiles_in_block == 0, "Input tiles must divide evenly among accumulated output tiles");

        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            perf_binary_mock<false, BROADCAST_TYPE, PERF_RUN_TYPE>(
                LOOP_FACTOR, num_input_tiles, tensor_shape.num_faces_r_dim, tensor_shape.num_faces_c_dim, tensor_shape.face_r_dim);
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t block = 0; block < num_blocks; ++block)
                {
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_wait_for_dest_available_<dest_sync>();
                    }
                    for (std::uint32_t tile = 0; tile < output_tiles_in_block; ++tile)
                    {
                        LLK_ASSERT(
                            (tile < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                            "Block tile index exceeds maximum destination tiles");
                        for (std::uint32_t accumulation = 0; accumulation < tiles_per_accumulation; ++accumulation)
                        {
#ifdef PER_TILE_RECONFIG
                            // Math half of the per-tile reconfig_data_format(srca, srcb) issued by unpack.
                            _llk_math_reconfig_data_format_<is_fp32_dest_acc_en>(srca_format, srcb_format);
#endif
                            math_binary(tensor_shape, tile);
                        }
                    }
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
#endif
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifdef SPEED_OF_LIGHT
    constexpr ckernel::TensorShape tensor_shape = {
        static_cast<std::uint8_t>(TEST_FACE_R_DIM),
        static_cast<std::uint8_t>(TEST_FACE_C_DIM),
        static_cast<std::uint8_t>(num_faces_r_dim_A),
        static_cast<std::uint8_t>(num_faces_c_dim_A)};
    constexpr std::uint32_t tile_size             = tensor_shape.total_tensor_size();
    constexpr std::uint32_t num_faces             = tensor_shape.total_num_faces();
    constexpr bool partial_face                   = tensor_shape.face_r_dim < FACE_R_DIM;
    constexpr bool narrow_tile                    = tensor_shape.num_faces_c_dim == 1;
    constexpr std::uint32_t output_tiles_in_block = OUTPUT_NUM_TILES_IN_BLOCK;
    constexpr std::uint32_t output_num_blocks     = OUTPUT_NUM_BLOCKS;
#else
#ifdef RUNTIME_FORMATS
    const FormatConfig& formats = params.formats;
#endif
    const std::uint32_t TEST_FACE_R_DIM           = params.TEST_FACE_R_DIM;
    const std::uint32_t TEST_FACE_C_DIM           = params.TEST_FACE_C_DIM;
    const int num_faces_r_dim_A                   = params.num_faces_r_dim_A;
    const int num_faces_c_dim_A                   = params.num_faces_c_dim_A;
    const std::uint32_t OUTPUT_NUM_TILES_IN_BLOCK = params.OUTPUT_NUM_TILES_IN_BLOCK;
    const int OUTPUT_NUM_BLOCKS                   = params.OUTPUT_NUM_BLOCKS;
    const Operand& buffer_Res                     = params.buffer_Res;
    // Cache volatile values to local variables first
    const ckernel::TensorShape tensor_shape = {
        static_cast<std::uint8_t>(TEST_FACE_R_DIM),
        static_cast<std::uint8_t>(TEST_FACE_C_DIM),
        static_cast<std::uint8_t>(num_faces_r_dim_A),
        static_cast<std::uint8_t>(num_faces_c_dim_A)};
    const std::uint32_t tile_size             = tensor_shape.total_tensor_size();
    const std::uint32_t num_faces             = tensor_shape.total_num_faces();
    const bool partial_face                   = tensor_shape.face_r_dim < FACE_R_DIM;
    const bool narrow_tile                    = tensor_shape.num_faces_c_dim == 1;
    const std::uint32_t output_tiles_in_block = OUTPUT_NUM_TILES_IN_BLOCK;
    const std::uint32_t output_num_blocks     = OUTPUT_NUM_BLOCKS;
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(
            formats.pack_src, formats.pack_dst, tile_size, tensor_shape.face_r_dim, tensor_shape.total_col_dim(), num_faces, partial_face, narrow_tile);

        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(
            formats.pack_dst, tensor_shape.face_r_dim, tensor_shape.total_col_dim(), num_faces, partial_face, narrow_tile);

        _llk_pack_dest_init_wrapper_<dest_sync, is_fp32_dest_acc_en, PackMode::Default>(tensor_shape.face_r_dim, narrow_tile);
        PROFILER_SYNC();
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
                for (std::uint32_t block = 0; block < output_num_blocks; ++block)
                {
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_packer_wait_for_math_done_();
                    }
                    for (std::uint32_t tile = 0; tile < output_tiles_in_block; ++tile)
                    {
                        const std::uint32_t res_tile_idx = block * output_tiles_in_block + tile;
                        LLK_ASSERT(
                            (tile < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                            "Block tile index exceeds maximum destination tiles");
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(tile, L1_ADDRESS(buffer_Res[res_tile_idx]));
                    }
                    // Wormhole: every run type that packs releases the dest section as production's tile_regs_release does
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_PACK_SECTION_RELEASE)
                    {
                        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
