// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// Buffer layout (params.TILE_CNT input tiles in buffer_A):
//   buffer_A[i] -> Dest[i]; SFPU writes the result to Dest[DST_TILE_IDX];
//   PACK reads Dest[DST_TILE_IDX] (one tile).
// For max/min the convention is in0=Dest[0], in1=Dest[1], out=Dest[2].
// VECTOR_MODE picks the faces max/min cover; the faces they skip keep what Dest held. A tile narrower than
// 32x32 is one SFPU face, so ADD/MUL on it need VECTOR_MODE None. Other 32x32 ops ignore it.
//
// With operand B in its own L1 format (unpack_to_dest only), buffer_A holds one src0 tile and
// buffer_B one src1 tile per block, each unpacked with its own format (UInt8 bytes beside fp32 scales).
//
// Two execution paths, selected by `unpack_to_dest`:
//   * unpack_to_dest=true  — UNPACK writes Dest directly (32-bit Dest formats,
//                            and all integer/float mul/div variants).
//   * unpack_to_dest=false — UNPACK -> SrcA -> FPU datacopy -> Dest (required for
//                            non-32-bit / MX block formats used by max/min).
//
// Tiles narrower than 32x32 (TEST_FACE_R_DIM, num_faces) run on the datacopy path only: unpack, datacopy
// and pack take the tile's TensorShape and the SFPU addresses Dest tiles by SFPU_DST_TILE_SHAPE.

#include <cstdint>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "perf.h"
#include "profiler.h"
#include "quasar_test_common.h"

// A run of TILE_CNT tiles is TILE_CNT / tiles_per_block operand sets, each staged into its own Dest section.
inline std::uint32_t binary_sfpu_tiles_per_block(const std::uint32_t src0_tile_idx, const std::uint32_t src1_tile_idx, const std::uint32_t dst_tile_idx)
{
    const std::uint32_t max_operand = src0_tile_idx > src1_tile_idx ? src0_tile_idx : src1_tile_idx;
    return (max_operand > dst_tile_idx ? max_operand : dst_tile_idx) + 1;
}

#ifdef LLK_TRISC_UNPACK

#include "cfg_defines.h"
#include "ckernel_buf_desc.h"
#include "llk_dest_borrow.h"
#include "llk_math_common.h"
#include "llk_unpack_common.h"
#include "llk_unpack_unary_operand.h"
#include "llk_unpack_unary_operand_to_dest.h"
#include "params.h"

// Unpacks L1 tile l1_tile_idx of the buffer behind bfd_id to DEST tile dst_tile_idx (one 4-face tile).
inline void unpack_split_operand_to_dest(const std::uint32_t bfd_id, const std::uint32_t l1_tile_idx, const std::uint32_t dst_tile_idx)
{
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, l1_tile_idx);
    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, _llk_unpack_to_dest_dst_tile_counter_(ckernel::DEFAULT_TENSOR_SHAPE, dst_tile_idx));
    TT_UNPACR_DEST_TILE_INC(1 /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, bfd_id, 0 /*SetDatValid*/);
}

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
    const Operand& buffer_B             = params.buffer_B;
    const std::uint32_t SRC0_TILE_IDX   = params.SRC0_TILE_IDX;
    const std::uint32_t SRC1_TILE_IDX   = params.SRC1_TILE_IDX;
    const std::uint32_t DST_TILE_IDX    = params.DST_TILE_IDX;
#endif
    const std::uint32_t tiles_per_block = binary_sfpu_tiles_per_block(SRC0_TILE_IDX, SRC1_TILE_IDX, DST_TILE_IDX);
    const std::uint32_t num_blocks      = dest_section_count(TILE_CNT, tiles_per_block);
    const std::uint32_t num_passes      = LOOP_FACTOR * num_blocks;
    // Unpack-to-dest only: operands in different L1 formats come from separate buffers (runtime, for RUNTIME_FORMATS).
    const bool split_operands = formats.unpack_B_src != formats.unpack_A_src;
    // The TensorShape of the tile, which the buffer descriptor takes. A 32x32 tile passes the compile-time default
    // to the unpack calls, so their loop bounds stay compile-time constants.
    const ckernel::TensorShape runtime_tile_shape = ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces);
    const ckernel::TensorShape& tile_shape =
        SFPU_DST_TILE_SHAPE == ckernel::trisc::DstTileShape::Tile32x32 ? ckernel::DEFAULT_TENSOR_SHAPE : runtime_tile_shape;

    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE != PerfRunType::L1_TO_L1 && unpack_to_dest)
        {
            // Isolated/congested UNP_DEST execution must not inherit a dest-dvalid wait mask.
            set_up_zero_dest_dvalid_handshake_for_unpack();
        }

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(runtime_tile_shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        constexpr std::uint8_t bfd_unpack = ckernel::trisc::BFD_ID_UNP0;
        if constexpr (unpack_to_dest)
        {
            if (split_operands)
            {
                ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(runtime_tile_shape, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
            }
        }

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
            // The to-dest placers carry no synchronization: in L1_TO_L1 a Dest loan from math brackets them and
            // sets the section base, so every section starts at DEST tile 0.
            _llk_unpack_dest_init_();
            _llk_unpack_unary_operand_to_dest_init_(bfd_unpack);
        }
        else
        {
            _llk_unpack_unary_operand_init_<UNPACKER_ENGINE_SEL, false /*transpose*/, is_fp32_dest_acc_en>(bfd_unpack, tile_shape, tiles_per_block);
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
                _perf_unpack_loop_set_valid<true /*set_a*/, is_fp32_dest_acc_en>(num_passes * tiles_per_block);
            }
        }
        else if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE && PERF_RUN_TYPE != PerfRunType::SFPU_ISOLATE)
        {
            for (std::uint32_t pass = 0; pass < num_passes; ++pass)
            {
                const std::uint32_t l1_tile_idx = (pass % num_blocks) * tiles_per_block;
                if constexpr (unpack_to_dest && PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                }
                if constexpr (unpack_to_dest)
                {
                    if (split_operands)
                    {
                        // One tile from each buffer, each with its own output format and descriptor.
                        const std::uint32_t block = pass % num_blocks;
                        _llk_unpack_hw_configure_<p_unpacr::UNP_DEST>(static_cast<DataFormat>(formats.unpack_A_dst));
                        unpack_split_operand_to_dest(ckernel::trisc::BFD_ID_UNP0, block, SRC0_TILE_IDX);
                        _llk_unpack_hw_configure_<p_unpacr::UNP_DEST>(static_cast<DataFormat>(formats.unpack_B_dst));
                        unpack_split_operand_to_dest(ckernel::trisc::BFD_ID_UNP1, block, SRC1_TILE_IDX);
                    }
                    else
                    {
                        _llk_unpack_unary_operand_to_dest_block_(l1_tile_idx, 0 /*dst_tile_idx*/, tiles_per_block);
                    }
                }
                else
                {
                    _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(l1_tile_idx, tile_shape);
                }
                if constexpr (unpack_to_dest && PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_UNPACK

#ifdef LLK_TRISC_MATH

#include "cfg_defines.h"
#include "cmath_common.h"
#include "llk_dest_borrow.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_binary_broadcast.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "params.h"

using namespace ckernel;
using namespace ckernel::math;

// The math thread only stages the operand tiles in Dest (FPU datacopy); the SFPU op runs on the SFPU thread.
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
    const std::uint32_t SRC0_TILE_IDX   = params.SRC0_TILE_IDX;
    const std::uint32_t SRC1_TILE_IDX   = params.SRC1_TILE_IDX;
    const std::uint32_t DST_TILE_IDX    = params.DST_TILE_IDX;
#endif
    const std::uint32_t tiles_per_block = binary_sfpu_tiles_per_block(SRC0_TILE_IDX, SRC1_TILE_IDX, DST_TILE_IDX);
    const std::uint32_t num_passes      = LOOP_FACTOR * (TILE_CNT / tiles_per_block);

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        _llk_math_pack_sync_init_<dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // The FPU datacopy (when present) runs alone: no chain whose
            // producer would also wait for inactive UNPACK/SFPU/PACK.
            set_up_zero_dest_dvalid_handshake_for_math();
        }

        if constexpr (!unpack_to_dest)
        {
            const DataFormat math_format = static_cast<DataFormat>(formats.math);
            _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
            const ckernel::TensorShape tensor_shape = ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces);
            _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, is_fp32_dest_acc_en>(tensor_shape);
        }
#ifdef ELTWISE_BCAST_HIFI_INIT
        // A HiFi3 Float32 Elwmul broadcast init next to the SFPU init (the SFPU thread runs that one), as a flow with one init per op has it. Unpack-to-Dest
        // stages the operands, so no FPU datacopy MOP shares bank 0 with it. The multiply is not issued, so the SFPU calculate must replay the body its own
        // init recorded, which the broadcast schedule has to leave alone.
        static_assert(unpack_to_dest, "the FPU datacopy path would share its MOP with the broadcast init");
        _llk_math_eltwise_binary_broadcast_init_<EltwiseBinaryType::ELWMUL, ELTWISE_BCAST_HIFI_INIT, MathFidelity::HiFi3>(
            DataFormat::Float32, DataFormat::Float32, ckernel::DEFAULT_TENSOR_SHAPE);
#endif
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            if constexpr (!unpack_to_dest)
            {
                _perf_math_loop_clear_valid<true /*clear_a*/, is_fp32_dest_acc_en>(num_passes * tiles_per_block);
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE && !unpack_to_dest))
        {
            for (std::uint32_t pass = 0; pass < num_passes; ++pass)
            {
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_wait_for_dest_available_();
                }
                if constexpr (!unpack_to_dest)
                {
                    for (std::uint32_t i = 0; i < tiles_per_block; ++i)
                    {
                        _llk_math_eltwise_unary_datacopy_(DST_INDEX + i);
                    }
                }
                else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                }
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    // The SFPU op runs on the SFPU thread: lend it the section, then hand the section to PACK.
                    _llk_tile_regs_borrow_<DstClient::MATH, DstClient::SFPU>();
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::SFPU>();
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
            // Drain FPU and MOP queues before PACK takes over.
            wait_fpu_idle();
            wait_mop_idle();
        }
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_MATH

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
    static_assert(VECTOR_MODE == VectorMode::RC || BCAST_DIM == BroadcastType::NONE, "VECTOR_MODE other than RC is swept only without broadcast");
    static_assert(
        VECTOR_MODE == VectorMode::RC || test_utils::quasar_binary_op_is_max_min(SFPU_BINARY_OPERATION) ||
            (VECTOR_MODE == VectorMode::None && SFPU_DST_TILE_SHAPE != ckernel::trisc::DstTileShape::Tile32x32),
        "VECTOR_MODE other than RC is swept only for max/min and as None for tiles narrower than 32x32");
    // A narrow tile is one SFPU face: R, C or RC would walk 16-row faces past it into the neighbouring Dest tiles.
    static_assert(
        SFPU_DST_TILE_SHAPE == ckernel::trisc::DstTileShape::Tile32x32 || VECTOR_MODE == VectorMode::None,
        "tiles narrower than 32x32 run with VECTOR_MODE None");
    static_assert(
        SFPU_DST_TILE_SHAPE == ckernel::trisc::DstTileShape::Tile32x32 || (!unpack_to_dest && BCAST_DIM == BroadcastType::NONE),
        "tiles narrower than 32x32 run on the FPU datacopy path without broadcast");
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT      = params.TILE_CNT;
    const std::uint32_t SRC0_TILE_IDX = params.SRC0_TILE_IDX;
    const std::uint32_t SRC1_TILE_IDX = params.SRC1_TILE_IDX;
    const std::uint32_t DST_TILE_IDX  = params.DST_TILE_IDX;
    const std::uint32_t ZERO_POINT    = params.ZERO_POINT;
#endif
    const std::uint32_t tiles_per_block = binary_sfpu_tiles_per_block(SRC0_TILE_IDX, SRC1_TILE_IDX, DST_TILE_IDX);
    const std::uint32_t num_passes      = LOOP_FACTOR * (TILE_CNT / tiles_per_block);
    // Each block stages both operands from buffer_A into Dest, as laid out by the test.
    LLK_ASSERT(tiles_per_block == 2 || tiles_per_block == 4, "Binary SFPU expects 2 or 4 staged tiles per block");
    LLK_ASSERT(TILE_CNT % tiles_per_block == 0, "Binary SFPU expects whole blocks of staged tiles");
    const DataFormat math_format = static_cast<DataFormat>(formats.math);

    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE == PerfRunType::SFPU_ISOLATE)
        {
            // The SFPU op runs alone: no chain whose producer and consumer are inactive.
            set_up_zero_dest_dvalid_handshake_for_sfpu();
        }

        if constexpr (unpack_to_dest)
        {
            // No FPU stage: the math thread configures nothing, so the Dest formats are set here.
            _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
        }

        _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();

        _llk_math_eltwise_sfpu_init_();
        test_utils::init_binary_sfpu_operation_quasar<SFPU_BINARY_OPERATION, is_fp32_dest_acc_en, SFPU_SIGN_MAGNITUDE, APPROX_MODE, BCAST_DIM>(ZERO_POINT);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::SFPU_ISOLATE)
        {
            for (std::uint32_t pass = 0; pass < num_passes; ++pass)
            {
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    // The math thread owns the Dest section and lends it for the op.
                    _llk_tile_regs_borrow_<DstClient::MATH, DstClient::SFPU>();
                }
                test_utils::call_binary_sfpu_operation_quasar<
                    SFPU_BINARY_OPERATION,
                    dest_sync,
                    is_fp32_dest_acc_en,
                    SFPU_DST_ROUNDING_MODE,
                    SFPU_ITERATIONS,
                    SFPU_SIGN_MAGNITUDE,
                    APPROX_MODE,
                    BCAST_DIM,
                    SFPU_DST_TILE_SHAPE,
                    VECTOR_MODE>(SRC0_TILE_IDX, SRC1_TILE_IDX, DST_TILE_IDX, math_format);
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::SFPU>();
                }
            }
            // Drain the SFPU queue before PACK takes over.
            wait_sfpu_idle();
        }
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_ISOLATE_SFPU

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
    const std::uint32_t DST_TILE_IDX    = params.DST_TILE_IDX;
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
    const Operand& buffer_Res           = params.buffer_Res;
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
    const std::uint32_t SRC0_TILE_IDX   = params.SRC0_TILE_IDX;
    const std::uint32_t SRC1_TILE_IDX   = params.SRC1_TILE_IDX;
#endif
    const std::uint32_t num_blocks = dest_section_count(TILE_CNT, binary_sfpu_tiles_per_block(SRC0_TILE_IDX, SRC1_TILE_IDX, DST_TILE_IDX));
    // The TensorShape of the tile, which the buffer descriptor takes. A 32x32 tile passes the compile-time default
    // to the pack calls, so their loop bounds stay compile-time constants.
    const ckernel::TensorShape runtime_tile_shape = ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces);
    const ckernel::TensorShape& tile_shape =
        SFPU_DST_TILE_SHAPE == ckernel::trisc::DstTileShape::Tile32x32 ? ckernel::DEFAULT_TENSOR_SHAPE : runtime_tile_shape;

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            // PACK runs without the L1_TO_L1 producer chain in isolated modes.
            set_up_zero_dest_dvalid_handshake_for_pack();
        }

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(runtime_tile_shape, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;

        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, tile_shape, 1 /*only the SFPU result tile*/);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t pass = 0; pass < LOOP_FACTOR * num_blocks; ++pass)
            {
                // One result tile per block.
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_packer_wait_for_math_done_();
                }
                _llk_pack_(DST_TILE_IDX, pass % num_blocks /*tile index*/, tile_shape);
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}
#endif // LLK_TRISC_PACK
