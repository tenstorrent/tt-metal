// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Matmul without a MOP (Quasar).
//
// Unpack and pack are the plain matmul paths; only math differs from matmul_quasar_test.cpp: instead of
// running MOP BANK0 it issues REPLAY + MVMUL straight from the RISC core. The result must match the
// MOP-based matmul bit for bit, so the golden remains ordinary MatmulGolden.
//
// Perf run types (same model as matmul_quasar_test.cpp): unpack and pack are the plain matmul paths, so
// UNPACK_ISOLATE and PACK_ISOLATE measure the same code perf_matmul_quasar does; MATH_ISOLATE is the no-MOP
// REPLAY + MVMUL issue this kernel exists for. The no-MOP stream pulses the same source dvalids as the MOP one
// (same replay image, same closing MVMULs), so the matmul source dvalid stand-ins apply unchanged.
//
// REINIT times mm_no_mop_reinit_short, which SDPA runs before most matmul subblocks: unpack reprograms both
// operand descriptors and the matmul init, math reprograms the ALU formats and re-records the replay image
// (every Quasar LLK records at replay slot 0, so an interleaved op overwrites it). Pack and SFPU have no reinit.
// REINIT runs after TILE_LOOP, as SDPA runs it after the previous matmul block. Code between INIT and TILE_LOOP
// changes how the compiler builds the math TILE_LOOP: an out-of-line reinit there slowed the small-block
// MATH_ISOLATE TILE_LOOP by up to 13% on the simulator, an inlined one sped it up by up to 9%.

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "perf.h"
#include "profiler.h"
#include "quasar_test_common.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

// In L1_TO_L1 the REINIT zone runs from unpack's start to pack's end, so hold pack's end until every thread has
// finished its reinit. On Quasar this is a four-thread rendezvous, so the idle SFPU thread joins it too.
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

#ifdef LLK_TRISC_ISOLATE_SFPU

using namespace ckernel;

#include "params.h"

// The SFPU thread is idle here (the sfpu_stub.h role), but every zone boundary is a four-thread rendezvous, so it
// opens the same three zones as the other threads.
void run_kernel(RUNTIME_PARAMETERS params)
{
    (void)params;
    {
        START_PERF_MEASURE("INIT")
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
    }
    {
        START_PERF_MEASURE("REINIT")
        sync_reinit_zone<PERF_RUN_TYPE>();
    }
}

#endif

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "llk_unpack_matmul.h"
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
    const Operand& buffer_A         = params.buffer_A;
    const Operand& buffer_B         = params.buffer_B;
    const ckernel::TensorShape tensor_shape_A =
        ckernel::make_tensor_shape(params.in0_face_r_dim, params.in0_face_c_dim, params.num_faces_r_dim_A, params.num_faces_c_dim_A);
    const ckernel::TensorShape tensor_shape_B =
        ckernel::make_tensor_shape(params.in1_face_r_dim, params.in1_face_c_dim, params.num_faces_r_dim_B, params.num_faces_c_dim_B);
#else
    constexpr ckernel::TensorShape tensor_shape_A = ckernel::make_tensor_shape(in0_face_r_dim, in0_face_c_dim, num_faces_r_dim_A, num_faces_c_dim_A);
    constexpr ckernel::TensorShape tensor_shape_B = ckernel::make_tensor_shape(in1_face_r_dim, in1_face_c_dim, num_faces_r_dim_B, num_faces_c_dim_B);
#endif
    // An output taller than one Dest section runs as blocks of rt_block rows, one section each.
    const std::uint32_t rt_block   = matmul_rows_per_dest_section<dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
    const std::uint32_t num_blocks = RT_DIM / rt_block;

    // Matmul flips the unpacker roles: _llk_unpack_matmul_init_ arg0 drives UNPACR1/SrcB, arg1 drives
    // UNPACR0/SrcA -- so operand A is recorded under Unp1 and operand B under Unp0 (matches product).
    constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP1;
    constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP0;
    {
        START_PERF_MEASURE("INIT")
        set_ttsync_enables<TRACK_ALL>(ckernel::TRISC_ID);

        ckernel::trisc::program_bfd<bfd_a>(tensor_shape_A, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        ckernel::trisc::program_bfd<bfd_b>(tensor_shape_B, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
        _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_B>(static_cast<DataFormat>(formats.unpack_A_dst));
        _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_A>(static_cast<DataFormat>(formats.unpack_B_dst));

        // UNPACK_TRANSPOSE_FACES transposes operand B (faces and within faces) on its way into SrcA.
        _llk_unpack_matmul_init_<UNPACK_TRANSPOSE_FACES>(bfd_a, bfd_b, CT_DIM, rt_block, KT_DIM, tensor_shape_A, tensor_shape_B);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            _perf_unpack_matmul_mock<PERF_RUN_TYPE>(LOOP_FACTOR * num_blocks, rt_block, KT_DIM, CT_DIM);
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                // Each block is the next rt_block rows of A; B is shared by every block.
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    for (std::uint32_t j = 0; j < KT_DIM; j++)
                    {
                        _llk_unpack_matmul_(CT_DIM, rt_block, KT_DIM, block * rt_block * KT_DIM + j, j * CT_DIM, tensor_shape_A, tensor_shape_B);
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
    {
        // Unpack half of mm_no_mop_reinit_short (llk_unpack_AB_matmul_init): both descriptors, then the init.
        START_PERF_MEASURE("REINIT")
        ckernel::trisc::program_bfd<bfd_a>(tensor_shape_A, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        ckernel::trisc::program_bfd<bfd_b>(tensor_shape_B, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
        _llk_unpack_matmul_init_<UNPACK_TRANSPOSE_FACES>(bfd_a, bfd_b, CT_DIM, rt_block, KT_DIM, tensor_shape_A, tensor_shape_B);
        PROFILER_SYNC();
        sync_reinit_zone<PERF_RUN_TYPE>();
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
    const std::uint32_t CT_DIM = params.CT_DIM;
    const std::uint32_t RT_DIM = params.RT_DIM;
    const std::uint32_t KT_DIM = params.KT_DIM;
    const ckernel::TensorShape tensor_shape_A =
        ckernel::make_tensor_shape(params.in0_face_r_dim, params.in0_face_c_dim, params.num_faces_r_dim_A, params.num_faces_c_dim_A);
    const ckernel::TensorShape tensor_shape_B =
        ckernel::make_tensor_shape(params.in1_face_r_dim, params.in1_face_c_dim, params.num_faces_r_dim_B, params.num_faces_c_dim_B);
#else
    constexpr ckernel::TensorShape tensor_shape_A = ckernel::make_tensor_shape(in0_face_r_dim, in0_face_c_dim, num_faces_r_dim_A, num_faces_c_dim_A);
    constexpr ckernel::TensorShape tensor_shape_B = ckernel::make_tensor_shape(in1_face_r_dim, in1_face_c_dim, num_faces_r_dim_B, num_faces_c_dim_B);
#endif
    // An output taller than one Dest section runs as blocks of rt_block rows, one section each.
    const std::uint32_t rt_block   = matmul_rows_per_dest_section<dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
    const std::uint32_t num_blocks = RT_DIM / rt_block;

    // ENABLE_2X_FORMAT enables the 2x-packed FP4 matmul path (8 MVMULs per tile vs 16, K-dim halved per
    // MVMUL via the SrcA 2x sub-datum expansion). Set when SrcA/SrcB are configured as MxFp4_2x_A/B.
    const DataFormat src_a_format = static_cast<DataFormat>(formats.math);
    const DataFormat src_b_format = static_cast<DataFormat>(formats.math);
    {
        START_PERF_MEASURE("INIT")
        // Only end-to-end and math-isolate runs use the FPU->PACK dest-dvalid handshake.
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        }

        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_a_format, src_b_format);
        _llk_math_matmul_init_no_mop_<(ckernel::MathFidelity)MATH_FIDELITY, ENABLE_2X_FORMAT>(
            src_a_format, src_b_format, CT_DIM, rt_block, tensor_shape_A, tensor_shape_B);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            _perf_math_matmul_mock<PERF_RUN_TYPE>(LOOP_FACTOR * num_blocks, rt_block, KT_DIM, CT_DIM);
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Same block walk as L1_TO_L1, without signalling the idle pack.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR * num_blocks; loop++)
            {
                for (std::uint32_t i = 0; i < KT_DIM; i++)
                {
                    _llk_math_matmul_block_no_mop_<(ckernel::MathFidelity)MATH_FIDELITY, ENABLE_2X_FORMAT>(
                        src_a_format, src_b_format, CT_DIM, rt_block, tensor_shape_A, tensor_shape_B);
                }
            }
        }
        else
        {
            // One Dest section per block of rt_block x CT_DIM output tiles.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR * num_blocks; loop++)
            {
                for (std::uint32_t i = 0; i < KT_DIM; i++)
                {
                    _llk_math_matmul_block_no_mop_<(ckernel::MathFidelity)MATH_FIDELITY, ENABLE_2X_FORMAT>(
                        src_a_format, src_b_format, CT_DIM, rt_block, tensor_shape_A, tensor_shape_B);
                }
                _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
            }
        }
        PROFILER_SYNC();
    }
    {
        // Math half of mm_no_mop_reinit_short (llk_math_matmul_reinit_no_mop): ALU formats, addrmods and the
        // replay image re-recorded.
        START_PERF_MEASURE("REINIT")
        _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(src_a_format, src_b_format);
        _llk_math_matmul_init_no_mop_<(ckernel::MathFidelity)MATH_FIDELITY, ENABLE_2X_FORMAT>(
            src_a_format, src_b_format, CT_DIM, rt_block, tensor_shape_A, tensor_shape_B);
        PROFILER_SYNC();
        sync_reinit_zone<PERF_RUN_TYPE>();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_matmul.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t CT_DIM = params.CT_DIM;
    const std::uint32_t RT_DIM = params.RT_DIM;
    const ckernel::TensorShape output_shape =
        ckernel::make_tensor_shape(params.in0_face_r_dim, params.in1_face_c_dim, params.num_faces_r_dim_A, params.num_faces_c_dim_B);
    const Operand& buffer_Res = params.buffer_Res;
#else
    constexpr ckernel::TensorShape output_shape = ckernel::make_tensor_shape(in0_face_r_dim, in1_face_c_dim, num_faces_r_dim_A, num_faces_c_dim_B);
#endif
    // An output taller than one Dest section runs as blocks of rt_block rows, one section each.
    const std::uint32_t rt_block   = matmul_rows_per_dest_section<dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
    const std::uint32_t num_blocks = RT_DIM / rt_block;

    {
        START_PERF_MEASURE("INIT")
        // PACK_ISOLATE packs without a math<->pack handshake.
        // Explicitly clear wait_mask: CFG can persist across run types in the same session.
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            set_up_zero_dest_dvalid_handshake_for_pack();
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
        }

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(output_shape, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_matmul_init_(bfd_pack, rt_block, CT_DIM, 1 /*num_subblocks_c_dim*/, output_shape);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            // No dest-dvalid section_done: the isolate packs without a math handshake.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    _llk_pack_matmul_(0 /*start_math_dest_tile_idx*/, block * rt_block * CT_DIM /*start_l1_tile_idx*/, output_shape);
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    _llk_pack_matmul_(0 /*start_math_dest_tile_idx*/, block * rt_block * CT_DIM /*start_l1_tile_idx*/, output_shape);
                    _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
    {
        // Pack has no reinit: the empty zone lets L1_TO_L1 pair it with unpack's REINIT.
        START_PERF_MEASURE("REINIT")
        PROFILER_SYNC();
        sync_reinit_zone<PERF_RUN_TYPE>();
    }
}

#endif
