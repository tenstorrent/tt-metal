// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// Parallel FPU matmul (TRISC0-2 -> buffer_C) + isolated SrcS SFPU add (TRISC3 -> buffer_Res).
// FPU path hands Dest to pack through the MATH_PACK semaphore. SFPU path uses UNP_S/SrcS/PACK1 only (no Dest).

#include <cstdint>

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
    const std::uint32_t num_faces_A = params.num_faces_A;
    const std::uint32_t num_faces_B = params.num_faces_B;
    const Operand& buffer_A         = params.buffer_A;
    const Operand& buffer_B         = params.buffer_B;
#endif
    // An output taller than one Dest section runs as blocks of rt_block rows, one section each.
    const std::uint32_t rt_block   = matmul_rows_per_dest_section<dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
    const std::uint32_t num_blocks = RT_DIM / rt_block;

    // compute_kernel_hw_startup work: HW_STARTUP times it, ahead of the op's init that INIT times.
    {
        ZONE_SCOPED("HW_STARTUP")
        // Matmul's hw startup takes the operands reversed: in0 (A) feeds SrcB and in1 (B) feeds SrcA.
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
            static_cast<DataFormat>(formats.unpack_B_dst), static_cast<DataFormat>(formats.unpack_A_dst));
    }
    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
        {
            set_up_dest_dvalid_per_thread<dest_dvalid_client::UNPACK>({dest_dvalid_client::FPU, dest_dvalid_client::PACK});
        }

        // Matmul flips the unpacker roles: _llk_unpack_matmul_init_ arg0 drives UNPACR1/SrcB, arg1 drives
        // UNPACR0/SrcA -- so operand A is recorded under Unp1 and operand B under Unp0 (matches product).
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(
            ckernel::tensor_shape_from_num_faces(FACE_R_DIM, num_faces_A), L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP1;
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
            ckernel::tensor_shape_from_num_faces(FACE_R_DIM, num_faces_B), L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
        constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP0;

        _llk_unpack_matmul_init_<UNPACK_TRANSPOSE_FACES>(bfd_a, bfd_b, CT_DIM, rt_block, KT_DIM);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE || PERF_RUN_TYPE == PerfRunType::SFPU_ISOLATE)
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
                        _llk_unpack_matmul_(CT_DIM, rt_block, KT_DIM, block * rt_block * KT_DIM + j, j * CT_DIM);
                    }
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
    // An output taller than one Dest section runs as blocks of rt_block rows, one section each.
    const std::uint32_t rt_block     = matmul_rows_per_dest_section<dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
    const std::uint32_t num_blocks   = RT_DIM / rt_block;
    const std::uint32_t num_sections = LOOP_FACTOR * num_blocks;

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        _llk_math_pack_sync_init_<dest_sync>();
    }
    // compute_kernel_hw_startup work: HW_STARTUP times it, ahead of the op's init that INIT times.
    {
        ZONE_SCOPED("HW_STARTUP")
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.math), static_cast<DataFormat>(formats.math));
    }
    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            set_up_dest_dvalid_per_thread<dest_dvalid_client::FPU>({dest_dvalid_client::FPU, dest_dvalid_client::PACK});
        }

        _llk_math_matmul_init_<(ckernel::MathFidelity)MATH_FIDELITY, ENABLE_DIRECT_INDEXING, ENABLE_2X_FORMAT>(
            static_cast<DataFormat>(formats.math), static_cast<DataFormat>(formats.math), CT_DIM, rt_block);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE || PERF_RUN_TYPE == PerfRunType::SFPU_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            _perf_math_matmul_mock<PERF_RUN_TYPE>(num_sections, rt_block, KT_DIM, CT_DIM);
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < num_sections; loop++)
            {
                for (std::uint32_t i = 0; i < KT_DIM; i++)
                {
                    _llk_math_matmul_block_(CT_DIM, rt_block);
                }
            }
        }
        else
        {
            // One Dest section per block of rt_block x CT_DIM output tiles.
            for (std::uint32_t loop = 0; loop < num_sections; loop++)
            {
                _llk_math_wait_for_dest_available_();
                for (std::uint32_t i = 0; i < KT_DIM; i++)
                {
                    _llk_math_matmul_block_(CT_DIM, rt_block);
                }
                _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_ISOLATE_SFPU

#include "llk_sfpu/ckernel_sfpu_add.h"
#include "llk_sfpu/ckernel_sfpu_srcs.h"
#include "llk_sfpu_common.h"
#include "llk_sfpu_srcs_api.h"
#include "params.h"
#include "sfpu_srcs_test_helpers.h"

using namespace ckernel;
using namespace ckernel::sfpu;

#ifdef SRCS_FORCED_AHEAD_NOPS
// The add op with SRCS_FORCED_AHEAD_NOPS SFPNOPs before each load phase, so the production SfpuSrcsOpBase<Op, 2>::run is
// the code under test: it issues the unpacks as the op's unpack_pair_ahead says (false: the in0 unpack of slice g+2
// first, so its SrcS write meets the bank slice g still holds, and the in1 unpack after load(); true: the whole pair of
// slice g+3 after load()) while the SFPU thread waits in the NOPs. A wrong result means the SrcS write did not hold.
// Layouts without a split release (calculate()) run unchanged. With THREE_PAIRS the op runs the three-pair order
// whatever its own trait says. The CRTP base is this exact specialization (THREE_PAIRS included), so run() reads the
// unpack_pair_ahead below.
template <typename AddOp, bool THREE_PAIRS = false>
struct ForcedAheadAddOp : SfpuSrcsOpBase<ForcedAheadAddOp<AddOp, THREE_PAIRS>, 2>
{
    using Layout                           = typename AddOp::Layout;
    static constexpr bool hw_clears_valids = AddOp::hw_clears_valids;
    static constexpr bool split_release    = AddOp::split_release;
    // Only a split_release op declares the trait; run() reads it for those only.
    static constexpr bool unpack_pair_ahead = []
    {
        if constexpr (AddOp::split_release)
        {
            return THREE_PAIRS || AddOp::unpack_pair_ahead;
        }
        else
        {
            return false;
        }
    }();

    static void init_op()
    {
        AddOp::init_op();
    }

    static void load()
    {
        for (int n = 0; n < SRCS_FORCED_AHEAD_NOPS; n++)
        {
            TTI_SFPNOP(0, 0, 0);
        }
        AddOp::load();
    }

    static void op_store()
    {
        AddOp::op_store();
    }

    static void calculate()
    {
        AddOp::calculate();
    }
};

#ifdef SRCS_TTI_THREE_PAIRS
// The raw TTI add of the layout an SfpuSrcsOp of the float add is on, whatever impl the dispatcher picked.
template <typename Op>
struct TtiAddOf
{
    using type = Op;
};

template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL>
struct TtiAddOf<SfpuSrcsOp<AddFloatMath<false>, LAYOUT, IMPL>>
{
    using type = SfpuSrcsOp<AddFloatMath<false>, LAYOUT, SfpuImpl::Tti>;
};

template <typename Op>
using ForcedAheadRunOp = ForcedAheadAddOp<typename TtiAddOf<Op>::type, true>;
#else
template <typename Op>
using ForcedAheadRunOp = ForcedAheadAddOp<Op>;
#endif
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const volatile FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT    = params.TILE_CNT;
    const Operand& buffer_S         = params.buffer_S;
    const Operand& buffer_T         = params.buffer_T;
    const Operand& buffer_Res       = params.buffer_Res;
#endif

    const std::uint32_t num_tiles = TILE_CNT;

    const DataFormat unpack_S_dst  = static_cast<DataFormat>(formats.unpack_S_dst);
    const DataFormat pack_S_src    = static_cast<DataFormat>(formats.pack_S_src);
    [[maybe_unused]] const DataFormat l1_in_format  = static_cast<DataFormat>(formats.unpack_S_src);
    [[maybe_unused]] const DataFormat l1_out_format = static_cast<DataFormat>(formats.pack_S_dst);

    // compute_kernel_hw_startup work: HW_STARTUP times it, ahead of the op's init that INIT times.
    {
        ZONE_SCOPED("HW_STARTUP")
        _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();
    }
    {
        START_PERF_MEASURE("INIT")
        // Callers must keep stimuli_T_format == stimuli_S_format (FormatConfig has no unpack_T_* fields), so T is
        // unpacked with S's format.
        // The SrcS layout is known only at runtime, so init and the tile loop each dispatch once.
#ifdef SRCS_FORCED_AHEAD_NOPS
        // The forced-ahead op runs the production run(num_tiles), which unpacks and packs through the buffers init() sets.
        dispatch_sfpu_srcs_op<op::Add<>>(
            unpack_S_dst,
            pack_S_src,
            [&](auto op)
            {
                decltype(op)::init(
                    L1_ADDRESS(buffer_S[0]),
                    L1_ADDRESS(buffer_T[0]),
                    static_cast<DataFormat>(formats.unpack_S_src),
                    L1_ADDRESS(buffer_Res[0]),
                    static_cast<DataFormat>(formats.pack_S_dst));
            });
#else
        // init() takes no format: the L1 formats come per tile from Op::unpack and Op::pack in TILE_LOOP.
        dispatch_sfpu_srcs_op<op::Add<>>(unpack_S_dst, pack_S_src, [&](auto op) { decltype(op)::init(); });
#endif
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::SFPU_ISOLATE)
        {
            dispatch_sfpu_srcs_op<op::Add<>>(
                unpack_S_dst,
                pack_S_src,
                [&](auto op)
                {
#ifndef SRCS_FORCED_AHEAD_NOPS
                    using Op = decltype(op);
#endif
                    for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
                    {
#ifdef SRCS_FORCED_AHEAD_NOPS
                        ForcedAheadRunOp<decltype(op)>::run(num_tiles);
#else
                        // As SfpuOp<op::Add<>, SfpuReg::SrcS, Unpack<S, T>, Pack<Res>>: unpack, pack and tile per tile.
                        for (std::uint32_t tile = 0; tile < num_tiles; ++tile)
                        {
                            Op::unpack(L1_ADDRESS(buffer_S[tile]), L1_ADDRESS(buffer_T[tile]), l1_in_format); // T is unpacked with S's format
                            Op::pack(L1_ADDRESS(buffer_Res[tile]), l1_out_format);
                            Op::run();
                        }
#endif
                    }
                });
        }
        wait_unpack_idle();
        wait_sfpu_idle();
        wait_pack_idle();
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t CT_DIM      = params.CT_DIM;
    const std::uint32_t RT_DIM      = params.RT_DIM;
    const std::uint32_t num_faces   = params.num_faces;
    const Operand& buffer_C         = params.buffer_C;
#endif
    // An output taller than one Dest section runs as blocks of rt_block rows, one section each.
    const std::uint32_t rt_block   = matmul_rows_per_dest_section<dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
    const std::uint32_t num_blocks = RT_DIM / rt_block;
    const ckernel::TensorShape output_shape = ckernel::tensor_shape_from_num_faces(FACE_R_DIM, num_faces);

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();
    }
    // compute_kernel_hw_startup work: HW_STARTUP times it, ahead of the op's init that INIT times.
    {
        ZONE_SCOPED("HW_STARTUP")
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        // matmul_block_init has no pack part on Quasar: the one-tile pack MOP is llk_pack_init's, and pack_block sets the count.
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(output_shape, L1_ADDRESS(buffer_C[0]), formats.pack_dst);
        _llk_pack_init_(ckernel::trisc::BFD_ID_PACK0, output_shape);
    }
    {
        START_PERF_MEASURE("INIT")
        // PACK_ISOLATE packs without a math<->pack handshake.
        // Explicitly clear wait_mask because CFG state can persist across run types.
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            set_up_zero_dest_dvalid_handshake_for_pack();
        }

        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE || PERF_RUN_TYPE == PerfRunType::SFPU_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    _llk_pack_(0 /*start_math_dest_tile_idx*/, block * rt_block * CT_DIM /*start_l1_tile_idx*/, output_shape, rt_block * CT_DIM);
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    _llk_packer_wait_for_math_done_();
                    _llk_pack_(0 /*start_math_dest_tile_idx*/, block * rt_block * CT_DIM /*start_l1_tile_idx*/, output_shape, rt_block * CT_DIM);
                    _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
