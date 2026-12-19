// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The compute API's constant-output reconfigure (pack_api_shim.h) of one output, before and after every other writer of the
// packer fields it writes (Blackhole); the steps (RL_STEPS) are named in test_pack_reconfig_live.py. A reconfigure step ('R')
// packs its own four tiles of the input to its own four result tiles; the writer steps pack nothing. The check steps ('O', 'G') read
// the state they are about back, and make the next 'R' step leave its first result tile unwritten where it is wrong.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "params.h"

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

namespace
{
constexpr std::uint32_t NT = 4;
} // namespace

#ifdef LLK_TRISC_UNPACK

#include "llk_fp32_dest_acc.h"
#include "llk_unpack_A.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
    const Operand& buffer_A = params.buffer_A;
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, 4, 4);
    _llk_unpack_A_init_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, false>(
        0, 0, ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, 4), formats.unpack_A_src, formats.unpack_A_dst);
    std::uint32_t r = 0;
    for (int s = 0; s < RL_NSTEPS; s++)
    {
        const char step = RL_STEPS[s];
        if (step == 'R')
        {
            for (std::uint32_t t = 0; t < NT; t++)
            {
                _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, false>(
                    L1_ADDRESS(buffer_A[r * NT + t]), formats.unpack_A_src, formats.unpack_A_dst);
            }
            r++;
        }
        else if (step == 'M')
        {
            // the compute API's reconfig_data_format to another input and back (unpack side)
            constexpr std::uint32_t alt = ckernel::to_underlying(DataFormat::Float16);
            _llk_unpack_reconfig_data_format_srca_impl_<is_fp32_dest_acc_en, p_dim_stride_target::IGNORE>(alt, alt, 2048);
            _llk_unpack_reconfig_data_format_srca_impl_<is_fp32_dest_acc_en, p_dim_stride_target::IGNORE>(
                formats.unpack_A_src, formats.unpack_A_dst, SCALE_DATUM_SIZE(formats.unpack_A_src, TILE_C_DIM * TILE_R_DIM));
        }
        else if (step == 'S')
        {
            if constexpr (is_fp32_dest_acc_en)
            {
                _llk_set_fp32_dest_acc_<ThreadId::UnpackThreadId>(false);
                _llk_set_fp32_dest_acc_<ThreadId::UnpackThreadId>(true);
            }
        }
        else if (step == 'O')
        {
            // the other FP32 DEST mode and back to the kernel's (the pack thread reconfigures at the other mode in between)
            _llk_set_fp32_dest_acc_<ThreadId::UnpackThreadId>(!is_fp32_dest_acc_en);
            _llk_set_fp32_dest_acc_<ThreadId::UnpackThreadId>(is_fp32_dest_acc_en);
        }
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_fp32_dest_acc.h"
#include "llk_lib_math_wrappers.h"
#include "llk_math_common.h"

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
    _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
    _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, false, PackMode::Default>(
        ckernel::DEFAULT_TENSOR_SHAPE, formats.math);
    for (int s = 0; s < RL_NSTEPS; s++)
    {
        const char step = RL_STEPS[s];
        if (step == 'R')
        {
            _llk_math_wait_for_dest_available_<dest_sync>();
            for (std::uint32_t t = 0; t < NT; t++)
            {
                _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, false>(
                    t, formats.math, formats.math, ckernel::DEFAULT_TENSOR_SHAPE);
            }
            _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
        }
        else if (step == 'M')
        {
            // the compute API's reconfig_data_format to another input and back (math side)
            _llk_math_reconfig_data_format_srca_<is_fp32_dest_acc_en>(ckernel::to_underlying(DataFormat::Float16));
            _llk_math_reconfig_data_format_srca_<is_fp32_dest_acc_en>(formats.math);
        }
        else if (step == 'S')
        {
            if constexpr (is_fp32_dest_acc_en)
            {
                _llk_set_fp32_dest_acc_<ThreadId::MathThreadId>(false);
                _llk_set_fp32_dest_acc_<ThreadId::MathThreadId>(true);
            }
        }
        else if (step == 'O')
        {
            _llk_set_fp32_dest_acc_<ThreadId::MathThreadId>(!is_fp32_dest_acc_en);
            _llk_set_fp32_dest_acc_<ThreadId::MathThreadId>(is_fp32_dest_acc_en);
        }
    }
}

#endif

#ifdef LLK_TRISC_PACK

#if RL_HAS_OUT2
// a second output of the same pack format and two faces (the 'G' step), next to the first's four
#define PACK_API_SHIM_OUT2           17
#define PACK_API_SHIM_OUT2_NUM_FACES 2
#endif
#if RL_LINKS_FAST_UNTILIZE
#include "experimental/llk_fast_untilize_common.h"
#include "experimental/llk_pack_fast_untilize.h"
#endif
#if RL_LINKS_FAST_TILIZE
#include "experimental/llk_pack_fast_tilize.h"
#endif
#include "llk_fp32_dest_acc.h"
#if !RL_LINKS_UNTILIZE
#define LLK_TEST_WRAPPERS_NO_PACK_UNTILIZE
#endif
#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"
#if RL_LINKS_PACK_ROWS
#include "llk_pack_rows.h"
#endif
#if RL_LINKS_UNTILIZE
#include "llk_pack_untilize.h"
#endif
#include "pack_api_shim.h"

#if PACK_API_SHIM_PR && defined(LLK_PACK_SHARED_DEST_RD_CTRL_API) && !RL_LINKS_PACK_ROWS && !RL_HAS_OUT2
// A chain with an O step and no W step is the kernel whose pack reconfigure is a no-op: the FP32 DEST switch back to the kernel's mode owns dest_rd_ctrl.
constexpr std::uint32_t rl_skip_all = ckernel::packer::llk_pack_reconfig_skip_all<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), /*gate=*/false>(
    pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face);
static_assert((rl_skip_all & ckernel::packer::LLK_PACK_RECONFIG_SKIP_ALL) != 0, "the O chain without a W step is a SKIP_ALL kernel");
constexpr ckernel::packer::llk_pack_dest_rd_ctrl_t rl_shared =
    ckernel::packer::llk_pack_shared_dest_rd_ctrl<is_fp32_dest_acc_en, DST_SYNC_MODE>(pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face);
static_assert(rl_shared.shared, "a SKIP_ALL kernel has one dest_rd_ctrl word for every pack output");
static_assert(
    rl_shared.bits == ckernel::packer::pack_dest_rd_ctrl_bits<is_fp32_dest_acc_en>(PACK_IN, PACK_OUT),
    "the shared word is the one hw_configure wrote for the output");
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(ARCH_BLACKHOLE)
    const Operand& buffer_Res = params.buffer_Res;
    constexpr std::uint32_t cb  = PACK_API_SHIM_OUT;
    const std::uint32_t page    = (L1_ADDRESS(buffer_Res[1]) - L1_ADDRESS(buffer_Res[0])) << 4;
    const std::uint32_t src     = formats.pack_src;
    const std::uint32_t dst     = formats.pack_dst;

    _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(src, dst, SCALE_DATUM_SIZE(dst, TILE_C_DIM * TILE_R_DIM));
    pack_api_shim::cb_bind(cb, L1_ADDRESS(buffer_Res[0]), page / 16, RL_NR * NT);
#if RL_HAS_OUT2
    pack_api_shim::cb_bind(PACK_API_SHIM_OUT2, L1_ADDRESS(buffer_Res[0]), page / 16, RL_NR * NT);
#endif
    pack_api_shim::pack_init(cb);
    _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();

    std::uint32_t r = 0;
    // a check step found the state wrong: the next 'R' step leaves its first result tile unwritten, which its golden compare catches
    bool bad = false;
    for (int s = 0; s < RL_NSTEPS; s++)
    {
        switch (RL_STEPS[s])
        {
            case 'R':
            {
                _llk_packer_wait_for_math_done_();
#if PACK_API_SHIM_PR
                pack_api_shim::pack_reconfig_data_format<is_fp32_dest_acc_en, cb>();
#else
                pack_api_shim::pack_reconfig_data_format<is_fp32_dest_acc_en>(cb);
#endif
                // the default program back after another pack program, the strides left to the reconfigure
                _llk_pack_init_<PackMode::Default, false, false, true>(src, FACE_R_DIM, TILE_C_DIM, 4, 1, false);
                for (std::uint32_t t = 0; t < NT; t++)
                {
                    if (!(bad && t == 0))
                    {
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en, PackMode::Default>(t, L1_ADDRESS(buffer_Res[r * NT + t]));
                    }
                }
                _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                bad = false;
                r++;
                break;
            }
#if RL_LINKS_UNTILIZE
            case 'U': // pack untilize
                _llk_pack_untilize_init_wrapper_<NT, NT>(src, dst, FACE_R_DIM, 4);
                _llk_init_packer_dest_offset_registers_<dest_sync>();
                _llk_pack_untilize_uninit_wrapper_(src, FACE_R_DIM);
                _llk_init_packer_dest_offset_registers_<dest_sync>();
                break;
#endif
#if RL_LINKS_UNTILIZE
            case 'u': // pack untilize init left in place (no uninit): its Z stride stays until the next reconfigure writes the strides
                _llk_pack_untilize_init_wrapper_<NT, NT>(src, dst, FACE_R_DIM, 4);
                _llk_init_packer_dest_offset_registers_<dest_sync>();
                break;
#endif
#if RL_LINKS_FAST_UNTILIZE
            case 'F': // fast untilize, its pack uninit called
                ckernel::_llk_pack_fast_untilize_init_<ckernel::FAST_UNTILIZE_MAX_UNIT_DIM, NT>(src, dst);
                ckernel::_llk_pack_fast_untilize_uninit_(src);
                _llk_init_packer_dest_offset_registers_<dest_sync>();
                break;
#endif
#if RL_LINKS_FAST_TILIZE
            case 'T': // fast tilize
                _llk_pack_fast_tilize_init_<dest_sync, is_fp32_dest_acc_en>(is_fp32_dest_acc_en, dst, 2, 4, src);
                _llk_pack_fast_tilize_uninit_<dest_sync, is_fp32_dest_acc_en>(dst, FACE_R_DIM, 4, src);
                break;
#endif
#if RL_LINKS_PACK_ROWS
            case 'W': // pack_rows
                _llk_pack_rows_init_(16);
                _llk_pack_rows_uninit_();
                break;
#endif
            case 'S': // the run-time FP32 DEST switch, off and back on (compute API: llk_pack_wait_fp32_dest_acc)
                if constexpr (is_fp32_dest_acc_en)
                {
                    pack_api_shim::pack_wait_fp32_dest_acc(false);
                    pack_api_shim::pack_wait_fp32_dest_acc(true);
                }
                break;
#if PACK_API_SHIM_PR
            case 'O': // the other FP32 DEST mode and back (compute API: enable/disable_fp32_dest_acc around a reconfigure at the other mode), then the
                      // reconfigure at the kernel's mode
            {
                pack_api_shim::pack_wait_fp32_dest_acc(!is_fp32_dest_acc_en);
                pack_api_shim::pack_reconfig_data_format<!is_fp32_dest_acc_en, cb>();
                pack_api_shim::pack_wait_fp32_dest_acc(is_fp32_dest_acc_en);
                pack_api_shim::pack_reconfig_data_format<is_fp32_dest_acc_en, cb>();
                // PCK_DEST_RD_CTRL, read back behind a drain, is the word the kernel's own mode wrote at hw_configure
                tensix_sync();
                const ckernel::packer::dest_rd_ctrl_t now = ckernel::packer::read_dest_rd_ctrl();
                const std::uint32_t got                   = now.PCK_DEST_RD_CTRL_Read_32b_data | (now.PCK_DEST_RD_CTRL_Read_unsigned << 1) |
                                          (now.PCK_DEST_RD_CTRL_Read_int8 << 2) | (now.PCK_DEST_RD_CTRL_Round_10b_mant << 3);
                bad = bad || got != ckernel::packer::pack_dest_rd_ctrl_bits<is_fp32_dest_acc_en>(src, dst);
                break;
            }
#endif
#if PACK_API_SHIM_PR && RL_HAS_OUT2 && defined(ENABLE_LLK_ASSERT)
            case 'G': // reconfigure to the two face output, then from it to the four face one of the same pack format: the block pack flags follow the new
                      // output
                pack_api_shim::pack_reconfig_data_format<is_fp32_dest_acc_en, PACK_API_SHIM_OUT2>();
                bad = bad || ckernel::packer::llk_assert_pack_block_faces4;
                pack_api_shim::pack_reconfig_data_format<is_fp32_dest_acc_en, PACK_API_SHIM_OUT2, cb>();
                bad = bad || !ckernel::packer::llk_assert_pack_block_faces4;
                break;
#endif
            case 'Z': // the experimental compute API's direct W stride writes (sdpa.h, face_compressed_mm.h): halve, then restore
#ifdef LLK_PACK_LIVE_OUTPUT
                ckernel::packer::llk_pack_live_forget();
#endif
                cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Wstride_RMW>((TILE_NUM_FACES / 2) * FACE_C_DIM * FACE_R_DIM * 2);
#ifdef LLK_PACK_LIVE_OUTPUT
                ckernel::packer::llk_pack_live_forget();
#endif
                cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Wstride_RMW>(TILE_NUM_FACES * FACE_C_DIM * FACE_R_DIM * 2);
                break;
            case 'h': // the same writer left in place: halved, not restored; the next reconfigure must write the strides again
#ifdef LLK_PACK_LIVE_OUTPUT
                ckernel::packer::llk_pack_live_forget();
#endif
                cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Wstride_RMW>((TILE_NUM_FACES / 2) * FACE_C_DIM * FACE_R_DIM * 2);
                break;
            case 'I': // a default pack init with its strides
                _llk_pack_init_<PackMode::Default, false, false, false>(src, FACE_R_DIM, TILE_C_DIM, 4, 1, false);
                break;
            default: // 'M': unpack and math only
                break;
        }
    }
#endif
}

#endif
