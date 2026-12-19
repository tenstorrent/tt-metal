// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Blackhole matmul whose unpack MOP streams the non-reused operand (ct_dim > 1 with reuse_a, rt_dim > 1 without).
//
// The MOP steps the streamed operand's L1 base by one tile with CFGSHIFTMASK (base += SCRATCH_SEC0/1), so:
//   - the step is loaded by the unpack execute from the tile sizes in effect then: before the init, the scratch
//     registers are filled with the garbage another op (8-bit tilize, custom_mm) would leave there, and with
//     MATMUL_RECONFIG_AFTER_INIT the tile sizes only become right through a srca/srcb reconfig between the init
//     and the execute;
//   - with MATMUL_KERNEL_BROADCAST_A/B == 1, that operand is read from its tile 0 throughout: the MOP leaves its
//     base alone and the execute replays a pre-MOP sequence without its step load;
//   - the MOP must not round-trip through an unpack GPR (RDCFG -> ADDDMAREG -> WRCFG races on RDCFG): TMP0 is
//     seeded with a sentinel after the init and read back after the last MOP.
//
// in0 (buffer_A) is unpacked to SrcB and in1 (buffer_B) to SrcA, so the SrcA unpacker takes B's format and tile
// size, and the SrcB unpacker A's.
//
// The unpack thread writes, at the first word of result tile CT_DIM * RT_DIM:
//   0  RESULT_MAGIC
//   1  p_gpr_unpack::TMP0 after the matmul (expected TMP0_SENTINEL)

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_defs.h"
#include "params.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_AB_matmul.h"
#include "llk_unpack_common.h"

// Must match test_matmul.py::test_matmul_unpack_step
constexpr std::uint32_t RESULT_MAGIC    = 0x53544550;
constexpr std::uint32_t TMP0_SENTINEL   = 0x5EEDC0DE;
// What custom_mm leaves in a CFGSHIFTMASK scratch register (a Bfp4_b tile, in 16-byte words): never one of this
// test's steps (Float16_b / Bfp8_b tiles are 128 / 68 words).
constexpr std::uint32_t SCRATCH_GARBAGE = 36;
// Tile size a previous op left in the tile-size GPRs when MATMUL_RECONFIG_AFTER_INIT is set (a Float32 tile, in 16-byte
// words): never one of this test's tile sizes.
constexpr std::uint32_t STALE_TILE_SIZE = 256;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_SIZE_UNPACK_A = params.TILE_SIZE_UNPACK_A;
    const std::uint32_t TILE_SIZE_UNPACK_B = params.TILE_SIZE_UNPACK_B;
    const std::uint32_t num_faces_A        = params.num_faces_A;
    const std::uint32_t num_faces_B        = params.num_faces_B;
    const std::uint32_t CT_DIM             = params.CT_DIM;
    const std::uint32_t RT_DIM             = params.RT_DIM;
    const std::uint32_t KT_DIM             = params.KT_DIM;
    const Operand& buffer_A                = params.buffer_A;
    const Operand& buffer_B                = params.buffer_B;
    const Operand& buffer_Res              = params.buffer_Res;
#endif

    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_B_src,
        formats.unpack_A_src,
        formats.unpack_B_dst,
        formats.unpack_A_dst,
        FACE_R_DIM,
        FACE_R_DIM,
        num_faces_B,
        num_faces_A,
        MATMUL_RECONFIG_AFTER_INIT ? STALE_TILE_SIZE : TILE_SIZE_UNPACK_B,
        MATMUL_RECONFIG_AFTER_INIT ? STALE_TILE_SIZE : TILE_SIZE_UNPACK_A);

    // Leave another op's steps in the scratch registers, in stream order with the init that follows.
    TT_SETDMAREG(0, LOWER_HALFWORD(SCRATCH_GARBAGE), 0, LO_16(p_gpr_unpack::TMP0));
    TT_SETDMAREG(0, UPPER_HALFWORD(SCRATCH_GARBAGE), 0, HI_16(p_gpr_unpack::TMP0));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_unpack::TMP0, p_cfg::WRCFG_32b, SCRATCH_SEC0_val_ADDR32);
    TTI_WRCFG(p_gpr_unpack::TMP0, p_cfg::WRCFG_32b, SCRATCH_SEC1_val_ADDR32);
    TTI_NOP;

    constexpr ckernel::TensorShape tensor_shape = ckernel::tensor_shape_from_tile_dims(TILE_R_DIM, TILE_C_DIM);
    _llk_unpack_AB_matmul_init_<MATMUL_KERNEL_BROADCAST_A, MATMUL_KERNEL_BROADCAST_B>(
        0 /*transpose*/, CT_DIM, RT_DIM, KT_DIM, tensor_shape, tensor_shape);

    if constexpr (MATMUL_RECONFIG_AFTER_INIT)
    {
        // Init first, then reconfig to the matmul's operands, as kernels that re-init after another stage do.
        _llk_unpack_reconfig_data_format_srca_impl_<is_fp32_dest_acc_en, p_dim_stride_target::IGNORE>(
            formats.unpack_B_src, formats.unpack_B_dst, TILE_SIZE_UNPACK_B);
        _llk_unpack_reconfig_data_format_srcb_impl_<is_fp32_dest_acc_en, p_dim_stride_target::IGNORE>(
            formats.unpack_A_src, formats.unpack_A_dst, TILE_SIZE_UNPACK_A);
    }

    TT_SETDMAREG(0, LOWER_HALFWORD(TMP0_SENTINEL), 0, LO_16(p_gpr_unpack::TMP0));
    TT_SETDMAREG(0, UPPER_HALFWORD(TMP0_SENTINEL), 0, HI_16(p_gpr_unpack::TMP0));

    for (std::uint32_t j = 0; j < KT_DIM; j++)
    {
        _llk_unpack_AB_matmul_<MATMUL_KERNEL_BROADCAST_A, MATMUL_KERNEL_BROADCAST_B>(
            L1_ADDRESS(buffer_A[0]),
            L1_ADDRESS(buffer_B[0]),
            j,
            j * CT_DIM,
            TILE_SIZE_UNPACK_A,
            TILE_SIZE_UNPACK_B,
            tensor_shape,
            tensor_shape,
            CT_DIM,
            RT_DIM,
            KT_DIM);
    }

    // Every MOP has run once the unpack thread's instructions have drained.
    tensix_sync();
    volatile std::uint32_t* report = reinterpret_cast<volatile std::uint32_t*>(buffer_Res[CT_DIM * RT_DIM]);
    report[1]                      = regfile[p_gpr_unpack::TMP0];
    report[0]                      = RESULT_MAGIC;
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_math_common.h"
#include "llk_math_matmul.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t CT_DIM = params.CT_DIM;
    const std::uint32_t RT_DIM = params.RT_DIM;
    const std::uint32_t KT_DIM = params.KT_DIM;
#endif

    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
    constexpr ckernel::TensorShape tensor_shape = ckernel::tensor_shape_from_tile_dims(TILE_R_DIM, TILE_C_DIM);
    _llk_math_matmul_init_<MATH_FIDELITY, THROTTLE_LEVEL>(tensor_shape, tensor_shape, 0 /*transpose*/, CT_DIM, RT_DIM);
    _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();

    _llk_math_wait_for_dest_available_<dest_sync>();
    for (std::uint32_t j = 0; j < KT_DIM; j++)
    {
        _llk_math_matmul_<MATH_FIDELITY, THROTTLE_LEVEL>(0 /*dest_index*/, CT_DIM, RT_DIM);
    }
    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();

    _llk_math_matmul_uninit_();
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_SIZE_PACK = params.TILE_SIZE_PACK;
    const std::uint32_t CT_DIM         = params.CT_DIM;
    const std::uint32_t RT_DIM         = params.RT_DIM;
    const Operand& buffer_Res          = params.buffer_Res;
#endif

    _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, TILE_SIZE_PACK);
    _llk_pack_init_wrapper_<PackMode::Default, false /*zero_output*/>(formats.pack_dst);
    _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();

    _llk_packer_wait_for_math_done_();
    for (std::uint32_t i = 0; i < CT_DIM * RT_DIM; i++)
    {
        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(i, L1_ADDRESS(buffer_Res[i]));
    }
    _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
}

#endif
