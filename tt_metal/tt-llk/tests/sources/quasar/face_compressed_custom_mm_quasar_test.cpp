// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Buffers, all written to L1 already packed by the Python test:
//   buffer_A: TILE_CNT tiles of two M x 16 faces, in0 is the last kt_dim of them
//   buffer_B: the compressed in1 stream, one stored face after another
//   buffer_C: the metadata, four words per in1 tile
//   buffer_Res: ct_dim output tiles of two M x 16 faces
//
// Only the unpack thread differs from compressed_custom_mm_quasar_test.cpp.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "quasar_test_common.h"
#include "sfpu_stub.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "experimental/llk_unpack_face_compressed_custom_mm.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    const ckernel::TensorShape tensor_shape_A =
        ckernel::make_tensor_shape(params.in0_face_r_dim, params.in0_face_c_dim, params.num_faces_r_dim_A, params.num_faces_c_dim_A);
    // One 16x16 face: what one UNPACR0_TILE of the op unpacks.
    constexpr ckernel::TensorShape face_shape =
        ckernel::make_tensor_shape(ckernel::MAX_FACE_R_DIM, ckernel::MAX_FACE_C_DIM, 1 /*num_faces_r_dim*/, 1 /*num_faces_c_dim*/);

    set_ttsync_enables<TRACK_ALL>(ckernel::TRISC_ID);
    // Same unpacker roles as matmul: in0 -> UNPACR1/SrcB, in1 -> UNPACR0/SrcA.
    // The in1 descriptor only gives the face shape, each face's address and format come from the metadata.
    constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP1;
    constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP0;
    ckernel::trisc::program_bfd<bfd_a>(tensor_shape_A, L1_ADDRESS(params.buffer_A[0]), formats.unpack_A_src);
    ckernel::trisc::program_bfd<bfd_b>(face_shape, L1_ADDRESS(params.buffer_B[0]), formats.unpack_B_src);
    _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_B>(static_cast<DataFormat>(formats.unpack_A_dst));
    _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_A>(static_cast<DataFormat>(formats.unpack_B_dst));

    // buffer_A holds TILE_CNT in0 tiles and the op multiplies the last KT_DIM of them, so that in0 does not always
    // start at tile 0 of its buffer descriptor.
    const std::uint32_t start_l1_tile_idx_0 = params.TILE_CNT - params.KT_DIM;

    // Leave every counter of UNPACR0 at a value another op could have left there: the op must not depend on them.
    constexpr std::uint32_t STALE_COUNTER_VALUE = 3;
    for (const std::uint32_t counter : {ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_set_inc_sel::FACE_SEL, ckernel::p_set_inc_sel::ROW_SEL})
    {
        TT_SET_SRC_TILE_FACE_ROW_IDX(counter, ckernel::p_unpacr::UNP_A, STALE_COUNTER_VALUE);
        TT_SET_DST_TILE_FACE_ROW_IDX(counter, ckernel::p_unpacr::UNP_A, STALE_COUNTER_VALUE);
    }

    _llk_unpack_face_compressed_custom_mm_init_(bfd_a, bfd_b, tensor_shape_A);
    // The metadata address is a byte address, not L1_ADDRESS(): the RISC-V reads it.
    _llk_unpack_face_compressed_custom_mm_(
        L1_ADDRESS(params.buffer_B[0]), params.buffer_C[0], params.KT_DIM, params.CT_DIM, start_l1_tile_idx_0, tensor_shape_A);
    _llk_unpack_face_compressed_custom_mm_uninit_();
}

#endif

#ifdef LLK_TRISC_MATH

#include "experimental/llk_math_compressed_custom_mm.h"
#include "llk_math_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    const ckernel::TensorShape tensor_shape_A =
        ckernel::make_tensor_shape(params.in0_face_r_dim, params.in0_face_c_dim, params.num_faces_r_dim_A, params.num_faces_c_dim_A);

    set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
    const DataFormat math_format = static_cast<DataFormat>(formats.math);
    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);

    _llk_math_compressed_custom_mm_init_<static_cast<ckernel::MathFidelity>(MATH_FIDELITY)>(math_format, math_format, tensor_shape_A);
    // The init has recorded how many Dest rows an output tile takes, which is what get_dest_max_tiles counts in.
    constexpr std::uint32_t dst_index = 0;
    LLK_ASSERT(
        (dst_index + params.CT_DIM <= ckernel::trisc::get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en>()),
        "compressed_custom_mm: CT_DIM output tiles overrun the Dest section");
    _llk_math_compressed_custom_mm_(dst_index, params.KT_DIM, params.CT_DIM);
    _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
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
    // Output tile [M, 32]: the rows of in0 by the columns of in1.
    const ckernel::TensorShape output_shape =
        ckernel::make_tensor_shape(params.in0_face_r_dim, params.in1_face_c_dim, params.num_faces_r_dim_A, params.num_faces_c_dim_B);

    set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
    constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
    ckernel::trisc::program_bfd<bfd_pack>(output_shape, L1_ADDRESS(params.buffer_Res[0]), formats.pack_dst);
    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());

    _llk_pack_matmul_init_(bfd_pack, 1 /*subblock_r_dim*/, params.CT_DIM, 1 /*num_subblocks_c_dim*/, output_shape);
    _llk_pack_matmul_(0 /*start_math_dest_tile_idx*/, 0 /*start_l1_tile_idx*/, output_shape);
    _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
}

#endif
