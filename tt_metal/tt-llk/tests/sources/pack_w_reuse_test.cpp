// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The W offset reuse of llk_pack_block (llk_pack_w_take) through the compute API's pack_block (pack_api_shim.h, arm W): every block
// of NT tiles goes to output A through the W form, and after it (w_case 't') one ordinary per tile pack of the same DEST block goes to
// output B, a second CB of the same format. That pack writes the destination and the W stride cache is stale: the next block to A
// must program its base again (LLK_PACK_W_INVALIDATE in program_packer_destination_t). w_case 'n' packs no tile to B: A's blocks
// continue with the W counter. 'k' and 'z' run a fast tilize init and uninit, or a pack untilize init and uninit, between the
// blocks instead (the other writers of the destination that invalidate the W state). w_arm 'W' forces the W form, '0' lets the
// form tables pick it (Float32 with a 32 bit DEST). Checked by test_pack_w_reuse.py (Blackhole).

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "params.h"

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

namespace
{
constexpr std::uint32_t NT = 2; // tiles per block
} // namespace

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_A.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
    const Operand& buffer_A = params.buffer_A;
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, 4, 4);
    _llk_unpack_A_init_<BroadcastType::NONE, false /* acc_to_dest */, EltwiseBinaryReuseDestType::NONE, false /* unpack_to_dest */>(
        0, 0, ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, 4), formats.unpack_A_src, formats.unpack_A_dst);
    for (std::uint32_t block = 0; block < W_BLOCKS; block++)
    {
        for (std::uint32_t t = 0; t < NT; t++)
        {
            _llk_unpack_A_<BroadcastType::NONE, false /* acc_to_dest */, EltwiseBinaryReuseDestType::NONE, false /* unpack_to_dest */>(
                L1_ADDRESS(buffer_A[block * NT + t]), formats.unpack_A_src, formats.unpack_A_dst);
        }
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_lib_math_wrappers.h"
#include "llk_math_common.h"

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
    _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
    _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, false, PackMode::Default>(
        ckernel::DEFAULT_TENSOR_SHAPE, formats.math);
    for (std::uint32_t block = 0; block < W_BLOCKS; block++)
    {
        _llk_math_wait_for_dest_available_<dest_sync>();
        for (std::uint32_t t = 0; t < NT; t++)
        {
            _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, false>(
                t, formats.math, formats.math, ckernel::DEFAULT_TENSOR_SHAPE);
        }
        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "experimental/llk_pack_fast_tilize.h"
#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"
#include "llk_pack_untilize.h"
#include "params.h"
#define PACK_API_SHIM_OUT2 17
#include "pack_api_shim.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(ARCH_BLACKHOLE) && PACK_API_SHIM_PR
    const Operand& buffer_Res    = params.buffer_Res;
    constexpr std::uint32_t cb_a = PACK_API_SHIM_OUT, cb_b = PACK_API_SHIM_OUT2;
    const std::uint32_t page   = (L1_ADDRESS(buffer_Res[1]) - L1_ADDRESS(buffer_Res[0])) << 4; // bytes of a 32x32 tile
    const std::uint32_t base_a = L1_ADDRESS(buffer_Res[0]);
    // output B follows the W_BLOCKS * NT tiles of A (the python side reads it from the same offset)
    const std::uint32_t base_b = base_a + (W_BLOCKS * NT * page) / 16;

    _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, ckernel::PackMode::Default>(
        formats.pack_src, formats.pack_dst, SCALE_DATUM_SIZE(formats.pack_dst, TILE_C_DIM * TILE_R_DIM));
    _llk_pack_init_wrapper_<ckernel::PackMode::Default, false /* zero_output */>(formats.pack_dst, FACE_R_DIM, TILE_C_DIM, 4 /* num_faces */);
    // the metal CB pointers carry the packer's one word offset: the tile address helper subtracts it (as in pack_api_test.cpp)
    pack_api_shim::cb_bind(cb_a, base_a + 1, page / 16, W_BLOCKS * NT);
    pack_api_shim::cb_bind(cb_b, base_b + 1, page / 16, W_BLOCKS);
    _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();

    for (std::uint32_t block = 0; block < W_BLOCKS; block++)
    {
        _llk_packer_wait_for_math_done_();
        pack_api_shim::pack_block<NT, is_fp32_dest_acc_en, 0 /* matmul_kt */, w_arm>(0 /* start_tile_index */, cb_a);
        if constexpr (w_case == 't')
        {
            // an ordinary per tile pack to output B: its destination write makes the W state of output A stale
            const std::uint32_t addr_b = get_output_tile_address<false, PackMode::Default>(get_output_id(cb_b), 0);
            _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(0 /* tile_index */, addr_b);
            pack_api_shim::cb_push_back(cb_b, 1);
        }
        else if constexpr (w_case == 'k')
        {
            _llk_pack_fast_tilize_init_<dest_sync, is_fp32_dest_acc_en>(is_fp32_dest_acc_en, formats.pack_dst, 2, 4, formats.pack_src);
            _llk_pack_fast_tilize_uninit_<dest_sync, is_fp32_dest_acc_en>(formats.pack_dst, FACE_R_DIM, 4, formats.pack_src);
            _llk_pack_init_wrapper_<ckernel::PackMode::Default, false /* zero_output */>(formats.pack_dst, FACE_R_DIM, TILE_C_DIM, 4 /* num_faces */);
        }
        else if constexpr (w_case == 'z')
        {
            _llk_pack_untilize_init_wrapper_<NT, NT>(formats.pack_src, formats.pack_dst, FACE_R_DIM, 4);
            _llk_init_packer_dest_offset_registers_<dest_sync>();
            _llk_pack_untilize_uninit_wrapper_(formats.pack_src, FACE_R_DIM);
            _llk_init_packer_dest_offset_registers_<dest_sync>();
            _llk_pack_init_wrapper_<ckernel::PackMode::Default, false /* zero_output */>(formats.pack_dst, FACE_R_DIM, TILE_C_DIM, 4 /* num_faces */);
        }
        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
        pack_api_shim::cb_push_back(cb_a, NT);
    }
#endif
}

#endif
