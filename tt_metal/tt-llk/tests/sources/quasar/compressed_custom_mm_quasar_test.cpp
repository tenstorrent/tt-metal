// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Buffers, all written to L1 already packed by the Python test:
//   buffer_A: TILE_CNT tiles of two M x 16 faces, in0 is the last kt_dim of them
//   buffer_B: the compressed in1 stream
//   buffer_C: the metadata, one word per in1 tile
//   buffer_Res: ct_dim output tiles of two M x 16 faces
//
// The K tiles are split over NUM_EXECUTE_CALLS calls of the op, back to back and every call on the same share, and
// all calls accumulate into the same output tiles. With INIT_PER_CALL every call of the unpack thread has an init and
// an uninit of its own, so a call starts right after the uninit of the one before. Otherwise all calls run between one
// init and one uninit.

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
#include "experimental/llk_unpack_compressed_custom_mm.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    const ckernel::TensorShape tensor_shape_A =
        ckernel::make_tensor_shape(params.in0_face_r_dim, params.in0_face_c_dim, params.num_faces_r_dim_A, params.num_faces_c_dim_A);

    set_ttsync_enables<TRACK_ALL>(ckernel::TRISC_ID);
    // The unpacker takes the address of the weight stream in 16 B units. The metadata address is a byte address, not
    // L1_ADDRESS(): the RISC-V reads it.
    const std::uint32_t base_address_in1  = L1_ADDRESS(params.buffer_B[0]);
    const std::uint32_t base_address_meta = params.buffer_C[0];

    // Same unpacker roles as matmul: in0 -> UNPACR1/SrcB, in1 -> UNPACR0/SrcA.
    // The in1 descriptor only gives the 32x32 tile shape, each tile's address and format come from the metadata.
    constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP1;
    constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP0;
    ckernel::trisc::program_bfd<bfd_a>(tensor_shape_A, L1_ADDRESS(params.buffer_A[0]), formats.unpack_A_src);
    ckernel::trisc::program_bfd<bfd_b>(ckernel::DEFAULT_TENSOR_SHAPE, base_address_in1, formats.unpack_B_src);
    _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_B>(static_cast<DataFormat>(formats.unpack_A_dst));
    _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_A>(static_cast<DataFormat>(formats.unpack_B_dst));

    // buffer_A holds TILE_CNT in0 tiles and the op multiplies the last KT_DIM of them, so that in0 does not always
    // start at tile 0 of its buffer descriptor.
    const std::uint32_t start_l1_tile_idx_0 = params.TILE_CNT - params.KT_DIM;

    // Leave every counter of both unpackers at a value another op could have left there: the op must not depend on
    // them.
    constexpr std::uint32_t STALE_COUNTER_VALUE = 3;
    for (const std::uint32_t unpacker : {ckernel::p_unpacr::UNP_A, ckernel::p_unpacr::UNP_B})
    {
        for (const std::uint32_t counter : {ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_set_inc_sel::FACE_SEL, ckernel::p_set_inc_sel::ROW_SEL})
        {
            TT_SET_SRC_TILE_FACE_ROW_IDX(counter, unpacker, STALE_COUNTER_VALUE);
            TT_SET_DST_TILE_FACE_ROW_IDX(counter, unpacker, STALE_COUNTER_VALUE);
        }
    }

    LLK_ASSERT(
        params.NUM_EXECUTE_CALLS >= 1 && params.KT_DIM % params.NUM_EXECUTE_CALLS == 0, "compressed_custom_mm: every call takes the same share of the K tiles");
    // One metadata word per weight tile.
    constexpr std::uint32_t meta_bytes_per_tile = sizeof(std::uint32_t);

    const std::uint32_t kt_dim_per_call     = params.KT_DIM / params.NUM_EXECUTE_CALLS;
    const std::uint32_t meta_bytes_per_call = kt_dim_per_call * params.CT_DIM * meta_bytes_per_tile;

    for (std::uint32_t call = 0; call < params.NUM_EXECUTE_CALLS; call++)
    {
        // Every call takes its own part of the metadata and of in0. The offsets in the metadata count from the start
        // of the weight stream, so the stream address is the same for all calls.
        const std::uint32_t call_address_meta = base_address_meta + call * meta_bytes_per_call;
        const std::uint32_t call_start_tile_0 = start_l1_tile_idx_0 + call * kt_dim_per_call;

        if (params.INIT_PER_CALL || call == 0)
        {
            _llk_unpack_compressed_custom_mm_init_(bfd_a, bfd_b, tensor_shape_A);
        }
        _llk_unpack_compressed_custom_mm_(base_address_in1, call_address_meta, kt_dim_per_call, params.CT_DIM, call_start_tile_0, tensor_shape_A);
        if (params.INIT_PER_CALL || call + 1 == params.NUM_EXECUTE_CALLS)
        {
            _llk_unpack_compressed_custom_mm_uninit_();
        }
    }

    // The check on the uninit. With the ARG FIFO off again, an UNPACR0 instruction reads what its buffer descriptor
    // points at: this one unpacks the first face of the in0 buffer, without Dvalid, so math never sees it. Had the
    // uninit left the ARG FIFO on, the instruction would wait for an entry that nobody pushes, and this thread would
    // never finish. What it unpacks is not checked.
    TTI_UNPACR0_TILE(0 /*Dst_Tile_Idx*/, 0 /*Src_Tile_Idx*/, bfd_a, 0 /*SetDatValid*/);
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
    // One execute per execute call of the unpack thread, all of them into the same Dest tiles.
    //
    // With more than one call the math thread is held back in front of every execute, as in the Blackhole test of this
    // op, so that the unpack thread runs ahead of math until the hardware stops it. A call with enough tiles fills the
    // ARG FIFO, and the store of the next entry is held until math takes a tile. A shorter call is pushed whole, and
    // with INIT_PER_CALL the entries of the second call can follow before the uninit of the first has turned the ARG
    // FIFO off. Either way the end of a call comes while math is still behind. A single call runs with the timing the
    // two threads have.
    constexpr std::uint32_t math_hold_back_cycles = 2000;
    const std::uint32_t kt_dim_per_call           = params.KT_DIM / params.NUM_EXECUTE_CALLS;
    for (std::uint32_t call = 0; call < params.NUM_EXECUTE_CALLS; call++)
    {
        if (params.NUM_EXECUTE_CALLS > 1)
        {
            const std::uint64_t hold_back_start = ckernel::read_wall_clock();
            while (ckernel::read_wall_clock() - hold_back_start < math_hold_back_cycles)
            {
            }
        }
        _llk_math_compressed_custom_mm_(dst_index, kt_dim_per_call, params.CT_DIM);
    }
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
