// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Buffers, all written to L1 already packed by the Python test:
//   buffer_A: START_L1_TILE_IDX_0 + kt_dim tiles of two M x 16 faces, in0 is the last kt_dim of them
//   buffer_B: the compressed in1 stream, one stored tile after another
//   buffer_C: the metadata, one word per in1 tile
//   buffer_Res: ct_dim output tiles of two M x 16 faces
//
// One call of the op has to fit one Dest section, so an output that is wider runs as blocks of one section each. A
// block multiplies in0 with the next columns of in1, and at its end math hands the section to pack. In SyncHalf mode
// the block after it then runs in the other Dest bank. The metadata holds one block after another.
//
// Math and pack hand Dest over with the semaphore scheme, which is the one the compute API uses on Quasar. In that
// scheme the math thread keeps the base of the bank it writes, and the execute of the op starts its output there.
//
// The K tiles of a block are split over NUM_EXECUTE_CALLS calls of the op, back to back and every call on the same
// share, and all calls accumulate into the output tiles of the block. With INIT_PER_CALL every call of the unpack
// thread has an init and an uninit of its own, so a call starts right after the uninit of the one before. Otherwise
// all calls run between one init and one uninit.
//
// With COMPRESSED_MM_PER_FACE the unpack thread runs the face version of the op. buffer_B then holds one stored face
// after another and buffer_C four words per in1 tile, from byte COMPRESSED_MM_FACE_META_OFFSET_BYTES of the buffer on.
// The math and the pack thread are the same for both versions.
//
// The source is laid out as the L1_TO_L1 run of a perf test: the profiler zones INIT, TILE_LOOP and UNINIT, and the
// work of TILE_LOOP repeated LOOP_FACTOR times. The functional test runs it with a loop factor of 1.

#include <cstdint>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "perf.h"
#include "profiler.h"
#include "quasar_test_common.h"

// The idle SFPU thread opens the UNINIT zone of this kernel too.
#define SFPU_STUB_UNINIT_ZONE
#include "sfpu_stub.h"

// dest_sync, is_fp32_dest_acc_en and RUNTIME_PARAMETERS for the helpers below.
#include "params.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

// An output tile is [M, 32] with M <= 8. In Dest that is the smallest footprint there is, 16 rows.
constexpr ckernel::trisc::DstTileShape OUTPUT_DEST_TILE_SHAPE = ckernel::trisc::DstTileShape::Tile32x8;

// How the test splits a run: the output into blocks of one Dest section, and the K tiles of a block over the execute
// calls. Every thread takes the split from the helpers below, because the threads hang when they disagree on it.
// Each helper returns one number: with the three in one struct the compiler computes kt_dim_per_call *
// ct_dim_per_block again in every call of the unpack thread, inside TILE_LOOP.

// Output tiles of one Dest section, which is one block.
inline std::uint32_t compressed_mm_ct_dim_per_block(RUNTIME_PARAMETERS params)
{
    return tiles_per_dest_section<dest_sync, is_fp32_dest_acc_en, OUTPUT_DEST_TILE_SHAPE>(params.CT_DIM);
}

// Dest sections the output takes.
inline std::uint32_t compressed_mm_dest_blocks(RUNTIME_PARAMETERS params)
{
    return dest_section_count(params.CT_DIM, compressed_mm_ct_dim_per_block(params));
}

// K tiles of one execute call.
inline std::uint32_t compressed_mm_kt_dim_per_call(RUNTIME_PARAMETERS params)
{
    LLK_ASSERT(
        params.NUM_EXECUTE_CALLS >= 1 && params.KT_DIM % params.NUM_EXECUTE_CALLS == 0, "compressed_custom_mm: every call takes the same share of the K tiles");
    return params.KT_DIM / params.NUM_EXECUTE_CALLS;
}

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "params.h"

// params.h says which version of the op this build runs.
#ifdef COMPRESSED_MM_PER_FACE
#include "experimental/llk_unpack_face_compressed_custom_mm.h"
#else
#include "experimental/llk_unpack_compressed_custom_mm.h"
#endif

// The three calls of the op in the version of this build. Both versions take the same arguments.
inline void unpack_op_init(const std::uint32_t buf_desc_id_0, const std::uint32_t buf_desc_id_1, const ckernel::TensorShape src_b_shape)
{
#ifdef COMPRESSED_MM_PER_FACE
    _llk_unpack_face_compressed_custom_mm_init_(buf_desc_id_0, buf_desc_id_1, src_b_shape);
#else
    _llk_unpack_compressed_custom_mm_init_(buf_desc_id_0, buf_desc_id_1, src_b_shape);
#endif
}

inline void unpack_op(
    const std::uint32_t base_address_in1,
    const std::uint32_t base_address_meta,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const std::uint32_t start_l1_tile_idx_0,
    const ckernel::TensorShape src_b_shape)
{
#ifdef COMPRESSED_MM_PER_FACE
    _llk_unpack_face_compressed_custom_mm_(base_address_in1, base_address_meta, kt_dim, ct_dim, start_l1_tile_idx_0, src_b_shape);
#else
    _llk_unpack_compressed_custom_mm_(base_address_in1, base_address_meta, kt_dim, ct_dim, start_l1_tile_idx_0, src_b_shape);
#endif
}

inline void unpack_op_uninit()
{
#ifdef COMPRESSED_MM_PER_FACE
    _llk_unpack_face_compressed_custom_mm_uninit_();
#else
    _llk_unpack_compressed_custom_mm_uninit_();
#endif
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    const ckernel::TensorShape tensor_shape_A =
        ckernel::make_tensor_shape(params.in0_face_r_dim, params.in0_face_c_dim, params.num_faces_r_dim_A, params.num_faces_c_dim_A);

    // Only the L1_TO_L1 run type is implemented. The source has no stand-ins for the isolate run types, so any other
    // run type stops the build here and does not measure the wrong thing.
    static_assert(PERF_RUN_TYPE == PerfRunType::L1_TO_L1, "compressed_custom_mm: the test source has the L1_TO_L1 run type only");

    // The unpacker takes the address of the weight stream in 16 B units. The metadata address is a byte address, not
    // L1_ADDRESS(): the RISC-V reads it.
    const std::uint32_t base_address_in1 = L1_ADDRESS(params.buffer_B[0]);
#ifdef COMPRESSED_MM_PER_FACE
    // The metadata of the face version starts COMPRESSED_MM_FACE_META_OFFSET_BYTES into buffer_C, which is 16 B
    // aligned. One word in, the vector loads of the op read from an address that is word-aligned and no more, which is
    // all the op asks for.
    static_assert(
        COMPRESSED_MM_FACE_META_OFFSET_BYTES % sizeof(std::uint32_t) == 0, "compressed_custom_mm: the metadata offset must keep the metadata word-aligned");
    const std::uint32_t base_address_meta = params.buffer_C[0] + COMPRESSED_MM_FACE_META_OFFSET_BYTES;
#else
    const std::uint32_t base_address_meta = params.buffer_C[0];
#endif

    // Same unpacker roles as matmul: in0 -> UNPACR1/SrcB, in1 -> UNPACR0/SrcA.
    // The in1 descriptor only gives the shape of what one UNPACR0_TILE of the op unpacks: a 32x32 tile, or one 16x16
    // face in the face version. The address and the format of each come from the metadata.
#ifdef COMPRESSED_MM_PER_FACE
    constexpr ckernel::TensorShape in1_unpack_shape =
        ckernel::make_tensor_shape(ckernel::MAX_FACE_R_DIM, ckernel::MAX_FACE_C_DIM, 1 /*num_faces_r_dim*/, 1 /*num_faces_c_dim*/);
#else
    constexpr ckernel::TensorShape in1_unpack_shape = ckernel::DEFAULT_TENSOR_SHAPE;
#endif
    constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP1;
    constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP0;

    // Leave every counter of both unpackers at a value another op could have left there: the op must not depend on
    // them. This stands in for the op that ran before, so it is in front of INIT.
    constexpr std::uint32_t STALE_COUNTER_VALUE = 3;
    for (const std::uint32_t unpacker : {ckernel::p_unpacr::UNP_A, ckernel::p_unpacr::UNP_B})
    {
        for (const std::uint32_t counter : {ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_set_inc_sel::FACE_SEL, ckernel::p_set_inc_sel::ROW_SEL})
        {
            TT_SET_SRC_TILE_FACE_ROW_IDX(counter, unpacker, STALE_COUNTER_VALUE);
            TT_SET_DST_TILE_FACE_ROW_IDX(counter, unpacker, STALE_COUNTER_VALUE);
        }
    }

    {
        START_PERF_MEASURE("INIT")
        ckernel::trisc::program_bfd<bfd_a>(tensor_shape_A, L1_ADDRESS(params.buffer_A[0]), formats.unpack_A_src);
        ckernel::trisc::program_bfd<bfd_b>(in1_unpack_shape, base_address_in1, formats.unpack_B_src);
        _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_B>(static_cast<DataFormat>(formats.unpack_A_dst));
        _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_A>(static_cast<DataFormat>(formats.unpack_B_dst));

        // The first init of the op. With INIT_PER_CALL every later call has its own in TILE_LOOP.
        unpack_op_init(bfd_a, bfd_b, tensor_shape_A);
        PROFILER_SYNC();
    }

    const std::uint32_t kt_dim_per_call  = compressed_mm_kt_dim_per_call(params);
    const std::uint32_t ct_dim_per_block = compressed_mm_ct_dim_per_block(params);
    const std::uint32_t dest_blocks      = compressed_mm_dest_blocks(params);

    // One metadata word per weight tile, or one per face of it in the face version.
#ifdef COMPRESSED_MM_PER_FACE
    constexpr std::uint32_t meta_bytes_per_tile = COMPRESSED_FACE_MM_ENTRIES_PER_TILE * sizeof(std::uint32_t);
#else
    constexpr std::uint32_t meta_bytes_per_tile = sizeof(std::uint32_t);
#endif

    const std::uint32_t meta_bytes_per_call  = kt_dim_per_call * ct_dim_per_block * meta_bytes_per_tile;
    const std::uint32_t meta_bytes_per_block = params.NUM_EXECUTE_CALLS * meta_bytes_per_call;

    {
        START_PERF_MEASURE("TILE_LOOP")
        for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
        {
            for (std::uint32_t block = 0; block < dest_blocks; block++)
            {
                for (std::uint32_t call = 0; call < params.NUM_EXECUTE_CALLS; call++)
                {
                    // Every call takes its own part of the metadata, and its own part of in0, which is the same for
                    // every block. in0 is the KT_DIM tiles of buffer_A from tile START_L1_TILE_IDX_0 on, so that it
                    // does not always start at tile 0 of its buffer descriptor. The offsets in the metadata count from
                    // the start of the weight stream, so the stream address is the same for all calls.
                    const std::uint32_t call_address_meta = base_address_meta + block * meta_bytes_per_block + call * meta_bytes_per_call;
                    const std::uint32_t call_start_tile_0 = params.START_L1_TILE_IDX_0 + call * kt_dim_per_call;
                    // The first init is in INIT and the last uninit in UNINIT.
                    const bool first_call = loop == 0 && block == 0 && call == 0;
                    const bool last_call  = loop + 1 == LOOP_FACTOR && block + 1 == dest_blocks && call + 1 == params.NUM_EXECUTE_CALLS;

                    if (params.INIT_PER_CALL && !first_call)
                    {
                        unpack_op_init(bfd_a, bfd_b, tensor_shape_A);
                    }
                    unpack_op(base_address_in1, call_address_meta, kt_dim_per_call, ct_dim_per_block, call_start_tile_0, tensor_shape_A);
                    if (params.INIT_PER_CALL && !last_call)
                    {
                        unpack_op_uninit();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
    {
        ZONE_SCOPED("UNINIT")
        unpack_op_uninit();
        PROFILER_SYNC();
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

    // Takes Dest for math and puts the base of the math thread at bank 0. A kernel does this in its startup and not in
    // the init of an op, so it is not in INIT.
    _llk_math_pack_sync_init_<dest_sync>();
    {
        START_PERF_MEASURE("INIT")
        const DataFormat math_format = static_cast<DataFormat>(formats.math);
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);

        _llk_math_compressed_custom_mm_init_<static_cast<ckernel::MathFidelity>(MATH_FIDELITY)>(math_format, math_format, tensor_shape_A);
        PROFILER_SYNC();
    }
    const std::uint32_t ct_dim_per_block = compressed_mm_ct_dim_per_block(params);
    const std::uint32_t dest_blocks      = compressed_mm_dest_blocks(params);
    // The caller of the op asserts the Dest capacity, as the math execute does not know the Dest sync mode. Here
    // get_dest_max_tiles counts in the Dest rows the init has recorded for an output tile, and
    // compressed_mm_ct_dim_per_block in those of OUTPUT_DEST_TILE_SHAPE, so the assert also fires when a block that fits
    // by the one does not fit by the other.
    constexpr std::uint32_t dst_index = 0;
    LLK_ASSERT(
        (dst_index + ct_dim_per_block <= ckernel::trisc::get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en>()),
        "compressed_custom_mm: the output tiles of a block overrun the Dest section");
    const std::uint32_t kt_dim_per_call = compressed_mm_kt_dim_per_call(params);
    // One execute per execute call of the unpack thread, all those of a block into the same Dest tiles. The section
    // goes to pack at the end of every block. In SyncHalf mode that moves the base of the math thread to the other Dest
    // bank, so the executes of the next block write there.
    //
    // With more than one call the math thread of a functional run is held back in front of every execute, as in the
    // Blackhole test of this op, so that the unpack thread runs ahead of math until the hardware stops it. A call with
    // enough tiles fills the ARG FIFO, and the store of the next entry is held until math takes a tile. A shorter call
    // is pushed whole, and with INIT_PER_CALL the entries of the second call can follow before the uninit of the first
    // has turned the ARG FIFO off. Either way the end of a call comes while math is still behind. A single call runs
    // with the timing the two threads have, and so does every call of a perf run: the wait is not work of the op.
    {
        START_PERF_MEASURE("TILE_LOOP")
        for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
        {
            for (std::uint32_t block = 0; block < dest_blocks; block++)
            {
                _llk_math_wait_for_dest_available_();
                for (std::uint32_t call = 0; call < params.NUM_EXECUTE_CALLS; call++)
                {
#ifndef LLK_PROFILER
                    if (params.NUM_EXECUTE_CALLS > 1)
                    {
                        constexpr std::uint32_t math_hold_back_cycles = 2000;
                        const std::uint64_t hold_back_start           = ckernel::read_wall_clock();
                        while (ckernel::read_wall_clock() - hold_back_start < math_hold_back_cycles)
                        {
                        }
                    }
#endif
                    _llk_math_compressed_custom_mm_(dst_index, kt_dim_per_call, ct_dim_per_block);
                }
                _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
            }
        }
        PROFILER_SYNC();
    }
    {
        // The op has no uninit on this thread. The zone is opened on every thread.
        ZONE_SCOPED("UNINIT")
        PROFILER_SYNC();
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
    // Output tile [M, 32]: the rows of in0 by the columns of in1.
    const ckernel::TensorShape output_shape =
        ckernel::make_tensor_shape(params.in0_face_r_dim, params.in1_face_c_dim, params.num_faces_r_dim_A, params.num_faces_c_dim_B);

    const std::uint32_t ct_dim_per_block = compressed_mm_ct_dim_per_block(params);
    const std::uint32_t dest_blocks      = compressed_mm_dest_blocks(params);

    // The pack side of the semaphore scheme starts at bank 0 as well. Like the math side it is startup work of a
    // kernel and not in INIT.
    _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();
    {
        START_PERF_MEASURE("INIT")
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        ckernel::trisc::program_bfd<bfd_pack>(output_shape, L1_ADDRESS(params.buffer_Res[0]), formats.pack_dst);
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());

        _llk_pack_matmul_init_(bfd_pack, 1 /*subblock_r_dim*/, ct_dim_per_block, 1 /*num_subblocks_c_dim*/, output_shape);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
        {
            // Every block is packed from the start of its Dest section to the next ct_dim_per_block output tiles in L1.
            for (std::uint32_t block = 0; block < dest_blocks; block++)
            {
                _llk_packer_wait_for_math_done_();
                _llk_pack_matmul_(0 /*start_math_dest_tile_idx*/, block * ct_dim_per_block /*start_l1_tile_idx*/, output_shape);
                _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
            }
        }
        PROFILER_SYNC();
    }
    {
        // The op has no uninit on this thread. The zone is opened on every thread.
        ZONE_SCOPED("UNINIT")
        PROFILER_SYNC();
    }
}

#endif
