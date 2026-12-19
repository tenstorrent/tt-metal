// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "llk_assert.h"
#include "llk_unpack_common_api.h"
#include "llk_unpack_tilize.h"
#include "llk_unpack_tilize_to_dest.h"
#include "llk_unpack_reduce_col_tilizeA_strided.h"
#include "api/dataflow/dataflow_buffer.h"

/*************************************************************************
 * LLK UNPACK TILIZE
 *************************************************************************/

/**
 * @brief Tiles one unpack-to-dest MOP run covers: the row, or the DEST section capacity if the row is longer.
 *
 * llk_unpack_tilize_init sizes the MOP loop with it and llk_unpack_tilize_block compares each chunk against it, so a
 * chunk of this length takes the MOP and a shorter one is issued directly.
 *
 * @param row_tiles Number of tiles in a full row of the input tensor.
 */
inline std::uint32_t llk_unpack_tilize_to_dest_mop_tiles(const std::uint32_t row_tiles) {
    constexpr std::uint32_t dest_section_tiles = ckernel::trisc::
        get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, ckernel::trisc::DstTileShape::Tile32x32>();
    return row_tiles < dest_section_tiles ? row_tiles : dest_section_tiles;
}

/**
 * @brief Initializes the unpacker for tilize operations on Quasar.
 *
 * Configures UNP_A stride registers and programs the MOP to tilize a full row of full_ct_dim tiles from
 * row-major L1 data into face format in SrcA per llk_unpack_tilize_block call (#42757). The MOP sets a SrcA
 * dvalid per tile, so math still consumes tile by tile and the unpacker back-pressures on the SrcA banks;
 * batching only takes the per-tile issue off the unpack RISC. A row longer than the MOP loop length runs one
 * tile per MOP.
 *
 * With UnpackToDestEn the unpacker tilizes into DEST instead, and the MOP is sized to one chunk: full_ct_dim tiles, or
 * the DEST section capacity if the row is longer (llk_unpack_tilize_to_dest_mop_tiles). A full chunk is one MOP run; a
 * shorter last chunk bypasses the MOP, which stays programmed for the full chunk (see llk_unpack_tilize_block).
 *
 * The operand's table entry on Unp0 / UNPACR0 is programmed here; the DFB id is used only to
 * fetch buffer info, never as the BFD id. Re-init before re-execute whenever the operand changes.
 *
 * @param operand       The input dataflow buffer identifier.
 * @param full_ct_dim   Number of tiles in a full row of the input tensor, the row llk_unpack_tilize_block tilizes.
 */
inline void llk_unpack_tilize_init(const std::uint32_t operand, const std::uint32_t full_ct_dim) {
    const std::uint32_t operand_id = get_operand_id(operand);

    const ckernel::TensorShape tensor_shape = get_operand_tensor_shape(operand_id);

    if constexpr (UnpackToDestEn) {
        LLK_ASSERT(
            tensor_shape.total_num_faces() == NUM_FACES, "unpack-to-dest tilize supports only 32x32 tiles on Quasar");
        llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0>(operand_id);
        constexpr std::uint8_t bfd_id = ckernel::trisc::BFD_ID_UNP0;
        // One MOP run unpacks a full chunk. A shorter last chunk bypasses the MOP.
        _llk_unpack_tilize_to_dest_init_(
            bfd_id, full_ct_dim, llk_unpack_tilize_to_dest_mop_tiles(full_ct_dim) /*block_ct_dim*/, tensor_shape);
    } else {
        // Tiles other than 32x32 need a strided buffer descriptor.
        if (_llk_unpack_tilize_is_strided_(tensor_shape)) {
            llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0, ckernel::trisc::L1AccessMode::Strided>(operand_id);
        } else {
            llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0>(operand_id);
        }
        _llk_unpack_tilize_init_<p_unpacr::UNP_A, DST_ACCUM_MODE>(
            ckernel::trisc::BFD_ID_UNP0, full_ct_dim, full_ct_dim /*block_ct_dim*/, tensor_shape);
    }
}

/**
 * @brief Tilizes one row of block_c_tiles tiles from L1 row-major layout, or with UnpackToDestEn one chunk of it.
 *
 * Computes the L1 face index from the DFB read position and the input tile index. Into SrcA the row is one MOP run,
 * sized to full_ct_dim by llk_unpack_tilize_init, or one tile per run past the MOP loop length.
 *
 * With UnpackToDestEn the call unpacks one chunk of dest_chunk_tiles tiles, starting at tile chunk_first_tile of the
 * row, into DEST tiles 0 .. dest_chunk_tiles - 1 of the section the caller has borrowed. A full chunk is one MOP run,
 * whose loop length llk_unpack_tilize_init set to the chunk length (the row, or the section capacity if the row is
 * longer). A shorter last chunk issues its UNPACR_TILIZE instructions directly and leaves the MOP as it is. This call
 * does not borrow: the caller wraps it in tile_regs_borrow / tile_regs_return, one loan per chunk, and the chunks must
 * be those of the math and pack loops of tilize_block, which lend and release one section per chunk.
 *
 * @param operand          The input dataflow buffer identifier.
 * @param block_c_tiles    Number of tiles in one block row. Must equal the init's full_ct_dim, which sizes the MOP run;
 *                         unlike WH/BH, where the init width only sets the row stride, a narrower block won't work.
 * @param input_tile_index Starting tile index (encodes row offset via block_c_tiles stride).
 * @param dest_chunk_tiles With UnpackToDestEn: tiles to unpack in this call, 1 .. the DEST section capacity. Unused
 *                         otherwise. Required in this form; the 2- and 3-argument form below is for SrcA only.
 * @param chunk_first_tile With UnpackToDestEn: first tile of the chunk within the row, added to the column of
 *                         input_tile_index; chunk_first_tile + dest_chunk_tiles must not exceed block_c_tiles. Unused
 *                         otherwise.
 */
inline void llk_unpack_tilize_block(
    const std::uint32_t operand,
    const std::uint32_t block_c_tiles,
    const std::uint32_t input_tile_index,
    [[maybe_unused]] const std::uint32_t dest_chunk_tiles,
    [[maybe_unused]] const std::uint32_t chunk_first_tile = 0) {
    LLK_TDMA_GUARD_NOTE_TDMA(operand);  // TEN-4746: real unpack (UNPACR) disarms this dfb
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP0,
        operand,
        "unpack_tilize operand DFB differs from the one llk_unpack_tilize_init programmed");
    const std::uint32_t operand_id = get_operand_id(operand);

    const ckernel::TensorShape tensor_shape = get_operand_tensor_shape(operand_id);

    const LocalDFBInterface& local_dfb = get_local_dfb_interface(operand_id);
    LLK_DFB_ASSERT_MY_CONSUMER(local_dfb, "unpack_tilize_block");
    dfb_require_page_order(local_dfb);
    const std::uint32_t rd_entry_idx = local_dfb.tc_slots[local_dfb.tc_idx].rd_entry_idx;

    // Compute how many l1_index units fit in one DFB entry.
    const std::uint32_t entry_size_16B = local_dfb.entry_size;  // DFB entry size in 16B
    const std::uint32_t face_row_16B =                          // Buffer Descriptor granularity in 16B
        SCALE_DATUM_SIZE(unpack_src_format[operand_id], ckernel::trisc::FACE_C_DIM) >> 4;
    const std::uint32_t l1_index_per_entry =  // l1_index steps per entry
        entry_size_16B / (face_row_16B * tensor_shape.num_faces_c_dim);

    const std::uint32_t block = input_tile_index / block_c_tiles;
    const std::uint32_t offset = input_tile_index % block_c_tiles;
    const std::uint32_t l1_base_idx =
        rd_entry_idx * l1_index_per_entry + block * (block_c_tiles * tensor_shape.total_row_dim());

    if constexpr (UnpackToDestEn) {
        // A chunk past the section capacity would write tiles into the other SyncHalf bank while pack may still be
        // draining it; a chunk of 0 would never advance.
        constexpr std::uint32_t dest_section_tiles = ckernel::trisc::
            get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, ckernel::trisc::DstTileShape::Tile32x32>();
        LLK_ASSERT(
            dest_chunk_tiles >= 1 && dest_chunk_tiles <= dest_section_tiles,
            "unpack tilize to dest: dest_chunk_tiles must be 1 .. the DEST section capacity for this sync mode and "
            "DEST width");
        LLK_ASSERT(
            chunk_first_tile + dest_chunk_tiles <= block_c_tiles,
            "unpack tilize to dest: the chunk must lie within the block row");
        // The MOP loop length the init set.
        const std::uint32_t mop_tiles = llk_unpack_tilize_to_dest_mop_tiles(block_c_tiles);
        _llk_unpack_tilize_to_dest_set_src_offset_(tensor_shape, l1_base_idx);
        if (dest_chunk_tiles == mop_tiles) {
            _llk_unpack_tilize_to_dest_(chunk_first_tile + offset, 0 /*dst_tile_idx*/);
        } else {
            _llk_unpack_tilize_to_dest_partial_(
                ckernel::trisc::BFD_ID_UNP0, chunk_first_tile + offset, 0 /*dst_tile_idx*/, dest_chunk_tiles);
        }
    } else {
        _llk_unpack_tilize_<p_unpacr::UNP_A>(l1_base_idx + offset, block_c_tiles, tensor_shape);
    }
}

/**
 * @brief Tilizes one row of block_c_tiles tiles from L1 row-major layout into SrcA (2- and 3-argument form).
 *
 * Not available with UnpackToDestEn: a static_assert fails the build. With UnpackToDestEn the unpacker takes one chunk
 * per call, under a Dest loan the caller holds, so use the form above with dest_chunk_tiles (and chunk_first_tile), as
 * tilize_block does.
 *
 * @tparam kUnpackToDest Do not set; it only defers the static_assert to the call.
 * @param operand          The input dataflow buffer identifier.
 * @param block_c_tiles    Number of tiles in one block row. Must equal the init's full_ct_dim.
 * @param input_tile_index Starting tile index (encodes row offset via block_c_tiles stride).
 */
template <bool kUnpackToDest = UnpackToDestEn>
inline void llk_unpack_tilize_block(
    const std::uint32_t operand, const std::uint32_t block_c_tiles, const std::uint32_t input_tile_index = 0) {
    static_assert(
        !kUnpackToDest,
        "llk_unpack_tilize_block with UnpackToDestEn unpacks one chunk per call and does not borrow Dest: use the "
        "form with dest_chunk_tiles (and chunk_first_tile), inside tile_regs_borrow / tile_regs_return");
    // dest_chunk_tiles and chunk_first_tile are unused with SrcA.
    llk_unpack_tilize_block(operand, block_c_tiles, input_tile_index, 1 /*dest_chunk_tiles*/, 0 /*chunk_first_tile*/);
}

/**
 * @brief No-op on Quasar — tilize teardown is not required.
 *
 * Safe because tilize leaves the face/row counters at zero and every later op programs the state it reads.
 */
inline void llk_unpack_tilize_uninit([[maybe_unused]] const std::uint32_t operand) {}

/*************************************************************************
 * LLK UNPACK TILIZE SRC A, UNPACK SRC B
 *************************************************************************/

/**
 * @brief Initialize the unpacker for the combined tilize-A / unpack-B reduce operation.
 *
 * This function is only compatible with the math reduce kernel. It configures both UNP_A (tilize
 * path) and UNP_B (scalar path) so that each subsequent llk_unpack_tilizeA_B call produces one
 * tilized srcA tile alongside the reloaded srcB scalar tile required by the reduce math op.
 *
 * On Quasar, operand A's buffer descriptor is programmed in Strided mode (y_dim=1, z_dim=1)
 * required by the UNPACR_STRIDE tilize sequence; operand B gets a normal Continuous descriptor.
 * Both ids are the fixed unpack-engine ids — DFB ids never double as BFD ids.
 *
 * @tparam neginf_srcA      No effect on Quasar; accepted for API compatibility with WH/BH.
 * @tparam reload_srcB      Must be true on Quasar (asserted true, srcB is reloaded every iteration for reduce);
 * accepted for API compatibility with WH/BH.
 * @tparam zero_srcA        No effect on Quasar (asserted false); accepted for API compatibility with WH/BH.
 * @tparam zero_srcA_reduce No effect on Quasar; accepted for API compatibility with WH/BH.
 * @param  operandA         Input A dataflow buffer identifier.
 * @param  operandB         Input B (scaler) dataflow buffer identifier.
 * @param  ct_dim           Number of column tiles in the tilize block.
 */
template <
    bool neginf_srcA /*maybe_unused*/ = false,
    std::uint32_t reload_srcB /*maybe_unused*/ = false,
    bool zero_srcA /*maybe_unused*/ = false,
    bool zero_srcA_reduce /*maybe_unused*/ = false>
inline void llk_unpack_tilizeA_B_init(
    const std::uint32_t operandA, const std::uint32_t operandB, const std::uint32_t ct_dim) {
    static_assert(!zero_srcA, "zero_srcA = true does not trigger any functionality on Quasar.");
    static_assert(
        reload_srcB,
        "reload_srcB has to be true for tilizeA_B_block on Quasar, due to the compatibility with the math reduce "
        "kernel.");

    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);

    const ckernel::TensorShape tensor_shape_A = get_operand_tensor_shape(operandA_id);

    // UNPACR_STRIDE used in unpack_tilize_operands_reduce requires a Strided buffer descriptor
    // (y_dim=1, z_dim=1) for operandA; operandB (scalar srcB) uses a Continuous descriptor.
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0, ckernel::trisc::L1AccessMode::Strided>(operandA_id);
    [[maybe_unused]] constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP1>(operandB_id);
    [[maybe_unused]] constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;
    llk_unpack_set_unp1_format(operandB_id);

#if defined(REDUCE_OP)
    _llk_unpack_reduce_col_tilizeA_strided_init_<REDUCE_OP>(bfd_a, bfd_b, ct_dim, tensor_shape_A);
#endif
}

/**
 * @brief Tilize one tile into srcA and unpack scaler tile into srcB for the math reduce column kernel.
 *
 * This function is only compatible with the math reduce column kernel. It tilizes a single tile
 * from operand A's row-major L1 data into SrcA while simultaneously unpacking the scalar tile
 * from operand B into SrcB. The resulting srcA/srcB pair is consumed by a single reduce column math
 * iteration.
 *
 * @tparam neginf_srcA      No effect on Quasar; accepted for API compatibility with WH/BH.
 * @tparam reload_srcB      Must be true on Quasar (asserted true, srcB is reloaded every iteration for reduce);
 * accepted for API compatibility with WH/BH.
 * @tparam zero_srcA        No effect on Quasar (asserted false); accepted for API compatibility with WH/BH.
 * @tparam zero_srcA_reduce No effect on Quasar; accepted for API compatibility with WH/BH.
 * @param  operandA     Input A dataflow buffer identifier.
 * @param  operandB     Input B (scaler) dataflow buffer identifier.
 * @param  tile_index_a Column tile index within operand A.
 * @param  tile_index_b Tile index within operand B.
 * @param  block_ct_dim Number of column tiles in the tilize block.
 */
template <
    bool neginf_srcA /*maybe_unused*/ = false,
    std::uint32_t reload_srcB /*maybe_unused*/ = false,
    bool zero_srcA /*maybe_unused*/ = false,
    bool zero_srcA_reduce /*maybe_unused*/ = false>
inline void llk_unpack_tilizeA_B(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    [[maybe_unused]] const std::uint32_t block_ct_dim) {
    static_assert(!zero_srcA, "zero_srcA = true does not trigger any functionality on Quasar.");
    static_assert(
        reload_srcB,
        "reload_srcB has to be true for tilizeA_B on Quasar, due to the compatibility with the math reduce kernel.");

    LLK_TDMA_GUARD_NOTE_TDMA(operandA);  // TEN-4746: real unpack (UNPACR) disarms these dfbs
    LLK_TDMA_GUARD_NOTE_TDMA(operandB);
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP0,
        operandA,
        "unpack_tilizeA_B operandA DFB differs from the one llk_unpack_tilizeA_B_init programmed");
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP1,
        operandB,
        "unpack_tilizeA_B operandB DFB differs from the one llk_unpack_tilizeA_B_init programmed");

    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);

    const ckernel::TensorShape tensor_shape_A = get_operand_tensor_shape(operandA_id);

    const LocalDFBInterface& local_dfb_interface_a = get_local_dfb_interface(operandA_id);
    const LocalDFBInterface& local_dfb_interface_b = get_local_dfb_interface(operandB_id);
    LLK_DFB_ASSERT_MY_CONSUMER(local_dfb_interface_a, "unpack_tilizeA_B operandA");
    LLK_DFB_ASSERT_MY_CONSUMER(local_dfb_interface_b, "unpack_tilizeA_B operandB");

    dfb_require_page_order(local_dfb_interface_a);
    const std::uint32_t rd_entry_idx_a = local_dfb_interface_a.tc_slots[local_dfb_interface_a.tc_idx].rd_entry_idx;
    // Compute how many l1_index units fit in one DFB entry.
    // _llk_unpack_reduce_col_tilizeA_strided_ internally scales
    // l1_index by num_faces_c_dim, so one l1_index unit = num_faces_c_dim face-rows in L1.
    const std::uint32_t entry_size_16B = local_dfb_interface_a.entry_size;  // DFB entry size in 16B
    const std::uint32_t face_row_16B =                                      // Buffer Descriptor granularity in 16B
        SCALE_DATUM_SIZE(unpack_src_format[operandA_id], ckernel::trisc::FACE_C_DIM) >> 4;
    const std::uint32_t l1_index_per_entry =  // l1_index steps per entry
        entry_size_16B / (face_row_16B * tensor_shape_A.num_faces_c_dim);
    const std::uint32_t l1_index_a = rd_entry_idx_a * l1_index_per_entry + tile_index_a;

    const std::uint32_t l1_index_b = dfb_ring_entry(
        local_dfb_interface_b,
        local_dfb_interface_b.tc_slots[local_dfb_interface_b.tc_idx].rd_entry_idx + tile_index_b);

    WAYPOINT("UPTW");

    _llk_unpack_reduce_col_tilizeA_strided_(tensor_shape_A, l1_index_a, l1_index_b);

    WAYPOINT("UPTD");
}

/**
 * @brief Tilize a block of srcA column tiles and unpack srcB for the math reduce column kernel.
 *
 * This function is only compatible with the math reduce column kernel. It iterates over block_c_tiles_a
 * column tiles, calling llk_unpack_tilizeA_B for each one. Each iteration produces a tilized srcA
 * tile paired with the reloaded srcB scalar tile consumed by a reduce column math step.
 *
 * @tparam neginf_srcA      No effect on Quasar; accepted for API compatibility with WH/BH.
 * @tparam reload_srcB      Must be true on Quasar (asserted true, srcB is reloaded every iteration for reduce);
 * accepted for API compatibility with WH/BH.
 * @tparam zero_srcA        No effect on Quasar (asserted false); accepted for API compatibility with WH/BH.
 * @tparam zero_srcA_reduce No effect on Quasar; accepted for API compatibility with WH/BH.
 * @param  operandA        Input A dataflow buffer identifier.
 * @param  operandB        Input B (scaler) dataflow buffer identifier.
 * @param  block_c_tiles_a Number of column tiles in operand A's block.
 * @param  tile_idx_b      Tile index within operand B.
 */
template <
    bool neginf_srcA /*maybe_unused*/ = false,
    std::uint32_t reload_srcB /*maybe_unused*/ = false,
    bool zero_srcA /*maybe_unused*/ = false,
    bool zero_srcA_reduce /*maybe_unused*/ = false>
inline void llk_unpack_tilizeA_B_block(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t block_c_tiles_a,
    const std::uint32_t tile_idx_b) {
    static_assert(!zero_srcA, "zero_srcA = true does not trigger any functionality on Quasar.");
    static_assert(
        reload_srcB,
        "reload_srcB has to be true for tilizeA_B_block on Quasar, due to the compatibility with math reduce kernel.");

    for (std::uint32_t tile_idx_a = 0; tile_idx_a < block_c_tiles_a; tile_idx_a++) {
        llk_unpack_tilizeA_B<neginf_srcA, reload_srcB, zero_srcA, zero_srcA_reduce>(
            operandA, operandB, tile_idx_a, tile_idx_b, block_c_tiles_a);
    }
}

/**
 * Tear down the combined tilize-A / unpack-B configuration so a subsequent operation can reprogram
 * the unpacker. -> No-op for Quasar.
 *
 * @param operand Input circular buffer / operand index.
 */
inline void llk_unpack_tilizeA_B_uninit([[maybe_unused]] const std::uint32_t operand) {}
