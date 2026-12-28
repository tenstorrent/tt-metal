// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "llk_io.h"
#include "llk_pack_common_api.h"
#include "llk_pack.h"
#include "tensor_shape.h"

/*************************************************************************
 * LLK PACK (tile / block)
 *************************************************************************/

/**
 * @brief Initialize packer to pack out a single tile
 *
 * @param pack_output The output DataFlow Buffer identifier
 *
 * This function initializes packer0 to pack a single tile from the destination register to the output
 * DataFlow Buffer.
 *
 * Programs the Pack0 BFD table entry from the output DFB's
 * info (shape, L1 base, formats); the DFB id never doubles as the BFD id.
 */
inline void llk_pack_init(const std::uint32_t pack_output) {
    const std::uint8_t output_id = static_cast<std::uint8_t>(get_output_id(pack_output));
    const ckernel::TensorShape tensor_shape = get_output_tensor_shape(output_id);

    llk_pack_program_bfd(output_id);
    _llk_pack_init_(ckernel::trisc::BFD_ID_PACK0, tensor_shape);
    // DEST bank tracking is deliberately not touched here: this per-op init may run inside a tile loop (pack_init,
    // binary_op_init_common etc). The once-per-program bank-0 reset lives in llk_pack_dest_init.
}

/**
 *
 * @brief Gets the output L1 tile index where the tile will be packed out to, determined by out_of_order_output
 *
 * @tparam out_of_order_output: Set true to write the output tile to the tile index specified by
 * the user in `output_tile_index`, set false for pack to operate sequentially: write to the next tile index
 * starting from index 0, and ignore the `output_tile_index` parameter
 * @tparam untilize: Selects pack or pack untilizem
 * @param output_id The output DataFlow Buffer identifier
 * @param output_tile_index: The index in the output CB to write to
 *
 * This function packs tiles from the destination register to the output DataFlow Buffer.
 *
 */
template <bool out_of_order_output, bool untilize>
inline std::uint32_t get_output_tile_index(std::uint8_t output_id, std::uint32_t output_tile_index) {
    std::uint32_t l1_tile_index;
    LocalDFBInterface& local_dfb_interface = get_local_dfb_interface(output_id);
    LLK_DFB_ASSERT_MY_PRODUCER(local_dfb_interface, "pack");
    const std::uint32_t wr_entry_idx = local_dfb_interface.tc_slots[local_dfb_interface.tc_idx].wr_entry_idx;
    const std::uint32_t stride_size_tiles = local_dfb_interface.stride_size_tiles;

    if constexpr (out_of_order_output) {
        // Consecutive tiles of a batch are stride_size_tiles entries apart, so step a full stride per tile (#56194).
        l1_tile_index = dfb_ring_entry(local_dfb_interface, wr_entry_idx + output_tile_index * stride_size_tiles);
    } else {
        if constexpr (untilize) {
            // TODO: uplift this option from BBE
        } else {
            // In-order packing: use wr_entry_ptr as the incrementing tile offset, stepping a full stride
            // per tile (#56194).
            l1_tile_index = dfb_ring_entry(local_dfb_interface, wr_entry_idx + local_dfb_interface.wr_entry_ptr);
            local_dfb_interface.wr_entry_ptr += stride_size_tiles;
        }
    }
    return l1_tile_index;
}

/**
 *
 * @brief Packs tiles from the destination register to L1 memory
 *
 * @tparam out_of_order_output: Set true to write the output tile to the tile index specified by
 * the user in `output_tile_index`, set false for pack to operqate sequentially: write to the next tile index
 * starting from index 0, and ignore the `output_tile_index` parameter
 * @param tile_idx: The tile index into the math destination register from where the packer can start packing from
 * @param pack_output The output DataFlow Buffer identifier
 * @param output_tile_index: The index in the output CB to write to
 *
 * This function packs tiles from the destination register to the output DataFlow Buffer, packer0 is used.
 */
template <bool out_of_order_output = false>
inline void llk_pack(
    const std::uint32_t tile_index, const std::uint32_t pack_output, const std::uint32_t output_tile_index = 0) {
    LLK_TDMA_GUARD_NOTE_TDMA(pack_output);  // TEN-4746: real pack (PACR) disarms this dfb
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_PACK0,
        pack_output,
        "pack_tile pack_output DFB differs from the one llk_pack_init programmed");
    const std::uint8_t output_id = get_output_id(pack_output);
    const std::uint32_t l1_tile_index = get_output_tile_index<out_of_order_output, false>(output_id, output_tile_index);
    const ckernel::TensorShape tensor_shape = get_output_tensor_shape(output_id);

    _llk_pack_(tile_index, l1_tile_index, tensor_shape);
}

/**
 * @brief Order a PUSH after its WAIT on the pack thread with one no-write PACR_STRIDE. Writes nothing to L1.
 *
 * Call between cb_reserve_back and cb_push_back on an output buffer that is being pushed but whose packed
 * data is not needed. Like llk_unpack_dummy on the unpack thread, this is a required Quasar primitive: the
 * PACR_STRIDE is a real packer TDMA that orders the PUSH_TILES after its WAIT_TILES on pack_output
 * (TEN-4746 / #48552). PACK_STRIDE_NO_WRITE=1 is the enable that makes masked rows skipped rather than
 * written with the mask value; with every row masked (PACK_STRIDE_ROW_MASK=0xF) the two together suppress
 * the store entirely, so the output buffer is left untouched. ClrDatValid is 0, so the DEST valid bits are
 * preserved for a later real pack. The strided-pack config is restored to pass-through afterwards so a
 * subsequent pack-untilize (also PACR_STRIDE) is unaffected. Side effect: Packer 0's source and destination
 * tile/face/row counters are zeroed.
 *
 * Suppressing the store does not suppress the descriptor fetch: PACR_STRIDE still reads the bd_table entry
 * it names and validates its tile size. The entry must therefore be programmed, so this primitive requires
 * pack init (llk_pack_init, which compute_kernel_hw_startup calls) to have run on this thread; it reads the
 * Pack0's fixed BFD id rather than programming one, and does not touch the DFB.
 *
 * @param pack_output  The output dataflow buffer whose WAIT/PUSH this orders; not used to address L1.
 */
inline void llk_pack_dummy(const std::uint32_t pack_output) {
    // No-write + mask every row so the PACR_STRIDE below stores nothing to L1.
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_RMW, 1);
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_RMW, 0xF);

    // PACR_STRIDE reads Dest at the source tile counter, which an earlier pack can leave anywhere (PACR_UNTILIZE
    // advances it and resets only the face counter, #66474). Zero the counters so the read stays in Dest. This
    // leaves them as the pack inits do, so the next pack sees init state.
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);

    // A dummy pack can run with no math section committed (e.g. ordering a status DFB push_back),
    // so temporarily bypass PACK_DEST_DVALID_CTRL around the no-write PACR_STRIDE and restore it once drained.
    ckernel::tensix_sync();
    auto cfg = reinterpret_cast<volatile std::uint32_t*>(TENSIX_CFG_BASE);
    // PACK_DEST_DVALID_CTRL is write-only on Quasar; restore from the shadow maintained by _llk_pack_dest_dvalid_init_.
    cfg[PACK_DEST_DVALID_CTRL_wait_mask_ADDR32] = 0;

    // Absolute src/dst index 0, no increment, Packer0, ClrDatValid=0 (must not clear DEST valids). Arg 6 is
    // a 5-bit index into the 32-entry bd_table. NO_WRITE suppresses the store but NOT the descriptor
    // fetch: the entry is still read and its tile size validated, so it must be programmed. Use this
    // thread's own pack-partition entry (llk_pack_init, via compute_kernel_hw_startup).
    TT_PACR_STRIDE(0, 0, 0, 0, 0, ckernel::trisc::BFD_ID_PACK0, 0 /*Packer0*/, 0 /*ClrDatValid*/);

    ckernel::tensix_sync();
    cfg[PACK_DEST_DVALID_CTRL_wait_mask_ADDR32] = ckernel::pack::pack_dest_dvalid_ctrl_shadow;

    // Restore pass-through so a later real pack-untilize (PACR_STRIDE) is unaffected.
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_RMW, 0);
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_RMW, 0);

    LLK_TDMA_GUARD_NOTE_TDMA(pack_output);  // TEN-4746: PACR_STRIDE orders PUSH after WAIT -> disarm this dfb
}

/**
 * @brief Packs a block of destination tiles into the specified output buffer
 *
 * @param start_tile_index Starting destination register tile index to pack out from
 * @param pack_output Logical output DataFlow Buffer identifier
 * @param ntiles Number of consecutive tiles to pack
 *
 * Packs ntiles tiles starting at start_tile_index from the destination register into the L1
 * output buffer identified by pack_output starting from output_tile_index
 *
 * @note start_tile_index + ntiles must fit in the current DEST section for the sync mode, DEST width and tile shape
 * (asserted).
 */
inline void llk_pack_block(std::uint32_t start_tile_index, std::uint32_t pack_output, std::uint32_t ntiles) {
    LLK_ASSERT(ntiles >= 1, "Pack block requires at least one tile");
    LLK_TDMA_GUARD_NOTE_TDMA(pack_output);  // TEN-4746: real pack (PACR) disarms this dfb
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_PACK0,
        pack_output,
        "pack_block pack_output DFB differs from the one llk_pack_init programmed");
    std::uint8_t output_id = get_output_id(pack_output);
    const ckernel::TensorShape tensor_shape = get_output_tensor_shape(output_id);

    LocalDFBInterface& local_dfb_interface = get_local_dfb_interface(output_id);
    constexpr std::uint32_t dest_rows =
        (DST_SYNC_MODE == DstSync::SyncHalf ? ckernel::trisc::DEST_REGISTER_HALF_SIZE
                                            : ckernel::trisc::DEST_REGISTER_FULL_SIZE) >>
        DST_ACCUM_MODE;
    const std::uint32_t rows_per_tile =
        tensor_shape.face_r_dim * tensor_shape.total_num_faces() * ckernel::tiny_face_stride(tensor_shape);
    const std::uint32_t capacity = dest_rows / rows_per_tile;
    LLK_ASSERT(
        start_tile_index < capacity && ntiles <= capacity - start_tile_index,
        "Pack block exceeds the current DEST section capacity");
    // One launch writes consecutive entries, so a bank-major block (out of page order) is packed tile by tile below.
    if (local_dfb_interface.stride_size_tiles == 1 && !dfb_block_is_permuted(local_dfb_interface)) {
        const std::uint32_t l1_tile_index =
            get_output_tile_index<false /* out_of_order_output */, false /* untilize */>(
                output_id, 0 /* output_tile_index */);
        // get_output_tile_index already advanced by one entry.
        local_dfb_interface.wr_entry_ptr += ntiles - 1;
        _llk_pack_(start_tile_index, l1_tile_index, tensor_shape, ntiles);
        return;
    }

    // The configured MOP advances L1 by one hardware tile, so retain per-tile packing for strided DFBs.
    for (std::uint32_t tile_index = start_tile_index; tile_index < start_tile_index + ntiles; tile_index++) {
        std::uint32_t l1_tile_index = get_output_tile_index<false /* out_of_order_output */, false /* untilize */>(
            output_id, 0 /* output_tile_index */);

        _llk_pack_(tile_index, l1_tile_index, tensor_shape);
    }
}
