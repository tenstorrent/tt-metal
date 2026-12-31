// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/topk.h"
#include "api/compute/transpose.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

/**
 * Transpose tiles from width-height to height-width format and pack to destination buffer
 * Used in final stage to convert sorted results back to output format
 *
 * @param input_dfb    Dataflow buffer holding the tiles to transpose (source buffer)
 * @param dest_dfb     Dataflow buffer to store transposed tiles (destination buffer)
 * @param total_tiles       Number of tiles to process and transpose
 */
template <bool strip_rank_tags = false, typename InputDfb, typename DestDfb>
FORCE_INLINE void transpose_and_pack(InputDfb& input_dfb, DestDfb& dest_dfb, const uint32_t total_tiles) {
    const uint32_t input_dfb_index = input_dfb.get_id();
    const uint32_t dest_dfb_index = dest_dfb.get_id();

    // Configure data formats for transpose operation.
    // Pack using the DESTINATION CB format: input_dfb may be bf16 (higher-precision
    // intermediate) while dest_dfb is the original bfp8/bfp4 output format.
    reconfig_data_format_srca(input_dfb_index);
    transpose_init(input_dfb_index);
    pack_reconfig_data_format(dest_dfb_index);
    // On Quasar, pack_reconfig_data_format does not change the buffer that pack_tile writes to; only
    // pack_init does (#58488). Every switch of the pack target needs a pack_init.
#ifdef ARCH_QUASAR
    pack_init(dest_dfb_index);
#endif

    // Wait for all tiles to be available (double-buffered, hence 2 * total_tiles)
    input_dfb.wait_front(static_cast<uint16_t>(2 * total_tiles));
    for (uint32_t i = 0; i < total_tiles; ++i) {
        // Transpose tile from WH to HW format
        tile_regs_acquire();
        transpose_tile(input_dfb_index, i, 0);
        if constexpr (strip_rank_tags) {
            // Rank-stamped values carry stale rank tags in their low 16 bits; clear them so the
            // following Float32->bf16 pack is exact instead of RNE-rounding on tag bits.
            ckernel::topk_strip_rank_tags(0);
        }
        tile_regs_commit();

        dest_dfb.reserve_back(1);

        // Pack transposed tile to destination
        tile_regs_wait();
        pack_tile(0, dest_dfb_index);
        tile_regs_release();

        dest_dfb.push_back(1);
    }  // i loop
    // Pop in two halves so a single pop never crosses the circular buffer
    // wrap boundary (fifo_rd_ptr must not exceed fifo_limit in one step).
    input_dfb.pop_front(static_cast<uint16_t>(total_tiles));
    input_dfb.pop_front(static_cast<uint16_t>(total_tiles));
}

/**
 * Pack two destination tiles (values and indices) to their respective dataflow buffers
 * Used after merge operation to store sorted results
 *
 * @param dfb0            Dataflow buffer id for packing the first tile (values)
 * @param dfb1            Dataflow buffer id for packing the second tile (indices)
 * @param base_offset    Base offset in destination registers (first tile at base_offset, second at base_offset+1)
 */
FORCE_INLINE void pack_results(const uint32_t dfb0, const uint32_t dfb1, const uint32_t base_offset) {
    // Pack first tile (values) to cb0
    pack_reconfig_data_format(dfb0);
    // On Quasar, only pack_init switches the pack target (#58488).
#ifdef ARCH_QUASAR
    pack_init(dfb0);
#endif
    pack_tile(base_offset, dfb0);

    // Pack second tile (indices) to cb1, reconfig only if different buffer
    if (dfb0 != dfb1) {
        pack_reconfig_data_format(dfb1);
        // On Quasar, only pack_init switches the pack target (#58488).
#ifdef ARCH_QUASAR
        pack_init(dfb1);
#endif
    }
    pack_tile(base_offset + 1, dfb1);
}

/**
 * Read tile from dataflow buffer and transpose it to destination register
 * Used to prepare input tiles for sorting operations
 *
 * @param dfb               Dataflow buffer id to read tile from
 * @param base_offset      Base offset in destination register where transposed tile will be stored
 */
FORCE_INLINE void read_cb_and_transpose(const uint32_t dfb, const uint32_t base_offset) {
    reconfig_data_format_srca(dfb);
    transpose_init(dfb);

    // Transpose first tile to destination register
    transpose_tile(dfb, 0, base_offset);
}

/**
 * Copy one tile from a dataflow buffer to the destination register
 * On Quasar, the unpack thread writes an unpack-to-dest copy to the destination register. Between
 * tile_regs_acquire and tile_regs_commit the math thread holds the part of the destination register that
 * the kernel works on, so the math thread must lend that part to the unpack thread for the copy.
 * tile_regs_borrow starts the loan and tile_regs_return ends it. Both calls do nothing on other
 * architectures and in kernels without unpack-to-dest.
 *
 * @param dfb             Dataflow buffer id to read the tile from; copy_init must already target it
 * @param tile_index      Index of the tile within the buffer
 * @param dst_tile_index  Index in the destination register where the tile is stored
 */
FORCE_INLINE void copy_tile_to_dest(const uint32_t dfb, const uint32_t tile_index, const uint32_t dst_tile_index) {
    tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
    copy_tile(dfb, tile_index, dst_tile_index);
    tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
}

/**
 * Utility function: Wait for tiles and pop them from front of dataflow buffer
 * Refactored to reduce code duplication
 *
 * @param dfb      Dataflow buffer to operate on
 * @param count   Number of tiles to wait for and then remove from the front of the buffer
 */
template <typename Dfb>
FORCE_INLINE void cb_wait_pop_front(Dfb& dfb, const uint32_t count) {
    dfb.wait_front(static_cast<uint16_t>(count));
#ifdef ARCH_QUASAR
    // The tiles are dropped unread, but Quasar needs a real unpack on this buffer between the wait and
    // the pop, or the pop can retire before the tiles are available (TEN-4746).
    dummy_unpack(dfb.get_id());
#endif
    dfb.pop_front(static_cast<uint16_t>(count));
}

/**
 * Utility function: Reserve space and push tiles to back of dataflow buffer
 * Refactored to reduce code duplication
 *
 * @param dfb      Dataflow buffer to operate on
 * @param count   Number of tile slots to reserve at the back and then mark as available
 */
template <typename Dfb>
FORCE_INLINE void cb_reserve_push_back(Dfb& dfb, const uint32_t count) {
    dfb.reserve_back(static_cast<uint16_t>(count));
#ifdef ARCH_QUASAR
    // Nothing is packed into the slots, but Quasar needs a real pack on this buffer between the reserve
    // and the push, or the push can retire before the space is available (TEN-4746).
    dummy_pack(dfb.get_id());
#endif
    dfb.push_back(static_cast<uint16_t>(count));
}

void kernel_main() {
    // Runtime arguments
    const uint32_t work_per_core = get_arg(args::work_per_core);

    // Dataflow buffer handles
    constexpr auto input_val_dfb_index = dfb::input;                  // Input values buffer
    constexpr auto input_ind_dfb_index = dfb::index;                  // Input indices buffer
    constexpr auto transposed_val_dfb_index = dfb::transposed_val;    // Transposed values buffer
    constexpr auto transposed_ind_dfb_index = dfb::transposed_ind;    // Transposed indices buffer
    constexpr auto result_prep_val_dfb_index = dfb::result_prep_val;  // Result preparation values buffer
    constexpr auto result_prep_ind_dfb_index = dfb::result_prep_ind;  // Result preparation indices buffer
    constexpr auto output_val_dfb_index = dfb::output_val;            // Final output values buffer
    constexpr auto output_ind_dfb_index = dfb::output_ind;            // Final output indices buffer

    // Compile time args
    constexpr uint32_t Ht = get_arg(args::Ht);                      // Height in tiles
    constexpr uint32_t Wt = get_arg(args::Wt);                      // Width in tiles
    constexpr uint32_t output_tiles = get_arg(args::output_tiles);  // Number of output tiles (ceil(K/32))
    constexpr uint32_t largest = get_arg(args::largest);            // 1 for largest K, 0 for smallest K
    constexpr bool stable_sort = get_arg(args::stable_sort) == 1;   // Ties keep the lowest index

    // Rank-stamped stable mode: sort [bf16 value | local-rank tag] keys with the unstable network
    // while the true u32 indices ride the index-tracking swaps, instead of running the index-aware
    // comparator network on every compare. The stamp before each local sort provides the
    // torch-stable tie order; the value intermediates travel as raw Float32 tiles.
    constexpr bool rank_stamped = get_arg(args::rank_stamped) == 1;
    // The rank tag IS the stable tie-break; the network itself runs unstable in rank-stamped mode.
    constexpr bool network_stable = stable_sort && !rank_stamped;

    // Initialize kernel components
    // This kernel has no SrcB operand: every tile it unpacks goes to SrcA or straight to the dest register.
    // The data format of the buffer that compute_kernel_hw_startup gets for SrcB still matters (see #69839).
    // The input values buffer is therefore given for SrcB as well as for SrcA.
    compute_kernel_hw_startup(input_val_dfb_index, output_val_dfb_index);
    ckernel::topk_tile_init<false, rank_stamped>();
    constexpr auto tie_order = ckernel::topk_tie_order_from_global_direction(largest != 0);

    // Construct the DataflowBuffer objects once, here, so that they live for the whole kernel; the helpers
    // above that wait, pop, reserve, or push take them by reference. On Quasar a DataflowBuffer destructor
    // waits until every pushed tile has been popped, so one constructed inside a helper or a loop body would
    // wait on a buffer that still holds tiles, and for the buffers this kernel both pushes to and pops from,
    // that wait would never end.
    DataflowBuffer input_val_dfb(input_val_dfb_index);
    DataflowBuffer input_ind_dfb(input_ind_dfb_index);
    DataflowBuffer transposed_val_dfb(transposed_val_dfb_index);
    DataflowBuffer transposed_ind_dfb(transposed_ind_dfb_index);
    DataflowBuffer result_prep_val_dfb(result_prep_val_dfb_index);
    DataflowBuffer result_prep_ind_dfb(result_prep_ind_dfb_index);
    DataflowBuffer output_val_dfb(output_val_dfb_index);
    DataflowBuffer output_ind_dfb(output_ind_dfb_index);

    constexpr uint32_t DST_VAL = 0;
    constexpr uint32_t DST_IND = 2;

    constexpr int end_phase = 5;  // The end phase of the local sort, based on topk_local_sort documentation
    for (uint32_t core_loop = 0; core_loop < work_per_core; core_loop++) {
#ifdef ARCH_QUASAR
        if constexpr (output_tiles == 1 && !stable_sort) {
            // k <= 32: the top 32 stay in Dest 0/2 for the whole row. Each new tile is transposed straight
            // into Dest 1/3 and sorted against them; the bottom 32 it leaves there are overwritten by the next
            // tile. The math thread holds one Dest section for the row, and the top 32 are packed once at the end.
            tile_regs_acquire();
            for (uint32_t count = 0; count < Wt; count++) {
                const uint32_t dst_offset = count == 0 ? 0 : 1;
                input_val_dfb.wait_front(1);
                input_ind_dfb.wait_front(1);
                read_cb_and_transpose(input_val_dfb_index, DST_VAL + dst_offset);
                read_cb_and_transpose(input_ind_dfb_index, DST_IND + dst_offset);
                input_val_dfb.pop_front(1);
                input_ind_dfb.pop_front(1);
                if (count == 0) {
                    continue;
                }
                ckernel::topk_local_sort<network_stable, DST_ACCUM_MODE, /*fused=*/false, rank_stamped, tie_order>(
                    0, static_cast<int>(largest == 0), end_phase);
                // The next transpose writes Dest 1/3 with the FPU, and nothing before it waits on the SFPU:
                // drain the sort's stores first so a late one cannot land in the new tile.
                ckernel::topk_wait_sfpu_idle();
            }
            tile_regs_commit();

            result_prep_val_dfb.reserve_back(1);
            result_prep_ind_dfb.reserve_back(1);
            tile_regs_wait();
            // Poll until math commits the row. pack_init blocks on one register read until earlier pack instructions
            // finish, and a read held for a long row hits the TRISC read timeout: a hardware fault that hangs the core.
            PACK((ckernel::wait_sync_idle()));
            pack_reconfig_data_format(result_prep_val_dfb_index);
            pack_init(result_prep_val_dfb_index);
            pack_tile(DST_VAL, result_prep_val_dfb_index);
            pack_reconfig_data_format(result_prep_ind_dfb_index);
            pack_init(result_prep_ind_dfb_index);
            pack_tile(DST_IND, result_prep_ind_dfb_index);
            tile_regs_release();
            result_prep_val_dfb.push_back(1);
            result_prep_ind_dfb.push_back(1);

            cb_reserve_push_back(result_prep_val_dfb, output_tiles);
            cb_reserve_push_back(result_prep_ind_dfb, output_tiles);
            transpose_and_pack(result_prep_val_dfb, output_val_dfb, output_tiles);
            transpose_and_pack(result_prep_ind_dfb, output_ind_dfb, output_tiles);
            continue;
        }
#endif
        uint32_t ktiles_saved = 0;

        /*
        ================================================================================================
        TOPK ALGORITHM IMPLEMENTATION - INSERTION SORT WITH DOUBLE BUFFERING
        ================================================================================================

        This kernel implements TopK using an insertion sort algorithm that maintains a sliding window
        of the K largest/smallest elements across all input tiles. The algorithm processes input
        tiles row by row (height dimension) and maintains sorted results in a double-buffered format.

        KEY CONCEPTS:
        - output_tiles = ceil(K/32): Number of tiles needed to store K elements
        - Each tile contains 32 elements, so for K=128, we need output_tiles=4
        - Double buffering: result_prep buffers have size 2*output_tiles for efficient insertion
        - ktiles_saved: Tracks how many output tiles currently contain valid sorted data

        ALGORITHM PHASES:

        PHASE 1: INITIALIZATION (First iteration, count=1)
        - Read first TWO input tiles (2 x values + 2 x indices)
        - Transpose from WH to HW format for processing
        - Sort these 64 elements using topk_local_sort
        - Store sorted results in result_prep buffer
        - Set ktiles_saved = 2 (consumed 2 tiles worth of sorted data)

        PHASE 2: INCREMENTAL INSERTION (count=2 to Wt-1)
        - Read ONE input tile at a time (32 new elements)
        - For each of the output_tiles positions, perform insertion sort:
          * Compare new tile with existing sorted tile at that position
          * Merge using topk_local_sort (keeping K largest/smallest)
          * Store result back to result_prep buffer

        PHASE 3: BUFFER MANAGEMENT STRATEGY
        Three distinct cases based on current state:

        Case A: FIRST SORT (ktiles_saved == 0)
        - Process initial two transposed tiles
        - No existing sorted data to merge with
        - Increment: output_tiles (jump to next buffer half)
        - Result: ktiles_saved = 2

        Case B: GROWING PHASE (index >= ktiles_saved-1 && ktiles_saved < output_tiles)
        - Still building up the sorted buffer
        - Insert new tile at the next available position
        - Each insertion increases ktiles_saved by 1
        - Increment: output_tiles - index (adaptive positioning)

        Case C: STEADY STATE (ktiles_saved == output_tiles)
        - Buffer is full with K best elements
        - New tiles compete with existing worst elements
        - Only better elements replace existing ones
        - Increment: 1 (simple linear processing)

        PHASE 4: DOUBLE BUFFERING MECHANICS
        - result_prep buffer alternates between two halves of size output_tiles
        - After each insertion, we flip between reading from one half and writing to the other
        - This prevents data corruption during the merge operation
        - The 'incr' variable controls how far to advance buffer pointers

        PHASE 5: OUTPUT GENERATION
        - After processing all Wt input tiles, result_prep contains the K best elements
        - Transpose results back from HW to WH format
        - Pack final results into output circular buffers

        EXAMPLE (K=128, output_tiles=4):
        Initial: [ ][ ][ ][ ] (4 empty slots)
        After 2 tiles: [64 elements][sorted][ ][ ] (ktiles_saved=2)
        After 3 tiles: [32 elements][32 elements][32 elements][ ] (ktiles_saved=3)
        After 4 tiles: [32][32][32][32] (ktiles_saved=4, buffer full)
        Subsequent tiles compete with existing elements, replacing worse ones
        */

        // Main processing loop: refactored into single loop to fit TRISC2 memory constraints
        uint32_t input_take = 2;  // First iteration processes 2 tiles, subsequent iterations process 1
        for (uint32_t count = 1; count < Wt; count++) {
            // Transpose input tiles from WH to HW format and pack to intermediate buffers

            for (uint32_t i = 0; i < input_take; i++) {
                input_val_dfb.wait_front(1);
                input_ind_dfb.wait_front(1);

                tile_regs_acquire();
                read_cb_and_transpose(input_val_dfb_index, DST_VAL);  // Values: dest regs 0,1
                read_cb_and_transpose(input_ind_dfb_index, DST_IND);  // Indices: dest regs 2,3
                tile_regs_commit();

                input_val_dfb.pop_front(1);
                input_ind_dfb.pop_front(1);

                transposed_val_dfb.reserve_back(1);
                transposed_ind_dfb.reserve_back(1);

                tile_regs_wait();
                // Pack transposed values
                pack_reconfig_data_format(transposed_val_dfb_index);
                // On Quasar, only pack_init switches the pack target (#58488).
#ifdef ARCH_QUASAR
                pack_init(transposed_val_dfb_index);
#endif
                pack_tile(DST_VAL, transposed_val_dfb_index);

                // Pack transposed indices
                pack_reconfig_data_format(transposed_ind_dfb_index);
                // On Quasar, only pack_init switches the pack target (#58488).
#ifdef ARCH_QUASAR
                pack_init(transposed_ind_dfb_index);
#endif
                pack_tile(DST_IND, transposed_ind_dfb_index);
                tile_regs_release();

                // Store each transposed tile separately so a push can wrap at the CB boundary.
                transposed_val_dfb.push_back(1);
                transposed_ind_dfb.push_back(1);
            }

            // Insertion sort into result preparation buffer
            // Process each output tile position for insertion sort
            for (uint32_t index = 0; index < output_tiles; index++) {
                // Cases A/B below overwrite `index` to exit the loop; the rank-stamp needs the
                // cascade level this iteration actually processes.
                const uint32_t cascade_level = index;
                // Initialize variables for current insertion iteration
                uint32_t incr = 1;                        // Default buffer advance increment
                uint32_t transposed_offset = 0;           // Offset in transposed buffer (0 or 1)
                uint32_t dfb0 = result_prep_val_dfb_index;  // Source buffer for values
                uint32_t dfb1 = result_prep_ind_dfb_index;  // Source buffer for indices
                uint32_t dfb2 = transposed_val_dfb_index;   // Destination buffer for values
                uint32_t dfb3 = transposed_ind_dfb_index;   // Destination buffer for indices
                uint32_t in_dfb_offset = incr;              // Input buffer offset
                bool first_sort_from_transposed = false;

                // CASE A: FIRST SORT - Process initial two tiles
                if (ktiles_saved == 0) {
                    incr = output_tiles;             // Jump to next buffer half
                    transposed_offset = 0;           // The second transposed tile becomes front after popping the first
                    dfb0 = transposed_val_dfb_index;  // Source: transposed values
                    dfb1 = transposed_ind_dfb_index;  // Source: transposed indices
                    if constexpr (output_tiles > 1) {
                        dfb2 = result_prep_val_dfb_index;  // Dest: result prep values
                        dfb3 = result_prep_ind_dfb_index;  // Dest: result prep indices
                        ktiles_saved += 2;               // Mark both sorted tiles as processed
                    } else {
                        ktiles_saved = 1;  // Keep only the top tile; discard the bottom tile after this iteration.
                    }
                    index = output_tiles;            // Exit loop after this iteration
                    in_dfb_offset = input_take;      // Use both input tiles
                    first_sort_from_transposed = true;

                    // CASE B: GROWING PHASE - Buffer not yet full, insert at next position
                } else if ((index >= (ktiles_saved - 1)) && (ktiles_saved < output_tiles)) {
                    incr = output_tiles - index;     // Adaptive buffer positioning
                    ktiles_saved++;                  // Increment saved tile count
                    index = output_tiles;            // Exit loop after this iteration
                    dfb2 = result_prep_val_dfb_index;  // Store result back to prep buffer
                    dfb3 = result_prep_ind_dfb_index;
                    in_dfb_offset = incr;

                    // CASE C: STEADY STATE - Buffer full, compete with existing elements
                    // (Uses default values set above - simple linear processing)
                }

                // Prepare data for merge operation
                // Wait for required tiles to be available: the existing sorted data in dfb0/dfb1, which are
                // the transposed buffers for the first sort and the result prep buffers otherwise.
                if (first_sort_from_transposed) {
                    transposed_val_dfb.wait_front(static_cast<uint16_t>(in_dfb_offset));
                    transposed_ind_dfb.wait_front(static_cast<uint16_t>(in_dfb_offset));
                } else {
                    result_prep_val_dfb.wait_front(static_cast<uint16_t>(in_dfb_offset));
                    result_prep_ind_dfb.wait_front(static_cast<uint16_t>(in_dfb_offset));
                }
                if (transposed_offset == 0) {
                    transposed_val_dfb.wait_front(1);  // Wait for new input tile
                    transposed_ind_dfb.wait_front(1);
                }

                // Reserve space for intermediate results
                transposed_val_dfb.reserve_back(1);
                transposed_ind_dfb.reserve_back(1);

                tile_regs_acquire();

                // Load tiles into destination registers for merging
                // Load existing sorted values into dest reg 0
                reconfig_data_format_srca(dfb1, dfb0);
                copy_init(dfb0);
                copy_tile_to_dest(dfb0, 0, DST_VAL);

                // Load existing sorted indices into dest reg 2
                reconfig_data_format_srca(dfb0, dfb1);
                copy_init(dfb1);
                copy_tile_to_dest(dfb1, 0, DST_IND);

                if (first_sort_from_transposed) {
                    // Avoid indexed reads across the CB wrap boundary: once tile 0 is in DST,
                    // pop it so the second staged tile can be read as tile 0.
                    transposed_val_dfb.pop_front(1);
                    transposed_ind_dfb.pop_front(1);
                }

                // Load new input values into dest reg 1
                reconfig_data_format_srca(transposed_ind_dfb_index, transposed_val_dfb_index);
                copy_init(transposed_val_dfb_index);
                copy_tile_to_dest(transposed_val_dfb_index, transposed_offset, 1);

                // Load new input indices into dest reg 3
                reconfig_data_format_srca(transposed_val_dfb_index, transposed_ind_dfb_index);
                copy_init(transposed_ind_dfb_index);
                copy_tile_to_dest(transposed_ind_dfb_index, transposed_offset, 3);

                // Perform merge and sort operation
                // Merge and sort 64 elements (32 existing + 32 new) using topk_local_sort
                // Results: dest reg 0 = top 32 elements, dest reg 1 = bottom 32 elements
                // largest flag determines ascending (0) vs descending (1) sort order
                if constexpr (rank_stamped) {
                    // Chain-rank stamps: every tag in one insertion round is that element's
                    // round-start CHAIN position (accumulator tile p = range [32p, 32p+32), the
                    // fresh chunk = the top range), which is globally consistent with the true
                    // (value, index) order — the accumulator chain is the (value, index)-sorted
                    // prefix of everything seen, and the fresh chunk holds the highest indices in
                    // ascending position order. Each 64-sort therefore compares distinct keys
                    // whose tie order is the true index order, at every cascade level: the
                    // accumulator side is re-stamped with its level's range when loaded, while a
                    // loser tile's tags RIDE unchanged into the next level (raw Float32
                    // transport), so a displaced OLD element still outranks NEWER accumulator
                    // entries. The stamp also folds -0.0 into +0.0; every fresh datum passes
                    // through exactly one stamp (level 0 / first sort) before its first compare.
                    if (first_sort_from_transposed) {
                        // Both tiles fresh (width chunks 0 and 1): plain positions [0, 64).
                        ckernel::topk_stamp_local_positions<largest != 0>(0);
                    } else {
                        ckernel::topk_stamp_tile_rank_range<largest != 0>(
                            0 /*idst*/, 0 /*dst_tile_index*/, 32 * cascade_level /*rank_base*/);
                        if (cascade_level == 0) {
                            ckernel::topk_stamp_tile_rank_range<largest != 0>(
                                0 /*idst*/, 1 /*dst_tile_index*/, 32 * output_tiles /*rank_base*/);
                        }
                    }
                }
                if constexpr (network_stable) {
                    if (cascade_level == 0) {
                        ckernel::topk_canonicalize_negzero_values(0);
                    }
                }
                ckernel::topk_local_sort<network_stable, DST_ACCUM_MODE, /*fused=*/false, rank_stamped, tie_order>(
                    0, static_cast<int>(largest == 0), end_phase);

                // Pack sorted results: dest reg 0 -> result buffer, dest reg 1 -> secondary buffer
                tile_regs_commit();

                // Clean up source buffers
                if (first_sort_from_transposed) {
                    transposed_val_dfb.pop_front(1);
                    transposed_ind_dfb.pop_front(1);
                } else {
                    result_prep_val_dfb.pop_front(static_cast<uint16_t>(in_dfb_offset));
                    result_prep_ind_dfb.pop_front(static_cast<uint16_t>(in_dfb_offset));
                }

                // Store sorted results back to buffers
                // Reserve space for storing the best K elements
                result_prep_val_dfb.reserve_back(static_cast<uint16_t>(incr));
                result_prep_ind_dfb.reserve_back(static_cast<uint16_t>(incr));

                tile_regs_wait();
                pack_results(result_prep_val_dfb_index, dfb2, 0);  // Store top 32 elements
                pack_results(result_prep_ind_dfb_index, dfb3, 2);  // Store corresponding indices
                tile_regs_release();

                // Advance result prep buffer pointers
                result_prep_val_dfb.push_back(static_cast<uint16_t>(incr));
                result_prep_ind_dfb.push_back(static_cast<uint16_t>(incr));

                // Clean up transposed buffers if we consumed from them
                if ((transposed_offset == 0) && !first_sort_from_transposed) {
                    transposed_val_dfb.pop_front(1);
                    transposed_ind_dfb.pop_front(1);
                }

                // Maintain transposed buffer structure
#ifdef ARCH_QUASAR
                // When the bottom 32 elements went to the result prep buffers, the transposed slot reserved
                // above holds no packed tile. Quasar still needs a real pack on that buffer between its
                // reserve and its push (TEN-4746).
                if (dfb2 != transposed_val_dfb_index) {
                    dummy_pack(transposed_val_dfb_index);
                }
                if (dfb3 != transposed_ind_dfb_index) {
                    dummy_pack(transposed_ind_dfb_index);
                }
#endif
                transposed_val_dfb.push_back(1);
                transposed_ind_dfb.push_back(1);
            }  // index loop

            // After first iteration, process only 1 tile at a time
            input_take = 1;

            // Clean up intermediate transposed tile
            cb_wait_pop_front(transposed_val_dfb, 1);
            cb_wait_pop_front(transposed_ind_dfb, 1);
        }  // count loop

        // Final output preparation
        // Prepare result buffers for final output
        cb_reserve_push_back(result_prep_val_dfb, output_tiles);
        cb_reserve_push_back(result_prep_ind_dfb, output_tiles);

        // Transpose and pack final results to output buffers
        // Convert sorted results from HW back to WH format for output
        transpose_and_pack<rank_stamped>(result_prep_val_dfb, output_val_dfb, output_tiles);
        transpose_and_pack(result_prep_ind_dfb, output_ind_dfb, output_tiles);
    }  // core_loop loop
}
