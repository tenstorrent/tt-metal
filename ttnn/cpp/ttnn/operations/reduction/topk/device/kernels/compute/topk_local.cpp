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

#include "topk_common_funcs.hpp"

/**
 * TopK Multicore Compute Kernel Implementation - Local Processing Phase
 *
 * This kernel implements the first stage of a two-stage multicore TopK algorithm that uses
 * width-based parallelization with bitonic sorting for optimal hardware utilization.
 *
 * ================================================================================================
 * MULTICORE TOPK ALGORITHM IMPLEMENTATION - DIVIDE-AND-CONQUER WITH BITONIC SORTING
 * ================================================================================================
 *
 * OVERVIEW:
 * The multicore TopK implementation splits the workload across multiple cores by dividing
 * the input tensor along the width dimension. Each core processes its assigned width chunk
 * independently using bitonic sorting, then sends results to a final aggregation core.
 *
 * ALGORITHM PHASES:
 *
 * PHASE 1: WORK DISTRIBUTION (Program Factory Level)
 * - Input tensor width is divided among available cores
 * - Each local core gets a contiguous chunk of width tiles (Wt_local)
 * - One final core is designated for global aggregation
 * - Core configuration optimized based on K value and available L1 memory
 *
 * PHASE 2: LOCAL PROCESSING (This Kernel - topk_local.cpp)
 * - Each core independently processes its width chunk using bitonic sort
 * - Bitonic sort naturally handles parallel merge operations
 * - Results in locally sorted TopK values and indices for each chunk
 * - Outputs Kt tiles (ceil(K/32)) of sorted data per height row
 *
 * PHASE 3: GLOBAL AGGREGATION (topk_final.cpp)
 * - Final core receives Kt tiles from each local core
 * - Performs final bitonic merge across all received chunks
 * - Produces globally optimal TopK results
 *
 * BITONIC SORTING STRATEGY:
 *
 * 1. INITIAL LOCAL SORT:
 * - Process input tiles in pairs (2 tiles = 64 elements at a time)
 * - Transpose from WH to HW format for optimal processing
 * - Apply topk_local_sort to create locally sorted sequences
 * - Alternate sort direction for bitonic properties
 *
 * 2. ITERATIVE DIVIDE-AND-CONQUER:
 * - log(Wt_local) iterations of bitonic merge
 * - Each iteration doubles the sequence length being compared
 * - Maintains bitonic properties through directional alternation
 * - In-place operations minimize memory overhead
 *
 * 3. RESULT EXTRACTION:
 * - Extract top Kt tiles containing the K best elements
 * - Transpose back to WH format for output
 * - Send to aggregation core via semaphore-synchronized communication
 *
 * MEMORY MANAGEMENT:
 * - Double-buffered input for continuous data flow
 * - Single-buffered intermediate results for in-place operations
 * - Separate circular buffers for values and indices
 * - Optimized buffer sizes based on L1 memory constraints
 *
 * INTER-CORE COMMUNICATION:
 * - Semaphore-based synchronization between local and final cores
 * - Direct NoC transfers for efficient data movement
 * - Flow control to prevent buffer overflow
 *
 * PERFORMANCE CHARACTERISTICS:
 * - Time complexity: O(Wt_local * log²(Wt_local) + K*log(num_cores))
 * - Space complexity: O(Wt_local + K) per core
 * - Scales efficiently with number of available cores
 * - Memory bandwidth optimized through tiled processing
 *
 * EXAMPLE WORKFLOW (K=128, 4 local cores):
 * Core 0: Processes tiles [0-15]   → Local TopK(128) → Send to final core
 * Core 1: Processes tiles [16-31]  → Local TopK(128) → Send to final core
 * Core 2: Processes tiles [32-47]  → Local TopK(128) → Send to final core
 * Core 3: Processes tiles [48-63]  → Local TopK(128) → Send to final core
 * Final:  Receives 4×128 elements → Global TopK(128) → Output final result
 */

void kernel_main() {
    // Compile time args
    constexpr std::uint32_t Ht = get_arg(args::Ht);
    constexpr std::uint32_t Wt = get_arg(args::Wt);
    constexpr std::uint32_t K = get_arg(args::K);
    constexpr std::uint32_t Kt = get_arg(args::Kt);
    constexpr std::uint32_t logk = get_arg(args::logk);
    constexpr std::uint32_t logWt = get_arg(args::logWt);
    constexpr std::uint32_t largest = get_arg(args::largest);
    constexpr std::uint32_t sorted = get_arg(args::sorted);
    constexpr bool stable_sort = get_arg(args::stable_sort) == 1;  // Ties keep the lowest index

    // Fused-key stable mode: sort packed [bf16|u16] keys with the unstable network instead of
    // running the comparator-stable network on separate value/index tiles.
    constexpr bool fused_keys = get_arg(args::fused_keys) == 1;
    // The packed key IS the stable tie-break; the network itself runs unstable in fused mode.
    constexpr bool network_stable = stable_sort && !fused_keys;

    constexpr std::uint32_t input_dfb_index = dfb::input;
#if !INDEX_TILES_ON_COMPUTE
    constexpr std::uint32_t index_dfb_index = dfb::index;
#endif
    constexpr std::uint32_t input_transposed_dfb_index = dfb::input_transposed;
    constexpr std::uint32_t values_dfb_index = dfb::values;
    // Fused-key mode binds no index workspace or index output DFB here (the indices ride inside the
    // packed value tiles); the value DFBs stand in for the ids it never touches.
    constexpr std::uint32_t index_transposed_dfb_index =
        fused_keys ? input_transposed_dfb_index : std::uint32_t{*dfb::get_token_if_present<"index_transposed">()};
    constexpr std::uint32_t output_ind_dfb_index =
        fused_keys ? values_dfb_index : std::uint32_t{*dfb::get_token_if_present<"output_ind">()};

    // Runtime args
    const auto direction_init = get_arg(args::direction_init);
    // First width tile of this core's chunk: the index tiles built in DEST carry global positions.
    const std::uint32_t start_wt = get_arg(args::start_wt);

    // Constants
    // Dest indices for where to unpack the tiles for the llk
    // the input goes in index 0,1 and the index goes in index 2,3
    constexpr std::uint32_t input_dest_start = 0;
    constexpr std::uint32_t index_dest_start = 2;
    constexpr std::uint32_t input_dest_end = 1;
    constexpr std::uint32_t index_dest_end = 3;
    constexpr std::uint32_t tiles_per_seq = (K + 31) / 32;

    // Supports K only up to 64
    const int end_phase = (K <= 64) ? logk - 1 : 5;

#if INDEX_TILES_ON_COMPUTE
    // No index CB on this core: the index tiles are built in DEST.
    compute_kernel_hw_startup(input_dfb_index, input_transposed_dfb_index, input_transposed_dfb_index);
#else
    compute_kernel_hw_startup(input_dfb_index, index_dfb_index, input_transposed_dfb_index);
#endif
    ckernel::topk_tile_init<fused_keys>();
    constexpr auto tie_order = ckernel::topk_tie_order_from_global_direction(largest != 0);

    DataflowBuffer input_dfb(input_dfb_index);
#if INDEX_TILES_ON_COMPUTE
    auto& index_dfb = input_dfb;  // no index DFB: stands in for the argument process_and_sort_tiles never touches
#else
    DataflowBuffer index_dfb(index_dfb_index);
#endif
    DataflowBuffer input_transposed_dfb(input_transposed_dfb_index);
    DataflowBuffer index_transposed_dfb(index_transposed_dfb_index);
    DataflowBuffer values_dfb(values_dfb_index);
    DataflowBuffer output_ind_dfb(output_ind_dfb_index);

    const bool switch_dir = (K == 64);
    uint32_t seq_per_2tiles = std::max<uint32_t>((2 * 32) / K, 2);

    // Process each height row independently
    for (std::uint32_t ht = 0; ht < Ht; ++ht) {
        bool ascending = largest == 0;  // Sort direction for bitonic sequence properties

        // Initial bitonic sort on local width chunk
        process_and_sort_tiles<network_stable, fused_keys, largest != 0, tie_order>(
            input_dfb,             // Input values buffer (double-buffered)
            index_dfb,             // Input indices buffer (double-buffered)
            input_transposed_dfb,  // Transposed values staging buffer
            index_transposed_dfb,  // Transposed indices staging buffer
            Wt,                    // Width tiles for this local chunk
            switch_dir,            // Whether to alternate sort direction
            ascending,             // Current sort direction
            end_phase,             // Ending phase for local sort
            start_wt);             // Global width tile of this chunk's first tile

        std::uint32_t num_k_sequences = (Wt * 32) / K;  // Number of K-element sequences in chunk

        // Iterative bitonic sort across the entire local width chunk
        // Perform log(Wt) iterations of divide-and-conquer merging:
        // - Iteration 0: Compare tiles (0,1), (2,3), (4,5), ... → pairs of 64 elements
        // - Iteration 1: Compare tiles (0,2), (4,6), (8,10), ... → groups of 128 elements
        // - Iteration n: Compare tiles with distance 2^n → groups of 64*(2^(n+1)) elements
        // Final iteration produces locally sorted TopK results for this width chunk.
        for (std::uint32_t m_iter = 0; m_iter < logWt; ++m_iter) {
            process_iteration<network_stable, fused_keys, tie_order>(
                m_iter,                // Current merge iteration (0 to logWt-1)
                K,                     // TopK value (number of elements to find)
                Wt,                    // Width tiles in local chunk
                num_k_sequences,       // Number of K-element sequences (updated each iter)
                tiles_per_seq,         // Tiles per sequence (ceil(K/32))
                input_transposed_dfb,  // Values buffer for in-place operations
                index_transposed_dfb,  // Indices buffer for in-place operations
                input_dest_start,      // Destination register 0 (first tile)
                input_dest_end,        // Destination register 1 (second tile)
                index_dest_start,      // Destination register 2 (first indices)
                index_dest_end,        // Destination register 3 (second indices)
                direction_init == 0,   // Base sort direction
                switch_dir,            // Whether to switch direction per iteration
                logk,                  // log2(K) for bitonic network depth
                seq_per_2tiles,        // Sequences that fit in 2 tiles
                largest != 0);         // Find largest (true) or smallest (false)
        }  // m_iter loop

        // Extract and prepare local TopK results for transmission
        // After bitonic merging, the top Kt tiles contain the locally optimal
        // TopK elements. Extract these and prepare for sending to the final core.

        // Configure data formats for tile copying and prepare value tiles.
        // Pack using values_dfb format: input_transposed_dfb may be bf16 (higher-precision
        // intermediate) while values_dfb is the original bfp8/bfp4 output format. In fused mode
        // both CBs are the packed UInt32 format and the keys move as raw bits.
        reconfig_data_format_srca(input_transposed_dfb_index);
        copy_init(input_transposed_dfb_index);
        pack_reconfig_data_format(values_dfb_index);

        // Extract local TopK values (first Kt tiles contain best values)
        input_transposed_dfb.wait_front(Kt);
        for (std::uint32_t i = 0; i < Kt; ++i) {
            tile_regs_acquire();
            copy_tile(input_transposed_dfb_index, i, 0);  // Copy i-th sorted value tile
            tile_regs_commit();

            values_dfb.reserve_back(1);

            tile_regs_wait();
            pack_tile(0, values_dfb_index);  // Pack for output transmission
            tile_regs_release();

            values_dfb.push_back(1);
        }
        // Clean up remaining tiles in transposed buffer
        input_transposed_dfb.wait_front(Wt);
        input_transposed_dfb.pop_front(Wt);

        if constexpr (!fused_keys) {
            // Extract local TopK indices (corresponding to the best values). In fused mode the
            // indices ride inside the packed value tiles already sent above; there is no separate
            // index stream (and no index-transposed CB).
            reconfig_data_format_srca(index_transposed_dfb_index);
            copy_init(index_transposed_dfb_index);
            pack_reconfig_data_format(index_transposed_dfb_index);
            index_transposed_dfb.wait_front(Kt);
            for (std::uint32_t i = 0; i < Kt; ++i) {
                tile_regs_acquire();
                copy_tile(index_transposed_dfb_index, i, 0);  // Copy i-th sorted index tile
                tile_regs_commit();

                output_ind_dfb.reserve_back(1);

                tile_regs_wait();
                pack_tile(0, output_ind_dfb_index);  // Pack for output transmission
                tile_regs_release();

                output_ind_dfb.push_back(1);
            }
            // Clean up remaining tiles in transposed buffer
            index_transposed_dfb.wait_front(Wt);
            index_transposed_dfb.pop_front(Wt);
        }

        // NOTE: At this point, values_cb_index and output_ind_cb_index contain
        // the locally optimal TopK results for this core's width chunk.
        // The writer kernel will send these to the final aggregation core.
    }  // ht loop
}
