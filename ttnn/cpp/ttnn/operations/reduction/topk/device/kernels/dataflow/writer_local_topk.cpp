// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    // Runtime args
    const auto start_wt = get_arg(args::start_wt);

    // Compile time args
    constexpr std::uint32_t noc_final_x = get_arg(args::noc_final_x);  // Final core X coordinate
    constexpr std::uint32_t noc_final_y = get_arg(args::noc_final_y);  // Final core Y coordinate
    constexpr std::uint32_t Ht = get_arg(args::Ht);                    // Height tiles to process
    constexpr std::uint32_t K = get_arg(args::K);                      // TopK value
    constexpr std::uint32_t Kt = get_arg(args::Kt);                    // TopK in tile units (ceil(K/32))

    // Constants
    constexpr std::uint32_t onetile = 1;

    const Noc noc;
    Semaphore<> receiver_sem(sem::receiver);
    Semaphore<> sender_sem(sem::sender);
    DataflowBuffer values_dfb(dfb::values);
    // The final core's aggregation buffers are L1 tensors sharded on it (one shard), so they are
    // written through their shard's NoC address, looked up once.
    const auto final_values_tensor = TensorAccessor(tensor::final_values);
    const auto final_values = ShardView(final_values_tensor).shard(0, noc.get_noc_id());

    // Memory transfer configuration
    const std::uint32_t tile_bytes_values = values_dfb.get_entry_size();

    // Offset of this core's contribution in the final core's aggregation buffer
    const std::uint32_t final_values_base = start_wt * tile_bytes_values * Kt;

#if !defined(TOPK_FUSED_STABLE_KEYS)
    // Fused-key mode has no separate index stream (and the index DFBs and tensor are not bound).
    DataflowBuffer indices_dfb(dfb::indices);
    const auto final_indices_tensor = TensorAccessor(tensor::final_indices);
    const auto final_indices = ShardView(final_indices_tensor).shard(0, noc.get_noc_id());
    const std::uint32_t tile_bytes_ind = indices_dfb.get_entry_size();
    const std::uint32_t final_indices_base = start_wt * tile_bytes_ind * Kt;
#endif

    // Send local TopK results to final core
    for (std::uint32_t j = 0; j < Ht; ++j) {  // For each height row
        // Wait for permission to send
        // Block until the final core signals readiness to receive data
        receiver_sem.wait(VALID);

        // Transfer local TopK results
        // Send Kt tiles of locally computed TopK values to final core
        for (std::uint32_t i = 0; i < Kt; ++i) {
            values_dfb.wait_front(onetile);  // Wait for compute kernel output

            // Direct NoC write to final core's aggregation buffer
            noc.async_write(
                values_dfb,
                final_values,
                tile_bytes_values,
                {.offset_bytes = 0},
                {.offset_bytes = final_values_base + (i * tile_bytes_values)});
            // Drain the write's source-read before releasing the slot for reuse by the compute
            // producer: cb_pop_front only advances the read pointer, so without this barrier the
            // producer's next pack_tile could overwrite this slot while the NoC write is still
            // reading it (WAR), corrupting the data landed at the final core.
            noc.async_write_barrier();
            values_dfb.pop_front(onetile);
        }  // i loop

#if !defined(TOPK_FUSED_STABLE_KEYS)
        // Transfer local TopK indices
        // Send Kt tiles of corresponding TopK indices to final core
        // (Fused-key mode: the indices ride inside the packed value tiles sent above — there is no
        // separate index stream, and half the NoC transactions disappear. The semaphore count is
        // unchanged: it has always counted only the Kt value tiles.)
        for (std::uint32_t i = 0; i < Kt; ++i) {
            indices_dfb.wait_front(onetile);  // Wait for compute kernel output

            // Direct NoC write to final core's aggregation buffer
            noc.async_write(
                indices_dfb,
                final_indices,
                tile_bytes_ind,
                {.offset_bytes = 0},
                {.offset_bytes = final_indices_base + (i * tile_bytes_ind)});
            noc.async_write_barrier();  // drain before releasing the slot for producer reuse (WAR)
            indices_dfb.pop_front(onetile);
        }  // i loop
#endif

        // All per-tile writes were drained before their slots were popped above.

        // Signal completion: increment sender semaphore by Kt (number of tiles sent)
        sender_sem.up(noc, noc_final_x, noc_final_y, Kt);
        noc.async_atomic_barrier();

        // Reset receiver semaphore to prepare for next round
        receiver_sem.set(INVALID);
    }  // j loop

    // Ensure all atomic operations complete before kernel termination
    noc.async_atomic_barrier();
}
