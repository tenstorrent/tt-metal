// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    // Compile time args
    constexpr std::uint32_t noc_start_x = get_arg(args::noc_start_x);  // Starting X coordinate of core range
    constexpr std::uint32_t noc_start_y = get_arg(args::noc_start_y);  // Starting Y coordinate of core range
    constexpr std::uint32_t noc_end_x = get_arg(args::noc_end_x);      // Ending X coordinate of core range
    constexpr std::uint32_t noc_end_y = get_arg(args::noc_end_y);      // Ending Y coordinate of core range
    constexpr std::uint32_t Ht = get_arg(args::Ht);                    // Height tiles to process
    constexpr std::uint32_t Wt_final = get_arg(args::Wt_final);        // Total width tiles from all cores
    constexpr std::uint32_t num_dests = get_arg(args::num_dests);      // Number of sending cores

    const Noc noc;
    Semaphore<> receiver_sem(sem::receiver);
    Semaphore<> sender_sem(sem::sender);
    // Borrowed from the L1 tensors the local cores write into.
    DataflowBuffer final_values_dfb(dfb::final_values);
#if !defined(TOPK_FUSED_STABLE_KEYS)
    // Fused-key mode: the indices ride inside the packed value tiles; no index gather DFB.
    DataflowBuffer final_indices_dfb(dfb::final_indices);
#endif

    // Collect local TopK results from all cores
    for (std::uint32_t i = 0; i < Ht; ++i) {  // Process each height row
        // Reserve space for incoming data from all local cores
        final_values_dfb.reserve_back(Wt_final);  // Space for all TopK values (packed keys when fused)
#if !defined(TOPK_FUSED_STABLE_KEYS)
        final_indices_dfb.reserve_back(Wt_final);  // Space for all TopK indices
#endif

        // Initialize semaphores for this height row
        // Reset synchronization state for this height row
        sender_sem.set(INVALID);  // Mark data as not yet sent
        receiver_sem.set(VALID);  // Signal readiness to receive

        // Coordinate multicast reception
        // Enable all local cores to send their data simultaneously by broadcasting
        // the receiver semaphore state. This allows for efficient parallel transmission.
        receiver_sem.set_multicast(noc, noc_start_x, noc_start_y, noc_end_x, noc_end_y, num_dests);
        noc.async_write_barrier();

        // Wait for all data to arrive
        // Block until all expected data (Wt_final tiles) has been received from
        // the local cores. The sender semaphore is incremented by each sending core.
        sender_sem.wait(Wt_final);

        // Commit received data
        // Mark the received data as available to the final compute kernel
        final_values_dfb.push_back(Wt_final);
#if !defined(TOPK_FUSED_STABLE_KEYS)
        final_indices_dfb.push_back(Wt_final);
#endif
    }  // i loop

    // Ensure all NoC operations complete before kernel termination
    noc.async_write_barrier();
}
