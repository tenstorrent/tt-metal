// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Mock Yukon DMA engine. Runs on a DM core of the DE other than the router's. Services the per-queue descriptor rings
// in SoftDmaShared (DE L1) strictly in order per queue, executing each descriptor over the NoC and then posting an
// in-order completion. All mock "BAR" addresses live on the same simulated chip, so a payload copy is a NoC read of
// the source into a bounce buffer followed by a NoC write to the destination.
//
// Runtime args:
//   0: SoftDmaShared L1 address
//   1: bounce buffer L1 address (>= kMaxChunkBytes)
//   2: AddressTable L1 address
//   3: teardown flag L1 address (non-zero = exit)
//
// Descriptor convention: end_data_in_desc == 1 carries a 32-bit value in the low 32 bits of src_addr. If the
// destination decodes into the atomics window it is a semaphore increment by that value, otherwise an inline dword
// write of that value. end_data_in_desc == 0 is a payload copy of transfer_size bytes.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/yukon/soft_dma_interface.hpp"

using namespace tt::tt_fabric::yukon;

namespace {

// Returns true on success, false if an address failed to decode (reported to the router as a completion error).
bool execute(const FWWriteDMADescriptor& desc, const AddressTable& table, uint32_t bounce_addr) {
    uint8_t dst_module, dst_x, dst_y;
    uint32_t dst_l1;
    bool dst_atomic;
    if (!mock_decode_bar(table, desc.dest_addr, dst_module, dst_x, dst_y, dst_l1, dst_atomic)) {
        return false;
    }
    const uint64_t dst_noc = get_noc_addr(dst_x, dst_y, dst_l1);

    if (desc.end_data_in_desc) {
        const uint32_t value = static_cast<uint32_t>(desc.src_addr);
        if (dst_atomic) {
            noc_semaphore_inc(dst_noc, value);
            noc_async_atomic_barrier();
        } else {
            noc_inline_dw_write(dst_noc, value);
            noc_async_write_barrier();
        }
        return true;
    }

    uint8_t src_module, src_x, src_y;
    uint32_t src_l1;
    bool src_atomic;
    if (dst_atomic || desc.transfer_size > kMaxChunkBytes ||
        !mock_decode_bar(table, desc.src_addr, src_module, src_x, src_y, src_l1, src_atomic) || src_atomic) {
        return false;
    }
    noc_async_read(get_noc_addr(src_x, src_y, src_l1), bounce_addr, desc.transfer_size);
    noc_async_read_barrier();
    noc_async_write(bounce_addr, dst_noc, desc.transfer_size);
    noc_async_write_barrier();
    return true;
}

}  // namespace

void kernel_main() {
    auto* shared = reinterpret_cast<SoftDmaShared*>(get_arg_val<uint32_t>(0));
    const uint32_t bounce_addr = get_arg_val<uint32_t>(1);
    const auto* table = reinterpret_cast<const AddressTable*>(get_arg_val<uint32_t>(2));
    const volatile uint32_t* teardown = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(3));

    uint32_t completions = 0;  // completions posted so far across all queues (for inject_error_on_seq)
    while (*teardown == 0) {
        for (uint32_t q = 0; q < kNumDmaQueues; q++) {
            // One descriptor per queue per sweep, in queue index order; each queue is strictly in order.
            FWWriteDMADescriptor desc;
            if (!soft_dma_pop(shared->q[q], desc)) {
                continue;
            }
            bool ok = execute(desc, *table, bounce_addr);
            completions++;
            if (soft_dma_should_inject_error(*shared, completions)) {
                ok = false;
            }
            soft_dma_post_completion(shared->q[q], !ok);
        }
    }
}
