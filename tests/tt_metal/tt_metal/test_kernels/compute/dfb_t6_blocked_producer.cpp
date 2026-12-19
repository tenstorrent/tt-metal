// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Metal 2.0 (declarative API) Tensix-side BLOCKED producer (TRISC -> DFB -> DM).
// The host pre-fills the ring; this kernel posts credits, one block per reserve/push. The producing thread
// also stamps word 0 of every entry it pushes with its thread id, so the host can see which thread pushed it.

#include "api/dataflow/dataflow_buffer.h"
#include "api/compute/common.h"  // for dummy_pack (TEN-4746 push ordering)
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t num_entries_per_producer = get_arg(args::num_entries_per_producer);
    constexpr uint32_t block_size = get_arg(args::block_size);
    constexpr bool producer_on_trisc3 = get_arg(args::producer_on_trisc3) != 0;
    constexpr uint32_t producer_stamp_base = get_arg(args::producer_stamp_base);
    constexpr bool i_produce = ckernel::TRISC_ID == (producer_on_trisc3 ? 3u : 2u);

    DataflowBuffer dfb(dfb::out);

    // No compute_kernel_hw_startup: this kernel neither packs nor unpacks, and dummy_pack needs no pack init.

    const uint32_t num_blocks = num_entries_per_producer / block_size;
    const uint32_t entry_bytes = dfb.get_entry_size();
    const uint32_t stride_tiles = dfb.get_producer_stride_tiles();
    for (uint32_t b = 0; b < num_blocks; ++b) {
        dfb.reserve_back(block_size);
        // TEN-4746: push_back's PUSH_TILES must not pass reserve_back's WAIT_FREE. The host pre-fills
        // the ring, so dummy_pack orders them without packing anything.
        ckernel::dummy_pack(dfb::out);
        if constexpr (i_produce) {
            // Make sure the space is free before storing: tensix_sync waits for reserve_back's WAIT_FREE.
            ckernel::tensix_sync();
            const uint32_t block_base = dfb.get_write_ptr() << 4;
            for (uint32_t j = 0; j < block_size; ++j) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(block_base + j * stride_tiles * entry_bytes) =
                    producer_stamp_base + ckernel::TRISC_ID;
            }
            asm volatile("fence" ::: "memory");  // the stamps land before push_back posts the credit
        }
        dfb.push_back(block_size);
    }
    dfb.finish();
}
