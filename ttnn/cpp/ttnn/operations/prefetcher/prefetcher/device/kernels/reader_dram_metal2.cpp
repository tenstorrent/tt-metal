// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 fork of reader_dram.cpp, which lives beside it and serves the GlobalCircularBuffer path. This
// fork serves the PrefetcherPipe path (DramPrefetcherPipeSpecFactory); the read algorithm is the same, so a
// change to either likely belongs in the other too.
//
// Reads this core's DRAM bank of every weight tensor, layer by layer, one block at a time into the staging
// buffer, keeping up to two blocks of reads in flight (one transaction id per staging slot).
//
// Bindings:
//   dfb::staging    - PRODUCER: the staging ring, num_staging_blocks slots of max_block_num_tiles entries
//   dfb::sync       - CONSUMER: the writer's one-entry exit signal
//   tensor::addrs   - this core's shard of the address tensor, [layer][tensor] weight base addresses
// Common runtime varargs: page_size[num_tensors], then block_num_pages[num_tensors].

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"

// DramPrefetcherPipeSpecFactory runs this kernel and the writer on NOC 0 as a dedicated-NOC pair with
// disjoint traffic (this kernel only reads); the counter re-sync at exit relies on it.
static_assert(noc_mode == DM_DEDICATED_NOC, "reader_dram_metal2 shares a dedicated NOC with the writer");

// The staging pointers are the uncached L1 alias on Quasar DM, which the NOC cannot take. The Noc class maps
// them back in Noc::l1_cached_view, but performance mode issues reads through the free function, so this
// kernel does the same mapping itself.
FORCE_INLINE uint32_t noc_local_l1_addr(uint32_t addr) {
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    return (addr >= MEM_L1_UNCACHED_BASE && addr < MEM_L1_UNCACHED_BASE + MEM_L1_SIZE) ? addr - MEM_L1_UNCACHED_BASE
                                                                                       : addr;
#else
    return addr;
#endif
}

void kernel_main() {
    constexpr uint32_t num_layers = get_arg(args::num_layers);
    constexpr uint32_t num_tensors = get_arg(args::num_tensors);
    constexpr uint32_t num_blocks = get_arg(args::num_blocks);
    constexpr uint32_t num_staging_blocks = get_arg(args::num_staging_blocks);
    constexpr uint32_t max_block_num_tiles = get_arg(args::max_block_num_tiles);
    constexpr bool skip_ptr_update = get_arg(args::skip_ptr_update);

    const uint32_t bank_id = get_arg(args::bank_id);
    const uint32_t vc = get_arg(args::vc);

    const Noc noc;
    const AllocatorBank<AllocatorBankType::DRAM> dram_bank;
    DataflowBuffer staging(dfb::staging);
    DataflowBuffer sync(dfb::sync);

    // The staging ring is addressed directly: reads for the next block are issued before the current one is
    // pushed, so the DFB's write pointer lags the address being filled.
    const uint32_t max_block_size = max_block_num_tiles * staging.get_entry_size();
    const uint32_t l1_buffer_start_addr = noc_local_l1_addr(staging.get_write_ptr());
    const uint32_t l1_buffer_end_addr = l1_buffer_start_addr + staging.get_total_size_bytes();

    // The host fills the address table before launch and nothing writes it again, so one lock spans the
    // kernel. The lock is what invalidates the table out of the L2 cache the Quasar DM cores read L1
    // through; elsewhere it compiles away.
    const LocalTensorAccessor<uint32_t> addrs(tensor::addrs);
    const auto addrs_lock = addrs.scoped_lock(0, num_layers * num_tensors);

    for (uint32_t layer = 0; layer < num_layers; layer++) {
        for (uint32_t t = 0; t < num_tensors; t++) {
            const uint32_t curr_page_size = get_common_vararg(t);
            const uint32_t curr_block_num_pages = get_common_vararg(num_tensors + t);

            // Address setup. The read state holds the bank's NoC coordinates, the page size and the VC; each
            // read supplies the low 32 bits of its address.
            const uint32_t tensor_base_address = addrs[layer * num_tensors + t];
            const uint32_t src_base_addr = static_cast<uint32_t>(
                dram_bank.get_noc_addr_from_bank_id(bank_id, tensor_base_address, noc.get_noc_id()));
            noc.set_async_read_state<NocOptions::CUSTOM_VC, NOC_MAX_BURST_SIZE>(
                dram_bank, curr_page_size, {.bank_id = bank_id, .addr = tensor_base_address}, {.vc = vc});

            uint32_t src_read_addr = 0;

            uint32_t num_free_blocks_in_buffer = num_staging_blocks;
            uint32_t curr_block_trid = 1;
            uint32_t block_trid_to_wait = 1;

            staging.reserve_back(max_block_num_tiles);

            uint32_t l1_write_addr_start = noc_local_l1_addr(staging.get_write_ptr());
            // Wrap around l1_write_addr if it reaches l1_buffer_end_addr
            if (l1_write_addr_start >= l1_buffer_end_addr) {
                l1_write_addr_start = l1_buffer_start_addr;
            }
            uint32_t l1_write_addr = l1_write_addr_start;

            for (uint32_t block = 0; block < num_blocks; block++) {
                // Every read of this block carries its staging slot's transaction id.
                noc_async_read_set_trid(curr_block_trid, noc.get_noc_id());

                // Issue noc async read commands for current block. Noc::async_read_with_state always counts
                // the read as issued; performance mode skips that count (re-synced at exit), which only the
                // free function can.
                uint32_t temp_l1_write_addr = l1_write_addr;
                for (uint32_t h = 0; h < curr_block_num_pages; ++h) {
                    noc_async_read_one_packet_with_state_with_trid<skip_ptr_update>(
                        src_base_addr, src_read_addr, temp_l1_write_addr, curr_block_trid);
                    src_read_addr += curr_page_size;
                    temp_l1_write_addr += curr_page_size;
                }

                if (num_free_blocks_in_buffer == num_staging_blocks) {
                    // After the first block, keep issuing reads rather than wait for it.
                    num_free_blocks_in_buffer -= 1;
                } else {
                    noc.async_read_barrier<NocOptions::TXN_ID>({.trid = block_trid_to_wait});
                    staging.push_back(max_block_num_tiles);
                    block_trid_to_wait = block_trid_to_wait == num_staging_blocks ? 1 : (block_trid_to_wait + 1);
                }

                // We still have blocks to read
                if (block != num_blocks - 1) {
                    // Increment block_trid, wrap around to 1 if it reaches num_staging_blocks
                    curr_block_trid = curr_block_trid == num_staging_blocks ? 1 : (curr_block_trid + 1);

                    // Wrap around l1_write_addr if it reaches l1_buffer_end_addr
                    l1_write_addr += max_block_size;
                    if (l1_write_addr >= l1_buffer_end_addr) {
                        l1_write_addr = l1_buffer_start_addr;
                    }

                    // Reserve two blocks of space to issue multiple block reads in parallel
                    staging.reserve_back(max_block_num_tiles * 2);
                }
            }

            // last block to wait
            noc.async_read_barrier<NocOptions::TXN_ID>({.trid = block_trid_to_wait});
            staging.push_back(max_block_num_tiles);
        }
    }

    // Leave the read command buffer untagged. Nothing clears packet tags between programs, and a later
    // dynamic-NOC program on this core uses this command buffer as BRISC's atomic buffer.
    noc_async_read_set_trid(0, noc.get_noc_id());

    // In performance mode the reads skipped the NoC counters; re-sync them before exit. The writer's traffic
    // on this NOC lands in the same hardware counters, so wait until it has none in flight.
    sync.wait_front(1);
    sync.pop_front(1);
#if !defined(ARCH_QUASAR)
    // Restore the firmware read VC for the next kernel on this core.
    const uint32_t noc_rd_cmd_field =
        NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(1);
    NOC_CMD_BUF_WRITE_REG(noc.get_noc_id(), read_cmd_buf, NOC_CTRL, noc_rd_cmd_field);
#endif
    ncrisc_noc_counters_init();
}
