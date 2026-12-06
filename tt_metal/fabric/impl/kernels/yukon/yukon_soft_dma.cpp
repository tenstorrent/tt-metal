// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Mock Yukon DMA engine. Runs on a DM core of the DE other than the router's. A thin shell: the per-step logic
// (common-queue intake, decode, wrong-module fault check, completion on send) is SoftDmaEngine in
// soft_dma_interface.hpp; this file only supplies the real NoC operations and the loop.
//
// Runtime args:
//   0: SoftDmaShared L1 address
//   1: bounce buffer L1 address (>= kMaxChunkBytes)
//   2: AddressTable L1 address
//   3: teardown flag L1 address (written by the host only; non-zero = exit once the router has exited and every queue
//      is empty)
//
// Descriptor convention: end_data_in_desc == 1 carries a 32-bit value in the low 32 bits of src_addr. If the
// destination decodes into the atomics window it is a semaphore increment by that value, otherwise an inline dword
// write of that value. end_data_in_desc == 0 is a payload copy of transfer_size bytes.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/yukon/soft_dma_interface.hpp"

using namespace tt::tt_fabric::yukon;

namespace {

// Real NoC policy for SoftDmaEngine. All mock "BAR" addresses live on the same simulated chip, so a payload copy is a
// NoC read of the source into the bounce buffer followed by a NoC write to the destination. Each op includes its
// barrier; the engine posts the completion between read_source and write_dest (completion on send).
struct DeNocOps {
    uint32_t bounce_addr;

    void read_source(uint8_t x, uint8_t y, uint32_t l1, uint32_t size) {
        noc_async_read(get_noc_addr(x, y, l1), bounce_addr, size);
        noc_async_read_barrier();
    }
    void write_dest(uint8_t x, uint8_t y, uint32_t l1, uint32_t size) {
        noc_async_write(bounce_addr, get_noc_addr(x, y, l1), size);
        noc_async_write_barrier();
    }
    void semaphore_inc(uint8_t x, uint8_t y, uint32_t l1, uint32_t value) {
        noc_semaphore_inc(get_noc_addr(x, y, l1), value);
        noc_async_atomic_barrier();
    }
    void inline_write(uint8_t x, uint8_t y, uint32_t l1, uint32_t value) {
#if defined(YUKON_TTSIM_INLINE_WRITE_WORKAROUND)
        // TODO(yukon-ttsim-inline-write): TT-sim rejects NoC inline dword writes with byte enable
        // (rocc_cmdbuf_issue_trans misc=0xa24). Sim-only: stage the dword in the bounce buffer and send a 4 B write.
        // The define is set by the host builder only when the simulator target is active, never on hardware.
        *reinterpret_cast<volatile uint32_t*>(bounce_addr + MEM_L1_UNCACHED_BASE) = value;
        noc_async_write(bounce_addr, get_noc_addr(x, y, l1), sizeof(uint32_t));
#else
        noc_inline_dw_write(get_noc_addr(x, y, l1), value);
#endif
        noc_async_write_barrier();
    }
};

}  // namespace

void kernel_main() {
    // Shared with the router DM and the host: CPU accesses go through the uncached L1 alias.
    auto* shared = reinterpret_cast<SoftDmaShared*>(get_arg_val<uint32_t>(0) + MEM_L1_UNCACHED_BASE);
    const uint32_t bounce_addr = get_arg_val<uint32_t>(1);
    const auto* table = reinterpret_cast<const AddressTable*>(get_arg_val<uint32_t>(2) + MEM_L1_UNCACHED_BASE);
    const volatile uint32_t* teardown =
        reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(3) + MEM_L1_UNCACHED_BASE);

    DeNocOps noc{bounce_addr};
    SoftDmaEngine<DeNocOps> engine(*shared, *table, noc);
    // Teardown drains: exit only once the router has exited and every descriptor it submitted has run.
    while (true) {
        engine.step();
        if (*teardown != 0 && shared->router_exited != 0 && soft_dma_idle(*shared)) {
            break;
        }
    }
}
