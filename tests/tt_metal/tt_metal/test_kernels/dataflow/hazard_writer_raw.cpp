// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Hazard-test WRITER on the intentionally UN-ANALYZABLE path (the "bail" case). Unlike hazard_writer,
// this kernel has NO tensor binding: its destination is a plain named runtime-arg carrying a raw DRAM
// address, written via the VANILLA C NoC free-functions (get_noc_addr_from_bank_id + noc_async_write) rather
// than a TensorAccessor. With no tensor binding the framework cannot infer which buffer this kernel
// touches, so a future op-to-op detector must conservatively KEEP the barrier. Its staging scratchpad
// is still a framework-allocated ScratchpadSpec binding -- no magic address anywhere.
//
// The `Scratchpad`, `scratch::`, and `args::` tokens are emitted by genfiles from the bindings.

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "internal/local_mem/address_access.h"

void kernel_main() {
    const uint32_t dst_addr = get_arg(args::dst_addr);  // plain address, NOT a tensor binding
    const uint32_t pattern = get_arg(args::pattern);
    const uint32_t stall_cycles = get_arg(args::stall);

    Scratchpad<uint32_t> pad(scratch::pad);

    const uint32_t n = pad.size();
    {
        auto lock = pad.scoped_lock(0, n);
        for (uint32_t i = 0; i < n; i++) {
            pad[i] = pattern;
        }
    }
    // The stores must reach L1 before the NoC reads the scratchpad. A fence doesn't ensure that (it is a no-op on
    // Wormhole, and on Blackhole it only drains the store queue). Read back the last stored word and use the value:
    // the load is answered only after the store lands, and the next instruction waits for the load.
    const uint32_t last = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(&pad[n - 1]);
    asm volatile("addi x0, %0, 0" ::"r"(last) : "memory");

    if (stall_cycles) {
        riscv_wait(stall_cycles);
    }

    // Vanilla C NoC path: build the interleaved-DRAM NoC address for page 0 (bank 0, offset 0) and push the
    // scratchpad out with the free-function noc_async_write -- no Noc / AllocatorBank / TensorAccessor abstraction.
    const uint64_t dst_noc_addr = get_noc_addr_from_bank_id<true>(/*bank_id=*/0, dst_addr);
    // Raw address: the vanilla free-function path takes a uint32_t L1 source address.
    noc_async_write(
        static_cast<uint32_t>(local_mem::detail::AddressAccess::address(pad.local_mem())),
        dst_noc_addr,
        pad.size_in_bytes());
    noc_async_write_barrier();
}
