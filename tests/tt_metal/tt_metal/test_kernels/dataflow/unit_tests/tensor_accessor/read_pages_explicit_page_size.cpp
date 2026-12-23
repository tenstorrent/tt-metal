// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Kernel that reads every page of the input through a TensorAccessor built with an explicit, possibly unaligned page
// size. Page i goes to slot i of an L1 scratchpad, which is first filled with 0xFF so that bytes past the page stay
// visible, and the slots are then written to a DRAM output buffer for host-side verification.
//
// Metal 2.0 kernel, but its two accessors are built from positional args, not from tensor bindings (a tensor binding
// gives no way to pass a page size): the compile-time varargs are the compile-time args of the host's
// TensorAccessorArgs for the input and the output. The slots are the scratchpad bound as "slots".

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "internal/local_mem/address_access.h"
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
#include "risc_common.h"
#endif

void kernel_main() {
    const uint32_t input_addr = get_arg(args::input_addr);
    const uint32_t output_addr = get_arg(args::output_addr);
    const uint32_t input_page_size = get_arg(args::input_page_size);
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t slot_size = get_arg(args::slot_size);

    constexpr uint32_t input_ta_cta_offset = 0;
    constexpr auto input_ta_args = TensorAccessorArgs<input_ta_cta_offset>();

    constexpr uint32_t output_ta_cta_offset = input_ta_args.next_compile_time_args_offset();
    constexpr auto output_ta_args = TensorAccessorArgs<output_ta_cta_offset>();

    auto input_accessor = TensorAccessor(input_ta_args, input_addr, input_page_size);
    auto output_accessor = TensorAccessor(output_ta_args, output_addr);

    Scratchpad<uint32_t> slots(scratch::slots);
    for (uint32_t i = 0; i < num_pages * slot_size / sizeof(uint32_t); i++) {
        slots[i] = 0xFFFFFFFF;
    }
    // Raw address: noc_async_read_page, whose transfer size is under test, takes its destination as an address.
    const uint32_t l1_addr = static_cast<uint32_t>(local_mem::detail::AddressAccess::address(slots.local_mem()));
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    // Quasar L1 is cacheable: flush the fill to node memory, where the NOC reads land and the NOC write reads from.
    flush_l2_cache_range(l1_addr, num_pages * slot_size);
#endif

    for (uint32_t page_id = 0; page_id < num_pages; page_id++) {
        noc_async_read_page(page_id, input_accessor, l1_addr + page_id * slot_size);
    }
    noc_async_read_barrier();

    noc_async_write(l1_addr, output_accessor.get_noc_addr(0), num_pages * slot_size);
    noc_async_write_barrier();
}
