// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    uint32_t src_addr = get_arg_val<uint32_t>(0);
    uint32_t dst_addr = get_arg_val<uint32_t>(1);
    uint32_t first_bank = get_arg_val<uint32_t>(2);
    uint32_t bank_stride = get_arg_val<uint32_t>(3);
    uint32_t num_pages = get_arg_val<uint32_t>(4);

    constexpr uint32_t dfb_id = get_compile_time_arg_val(0);
    constexpr uint32_t page_size = get_compile_time_arg_val(1);
    constexpr uint32_t num_banks = get_compile_time_arg_val(2);
    constexpr bool backwards = get_compile_time_arg_val(3) == 1;
    constexpr auto src_args = TensorAccessorArgs<4>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer dfb(dfb_id);

    const auto src_addrgen = TensorAccessor(src_args, src_addr);
    const auto dst_addrgen = TensorAccessor(dst_args, dst_addr);

    dfb.reserve_back(1);
    CoreLocalMem<uint32_t> scratch(dfb.get_write_ptr());

    // Page p sits in bank p % num_banks at slot p / num_banks. Each page is read in full before it is written, and
    // slots are walked so that every source slot a write can reach has already been read.
    for (uint32_t bank = first_bank; bank < num_banks && bank < num_pages; bank += bank_stride) {
        const uint32_t num_slots = (num_pages - bank - 1) / num_banks + 1;
        for (uint32_t i = 0; i < num_slots; ++i) {
            const uint32_t slot = backwards ? num_slots - 1 - i : i;
            const uint32_t page_id = bank + slot * num_banks;
            noc.async_read(
                src_addrgen, scratch, page_size, {.page_id = page_id, .offset_bytes = 0}, {.offset_bytes = 0});
            noc.async_read_barrier();
            noc.async_write(
                scratch, dst_addrgen, page_size, {.offset_bytes = 0}, {.page_id = page_id, .offset_bytes = 0});
            noc.async_write_barrier();
        }
    }

    dfb.push_back(1);
    dfb.wait_front(1);
    dfb.pop_front(1);
}
