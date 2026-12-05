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
    constexpr uint32_t pages_per_batch = get_compile_time_arg_val(4);
    constexpr uint32_t aligned_page_size = get_compile_time_arg_val(5);
    constexpr auto src_args = TensorAccessorArgs<6>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer dfb(dfb_id);

    const auto src_addrgen = TensorAccessor(src_args, src_addr);
    const auto dst_addrgen = TensorAccessor(dst_args, dst_addr);

    dfb.reserve_back(pages_per_batch);
    const uint32_t scratch_addr = dfb.get_write_ptr();

    // Page p sits in bank p % num_banks at slot p / num_banks. Slots are walked so that a write only reaches source
    // slots at or before it in walk order; every slot after the current batch is still intact, so a whole batch can be
    // read before any of it is written.
    for (uint32_t bank = first_bank; bank < num_banks && bank < num_pages; bank += bank_stride) {
        const uint32_t num_slots = (num_pages - bank - 1) / num_banks + 1;
        for (uint32_t batch_start = 0; batch_start < num_slots; batch_start += pages_per_batch) {
            const uint32_t batch_size =
                num_slots - batch_start < pages_per_batch ? num_slots - batch_start : pages_per_batch;
            for (uint32_t j = 0; j < batch_size; ++j) {
                const uint32_t i = batch_start + j;
                const uint32_t page_id = bank + (backwards ? num_slots - 1 - i : i) * num_banks;
                CoreLocalMem<uint32_t> scratch(scratch_addr + j * aligned_page_size);
                noc.async_read(
                    src_addrgen, scratch, page_size, {.page_id = page_id, .offset_bytes = 0}, {.offset_bytes = 0});
            }
            noc.async_read_barrier();
            for (uint32_t j = 0; j < batch_size; ++j) {
                const uint32_t i = batch_start + j;
                const uint32_t page_id = bank + (backwards ? num_slots - 1 - i : i) * num_banks;
                CoreLocalMem<uint32_t> scratch(scratch_addr + j * aligned_page_size);
                noc.async_write(
                    scratch, dst_addrgen, page_size, {.offset_bytes = 0}, {.page_id = page_id, .offset_bytes = 0});
            }
            noc.async_write_barrier();
        }
    }

    dfb.push_back(pages_per_batch);
    dfb.wait_front(pages_per_batch);
    dfb.pop_front(pages_per_batch);
}
