// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reads this lane's copy list, then streams each copy's banks of the source slot into the staging CB,
// kChunksPerBatch chunks per CB reservation.

#include <algorithm>
#include <array>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "copy_list.hpp"

void kernel_main() {
    constexpr uint32_t cb_list = get_compile_time_arg_val(0);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(1);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t chunks_per_batch = get_compile_time_arg_val(3);
    constexpr uint32_t list_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t num_kinds = get_compile_time_arg_val(5);
    constexpr auto bytes_per_bank = make_array_from_ct_args<6>(std::make_index_sequence<num_kinds>{});
    constexpr auto list_args = TensorAccessorArgs<6 + num_kinds>();
    constexpr uint32_t batch_bytes = chunk_bytes * chunks_per_batch;

    const uint32_t list_addr = get_arg_val<uint32_t>(0);
    const uint32_t list_page = get_arg_val<uint32_t>(1);
    const uint32_t first_bank = get_arg_val<uint32_t>(2);
    const uint32_t bank_step = get_arg_val<uint32_t>(3);
    const uint32_t num_banks = get_arg_val<uint32_t>(4);

    cb_reserve_back(cb_list, 1);
    const uint32_t list_l1 = get_write_ptr(cb_list);
    noc_async_read(TensorAccessor(list_args, list_addr).get_noc_addr(list_page), list_l1, list_bytes);
    noc_async_read_barrier();
    // The list stays in L1 for both kernels: the writer never pops it.
    cb_push_back(cb_list, 1);

    const auto* list = reinterpret_cast<const tt_l1_ptr CopyList*>(list_l1);
    for (uint32_t i = 0; i < list->count; ++i) {
        const Copy copy = list->copies[i];
        const uint32_t size_per_bank = bytes_per_bank[copy.kind];
        for (uint32_t bank = first_bank; bank < num_banks; bank += bank_step) {
            for (uint32_t batch = 0; batch < size_per_bank; batch += batch_bytes) {
                cb_reserve_back(cb_stage, chunks_per_batch);
                const uint32_t size = std::min(batch_bytes, size_per_bank - batch);
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank, copy.src_addr + batch), get_write_ptr(cb_stage), size);
                noc_async_read_barrier();
                cb_push_back(cb_stage, chunks_per_batch);
            }
        }
    }
}
