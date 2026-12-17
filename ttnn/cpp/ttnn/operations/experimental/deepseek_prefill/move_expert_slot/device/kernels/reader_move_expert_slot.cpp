// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Streams this lane's DRAM banks of src into the staging CB, kChunksPerBatch chunks per CB reservation.

#include <algorithm>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t chunks_per_batch = get_compile_time_arg_val(2);
    constexpr uint32_t batch_bytes = chunk_bytes * chunks_per_batch;

    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t bytes_per_bank = get_arg_val<uint32_t>(1);
    const uint32_t first_bank = get_arg_val<uint32_t>(2);
    const uint32_t bank_step = get_arg_val<uint32_t>(3);
    const uint32_t num_banks = get_arg_val<uint32_t>(4);

    for (uint32_t bank = first_bank; bank < num_banks; bank += bank_step) {
        for (uint32_t batch = 0; batch < bytes_per_bank; batch += batch_bytes) {
            cb_reserve_back(cb_stage, chunks_per_batch);
            const uint32_t l1 = get_write_ptr(cb_stage);
            const uint32_t size = std::min(batch_bytes, bytes_per_bank - batch);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, src_addr + batch), l1, size);
            noc_async_read_barrier();
            cb_push_back(cb_stage, chunks_per_batch);
        }
    }
}
