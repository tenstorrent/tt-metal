// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"

// Per round: Q tile 0, Q tile 1, the mask (if any), then K chunk n into c_1 when n % 3 < 2, else into c_5.
void kernel_main() {
    constexpr std::uint32_t rounds = get_compile_time_arg_val(0);
    constexpr std::uint32_t chunks = get_compile_time_arg_val(1);
    constexpr std::uint32_t chunk_tiles = get_compile_time_arg_val(2);
    constexpr bool mask_last = get_compile_time_arg_val(3);
    constexpr std::uint32_t qk_tiles = 4;
    std::uint32_t q0_address = get_arg_val<std::uint32_t>(0);
    std::uint32_t q1_address = get_arg_val<std::uint32_t>(1);
    std::uint32_t k_address = get_arg_val<std::uint32_t>(2);
    std::uint32_t mask_address = get_arg_val<std::uint32_t>(3);
    Noc noc;
    auto read_tiles = [&](std::uint32_t cb, std::uint32_t count, std::uint32_t& address) {
        CircularBuffer input(cb);
        const auto bytes = count * input.get_tile_size();
        input.reserve_back(count);
        noc.async_read(AllocatorBank<AllocatorBankType::DRAM>{}, input, bytes, {.bank_id = 0, .addr = address}, {});
        noc.async_read_barrier();
        input.push_back(count);
        address += bytes;
    };
    for (std::uint32_t round = 0; round < rounds; ++round) {
        read_tiles(tt::CBIndex::c_0, qk_tiles, q0_address);
        read_tiles(tt::CBIndex::c_4, qk_tiles, q1_address);
        if constexpr (mask_last) {
            read_tiles(tt::CBIndex::c_3, 1, mask_address);
        }
        for (std::uint32_t n = 0; n < chunks; ++n) {
            read_tiles(n % 3 == 2 ? tt::CBIndex::c_5 : tt::CBIndex::c_1, chunk_tiles * qk_tiles, k_address);
        }
    }
}
