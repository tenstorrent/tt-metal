// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"

// Per round and Q tile t: the stats tile from c_17 + 2t, then the O tiles from c_16 + 2t.
void kernel_main() {
    constexpr std::uint32_t rounds = get_compile_time_arg_val(0);
    constexpr std::uint32_t v_tiles = 2;
    std::uint32_t output_address = get_arg_val<std::uint32_t>(0);
    std::uint32_t stats_address = get_arg_val<std::uint32_t>(1);
    Noc noc;
    auto write_tiles = [&](std::uint32_t cb, std::uint32_t count, std::uint32_t& address) {
        CircularBuffer output(cb);
        const auto bytes = count * output.get_tile_size();
        output.wait_front(count);
        noc.async_write(output, AllocatorBank<AllocatorBankType::DRAM>{}, bytes, {}, {.bank_id = 0, .addr = address});
        noc.async_write_barrier();
        output.pop_front(count);
        address += bytes;
    };
    for (std::uint32_t round = 0; round < rounds; ++round) {
        for (std::uint32_t t = 0; t < 2; ++t) {
            write_tiles(tt::CBIndex::c_17 + 2 * t, 1, stats_address);
            write_tiles(tt::CBIndex::c_16 + 2 * t, v_tiles, output_address);
        }
    }
}
