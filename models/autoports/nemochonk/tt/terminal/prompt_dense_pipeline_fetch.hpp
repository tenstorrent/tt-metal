// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../gdp/projection/sync.hpp"

// Read consecutive groups of three activation tiles. In the dual-stream
// schedule each processor fills its own CB, alternating K groups in the
// same order the compute kernel consumes them.
template <uint32_t m, uint32_t chunk, uint32_t src, bool second>
inline void fetch_dense_input(uint32_t first, uint32_t index, uint32_t base, bool down) {
    constexpr uint32_t groups = chunk / 3;
    constexpr uint32_t input = second ? 3 : 2;
#ifdef NEMO_DENSE_DUAL
    constexpr uint32_t stride = 2 * groups;
#else
    constexpr uint32_t stride = groups;
#endif
    static_assert(chunk % 3 == 0 && 32 % stride == 0);
    for (uint32_t block = second ? groups : 0; block < 32; block += stride) {
        cb_reserve_back(input, m * chunk);
        const uint32_t local = get_write_ptr(input);
        for (uint32_t r = 0; r < m * groups; ++r) {
            const uint32_t j = (index + r) % (m * groups);
            const uint32_t page = first + j / groups;
            const uint32_t group = block + j % groups;
            const uint32_t source = down ? group : (group + page * 8) % 32;
            const uint32_t xy = get_arg_val<uint32_t>(src + source);
            const auto remote = get_noc_addr(xy >> 16, xy & 65535, base + page % 16 * 6144);
            noc_async_read(remote, local + j * 6144, 6144);
        }
        noc_async_read_barrier();
        cb_push_back(input, m * chunk);
    }
}
