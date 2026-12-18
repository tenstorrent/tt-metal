// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "layout.hpp"

namespace pf::resident {
constexpr auto xa = TensorAccessorArgs<13>();
constexpr auto ya = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
constexpr uint32_t X_PAGE = 1024;
constexpr uint32_t IQ_FIRST = 0, IK_FIRST = LANES * 8, WEIGHT_FIRST = 2 * IK_FIRST;
constexpr uint32_t MASK_FIRST = WEIGHT_FIRST + 2 * LANES;
constexpr uint32_t PACKED_FIRST = MASK_FIRST + 2 * LANES;
constexpr uint32_t RAW_FIRST = PACKED_FIRST + 2 * LANES;

inline auto ptr(uint32_t addr) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr); }
inline uint64_t remote(uint32_t i, uint32_t addr) {
    const auto xy = get_arg_val<uint32_t>(4 + i);
    return get_noc_addr(xy >> 16, xy & 65535, addr);
}

inline void vote(uint32_t slot) {
    const auto addr = get_semaphore(slot);
    for (uint32_t i = 0; i < LANES; ++i) {
        noc_semaphore_inc(remote(i, addr), 1);
    }
    noc_async_atomic_barrier();
}

inline void sample(uint32_t round, uint32_t position, uint32_t page) {
    // One live score from every generation, including the ones that
    // disappear on wrap. The host checks the full final generation too.
    ptr(get_write_ptr(AUDIT))[round * LANES + position] = ptr(page)[(round / LANES) & 127];
}

template <typename Output>
inline void flush(uint32_t begin, const Output& out) {
    for (uint32_t j = 0; j < SAMPLE_PAGES; ++j) {
        noc_async_write(get_write_ptr(AUDIT) + j * PACKET, out.get_noc_addr(begin + LANES + j), PACKET);
    }
    noc_async_write_barrier();
}
}  // namespace pf::resident
