// SPDX-License-Identifier: Apache-2.0
#pragma once

// 256-byte interleaved storage. Reassign slots inside groups of
// B physical pages. Each page occupies 8/B banks at a time. All
// page reads produce the original eight-bank order in the input CB.
namespace key_bursts {
#ifdef NEMO_KEY_BURST
constexpr uint32_t width = NEMO_KEY_BURST;
constexpr uint32_t complete = NEMO_KEY_ROWS / (32 * width) * (32 * width);
static_assert(width == 2 || width == 4 || width == 8);

constexpr uint32_t slot(uint32_t row) {
    if (row >= complete) {
        return row;
    }
    const uint32_t stripe = row / 32;
    const uint32_t lane = (stripe ^ (stripe >> 7)) & (width - 1);
    const uint32_t bank = (row & (8 - width)) + lane;
    const uint32_t offset = (row & (width - 1)) * 4 + ((row >> 3) & 3);
    return (row & ~(width * 32 - 1)) + 8 * offset + bank;
}
#else
constexpr uint32_t slot(uint32_t row) { return row; }
#endif

template <class Tensor>
inline void read(const Tensor& keys, uint32_t index, uint32_t dst, uint32_t id) {
#ifdef NEMO_KEY_BURST
    if (index < complete) {
        const uint32_t base = slot(index);
        for (uint32_t j = 0; j < 8 / width; ++j) {
            const uint32_t group = (id + j) & (8 / width - 1);
            noc_async_read(keys.get_noc_addr(base + group * width), dst + group * width * 1024, width * 1024);
        }
        return;
    }
#endif
    for (uint32_t j = 0; j < 8; ++j) {
        const auto bank = (id + j) & 7;
        noc_async_read(keys.get_noc_addr(index + bank), dst + bank * 1024, 1024);
    }
}
}  // namespace key_bursts
