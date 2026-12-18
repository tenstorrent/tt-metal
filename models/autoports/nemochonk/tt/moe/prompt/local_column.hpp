// SPDX-License-Identifier: Apache-2.0
#pragma once

// Integrated T4096 W2 only. The last 4 KiB of the latent ring precedes
// the immutable first 2048 projected rows. Neither region is a rolling
// CB16 FIFO on W2. Projection retires CB27 before this use of its alias.
namespace local_column {
constexpr uint32_t bytes = 2048;
constexpr uint32_t slots = 65536 / (3 * bytes);
static_assert(MOE_GROUP == 32 && MOE_AHEAD >= 2 && MOE_AHEAD < slots);
static_assert(!MOE_PAIRS && !MOE_COLUMN_READS && !MOE_ASSEMBLE_UP && !MOE_STAGES);
static_assert(get_compile_time_arg_val(0) == 32 && get_compile_time_arg_val(2) == 4096);
inline auto signal() { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(16) + 65504); }

template <typename Records>
inline void fill(Records records, uint32_t lane, uint32_t i, uint32_t groups) {
    // Two slots per weight stream. The reservation for i >= 2 implies
    // W2 has consumed at least the high weight plane for i-2. Its input
    // was ready, so W1 already read the old latent from every producer.
    // The I/O RISC handles the initial ring fill and all publication.
    const uint32_t g = i + MOE_AHEAD - 2;
    if (i < 2 || g >= groups) {
        return;
    }
    if (i == 2) {
        invalidate_l1_cache();
    }
    const auto entry = records + 34 * (1 + assignment::index(lane, g));
    const auto n = entry[1];
    const auto base = get_write_ptr(16);
    const auto dst_base = base + (3 * (g % slots) + lane) * bytes;
    for (uint32_t r = 0; r < n; ++r) {
        const auto row = entry[2 + r] / 10;
        const auto source = row < 2048 ? base + 65536 + row * 64 : get_write_ptr(23) + (row - 2048) * 64;
        const auto src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(source);
        auto dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_base + r / 16 * 1024 + (r % 16) * 32);
#pragma GCC unroll 8
        for (uint32_t j = 0; j < 8; ++j) {
            dst[j] = src[j];
            dst[128 + j] = src[8 + j];
        }
    }
    asm volatile("fence" ::: "memory");
    noc_semaphore_set(signal(), g + 1);
}
}  // namespace local_column
