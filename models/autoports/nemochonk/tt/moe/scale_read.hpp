// SPDX-License-Identifier: Apache-2.0
#pragma once
// Cache pages remain identical for prompt, single-user and batched paths.
// A cache miss can omit one plane's header, keeping 832/896 bytes. The
// other plane has the same 32 exponent bytes on two pairs of faces.
namespace scale_read {
static_assert(NEMO_SHARE_SCALE == 1 || NEMO_SHARE_SCALE == 2);
constexpr bool omit_high = NEMO_SHARE_SCALE == 1;
constexpr uint32_t full = omit_high ? 320 : 576;
constexpr uint32_t short_tile = 896 - full;

template <uint32_t tiles>
inline void issue(uint64_t page, uint32_t reader, uint32_t high, uint32_t low) {
    constexpr uint32_t step = (tiles * full <= 16384) ? tiles : tiles / 2;
    static_assert((tiles == 24 || tiles == 32) && step * full <= 16384);
    const auto h = page + reader * tiles * 576;
    const auto l = page + 96 * 576 + reader * tiles * 320;
    auto src = omit_high ? l : h;
    auto dst = omit_high ? low : high;
    for (uint32_t i = 0; i < tiles; i += step) {
        noc_async_read_one_packet(src + i * full, dst + i * full, step * full);
    }
    src = (omit_high ? h : l) + 64;
    dst = (omit_high ? high : low) + 64;
    noc_async_read_one_packet_set_state(src, short_tile - 64);
    for (uint32_t i = 0; i < tiles; ++i) {
        noc_async_read_one_packet_with_state(static_cast<uint32_t>(src) + i * short_tile, dst + i * short_tile);
    }
}

template <uint32_t tiles>
inline void restore(uint32_t high, uint32_t low) {
    // A completion barrier covers both planes. The source bytes are in
    // [1,251] when adding and [4,254] when subtracting, so arithmetic
    // never carries or borrows across bytes, even at the two extremes.
    invalidate_l1_cache();
    constexpr uint32_t shift = omit_high ? 0x03030303u : 0u - 0x03030303u;
    auto src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(omit_high ? low : high);
    auto dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(omit_high ? high : low);
    for (uint32_t i = 0; i < tiles; ++i) {
#pragma GCC unroll 2
        for (uint32_t j = 0; j < 16; j += 8) {
            const auto a = src[j], b = src[j + 1], c = src[j + 2], d = src[j + 3];
            dst[j] = a + shift;
            dst[j + 4] = a + shift;
            dst[j + 1] = b + shift;
            dst[j + 5] = b + shift;
            dst[j + 2] = c + shift;
            dst[j + 6] = c + shift;
            dst[j + 3] = d + shift;
            dst[j + 7] = d + shift;
        }
        src += full / 4;
        dst += short_tile / 4;
    }
}
}  // namespace scale_read
