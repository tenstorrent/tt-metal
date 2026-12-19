// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ink::moe::prefill::resident {
// Keep the unused lanes zero across trips through the ring. At each
// valid token only the diagonal K-lane coefficients are nonzero.
// Each low face contains the same 16 consecutive values as before.
template <bool Tile, unsigned Cells = Tile ? 9 : 8>
__attribute__((noinline)) void expand_rows(uint32_t source, uint32_t target, uint32_t first, uint32_t n) {
    auto* high = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(source);
    auto* dest = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(target);
    constexpr uint32_t length = Cells;
#ifdef INK_MOE_FOLD_COOP
    constexpr unsigned pitch = 2304;
#else
    constexpr unsigned pitch = 256;
#endif
    for (uint32_t t = 0; t < 3 && first + t < n; ++t) {
        const uint32_t slot = t / 2 * 512 + t % 2 * 128;
        const unsigned row = first + t;
        for (unsigned k = 0; k < length; ++k) {
            for (unsigned f = 0; f < 2; ++f) {
                const unsigned origin = Tile ? k * 1024 + 256 * f + 16 * row : row * pitch + k * 32 + 16 * f;
                auto* p = high + origin;
                auto* q = dest + k * 1024 + 256 * f;
#ifdef INK_MOE_FOLD_ISSUE
                // Issue unrelated loads before the first dependent
                // store. Each half-word is still copied bit for bit.
                uint16_t v[8];
#pragma GCC unroll 2
                for (unsigned i = 0; i < 16; i += 8) {
#pragma GCC unroll 8
                    for (unsigned j = 0; j < 8; ++j) {
                        v[j] = p[i + j];
                    }
#pragma GCC unroll 8
                    for (unsigned j = 0; j < 8; ++j) {
#ifdef INK_MOE_FOLD_W2
                        const auto lane = Tile ? 2 * (j % 4) + j / 4 : j;
                        q[slot + i + 16 * lane + j] = v[j];
#else
                        q[slot + i + j * 17] = v[j];
#endif
                    }
                }
#else
#pragma GCC unroll 16
                for (unsigned j = 0; j < 16; ++j) {
                    q[slot + (j % 8) * 16 + j] = p[j];
                }
#endif
                auto* lo = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p + (Tile ? 512 : 16 * pitch));
                auto* bottom = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(q + 640 + t * 16);
#ifdef INK_MOE_FOLD_ISSUE
                uint32_t u[8];
#pragma GCC unroll 8
                for (unsigned j = 0; j < 8; ++j) {
                    u[j] = lo[j];
                }
#pragma GCC unroll 8
                for (unsigned j = 0; j < 8; ++j) {
                    bottom[j] = u[j];
                }
#else
#pragma GCC unroll 8
                for (unsigned j = 0; j < 8; ++j) {
                    bottom[j] = lo[j];
                }
#endif
            }
        }
    }
}

}  // namespace ink::moe::prefill::resident
