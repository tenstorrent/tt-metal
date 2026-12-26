// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Increasing priorities in the low seven bits favor lower expert IDs.
// The high 25 bits carry the exact fixed-point sum plus a common offset.
// Rejecting below the sixth key needs one compare and no score stores.
struct TopSix {
    uint32_t a = 0, b = 0, c = 0, d = 0, e = 0, f = 0;
    inline void add(uint32_t x) {
        if (x <= f) {
            return;
        }
        if (x <= e) {
            f = x;
            return;
        }
        f = e;
        if (x <= d) {
            e = x;
            return;
        }
        e = d;
        if (x <= c) {
            d = x;
            return;
        }
        d = c;
        if (x <= b) {
            c = x;
            return;
        }
        c = b;
        if (x <= a) {
            b = x;
            return;
        }
        b = a;
        a = x;
    }
};

template <uint32_t tiles, typename Emit>
inline void rank_gate(const volatile tt_l1_ptr uint32_t* raw, const volatile tt_l1_ptr uint32_t* bias, Emit emit) {
    static_assert(tiles == 1 || tiles == 4);
    TopSix best;
    // Row zero is unchanged. Row one holds integer priorities in the
    // same face-major format, precomputed once at checkpoint load.
    const auto priorities = bias + 16;
    for (uint32_t face = 0; face < tiles * 2; ++face) {
        const uint32_t start = (face / 2) * 1024 + (face % 2) * 256;
        for (uint32_t i = 0; i < 16; i++) {
            const uint32_t value = q24(raw[start + i]);
            best.add((value << 7) + priorities[start + i]);
        }
    }
    const uint32_t winners[] = {best.a, best.b, best.c, best.d, best.e, best.f};
    for (uint32_t j = 0; j < 6; j++) {
        const uint32_t key = winners[j];
        const uint32_t id = 127 - (key & 127);
        const uint32_t offset = ((id / 32) % tiles) * 1024 + (id / 16 % 2) * 256 + id % 16;
        emit(j, key, id, (key - priorities[offset]) >> 7);
    }
}
