// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DFlash penalty state of one slot on this device (dflash/penalty.py LanePenalties), shared by the lane rounds'
// kernels/pen_ring.cpp and the batch-1 verify merge (kernels/argmax_merge.cpp B1_PEN). Each device holds its vocabulary
// shard [off, off + W) of the slot's rows: CNT (FP32: the output count, + 0.25 for a prompt token) and the dense
// tables A = -(pres (count > 0) + freq count), SP = seen ? 1 / rep : 1, SN = seen ? rep : 1 (BF16; seen: count > 0 or
// in the prompt). The slot's ring (replicated: every device keeps the same copy) holds the last RING committed
// (position, token) pairs, so a round can undo the commits of a dropped round queued ahead of it.

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace pen {

inline float bf2f(uint16_t b) {
    union {
        uint32_t u;
        float f;
    } x;
    x.u = static_cast<uint32_t>(b) << 16;
    return x.f;
}
inline uint16_t f2bf(float f) {
    union {
        uint32_t u;
        float f;
    } x;
    x.f = f;
    const uint32_t r = x.u + 0x7FFF + ((x.u >> 16) & 1);  // (round to nearest even)
    return static_cast<uint16_t>(r >> 16);
}
inline float u2f(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } x;
    x.u = u;
    return x.f;
}
inline uint32_t f2u(float f) {
    union {
        uint32_t u;
        float f;
    } x;
    x.f = f;
    return x.u;
}

// count delta on token t of slot s (this device's tokens only): CNT and the dense tables at t. b_t: 256 B of L1 scratch
// (64-byte aligned: four 64-byte chunks).
template <typename AC, typename AA, typename AP, typename AN>
inline void upd(
    const AC& s_cnt,
    const AA& s_a,
    const AP& s_sp,
    const AN& s_sn,
    uint32_t s,
    uint32_t off,
    uint32_t W,
    float pres,
    float freq,
    float rep,
    float inv,
    uint32_t b_t,
    uint32_t t,
    int32_t delta) {
    if (t < off || t >= off + W) {
        return;
    }
    const uint32_t tl = t - off;
    const uint32_t o4 = (tl * 4) & ~63u, o2 = (tl * 2) & ~63u;
    const uint32_t bc = b_t, ba = b_t + 64, bp = b_t + 128, bn = b_t + 192;
    noc_async_read(s_cnt.get_noc_addr(s, o4), bc, 64);
    noc_async_read(s_a.get_noc_addr(s, o2), ba, 64);
    noc_async_read(s_sp.get_noc_addr(s, o2), bp, 64);
    noc_async_read(s_sn.get_noc_addr(s, o2), bn, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bc) + (tl * 4 - o4) / 4;
    float cv = u2f(*c) + static_cast<float>(delta);
    if (cv < 0.0f) {
        cv = 0.0f;
    }
    *c = f2u(cv);
    const float n = static_cast<float>(static_cast<int32_t>(cv));  // (the count; cv - n: 0.25 for a prompt token)
    const bool seen = cv > 0.0f;
    const float av = -(pres * (n > 0.0f ? 1.0f : 0.0f) + freq * n);
    const uint32_t e2 = (tl * 2 - o2) / 2;
    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ba)[e2] = f2bf(av);
    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bp)[e2] = f2bf(seen ? inv : 1.0f);
    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bn)[e2] = f2bf(seen ? rep : 1.0f);
    noc_async_write(bc, s_cnt.get_noc_addr(s, o4), 64);
    noc_async_write(ba, s_a.get_noc_addr(s, o2), 64);
    noc_async_write(bp, s_sp.get_noc_addr(s, o2), 64);
    noc_async_write(bn, s_sn.get_noc_addr(s, o2), 64);
    noc_async_write_barrier();
}

// undo every ring entry past position end (u(t, delta): the count update)
template <typename U>
inline void clear_past(volatile tt_l1_ptr int32_t* ring, uint32_t RING, int32_t end, U&& u) {
    for (uint32_t e = 0; e < RING; ++e) {
        const int32_t p = ring[2 * e];
        if (p > end) {
            u(static_cast<uint32_t>(ring[2 * e + 1]), -1);
            ring[2 * e] = -1;
        }
    }
}

// commit token t at position p (an entry already holding p with another token is undone first; the same token:
// nothing)
template <typename U>
inline void commit(volatile tt_l1_ptr int32_t* ring, uint32_t RING, int32_t p, uint32_t t, U&& u) {
    const uint32_t e = static_cast<uint32_t>(p) % RING;
    if (ring[2 * e] == p) {
        if (static_cast<uint32_t>(ring[2 * e + 1]) == t) {
            return;
        }
        u(static_cast<uint32_t>(ring[2 * e + 1]), -1);
    }
    u(t, 1);
    ring[2 * e] = p;
    ring[2 * e + 1] = static_cast<int32_t>(t);
}

}  // namespace pen
