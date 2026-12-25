// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// send_slice: one multicast to the other cores of the grid column (NOC 1: from the last to the first row), then their flag.
// A multicast from inside its rectangle leaves the sender out; two multicasts (cores above, cores below) took twice as long.
// read_slice / read_burst (one bank, j < NB): issue the reads of weight slice `i` (n bfp8 tiles) to L1 address dst. Slices are stored for long bursts (mlp_ring.py): NB banks
// with Q consecutive tiles each, at pages i * NB * Q + bank + NB * j. Pages of one bank are contiguous in it.

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

inline void send_slice(uint32_t p, uint32_t bytes, uint32_t sem, uint32_t x, uint32_t yfirst, uint32_t ylast, uint32_t others) {
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem) = 1;
    if (others) {
        const uint32_t from = noc_index ? ylast : yfirst, to = noc_index ? yfirst : ylast;  // NOC 1 goes up
        noc_async_write_multicast(p, get_noc_multicast_addr(x, from, x, to, p), bytes, others);
        noc_semaphore_set_multicast(sem, get_noc_multicast_addr(x, from, x, to, sem), others);
        noc_async_writes_flushed();
    }
}

template <uint32_t NB, uint32_t Q, typename Accessor>
inline void read_burst(const Accessor& w, uint32_t i, uint32_t n, uint32_t dst, uint32_t j) {
    constexpr uint32_t wb = 1088;  // bfp8 tile
    const uint32_t b = (i + j) % NB, t = b * Q;  // the grid columns start at different banks
    if (t < n) {
        noc_async_read(w.get_noc_addr(i * NB * Q + b), dst + t * wb, ((n - t) < Q ? (n - t) : Q) * wb);
    }
}

// A slice in two halves, for two cores that read and send one each: tiles 0 .. half_at() - 1 (half 0) and the rest (half 1)
template <uint32_t NB, uint32_t Q>
constexpr uint32_t half_at(uint32_t n) { return NB / 2 * Q < n ? NB / 2 * Q : n; }

template <uint32_t NB, uint32_t Q, typename Accessor>
inline void read_half(const Accessor& w, uint32_t i, uint32_t n, uint32_t dst, uint32_t half) {
    for (uint32_t j = 0; j < NB; ++j) {
        if ((i + j) % NB / (NB / 2) == half) {
            read_burst<NB, Q>(w, i, n, dst, j);
        }
    }
}

template <uint32_t NB, uint32_t Q, typename Accessor>
inline void read_slice(const Accessor& w, uint32_t i, uint32_t n, uint32_t dst) {
    for (uint32_t j = 0; j < NB; ++j) {
        read_burst<NB, Q>(w, i, n, dst, j);
    }
}
