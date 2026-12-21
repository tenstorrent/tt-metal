// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — shared pieces of the matmul cores' dataflow kernels: the entry table and the DRAM reads of
// one K-block window of each operand.
//
// Entry table (common runtime args, one copy per half, 3 words per entry):
//   w0 = row_off | col_off << 16  (the piece's first tile row / column in the chip's M x N partial)
//   w1 = rows | cols << 16        (the piece's extent in tiles)
//   w2 = role | send_dir << 2 | arrival mask << 4 | piece id << 8 (12 bits) | M-band shift << 20 | N-band shift << 26
// Every core of a half computes a bm x bn block of each piece: band (i + M-band shift) mod gm of the rows, band
// (j + N-band shift) mod gn of the columns (the shifts are per piece, the same on every chip, so a remainder's short
// band visits every grid line of a rotatable axis over the call: compute bucket Perf 1, round 3); tiles past the piece
// are garbage that is never stored (nor computed: the compute runs only the valid rows x cols of its band).

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/variants/compute/kernels/matmul_reduce_scatter_order.hpp"

// Per-stage device zones (permanent). Compiled in only with MRS_PERF_ZONES (host: MRS_ZONES=1): the ccl_perf protocol
// holds 600 programs per profiler read, which per-entry zones would overflow, so headline numbers run without them.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_PERF_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

// Ablation switches (perf breakdown only, MRS_ABLATE on the host): payload stubbed, synchronization kept.
#if defined(MRS_ABL_NOMCAST)
#define MRS_MCAST_BYTES(b) 16u
#else
#define MRS_MCAST_BYTES(b) (b)
#endif

namespace mrs {

constexpr uint32_t ROLE_START = 0, ROLE_RELAY = 1, ROLE_FINAL = 2;

struct Entry {
    uint32_t row_off, col_off, rows, cols, role, send_dir, arr_mask, gid, shift_m, shift_n;
};

FORCE_INLINE Entry entry(uint32_t table_base, uint32_t half, uint32_t num_entries, uint32_t e) {
    const uint32_t i = table_base + 3 * (half * num_entries + e);
    const uint32_t w0 = get_common_arg_val<uint32_t>(i);
    const uint32_t w1 = get_common_arg_val<uint32_t>(i + 1);
    const uint32_t w2 = get_common_arg_val<uint32_t>(i + 2);
    return Entry{
        w0 & 0xFFFF,
        w0 >> 16,
        w1 & 0xFFFF,
        w1 >> 16,
        w2 & 0x3,
        (w2 >> 2) & 0x1,
        (w2 >> 4) & 0x3,
        (w2 >> 8) & 0xFFF,
        (w2 >> 20) & 0x3F,
        w2 >> 26};
}

// The band a core of grid line b computes in a piece whose bands are shifted by s (b, s < g).
FORCE_INLINE uint32_t rot_band(uint32_t b, uint32_t s, uint32_t g) { return b + s >= g ? b + s - g : b + s; }

// Tiles of band b (width w) inside an extent of n tiles.
FORCE_INLINE uint32_t band_valid(uint32_t n, uint32_t b, uint32_t w) {
    const uint32_t lo = b * w;
    return n > lo ? ((n - lo) < w ? (n - lo) : w) : 0;
}

// A window of K-block blk: rows [row0, row0 + nrows) x K tiles [blk kb, +kb), row-major (r * kb + k).
template <typename Accessor>
FORCE_INLINE void read_act_window(
    const Accessor& act,
    uint32_t row0,
    uint32_t nrows,
    uint32_t blk,
    uint32_t kb,
    uint32_t Kt,
    uint32_t l1,
    uint32_t tile_bytes) {
    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t page0 = (row0 + r) * Kt + blk * kb;
        for (uint32_t k = 0; k < kb; ++k) {
#if !defined(MRS_ABL_NODRAM)
            noc_async_read_page(page0 + k, act, l1 + (r * kb + k) * tile_bytes);
#endif
        }
    }
}

// ---- a streamed window split over S (1 or 2) senders of its multicast line (Perf 1, bucket compute) ----
// Part s of a window is a contiguous tile range of it: whole K-rows of a W window (k-major k * bn + c: K-rows
// [s kb / S, (s + 1) kb / S)), whole rows of an A window (row-major r * kb + k: rows [s bm / S, (s + 1) bm / S)) or,
// for a one-row A window (bm < S), K-columns [s kb / S, (s + 1) kb / S) of its row. Each part is one multicast, so the
// CB layout the compute reads is unchanged. S = 1: the whole window.
struct Part {
    uint32_t r0, r1, k0, k1;  // A: rows [r0, r1) x K [k0, k1); W: K-rows [k0, k1) (r0 / r1 unused)
};

constexpr Part act_part(uint32_t bm, uint32_t kb, uint32_t s, uint32_t S) {
    return bm >= S ? Part{bm * s / S, bm * (s + 1) / S, 0, kb} : Part{0, 1, kb * s / S, kb * (s + 1) / S};
}

constexpr Part wgt_part(uint32_t kb, uint32_t s, uint32_t S) { return Part{0, 0, kb * s / S, kb * (s + 1) / S}; }

// Bytes of part 0 (part 1 lands right after it).
constexpr uint32_t act_part0_bytes(uint32_t bm, uint32_t kb, uint32_t S, uint32_t tile_bytes) {
    return (act_part(bm, kb, 0, S).r1 - act_part(bm, kb, 0, S).r0) *
           (act_part(bm, kb, 0, S).k1 - act_part(bm, kb, 0, S).k0) * tile_bytes;
}

constexpr uint32_t wgt_part0_bytes(uint32_t kb, uint32_t bn, uint32_t S, uint32_t tile_bytes) {
    return (wgt_part(kb, 0, S).k1 - wgt_part(kb, 0, S).k0) * bn * tile_bytes;
}

// The reads of one part (compile-time bounds: the sender's per-tile issue loop is on the feed's critical path; A parts
// keep read_act_window's shape, W parts are k-major, k * bn + c). Tiles past the piece (rows >= nrows, columns >=
// ncols) are not read.
template <uint32_t R0, uint32_t R1, uint32_t K0, uint32_t K1, typename Accessor>
FORCE_INLINE void read_act_part(
    const Accessor& act,
    uint32_t row0,
    uint32_t nrows,
    uint32_t blk,
    uint32_t kb,
    uint32_t Kt,
    uint32_t l1,
    uint32_t tile_bytes) {
    const uint32_t r1 = R1 < nrows ? R1 : nrows;
    for (uint32_t r = R0; r < r1; ++r) {
        const uint32_t page0 = (row0 + r) * Kt + blk * kb;
        const uint32_t dst0 = l1 + r * kb * tile_bytes;
        for (uint32_t k = K0; k < K1; ++k) {
#if !defined(MRS_ABL_NODRAM)
            noc_async_read_page(page0 + k, act, dst0 + k * tile_bytes);
#endif
        }
    }
}

template <uint32_t K0, uint32_t K1, typename Accessor>
FORCE_INLINE void read_wgt_part(
    const Accessor& wgt,
    uint32_t col0,
    uint32_t ncols,
    uint32_t blk,
    uint32_t kb,
    uint32_t Nt,
    uint32_t bn,
    uint32_t l1,
    uint32_t tile_bytes) {
    for (uint32_t k = K0; k < K1; ++k) {
        const uint32_t page0 = (blk * kb + k) * Nt + col0;
        for (uint32_t c = 0; c < ncols; ++c) {
#if !defined(MRS_ABL_NODRAM)
            noc_async_read_page(page0 + c, wgt, l1 + (k * bn + c) * tile_bytes);
#endif
        }
    }
}

// One window over an operand's S multicast channels, in channel order: part 1's sender receives part 0 first and every
// other core receives the parts in order, so each channel's handshake completes (no cycle between the two senders).
template <uint32_t S, typename Tx0, typename Rx0, typename Tx1, typename Rx1>
FORCE_INLINE void exchange_window(
    Tx0& tx0, Rx0& rx0, bool send0, Tx1& tx1, Rx1& rx1, bool send1, uint32_t wp, uint32_t bytes0, uint32_t bytes1) {
    if (send0) {
        tx0->send(wp, wp, MRS_MCAST_BYTES(bytes0));
    } else {
        rx0->receive();
    }
    if constexpr (S > 1) {
        const uint32_t a = wp + bytes0;
        if (send1) {
            tx1->send(a, a, MRS_MCAST_BYTES(bytes1));
        } else {
            rx1->receive();
        }
    }
}

}  // namespace mrs
