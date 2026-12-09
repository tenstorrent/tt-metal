// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_move — hazard-ordered walk over one bank's byte region (shared by the DRAM stager's
// reader and writer so both sides see the identical item sequence).
//
// A bank holds the region [src, src + B) and must end up at [dst, dst + B) with memmove
// semantics, d = dst - src. Along the copy order (descending offsets for d > 0, ascending for
// d < 0) the region is cut into periods of |d| (overlapping, |d| < B) or one period of B
// (disjoint). Byte y of the copy order is written over the source of byte y - |d|, the same
// residue modulo |d|, so the residues [0, period) split into `segments` contiguous slices that
// are fully independent chains (no cross-mover ordering). This mover owns slice `seg_idx`:
// [seg_off, seg_off + seg_len) of every period, walked period by period, cut into chunks of at
// most `chunk` bytes (chunk <= seg_len <= |d| keeps each transfer's own src/dst disjoint).
// Item k + 1 of a chain is only ever written over the source of an item <= k, never read
// after it: the caller must finish reading item k before writing item k + 1.
//
// Staged walkers (`staged` = true: every item is read completely into L1 before any of it is
// written) with a single slice per bank use the sequential walk instead: the whole region in
// copy order, chunks of `max_chunk` regardless of |d|. Legal because chunk k's destination lies
// above (d > 0) / below (d < 0) every byte not yet read, and its own overlap with chunk k's
// source is harmless once chunk k is in L1; reads may run ahead of writes (a pending write only
// covers bytes already read).

#pragma once

#include <stdint.h>

namespace gen_move {

struct BankWalk {
    uint32_t region;  // B
    uint32_t period;  // |d| (overlapping) or B (disjoint)
    uint32_t seg_len;
    uint32_t chunk;
    uint32_t seg_base;
    uint32_t seg_end;
    uint32_t y;
    bool move_up;
    bool active;

    // `align` = buffer alignment (d and B are multiples); `segments_max` = movers per bank;
    // `min_seg` = smallest slice worth a mover; `max_chunk` = largest item of a residue slice;
    // `seq_chunk` = largest item of a staged sequential walk (the staging slot).
    BankWalk(
        uint32_t src,
        uint32_t dst,
        uint32_t region_bytes,
        uint32_t align,
        uint32_t segments_max,
        uint32_t seg_idx,
        uint32_t min_seg,
        uint32_t max_chunk,
        bool staged = false,
        uint32_t seq_chunk = 0) {
        region = region_bytes;
        move_up = dst > src;
        const uint32_t dist = move_up ? dst - src : src - dst;
        active = dist != 0 && region != 0;
        if (!active) {
            return;
        }
        period = dist < region ? dist : region;
        const uint32_t units = period / align;
        uint32_t segments = period / min_seg;
        segments = segments == 0 ? 1 : segments;
        segments = segments < segments_max ? segments : segments_max;
        segments = segments < units ? segments : units;
        if (seg_idx >= segments) {
            active = false;
            return;
        }
        if (staged && segments == 1) {
            period = region;  // sequential walk: one slice = the whole region
            max_chunk = seq_chunk;
        }
        const uint32_t all_units = period / align;
        const uint32_t u0 = (uint32_t)(((uint64_t)seg_idx * all_units) / segments);
        const uint32_t u1 = (uint32_t)(((uint64_t)(seg_idx + 1) * all_units) / segments);
        const uint32_t seg_off = u0 * align;
        seg_len = (u1 - u0) * align;
        if (seg_len == 0) {
            active = false;
            return;
        }
        chunk = max_chunk < seg_len ? max_chunk : seg_len;
        seg_base = seg_off;
        seg_end = seg_base + seg_len < region ? seg_base + seg_len : region;
        y = seg_base;
    }

    // Next item along the copy order; false when the chain is exhausted.
    bool next(uint32_t& lo, uint32_t& len) {
        if (!active || y >= region) {
            return false;
        }
        const uint32_t rem = seg_end - y;
        len = rem < chunk ? rem : chunk;
        lo = move_up ? region - y - len : y;
        y += len;
        if (y == seg_end) {
            seg_base += period;
            y = seg_base;
            seg_end = seg_base + seg_len < region ? seg_base + seg_len : region;
        }
        return true;
    }
};

}  // namespace gen_move
