// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// K split for the chunked ring path: several cores share one Q unit, each attends to a disjoint slice of every ring
// iteration's K chunks (sliding: a band of the unit's work plan), and the last split (the reducer) merges their raw
// (max, sum, out) states and normalizes. A dense unit is Sq_chunk_t Q tile rows of the heads laid end to end (unit u
// holds rows [u * Sq_chunk_t, (u + 1) * Sq_chunk_t) of the [B, 1, NH * Nt, D] view of Q and of the output), so a Q
// chunk that does not divide a head's rows runs into the next head instead of padding every head's last chunk; all
// heads share the one grouped K/V head. A sliding unit stays one (head, Q chunk): its work plan follows the Q rows'
// positions. The logical length is derived on device (trace replay), so a slice
// is a pure function of values reader, compute and writer all hold: ring id, logical tile count and split index.
//
// Dense slices deal each shard's K chunks round-robin: split i of n owns local chunk k iff k % n == n - 1 - i. A
// chunk's owner follows from its cache position alone, never from the live chunk count, so a prefill chunk that starts
// or ends elsewhere (a mid-chunk resume) hands every split the same keys, and the reducer the same partial sums to
// merge in the same order, as a full recompute. The chunks only one of the two runs processes lie past that run's last
// Q row or logical end, so they are fully masked for every row both runs compute. The reducer owns chunk 0 of every
// shard; the local shard's chunk 0 holds the device's first position, so none of the reducer's rows is ever fully
// masked.

#pragma once

#include <cstdint>

#include "dataflow/chunked_prefill_utils.hpp"

namespace ttnn::operations::transformer::sdpa::ring_joint {

// Bounds the reducer's serial merge, one pass per sender.
constexpr uint32_t kKSplitMaxCount = 4;

struct KSplitRange {
    uint32_t begin;
    uint32_t end;
    uint32_t stride = 1;
    bool empty() const { return begin >= end; }
    bool contains(uint32_t k_chunk) const {
        return k_chunk >= begin && k_chunk < end && (k_chunk - begin) % stride == 0;
    }
};

constexpr KSplitRange kKSplitAll{0, 0xFFFFFFFFu};

// Dense K-split units pack heads' Q rows.
constexpr bool ksplit_packs_q_rows(uint32_t ksplit_count, uint32_t sliding_window_size) {
    return ksplit_count > 1 && sliding_window_size == 0;
}

// Local K chunks of ring_id's shard that the K loop processes (chunked_kv_chunk_is_live; causal_end_nt is logical_nt
// without the causal skip). The local-to-global tile map is increasing, so they form a prefix.
template <
    bool kv_pad_rotation_enabled,
    bool chunked_enabled,
    uint32_t kv_local_padded_Nt,
    uint32_t chunk_size_t,
    uint32_t q_local_padded_Nt,
    uint32_t Sk_chunk_t>
inline uint32_t ksplit_valid_local_k_chunks(
    uint32_t num_local_k_chunks, uint32_t ring_id, uint32_t logical_nt, uint32_t causal_end_nt) {
    uint32_t lo = 0;
    uint32_t hi = num_local_k_chunks;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2;
        if (chunked_kv_chunk_is_live<
                kv_pad_rotation_enabled,
                chunked_enabled,
                kv_local_padded_Nt,
                chunk_size_t,
                q_local_padded_Nt>(ring_id, mid, Sk_chunk_t, logical_nt, causal_end_nt)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Split's live chunks, dealt round-robin from chunk 0.
inline KSplitRange ksplit_range(uint32_t num_valid, uint32_t split_idx, uint32_t split_count) {
    return {split_count - 1 - split_idx, num_valid, split_count};
}

// Sliding split of a (head, Q chunk) unit's work plan. A plan shorter than two chunks per band (the first window of the
// sequence) stays whole on the reducer, the band that holds the diagonal chunk.
inline KSplitRange sliding_ksplit_range(uint32_t num_items, uint32_t split_idx, uint32_t split_count) {
    if (num_items < 2 * split_count) {
        return split_idx + 1 == split_count ? KSplitRange{0, num_items} : KSplitRange{0, 0};
    }
    return {split_idx * num_items / split_count, (split_idx + 1) * num_items / split_count};
}

}  // namespace ttnn::operations::transformer::sdpa::ring_joint
