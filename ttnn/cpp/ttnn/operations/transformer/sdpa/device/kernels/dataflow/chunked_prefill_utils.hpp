// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Chunked-prefill helpers consumed by the compute kernels (compute_common.hpp,
// compute_streaming.hpp). Kept separate from ring_utils.hpp so the compute
// headers don't pull in RingIdSequencer. The experimental sibling kernel
// (exp_ring_joint_sdpa) defines its own copy in exp_ring_utils.hpp, and
// including ring_utils.hpp from the compute headers would collide with it.

#pragma once

#include <algorithm>
#include <cstdint>

struct KVPadRotationContext {
    // Maps the fixed-size Q slab used by KV-pad rotation back to absolute sequence tiles.
    // Current Q rows can straddle a chunk-group boundary, so they are represented as
    // pre-wrap and post-wrap segments. K fields are filled for each masked K chunk.
    uint32_t q_pre_wrap_start_tile = 0;
    uint32_t q_pre_wrap_tile_count = 0;
    uint32_t q_post_wrap_start_tile = 0;
    uint32_t q_valid_tile_count = 0;
    uint32_t k_local_start_tile = 0;
    uint32_t ring_id = 0;
    uint32_t logical_tile_count = 0;
};

/**
 * Per-call chunked-prefill runtime state for sdpa_ring_v2. The compile-time per-chunk
 * geometry (q_local_padded_Nt / chunk_size_t) lives in template params; this struct
 * carries the per-chunk runtime offsets.
 */
struct ChunkedContext {
    uint32_t q_start_idx_t = 0;  // absolute Q-tile offset of this chunk's Q slab
    uint32_t ring_index = 0;     // Q-slab rank (tensor rank / kv_stripe_split) for absolute-Q-tile compute
    KVPadRotationContext kv_pad_rotation = {};
};

constexpr uint32_t chunks_until_next_multiple(uint32_t processed_chunks, uint32_t alignment) {
    const uint32_t remainder = processed_chunks % alignment;
    return remainder == 0 ? 0 : alignment - remainder;
}

// Single source of truth for the in-place latent-V predicate, derived identically by the
// program factory, the reader, and the compute kernel. In-place latent-V reads V straight
// from K^T (skipping V materialization) when the latent K/V buffer is shared AND the Q chunk
// is a single tile, where the softmax@V matmul is data-movement bound.
constexpr bool kt_inplace_v_enabled(bool v_shares_k_buffer, uint32_t Sq_chunk_t) {
    return v_shares_k_buffer && (Sq_chunk_t == 1);
}

// ---------------------------------------------------------------------------
// Rotated Q split: host/device contract. The remainder ("float") Q chunks of an uneven work split
// change owner core between ring iterations, so no LOCKSTEP GROUP pays the +1 K-mcast slot on
// every one. A group is the set of cores one injector multicasts to while waiting for every
// receiver -- today a full grid row, for either the shared-K (latent-V) or the GQA-grouped family.
// Everything here is derived identically by the program factory and all three kernels.
//
// rotated_max_slots -- the maximum owned chunk count -- is not here: the factory pushes it as
// each kernel's LAST compile-time arg, and each kernel reads it back from that position.
// ---------------------------------------------------------------------------

// One semaphore holds distinct completion bits for all receiving active ordinals.
// Bits stay set until kernel completion, so arbitrary inter-core skew is safe.
constexpr uint32_t kRotatedHandoffSemCount = 1;

// Per active ordinal, only the moving unit is sent. Its ID is its first flat chunk
// index (a balanced unit has two consecutive chunks); ~0u means no remainder.
// The existing global_q_start/end args describe the fixed base range.
constexpr uint32_t kRotatedNoRemainder = ~0u;
constexpr uint32_t kRotatedReaderIterWords = 2;   // [remainder_start, group_has_remainder]
constexpr uint32_t kRotatedWriterIterWords = 2;   // [remainder_start, float_dest]
constexpr uint32_t kRotatedComputeIterWords = 2;  // [remainder_start, group_has_remainder]

struct RotatedQSlots {
    uint32_t base_start = 0;
    uint32_t base_count = 0;
    uint32_t remainder_start = kRotatedNoRemainder;

    constexpr uint32_t count(uint32_t unit_chunks) const {
        return base_count + (remainder_start != kRotatedNoRemainder ? unit_chunks : 0);
    }

    constexpr uint32_t at(uint32_t slot) const {
        return slot < base_count ? base_start + slot : remainder_start + slot - base_count;
    }
};

// Flat Q chunk that padded multicast slot `q_iter` (>= owned_count) stands for. The reader decodes it so
// causal skips match the multicast group; compute decodes the same chunk to drain exactly the K/V entries
// the reader pushed. Rotated: a member of the last owned unit. Static: the next flat chunk.
template <bool Rotated>
constexpr uint32_t padded_slot_flat_q(
    const RotatedQSlots& slots, uint32_t flat_start, uint32_t owned_count, uint32_t q_iter, uint32_t unit_chunks) {
    if constexpr (Rotated) {
        return slots.at(owned_count - unit_chunks + q_iter % unit_chunks);
    } else {
        return flat_start + q_iter;
    }
}

constexpr uint32_t rotated_iter_base(uint32_t args_base, uint32_t iter_stride, uint32_t ordinal) {
    return args_base + ordinal * iter_stride;
}

// Ordinal of `ring_iter` within the ACTIVE subsequence. All three kernels index the schedule by
// this rather than by absolute ring_iter: the handoff pairs a donor signal with a receiver wait in
// the NEXT EXECUTED iteration, and consecutive ordinals cannot straddle a skipped one. Equal to
// ring_iter for a full mask, which is what lets the device-derived kv-pad mask rotate too.
constexpr uint32_t rotated_active_ordinal(uint32_t active_ring_iter_mask, uint32_t ring_iter) {
    constexpr uint32_t kRingIterMaskBits = 32;
    const uint32_t before = ring_iter >= kRingIterMaskBits ? ~0u : ((1u << ring_iter) - 1u);
    uint32_t bits = active_ring_iter_mask & before;
    uint32_t count = 0;
    while (bits) {
        bits &= bits - 1u;  // clear lowest set bit
        ++count;
    }
    return count;
}

// float_dest: the float's next owner as one packed word, or kRotatedNoDest when it stays put.
// Physical NoC coordinates are small, so y takes the low byte and x the rest.
constexpr uint32_t kRotatedDestYBits = 8;
constexpr uint32_t kRotatedDestYMask = (1u << kRotatedDestYBits) - 1u;
constexpr uint32_t kRotatedNoDest = ~0u;
constexpr uint32_t rotated_pack_dest(uint32_t phys_x, uint32_t phys_y) {
    return (phys_x << kRotatedDestYBits) | phys_y;
}
constexpr uint32_t rotated_dest_x(uint32_t packed_dest) { return packed_dest >> kRotatedDestYBits; }
constexpr uint32_t rotated_dest_y(uint32_t packed_dest) { return packed_dest & kRotatedDestYMask; }

template <bool v_shares_k_buffer, bool kt_inplace_v = false>
constexpr uint32_t dummy_kv_chunks_for_phase_alignment(uint32_t processed_chunks) {
    // Reader pushes one K entry and one V entry per real chunk; compute pops the
    // same entries. The dummy count pads the iteration so the next iteration
    // starts on the same CB phase on every chained reader core.
    if constexpr (kt_inplace_v) {
        // In-place latent-V (Sq_chunk_t==1): V is never materialized; the second
        // matmul reads K^T directly. Each real chunk consumes a single K^T entry in
        // the triple-buffered K^T CB, so a depth-3 write-pointer cycle realigns —
        // pad to the next multiple of three (matches the materialized-V phase).
        constexpr uint32_t inplace_kt_cb_entries = 3;
        return chunks_until_next_multiple(processed_chunks, inplace_kt_cb_entries);
    } else if constexpr (v_shares_k_buffer) {
        // Latent-V aliases cb_v_in to cb_k_in. Each real chunk consumes two
        // entries in a three-entry CB cycle: K^T, then materialized V. Pad to
        // the next multiple of three so the next K^T lands in the K phase.
        constexpr uint32_t aliased_kv_cb_entries = 3;
        return chunks_until_next_multiple(processed_chunks, aliased_kv_cb_entries);
    }

    // Separate K and V CBs keep the legacy two-phase chain cadence. Even chunk
    // counts need one dummy K/V pair; odd counts already leave the next writer
    // on the expected phase.
#ifdef SDPA_KV_CB_ENTRIES
    // K / V CBs with SDPA_KV_CB_ENTRIES entries (ring joint TT_SDPA_RING_KV_BUFFERS): pad to 1 mod the entry count.
    constexpr uint32_t separate_kv_phase_count = SDPA_KV_CB_ENTRIES;
    return (separate_kv_phase_count + 1 - processed_chunks % separate_kv_phase_count) % separate_kv_phase_count;
#else
    constexpr uint32_t separate_kv_phase_count = 2;
    return (processed_chunks % separate_kv_phase_count) == 0 ? 1 : 0;
#endif
}

/**
 * Map a device-local K tile index to its global attention K position. Used by the
 * logical_n skip predicate and the diagonal-stamp mask coords. Under chunked-prefill
 * the local cache packs this source's K region for each chunk back-to-back, so
 * adjacent local slabs have gaps in global position space. A region is Q's per-device
 * extent when Q and KV share the ring, and Q's extent / kv_stripe_split under split KV.
 */
inline uint32_t chunked_kv_global_tile_for_local(
    uint32_t ring_id, uint32_t local_tile_idx, uint32_t chunk_size_t, uint32_t kv_region_Nt) {
    return (local_tile_idx / kv_region_Nt) * chunk_size_t + ring_id * kv_region_Nt + (local_tile_idx % kv_region_Nt);
}

template <uint32_t chunk_size_t, uint32_t kv_region_Nt>
inline uint32_t chunked_kv_global_tile_for_local(uint32_t ring_id, uint32_t local_tile_idx) {
    return chunked_kv_global_tile_for_local(ring_id, local_tile_idx, chunk_size_t, kv_region_Nt);
}

// Runtime-geometry forms; the template forms below forward to these so both paths share one formula.
template <bool chunked_enabled>
inline uint32_t kv_global_tile_for_local(
    uint32_t ring_id,
    uint32_t local_tile_idx,
    uint32_t kv_local_padded_Nt,
    uint32_t chunk_size_t,
    uint32_t kv_region_Nt) {
    if constexpr (chunked_enabled) {
        return chunked_kv_global_tile_for_local(ring_id, local_tile_idx, chunk_size_t, kv_region_Nt);
    } else {
        return ring_id * kv_local_padded_Nt + local_tile_idx;
    }
}

template <bool chunked_enabled, uint32_t kv_local_padded_Nt = 0, uint32_t chunk_size_t = 0, uint32_t kv_region_Nt = 0>
inline uint32_t kv_global_tile_for_local(uint32_t ring_id, uint32_t local_tile_idx) {
    return kv_global_tile_for_local<chunked_enabled>(
        ring_id, local_tile_idx, kv_local_padded_Nt, chunk_size_t, kv_region_Nt);
}

template <bool kv_pad_rotation_enabled, bool chunked_enabled>
inline bool kv_chunk_starts_before_logical_end(
    uint32_t ring_id,
    uint32_t local_k_chunk_start_tile,
    uint32_t logical_tile_count,
    uint32_t kv_local_padded_Nt,
    uint32_t chunk_size_t,
    uint32_t kv_region_Nt) {
    if (local_k_chunk_start_tile >= kv_local_padded_Nt) {
        return false;
    }
    // A partial trailing K chunk still returns true here; mask logic handles invalid columns inside it.
    if constexpr (kv_pad_rotation_enabled) {
        return chunked_kv_global_tile_for_local(ring_id, local_k_chunk_start_tile, chunk_size_t, kv_region_Nt) <
               logical_tile_count;
    } else {
        return kv_global_tile_for_local<chunked_enabled>(
                   ring_id, local_k_chunk_start_tile, kv_local_padded_Nt, chunk_size_t, kv_region_Nt) <
               logical_tile_count;
    }
}

template <
    bool kv_pad_rotation_enabled,
    bool chunked_enabled,
    uint32_t kv_local_padded_Nt,
    uint32_t chunk_size_t = 0,
    uint32_t kv_region_Nt = 0>
inline bool kv_chunk_starts_before_logical_end(
    uint32_t ring_id, uint32_t local_k_chunk_start_tile, uint32_t logical_tile_count) {
    return kv_chunk_starts_before_logical_end<kv_pad_rotation_enabled, chunked_enabled>(
        ring_id, local_k_chunk_start_tile, logical_tile_count, kv_local_padded_Nt, chunk_size_t, kv_region_Nt);
}

// One past the last global tile of this device's Q rows in the current chunk. A K chunk starting at or past it is
// fully masked for all of them. KV-pad rotation maps the Q slab through pre-/post-wrap segments.
// Assumes one Q slab per transport rank: split KV (kv_stripe_split > 1) indexes Q slabs by
// ring_index / kv_stripe_split, so the host keeps dense_causal_skip and K split off for it.
template <bool kv_pad_rotation_enabled, uint32_t q_local_padded_Nt>
inline uint32_t chunked_q_global_end_tile(
    uint32_t logical_nt,
    uint32_t ring_index,
    uint32_t ring_size,
    uint32_t q_pre_wrap_start_tile,
    uint32_t q_pre_wrap_tile_count,
    uint32_t q_post_wrap_start_tile,
    uint32_t q_valid_tile_count) {
    if constexpr (kv_pad_rotation_enabled) {
        if (q_valid_tile_count > q_pre_wrap_tile_count) {
            return q_post_wrap_start_tile + (q_valid_tile_count - q_pre_wrap_tile_count);
        }
        return q_pre_wrap_start_tile + q_pre_wrap_tile_count;
    } else {
        return logical_nt - q_local_padded_Nt * ring_size + (ring_index + 1) * q_local_padded_Nt;
    }
}

// Whether a dense chunked K chunk has any visible key for this device's Q rows. The causal skip never drops chunk 0,
// so every ring iteration processes a chunk and the last one still normalizes.
template <bool kv_pad_rotation_enabled, bool chunked_enabled>
inline bool chunked_kv_chunk_is_live(
    uint32_t ring_id,
    uint32_t k_chunk,
    uint32_t k_chunk_tiles,
    uint32_t logical_nt,
    uint32_t causal_end_nt,
    uint32_t kv_local_padded_Nt,
    uint32_t chunk_size_t,
    uint32_t q_local_padded_Nt) {
    return kv_chunk_starts_before_logical_end<kv_pad_rotation_enabled, chunked_enabled>(
        ring_id,
        k_chunk * k_chunk_tiles,
        k_chunk == 0 ? logical_nt : causal_end_nt,
        kv_local_padded_Nt,
        chunk_size_t,
        q_local_padded_Nt);
}

template <
    bool kv_pad_rotation_enabled,
    bool chunked_enabled,
    uint32_t kv_local_padded_Nt,
    uint32_t chunk_size_t,
    uint32_t q_local_padded_Nt>
inline bool chunked_kv_chunk_is_live(
    uint32_t ring_id, uint32_t k_chunk, uint32_t k_chunk_tiles, uint32_t logical_nt, uint32_t causal_end_nt) {
    return chunked_kv_chunk_is_live<kv_pad_rotation_enabled, chunked_enabled>(
        ring_id,
        k_chunk,
        k_chunk_tiles,
        logical_nt,
        causal_end_nt,
        kv_local_padded_Nt,
        chunk_size_t,
        q_local_padded_Nt);
}

constexpr uint32_t KV_PAD_ROTATION_INVALID_TILE = 0xFFFFFFFFu;

// Map a Q row used by the mask path to its absolute sequence tile. KV-pad rotation
// leaves padded Q rows in the fixed slab; those rows map to INVALID and get fully masked.
template <bool kv_pad_rotation_enabled>
inline uint32_t q_global_tile_for_mask_row(
    uint32_t q_tile, uint32_t q_start_tile, const KVPadRotationContext& kv_pad_rotation = {}) {
    if constexpr (kv_pad_rotation_enabled) {
        const uint32_t kv_pad_q_tile = q_start_tile + q_tile;
        if (kv_pad_q_tile < kv_pad_rotation.q_pre_wrap_tile_count) {
            return kv_pad_rotation.q_pre_wrap_start_tile + kv_pad_q_tile;
        }
        if (kv_pad_q_tile < kv_pad_rotation.q_valid_tile_count) {
            return kv_pad_rotation.q_post_wrap_start_tile + (kv_pad_q_tile - kv_pad_rotation.q_pre_wrap_tile_count);
        }
        return KV_PAD_ROTATION_INVALID_TILE;
    } else {
        return q_start_tile + q_tile;
    }
}

// Real tokens of padded block b of shard s from the geometry: kBlockTokens, a shard or logical_n tail, or 0 for
// padding blocks (b >= nb). Shared by the sparse reader and compute.
namespace sparse_blocks {
template <uint32_t kBlockTokens>
inline uint32_t geometric_len(uint32_t shard_tokens, uint32_t logical_n, uint32_t nb, uint32_t s, uint32_t b) {
    if (b >= nb) {
        return 0;
    }
    const uint32_t start = s * shard_tokens + b * kBlockTokens;
    const uint32_t end = std::min({start + kBlockTokens, s * shard_tokens + shard_tokens, logical_n});
    return end > start ? end - start : 0;
}
}  // namespace sparse_blocks
