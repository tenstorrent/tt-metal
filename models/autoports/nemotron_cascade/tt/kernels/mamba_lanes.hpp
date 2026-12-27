// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Each group of 32 workers processes disjoint users of all 16 heads.
// The prompt scanner sets BATCH_SIZE=1 because user rows there are time.
#ifdef MAMBA_FUSED_POST
// The scan has one sequence. The output reduction has 32 token rows.
constexpr uint32_t mamba_aux = 31;
constexpr uint32_t mamba_users = 1;
constexpr uint32_t ssm_slices = 1;
#else
constexpr uint32_t mamba_aux = 16;
constexpr uint32_t mamba_users = BATCH_SIZE;
#ifndef POST_ONLY
static_assert(BATCH_SIZE >= 1 && BATCH_SIZE <= 16);
#endif
constexpr uint32_t ssm_slices = BATCH_SIZE >= 3 ? 3 : BATCH_SIZE;
#endif
constexpr uint32_t ssm_workers = 32 * ssm_slices;
#if WIDE_PIPE & 1
// 10 live pages plus padding for a 3-way circular buffer in CB21.
constexpr uint32_t mamba_vectors = 14;
#else
constexpr uint32_t mamba_vectors = 10;
#endif

#if defined(MAMBA_PROBE) && (MAMBA_PROBE & 32)
#define MAMBA_READER_HISTORY 1
#endif
#if defined(MAMBA_PROBE) && (MAMBA_PROBE & 64)
#define MAMBA_DT_BROADCAST 1
#endif
#if defined(MAMBA_PROBE) && (MAMBA_PROBE & 128) && BATCH_SIZE == 16 && defined(DECODE_RING)
#define MAMBA_OUTPUT_RELAY 1
#endif

#ifdef SPLIT_SCAN_NORM
constexpr uint32_t scan_norm_offset = 49;
#else
constexpr uint32_t scan_norm_offset = 0;
#endif

#if defined(MAMBA_PROBE) && (MAMBA_PROBE & 512) && BATCH_SIZE == 1
#define MAMBA_DEFER_STATE 1
#endif
#if defined(MAMBA_PROBE) && (MAMBA_PROBE & 4096)
#define SCAN_NORM_GROUP 1
#endif

#ifdef SHARE_SCAN_DECAY
// One helper per local head, after the 49 projections and 32 X/norm
// workers. Both channel halves consume its four scaled B tiles.
constexpr uint32_t decay_base = 81;
inline bool decay_worker(uint32_t core) { return core >= decay_base && core < decay_base + 16; }
#endif

// The B16 bank sweep reuses the B1 gather schedule field.
// A separate RISC can drain the single-producer CB11 while the
// writer gathers the next vectors and transposes the prior readout.
#if BATCH_SIZE == 16 && (MAMBA_PROBE & (7 << 24))
#define MAMBA_STATE_WINDOW 1
#endif
#if BATCH_SIZE == 16 && ((MAMBA_PROBE & (1 << 18)) || defined(MAMBA_STATE_WINDOW))
#define MAMBA_READER_DRAIN 1
#endif
inline uint32_t mamba_bank_order(uint32_t core, uint32_t index, bool write) {
#if BATCH_SIZE == 16 && defined(MAMBA_PROBE)
    constexpr uint32_t mode = (MAMBA_PROBE >> 16) & 3;
    if (mode & (write ? 2u : 1u)) {
        // Every state spans four consecutive banks. Vary the first
        // bank of the burst across workers, keeping state order intact.
        return (index + core / 2) % 4;
    }
#endif
    return index;
}

#ifdef COUNTED_SCAN
// Older fused-post descriptors use a boolean for the T128 program.
constexpr uint32_t counted_tokens = COUNTED_SCAN == 1 ? 128 : COUNTED_SCAN;
static_assert(counted_tokens % 32 == 0);
#endif

// Assign every user to exactly one worker for each half-head. The
// six-user stripe may rotate, but the physical state indices do not.
inline uint32_t mamba_first_user(uint32_t core) {
    const uint32_t stripe = core / 32;
#if BATCH_SIZE == 16 && ((MAMBA_PROBE >> 20) & 7)
    constexpr uint32_t schedule = (MAMBA_PROBE >> 20) & 7;
    const uint32_t lane = core % 32;
    if constexpr (schedule == 1 || schedule == 2) {
        return (stripe + schedule) % 3;
    } else if constexpr (schedule == 3) {
        return (stripe + lane) % 3;
    } else if constexpr (schedule == 4) {
        return (stripe + lane / 2) % 3;
    } else if constexpr (schedule == 5) {
        return (stripe + lane / 8) % 3;
    }
#endif
    return stripe;
}

#if defined(MAMBA_STATE_WINDOW) && !defined(TRISC_MATH) && !defined(TRISC_PACK) && !defined(TRISC_UNPACK)
// CB11 holds every completed state in order, with the metadata
// remaining in CB24 for the entire kernel. Both RISC processors
// observe cumulative publication and never recycle either buffer.
template <bool reader>
inline void mamba_drain_item(uint32_t core, uint32_t j) {
    constexpr uint32_t mode = (MAMBA_PROBE >> 24) & 7;
    const uint32_t index = j / ssm_slices;
    constexpr uint32_t boundary = (MAMBA_PROBE >> 27) & 7;
    constexpr uint32_t cutoff = boundary == 0 ? 32 : boundary * 8;
    const bool on_reader = mode == 2 || (mode == 3 && index >= 2) || (mode == 4 && index >= 4) ||
                           (mode == 5 && core >= 64) || (mode == 6 && core >= cutoff) || (mode == 7 && (core & 1));
    if (on_reader != reader) {
        return;
    }
    const auto* slots = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_read_ptr(24));
    const int32_t slot = slots[2 * j];
    if (slot < 0 || slots[2 * j + 1] < 0) {
        return;
    }
    const InterleavedAddrGen<true> state = {
        .bank_base_address = get_arg_val<uint32_t>(mamba_aux + 3), .page_size = 4096};
    cb_wait_front(11, (index + 1) * 4);
    const uint32_t page = ((slot + 1) * 32 + core % 32) * 4;
    const uint32_t data = get_read_ptr(11) + index * 16384;
    for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t t = mamba_bank_order(core, k, true);
        noc_async_write_page(page + t, state, data + t * 4096);
    }
}
#endif
