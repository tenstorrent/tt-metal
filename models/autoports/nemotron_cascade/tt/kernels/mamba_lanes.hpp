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
#if BATCH_SIZE == 16 && (MAMBA_PROBE & (1 << 18))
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
