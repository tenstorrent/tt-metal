// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

#ifdef NEMO_DIRECT_W1
#ifdef NEMO_W1_EDGES
// The wave64 W1 readers never touch the 144-page remote weight cache.
// Use its first 28 pages for the two boundary stripes in each ring slot.
static_assert(NEMO_DIRECT_W1 == 5);
#if !defined(NEMO_DIRECT_CACHE) || defined(NEMO_W1_PACKETS)
#error Boundary packets require the ordinary fourteen-slot cached layout
#endif
inline uint32_t edge_offset(uint32_t chunk) { return chunk / 5 % 14 * 4096; }
#endif

// Consecutive chunks of eight rows rotate through preparation groups.
// The last three rows of the preceding chunk are still live as a halo.
inline uint32_t w1_offset(uint32_t chunk) {
#ifdef NEMO_W1_PACKETS
    static_assert(NEMO_DIRECT_W1 == 5);
    return 144 * 2048 + chunk / 5 % 13 * 7 * 2048;
#else
#ifdef NEMO_DIRECT_CACHE
    constexpr uint32_t capacity = 70, offset = 144 * 2048;
#else
    constexpr uint32_t capacity = 80, offset = 0;
#endif
    constexpr uint32_t slots = (capacity + NEMO_DIRECT_W1 - 1) / NEMO_DIRECT_W1;
    return offset + chunk / NEMO_DIRECT_W1 % slots * 8 * 1568;
#endif
}
#endif

#ifdef NEMO_HEAD_READY
#ifdef NEMO_WAVE_HEAD
constexpr uint32_t head_rows = 64;
#else
constexpr uint32_t head_rows = 128;
#endif
// Four counters per destination, one credit from each producer per panel.
inline uint32_t head_counter(uint32_t word) { return get_semaphore(word == 3 ? 6 : word); }

inline void await_head(uint32_t panel, [[maybe_unused]] uint32_t head) {
#ifdef NEMO_WAVE_HEAD
    // Each slot has two cumulative 16-bit counts. Even panels use
    // the high half first. Its next increment (p+7 for odd p) needs
    // entry p+7, hence all scans through p and this wait. Each of the
    // writers retires the preceding panel's halo writes first.
    const auto goal = (7 + (head == 5)) * (1 + panel / 8);
    const auto addr = head_counter(panel / 2 % 4);
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    noc_semaphore_wait_min(ready, (goal << 16) | ((panel % 2) ? goal : 0));
#else
    for (uint32_t word = 0; word <= panel / 8; ++word) {
        const uint32_t used = word == panel / 8 ? panel % 8 + 1 : 8;
        const uint32_t expected = 0x77777777u & (~0u << (4 * (8 - used)));
        auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(head_counter(word));
        noc_semaphore_wait_min(ready, expected);
    }
#endif
}

inline void publish_head(uint32_t idx, uint32_t panel, uint32_t head, bool split) {
#ifdef NEMO_WAVE_HEAD
    // Worker 37 only reads X. Include its completion in the last
    // head so even this padding worker finishes before X can wrap.
    if (head == 6) {
        head = 5;
    }
    const auto addr = head_counter(panel / 2 % 4);
    const uint32_t amount = panel % 2 ? 1 : 65536;
#else
    const uint32_t addr = head_counter(panel / 8);
    const uint32_t amount = 1u << (4 * (7 - panel % 8));
#endif
    for (uint32_t h = head; h <= head + split && h < 6; ++h) {
        for (uint32_t g = 0; g < NEMO_DIRECT_W1; ++g) {
            const uint32_t xy = get_arg_val<uint32_t>(idx + 4 + 6 * g + h);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, addr), amount);
        }
    }
    noc_async_atomic_barrier();
}
#endif

// [local semaphore, expected count, destination semaphore, destination count, XY ...]
// All producers finish their writes before publishing to any receiver. Semaphores
// are used once per phase so a fast next phase cannot be erased by a late reset.
inline void await_input(uint32_t idx) {
    const uint32_t n = get_arg_val<uint32_t>(idx + 1);
    if (n) {
        const uint32_t addr = get_semaphore(get_arg_val<uint32_t>(idx));
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr), n);
    }
}

inline void signal_next(uint32_t idx, uint32_t amount = 1, uint32_t offset = 0) {
    const uint32_t n = get_arg_val<uint32_t>(idx + 3);
    if (!n) {
        return;
    }
    const uint32_t addr = get_semaphore(get_arg_val<uint32_t>(idx + 2) + offset);
    for (uint32_t k = 0; k < n; ++k) {
        const uint32_t xy = get_arg_val<uint32_t>(idx + 4 + k);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, addr), amount);
    }
    noc_async_atomic_barrier();
}

#ifdef NEMO_GDP_PANELS
// Producers coordinate through semaphore 6. Worker zero counts arrivals,
// then signals the corresponding panel to the next stage. All other
// producers count releases, one per panel. Consumers count monotonically
// and may observe multiple completed panels before starting.
inline uint32_t peer_args(uint32_t idx) { return idx + 4 + get_arg_val<uint32_t>(idx + 3); }

#if defined(NEMO_ROTATE_W1) || defined(NEMO_ROTATE_HELPER) || defined(NEMO_ROLLING_W1)
// Panel p owns one semaphore on worker p. It receives one arrival per
// other writer, plus one predecessor release except on the first panel.
// Writers outside this chain can proceed without waiting for the leader.
template <uint32_t slot = 6>
inline void publish_rotating(uint32_t idx, uint32_t me, uint32_t panel, uint32_t units, bool more) {
    const uint32_t peers = peer_args(idx);
    const uint32_t addr = get_semaphore(slot);
#if defined(NEMO_ROLLING_W1)
    static_assert(slot == 6 && NEMO_ROLLING_W1 == 38);
    constexpr uint32_t span = NEMO_ROLLING_W1;
#elif defined(NEMO_ROLLING_ENTRY) || defined(NEMO_ROLLING_DOWN)
    static_assert(slot == 6 || slot == 7);
    constexpr uint32_t span = 32;
#endif
#if defined(NEMO_ROLLING_ENTRY) || defined(NEMO_ROLLING_DOWN) || defined(NEMO_ROLLING_W1)
    const uint32_t owner = panel % span;
#else
    const uint32_t owner = panel;
#endif
    if (me != owner) {
        const uint32_t xy = get_arg_val<uint32_t>(peers + 2 + owner);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, addr), 1);
        noc_async_atomic_barrier();
        return;
    }
#if defined(NEMO_ROLLING_ENTRY) || defined(NEMO_ROLLING_DOWN) || defined(NEMO_ROLLING_W1)
    // Entry and W2 reuse a leader after 32 panels. W1 does so after 38.
    // W1 n+38 requires entry n+38, hence W2 and all W1 writes for n.
    // Count the peers and preceding leader cumulatively. The very first
    // panel has no predecessor.
    const uint32_t goal = span * (1 + panel / span) - (owner == 0);
    const uint32_t next = (owner + 1) % span;
#else
    const uint32_t count = get_arg_val<uint32_t>(peers + 1);
    const uint32_t goal = count - 1 + (panel != 0);
    const uint32_t next = panel + 1;
#endif
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr), goal);
    signal_next(idx, units);
    if (more) {
        const uint32_t xy = get_arg_val<uint32_t>(peers + 2 + next);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, addr), 1);
        noc_async_atomic_barrier();
    }
}
#endif

// For the streaming W1 writer, panel is the final completed
// 64-row interval and units may count two intervals in one release.
inline void publish_panel(uint32_t idx, uint32_t panel, uint32_t prior = 0, uint32_t units = 1) {
    const uint32_t peers = peer_args(idx);
    const bool leader = get_arg_val<uint32_t>(peers);
    const uint32_t count = get_arg_val<uint32_t>(peers + 1);
    if (count == 0) {
        // Four independent bytes per word. Panels 5-8 use a second word
        // six semaphore slots later. First panel is the high byte.
        signal_next(idx, 1u << (8 * ((8 - panel) % 4)), panel > 4 ? 6 : 0);
        return;
    }
#if defined(NEMO_GDP_STREAM) && defined(NEMO_HELPER_DOWN)
    // Entry and down run concurrently on the same helpers. Give the
    // writer a private leader counter and count from panel 1.
    const uint32_t addr = get_semaphore(7);
#else
    panel += prior;
    const uint32_t addr = get_semaphore(6);
#endif
    auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    if (leader) {
        noc_semaphore_wait_min(flag, panel * (count - 1));
        signal_next(idx, units);
        for (uint32_t i = 1; i < count; ++i) {
            uint32_t xy = get_arg_val<uint32_t>(peers + 2 + i);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, addr), units);
        }
        noc_async_atomic_barrier();
    } else {
        uint32_t xy = get_arg_val<uint32_t>(peers + 2);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, addr), units);
        noc_async_atomic_barrier();
        noc_semaphore_wait_min(flag, panel);
    }
}

inline void await_panel(uint32_t idx, uint32_t panel) {
    uint32_t addr = get_semaphore(get_arg_val<uint32_t>(idx));
    const uint32_t producers = get_arg_val<uint32_t>(idx + 1);
    if (producers > 1) {
        if (panel > 4) {
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr), producers * 0x01010101u);
            addr = get_semaphore(get_arg_val<uint32_t>(idx) + 6);
            panel -= 4;
        }
        // All earlier bytes must be full. Later panels cannot carry into
        // those bytes, even when producers run at different speeds.
        panel = producers * (0x01010101u & (~0u << (8 * (4 - panel))));
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr), panel);
}
#endif
