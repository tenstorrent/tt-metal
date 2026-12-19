// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace pf::pilot_pool {
constexpr uint32_t sample = 8192, shared = sample - TOKENS, page = 8192;
constexpr uint32_t stripes = shared / (READERS * 32);
static_assert(READERS == 16 && WORKERS == READERS * SHARDS && SHARDS == 6 && RANKS == 4);
static_assert(TOKENS == 512 && EPOCH == TOKENS && SAMPLE_THRESHOLD == 4 && QUERIES == 8);
static_assert(stripes == 15 && stripes * page <= 131072 && CHUNK + TOP == sample);

inline uint32_t storage(uint32_t stripe) { return get_read_ptr(CUTOFF) + 131072 + stripe * page; }

inline auto peer(uint32_t shard, uint32_t lane, uint32_t address) {
    const auto xy = get_arg_val<uint32_t>(9 + lane * SHARDS + shard);
    return get_noc_addr(xy >> 16, xy & 65535, address);
}

// One epoch only. Credits 8 and 9 on the loaders are disjoint from
// these two one-shot counters on each of the 96 reader cores.
inline void barrier(uint32_t shard, uint32_t lane, uint32_t sem) {
    const auto address = get_semaphore(sem);
    for (uint32_t i = 1; i < READERS; ++i) {
        noc_semaphore_inc(peer(shard, (i + lane) % READERS, address), 1);
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait(words(address), READERS - 1);
}

#ifdef NEMO_PILOT_TILES
constexpr uint32_t group = 8;
static_assert(group * 2 == READERS && PILOT_SHARED == shared && page <= NOC_MAX_BURST_SIZE);
static_assert(group * 2 * page == 64 * 2048);
inline void issue(uint32_t shard, uint32_t lane, uint32_t index) {
    cb_reserve_back(PILOT_RING, 4 * group);
    const auto dst = get_write_ptr(PILOT_RING);
    const auto src = storage(index / READERS);
    // Use the same page rotation as the row-major pool.
    for (uint32_t j = 0; j < group; ++j) {
        const auto source = (index + j + lane) % READERS;
        noc_async_read_one_packet(peer(shard, source, src), dst + j * page, page);
    }
}
#endif

template <typename Fetch>
inline void run(
    uint32_t id, uint32_t start, uint32_t live, uint32_t end, uint32_t nr, uint32_t* threshold, Fetch fetch) {
    const auto lane = id / SHARDS, shard = id % SHARDS;
#ifdef NEMO_PILOT_TILES
    const bool active = tiled_pilot(start, live);
#else
    const bool active = start >= 262144 && live == TOKENS;
#endif
    const auto origin = active ? pilot_origin(start + TOKENS, shard, sample) : 0;
    if (active) {
        // This interval is inside each of the sixteen original pilots,
        // so even the sparse page table includes every address.
#ifdef NEMO_PILOT_TILES
        // Use all 64 tiles of SORT for a single reservation. Only
        // fifteen pages are loaded and converted. The sixteenth is
        // padding to wrap directly back to the start of the FIFO.
        cb_reserve_back(PILOT_RING, 64);
        const auto raw = get_write_ptr(PILOT_RING);
        for (uint32_t i = 0; i < stripes; ++i) {
            fetch(origin + 32 * (i * READERS + lane), raw + i * page);
        }
        noc_async_read_barrier();
        cb_push_back(PILOT_RING, 64);
        cb_wait_front(PILOT_TABLE, 128);
        cb_pop_front(PILOT_TABLE, 128);
#else
        for (uint32_t i = 0; i < stripes; ++i) {
            fetch(origin + 32 * (i * READERS + lane), storage(i));
        }
        noc_async_read_barrier();
#endif
        barrier(shard, lane, 8);
    }
#ifdef NEMO_PILOT_TILES
    auto read = [&](uint32_t k, bool publish) {
        const auto offset = k - origin;
        if (!active || offset >= shared) {
            if (publish) {
                noc_async_read_barrier();
                cb_push_back(IK_RM, 4);
            } else {
                cb_reserve_back(IK_RM, 4);
                fetch(k, get_write_ptr(IK_RM));
            }
            return;
        }
        const auto index = offset / 32;
        if (index % group) {
            return;
        }
        if (!publish) {
            if (!index) {
                issue(shard, lane, index);
            }
            return;
        }
        noc_async_read_barrier();
        cb_push_back(PILOT_RING, 4 * group);
        // The next eight pages can fill while both movers count this
        // group. Publish first so an odd leading single cannot block
        // the pair spanning the two groups during reserve.
        if (index + group < shared / 32) {
            issue(shard, lane, index + group);
        }
    };
#else
    auto read = [&](uint32_t k, uint32_t dst) {
        const uint32_t offset = k - origin;
        if (!active || offset >= shared) {
            fetch(k, dst);
            return;
        }
        // Permute whole pages within each stripe. All 16 pages
        // contribute to the same unordered histogram. No pilot ID is
        // retained. Rotate each reader to a different source.
        const auto index = offset / 32;
        const auto source = (index + lane) % READERS;
        noc_async_read(peer(shard, source, storage(index / READERS)), dst, page);
    };
#endif
    pilot_bound<1>(id, end, nr, threshold, read);
    // The two 64 KiB pilot halves perform their reductions without
    // touching the upper 128 KiB. No regular IK or candidate write
    // can start until every reader has drained the shared pilot.
    if (active) {
        barrier(shard, lane, 9);
    }
}
}  // namespace pf::pilot_pool
