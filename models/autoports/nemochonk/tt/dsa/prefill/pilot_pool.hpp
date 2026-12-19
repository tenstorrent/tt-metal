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

template <typename Fetch>
inline void run(
    uint32_t id, uint32_t start, uint32_t live, uint32_t end, uint32_t nr, uint32_t* threshold, Fetch fetch) {
    const auto lane = id / SHARDS, shard = id % SHARDS;
    const bool active = start >= 262144 && live == TOKENS;
    const auto origin = active ? pilot_origin(start + TOKENS, shard, sample) : 0;
    if (active) {
        // This interval is inside each of the sixteen original pilots,
        // so even the sparse page table includes every address.
        for (uint32_t i = 0; i < stripes; ++i) {
            fetch(origin + 32 * (i * READERS + lane), storage(i));
        }
        noc_async_read_barrier();
        barrier(shard, lane, 8);
    }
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
    pilot_bound<1>(id, end, nr, threshold, read);
    // The two 64 KiB pilot halves perform their reductions without
    // touching the upper 128 KiB. No regular IK or candidate write
    // can start until every reader has drained the shared pilot.
    if (active) {
        barrier(shard, lane, 9);
    }
}
}  // namespace pf::pilot_pool
