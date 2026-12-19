// SPDX-License-Identifier: Apache-2.0
#include "io.hpp"
#ifdef NEMO_SPLIT_FEED
#include "split_feed.hpp"
#endif
#ifdef DSA_TAIL_SIX
#include "overlay/weight.hpp"
#endif

// Feed one compute kernel on the loader. Every query group on this shard
// consumes those same tiles in the original bank order.
void kernel_main() {
    using namespace pf;
    static_assert(PACKED_KEYS && SHARDS == 6 && READERS == 16);
    constexpr uint32_t block = get_compile_time_arg_val(5);
    const auto shard = get_arg_val<uint32_t>(0);
    const auto ik = TensorAccessor(ia, get_arg_val<uint32_t>(3), 256);
    const auto offset = get_arg_val<uint32_t>(4);
    const auto meta = get_write_ptr(INFO);
    const auto pt = get_write_ptr(TEMP) + 8192;
    // BRISC adjusts the active row count and reads the table before
    // publishing. Even a zero-count dispatch signals this semaphore.
#ifdef DSA_TAIL_SIX
    // With no shared keys BRISC can already be at the second phase.
    noc_semaphore_wait_min(words(get_semaphore(METADATA_READY)), 1);
#else
    noc_semaphore_wait(words(get_semaphore(METADATA_READY)), 1);
#endif
    invalidate_l1_cache();
    const auto start = words(meta)[0] + offset;
#ifdef NEMO_SPLIT_FEED
    const split_feed::PrimaryStream stream(shard, shared_stream(start, valid_rows(meta), shard));
#else
    const auto stream = shared_stream(start, valid_rows(meta), shard);
#endif
#ifdef NEMO_FEED_AHEAD
    // SOURCE_RM has 48 tiles. Three slots of four pages let TRISC
    // tilize one while the two other slots receive tagged reads.
    static_assert(RING_PAIRS == 3 && ia.is_dram && !ia.is_sharded);
    constexpr uint32_t step = 128, tiles = step / 8;
    uint64_t bank_base[8];
    for (uint32_t j = 0; j < 8; ++j) {
        bank_base[j] = ik.get_noc_addr((shard + j) & 7);
    }
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    uint32_t previous = 0;
    for (uint32_t pair = 0; pair < stream.size(); pair += step) {
        const auto left = stream.size() - pair;
        const auto n = left < step ? left : step;
        // The one pending slot is still invisible to the consumer.
        // A final partial slot only occurs in the last iteration.
        cb_reserve_back(SOURCE_RM, (previous ? tiles : 0) + n / 8);
        auto dst = get_write_ptr(SOURCE_RM);
        if (previous) {
            dst += tiles * 2048;
            if (!(pair % (3 * step))) {
                dst -= 3 * tiles * 2048;
            }
        }
        const auto tag = 1 + (pair / step) % 2;
        noc_async_read_set_trid(tag);
        for (uint32_t page = 0; page < n / 32; ++page) {
            const auto logical = stream.logical(pair + page * 32);
            const auto index = words(pt)[logical / block] * block + logical % block;
            // PACKED_KEYS guarantees a multiple of 32 interleaved
            // rows. Each group of eight advances every bank by 256 B.
            for (uint32_t j = 0; j < 8; ++j) {
                const auto bank = (shard + j) & 7;
                noc_async_read_one_packet(bank_base[j] + index * 32, dst + page * 8192 + bank * 1024, 1024);
            }
        }
        noc_async_read_set_trid(0);
        if (previous) {
            noc_async_read_barrier_with_trid(previous);
            cb_push_back(SOURCE_RM, tiles);
        }
        previous = tag;
        if (left <= step) {
            noc_async_read_barrier_with_trid(tag);
            cb_push_back(SOURCE_RM, n / 8);
        }
    }
#else
#ifdef RING_PAIRS
    constexpr uint32_t step = 64 * RING_PAIRS;
#else
    constexpr uint32_t step = 64;
#endif
    for (uint32_t pair = 0; pair < stream.size(); pair += step) {
#ifdef RING_PAIRS
        const auto n = stream.size() - pair < step ? stream.size() - pair : step;
#else
        constexpr uint32_t n = step;
#endif
        cb_reserve_back(SOURCE_RM, n / 8);
        const auto dst = get_write_ptr(SOURCE_RM);
        for (uint32_t page = 0; page < n / 32; ++page) {
            const auto logical = stream.logical(pair + page * 32);
            const auto index = words(pt)[logical / block] * block + logical % block;
            for (uint32_t j = 0; j < 8; ++j) {
                const auto bank = (j + shard) & 7;
                noc_async_read(ik.get_noc_addr(index + bank), dst + page * 8192 + bank * 1024, 1024);
            }
        }
        noc_async_read_barrier();
        cb_push_back(SOURCE_RM, n / 8);
    }
#endif
#ifdef DSA_TAIL_SIX
    noc_semaphore_wait(words(get_semaphore(METADATA_READY)), 2);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    side::read_pass<288, 128, 8, 49>(get_write_ptr(49), 6 + 3 * get_arg_val<uint32_t>(5) + READERS + 1);
#endif
}
