// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "common.hpp"
#ifdef SHORT_TIMING
#include "ckernel.h"
#include "ckernel_defs.h"
#endif
#ifdef SPLIT_KV
#include "../cache_io.hpp"
#endif

namespace pf {
// A full index tile stays in one physical page whenever its block
// is a multiple of 32. Four contiguous rows per bank on Blackhole.
constexpr bool PACKED_KEYS = NUM_DRAM_BANKS == 8 && get_compile_time_arg_val(5) % 32 == 0;

constexpr uint32_t POS_BYTES = get_compile_time_arg_val(3), TABLE_BYTES = get_compile_time_arg_val(4);
constexpr auto xa = TensorAccessorArgs<11>();
constexpr auto pa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
constexpr auto ta = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
constexpr auto ka = TensorAccessorArgs<ta.next_compile_time_args_offset()>();
constexpr auto ia = TensorAccessorArgs<ka.next_compile_time_args_offset()>();
constexpr auto ya = TensorAccessorArgs<ia.next_compile_time_args_offset()>();

inline auto words(uint32_t addr) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr); }
inline uint32_t valid_rows(uint32_t info) {
#ifdef DYNAMIC_ROWS
    const uint32_t count = words(info)[2];
    return count < TOKENS ? count : TOKENS;
#else
    return TOKENS;
#endif
}

inline void zero(uint32_t p, uint32_t bytes) {
    for (uint32_t z = 0; z < bytes; z += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), p + z, bytes - z < MEM_ZEROS_SIZE ? bytes - z : MEM_ZEROS_SIZE);
    }
}
#ifdef SPLIT_KV
#ifdef RESIDENT_COMPACT
// At most 32768 keys means the 32-key page table ends before byte
// 4096. The rest of that allocation can hold packed K/V pairs.
namespace resident {
constexpr uint32_t offset = 4096, pair_bytes = 1088;
constexpr uint32_t room = (TABLE_BYTES - offset) / pair_bytes;
constexpr uint32_t capacity = WORKERS * (room < 112 ? room : 112);
constexpr uint32_t leading = 2048;
constexpr uint32_t tag = 0x80000000u;
static_assert(WORKERS == 96 && get_compile_time_arg_val(5) % 32 == 0);
static_assert(TABLE_BYTES >= 32768 && capacity > leading);
constexpr uint32_t skip(uint32_t pairs) { return pairs <= capacity ? 0 : pairs - capacity; }
constexpr uint32_t position(uint32_t flat, uint32_t skipped) { return flat < leading ? flat : flat + skipped; }
constexpr uint32_t index(uint32_t pair, uint32_t skipped) {
    return pair < leading ? pair : pair < leading + skipped ? capacity : pair - skipped;
}
inline uint64_t address(uint32_t table, uint32_t flat) {
    const auto xy = get_arg_val<uint32_t>(9 + flat % WORKERS);
    return get_noc_addr(xy >> 16, xy & 65535, table + offset + (flat / WORKERS) * pair_bytes);
}
template <typename Cache>
struct Source {
    const Cache& kv;
    uint32_t table;
    uint64_t get_noc_addr(uint32_t pair) const {
        if (!(pair & (tag >> 1))) {
            return kv.get_noc_addr(pair);
        }
        return address(table, pair ^ (tag >> 1));
    }
};
}  // namespace resident
#endif
#ifdef LOCAL_KV
// One stripe across the 96 workers is contiguous in logical token order.
#ifdef NEMO_HELD_KV
// Hold the first 15360 in the decode workspace. CB52 holds up to
// 12288 recent rows. Only the intervening hole needs direct DRAM reads.
constexpr uint32_t KV_ROWS = 52, KV_PREFIX = 58, RESIDENT_PREFIX = 160 * WORKERS;
constexpr uint32_t RESIDENT = RESIDENT_PREFIX + 128 * WORKERS;
#else
// Place the first 4096 and the most recent 8192 rows in L1.
// At shorter lengths the two ranges join without overlap.
constexpr uint32_t KV_ROWS = 52, RESIDENT_PREFIX = 4096;
#if NEMO_KV_SLOTS == 4
constexpr uint32_t RESIDENT = 96 * WORKERS;
#else
constexpr uint32_t RESIDENT = 128 * WORKERS;
#endif
#endif
static_assert(WORKERS == 96 && TOKENS == 384 && SHARDS == 4 && QUERIES == 4);
constexpr uint32_t skip_rows(uint32_t end) { return end > RESIDENT ? end - RESIDENT : 0; }
constexpr uint32_t staged_token(uint32_t flat, uint32_t skip) { return flat < RESIDENT_PREFIX ? flat : flat + skip; }
constexpr uint32_t staged_index(uint32_t row, uint32_t skip) {
    return row < RESIDENT_PREFIX ? row : row < RESIDENT_PREFIX + skip ? RESIDENT : row - skip;
}
#ifdef NEMO_SPARE_KV
#include "spare_kv.hpp"
#endif
inline uint64_t peer_kv(uint32_t flat) {
    const auto xy = get_arg_val<uint32_t>(9 + flat % WORKERS);
#ifdef NEMO_HELD_KV
    const auto base = flat < RESIDENT_PREFIX ? get_read_ptr(KV_PREFIX) : get_read_ptr(KV_ROWS) - 160u * 1024;
    return get_noc_addr(xy >> 16, xy & 65535, base + flat / WORKERS * 1024);
#else
    return get_noc_addr(xy >> 16, xy & 65535, get_read_ptr(KV_ROWS) + flat / WORKERS * 1024);
#endif
}
#endif
#ifdef SHORT_TIMING
inline uint32_t gather_stamp() {
    return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}
#endif
#ifdef NEMO_DENSE_PAGES
#include "dense_pages.hpp"
#endif

#ifdef NEMO_QUICK_LOCAL
// Keep the full group translation out of the issue loop. This avoids
// spilling the lookup pointers, divisor and current K/V credit state.
template <typename Ptr>
__attribute__((noinline)) void prepare_local(Ptr selected, Ptr low, Ptr route, Ptr peers) {
    const auto base = get_read_ptr(KV_ROWS);
#ifdef NEMO_HELD_KV
    const auto delta = get_read_ptr(KV_PREFIX) - (base - 160u * 1024);
#endif
    auto address = [&](uint32_t row) {
#ifdef NEMO_HELD_KV
        const auto origin = base - 160u * 1024 + (delta & (0u - (row < RESIDENT_PREFIX)));
#else
        const auto origin = base;
#endif
        return origin + row / WORKERS * 1024;
    };
#pragma GCC unroll 8
    for (uint32_t j = 0; j < 16; j += 2) {
        const auto a = selected[j], b = selected[j + 1];
        const auto xy0 = peers[a % WORKERS], xy1 = peers[b % WORKERS];
        low[j] = address(a);
        low[j + 1] = address(b);
        route[j] = xy0;
        route[j + 1] = xy1;
    }
}
#endif

template <uint32_t Half>
inline void gather_half(uint32_t count, uint32_t ids, uint32_t tmp) {
    static_assert(ALL_HEADS && EPOCH == TOKENS && Half < 2);
#ifdef EXPAND_COMPACT
    const auto metadata = get_read_ptr(INFO);
    if (expand_steps(words(metadata)[0], valid_rows(metadata))) {
        constexpr auto queue = Half ? EXPANDED_PEER : DATA;
        const auto valid = length(count);
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const auto bound = pass ? groups(count) * 256 : index_tiles(valid) * 32;
            for (uint32_t k = 0; k < bound; k += 32) {
                const auto first = k + Half * 16;
                const auto n = rows(first, 16, valid);
                cb_reserve_back(queue, 8);
                const auto dst = get_write_ptr(queue) + Half * 8192;
                for (uint32_t j = 0; j < n; ++j) {
                    const auto row = count > TOP ? words(ids)[first + j] : first + j;
                    const auto xy = get_arg_val<uint32_t>(9 + (row / 2) % WORKERS);
                    const auto src = tmp + EXPAND_OFFSET + row / (2 * WORKERS) * 2048 + (row & 1) * 1024;
                    noc_async_read(get_noc_addr(xy >> 16, xy & 65535, src + pass * 512), dst + j * 512, 512);
                }
                zero(dst + n * 512, (16 - n) * 512);
                noc_async_read_barrier();
                cb_push_back(queue, 8);
            }
        }
        return;
    }
#endif
#ifdef BFP8_CACHE
    constexpr auto input = Half ? SECOND_DATA : 47;
#else
    constexpr auto input = Half ? SECOND_DATA : DATA;
#endif
    constexpr auto block = get_compile_time_arg_val(5);
#ifdef NEMO_COLD_SEGMENTS
    static_assert(block == cold::block);
    const auto table = words(tmp + 8192) + cold::pages(get_arg_val<uint32_t>(0));
#else
    const auto table = words(tmp + 8192);
#endif
    auto physical = words(tmp + Half * 4096);
#ifdef NEMO_KV_PHASE
    const auto kv = packed_kv::BankOrder{TensorAccessor(ka, get_arg_val<uint32_t>(4), packed_kv::bytes)};
#else
    const auto kv = TensorAccessor(ka, get_arg_val<uint32_t>(4), packed_kv::bytes);
#endif
    const auto valid = length(count);
#ifdef RESIDENT_COMPACT
    const auto info = get_read_ptr(INFO);
    const auto end = words(info)[0] + valid_rows(info);
    const auto skip = resident::skip((end + 1) / 2);
    const resident::Source<decltype(kv)> source{kv, tmp + 8192};
#elif defined(BFP8_CACHE)
    const auto& source = kv;
#endif
#ifdef LOCAL_KV
    const auto info = get_read_ptr(INFO);
#ifdef NEMO_DENSE_PAGES
    if (grouped_dense(words(info)[0], valid_rows(info))) {
        dense_page::gather<Half>(count);
        return;
    }
#endif
    const auto skip = skip_rows(words(info)[0] + valid_rows(info));
#ifdef NEMO_SPARE_KV
    if (spare_kv::active(skip)) {
        // One arrival per helper. Both movers can observe the same
        // count without resetting it, even if their gathers start apart.
        noc_semaphore_wait(words(get_semaphore(spare_kv::ready)), spare_kv::peers);
        invalidate_l1_cache();
    }
#endif
    // TEMP has 8 KiB for low address words, the page table, then
    // 8 KiB for high words. Each data mover owns half of each array.
    constexpr auto high_offset = 8192 + ((TABLE_BYTES + 2047) & ~2047u);
    auto high = words(tmp + high_offset + Half * 4096);
#endif
#if defined(SHORT_TIMING) && !defined(BFP8_CACHE)
    constexpr bool measure = Half == 1;
    const auto begin = measure ? gather_stamp() : 0;
    uint32_t credit[2] = {}, issue = 0, barrier = 0, key_end = 0;
#endif
#ifdef NEMO_QUICK_LOCAL
    // A full top-k inside the contiguous local range has no tail and
    // needs neither skipped-row remapping nor a page table lookup.
    // Cache this mover's NoC coordinate words once. INFO[0,256) holds
    // metadata, and scan timing starts at byte 1024. BRISC writes its
    // own gather timing at byte 256 after consuming its table.
    static_assert(TOP == 2048 && LOCAL_ROWS == 1 && WORKERS == 96 && POS_BYTES <= 256);
    auto peers = words(info + (Half ? 256 : 640));
    const bool all_local = !skip && count > TOP;
    if (all_local) {
        for (uint32_t i = 0; i < WORKERS; ++i) {
            const auto xy = get_arg_val<uint32_t>(9 + i);
            peers[i] = get_noc_addr(xy >> 16, xy & 65535, 0) >> 32;
        }
    }
#endif
#ifdef NEMO_PIPE_KV
    // Translate the first 16 addresses per mover before issuing K.
    // The remaining groups can be translated while reads are in flight.
    auto prepare = [&](uint32_t k) {
#ifdef NEMO_QUICK_LOCAL
        if (all_local) {
            prepare_local(words(ids) + k + Half * 16, physical + k / 2, high + k / 2, peers);
            return;
        }
#endif
#else
    for (uint32_t k = 0; k < valid; k += 32) {
#endif
        const auto first = k + Half * 16;
        const auto n = rows(first, 16, valid);
        for (uint32_t j = 0; j < n; ++j) {
            const auto row = count > TOP ? words(ids)[first + j] : first + j;
#ifdef LOCAL_KV
            const auto flat = staged_index(row, skip);
#ifdef NEMO_SPARE_KV
            uint64_t src;
            if (flat < RESIDENT) {
                src = peer_kv(flat);
            } else {
                const auto extra = spare_kv::index(row, skip);
                src = extra < spare_kv::capacity ? spare_kv::source(info, extra)
                                                 : kv.get_noc_addr(table[row / block] * block + row % block);
            }
#else
            const auto src =
                flat < RESIDENT ? peer_kv(flat) : kv.get_noc_addr(table[row / block] * block + row % block);
#endif
            physical[k / 2 + j] = static_cast<uint32_t>(src);
            high[k / 2 + j] = src >> 32;
#elif defined(RESIDENT_COMPACT)
            const auto flat = end <= 32768 ? resident::index(row / 2, skip) : resident::capacity;
            physical[k / 2 + j] = flat < resident::capacity ? (resident::tag | flat * 2 | (row & 1))
                                                            : table[row / block] * block + row % block;
#else
        physical[k / 2 + j] = table[row / block] * block + row % block;
#endif
        }
#ifdef NEMO_PIPE_KV
    };
    prepare(0);
#else
    }
#endif
#ifdef NEMO_KV_SLOTS
    // Each worker gathers one query. CB12 and CB36 alias, but use
    // independent credits. NCRISC and BRISC each own half of every
    // slot on separate networks. Carry the slot index across K and V.
    static_assert(QUERIES == SHARDS && LOCAL_ROWS == 1 && EPOCH == TOKENS);
    constexpr uint32_t slots = NEMO_KV_SLOTS;
    static_assert(slots == 2 || slots == 4);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    const auto base = get_write_ptr(input) + Half * 8192;
    uint32_t slot = 0;
#endif
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const auto bound = pass ? groups(count) * 256 : index_tiles(valid) * 32;
#ifdef NEMO_KV_SLOTS
        uint32_t pending = 0;
        auto publish = [&]() {
            noc_async_read_barrier_with_trid(pending);
            cb_push_back(input, 8);
        };
#endif
        for (uint32_t k = 0; k < bound; k += 32) {
            const auto n = rows(k + Half * 16, 16, valid);
            // Two independent credit queues address the same pair of
            // tilesets. Each producer writes only half of every set.
#ifdef BFP8_CACHE
            packed_kv::gather<256, 16, input>(source, [&](uint32_t j) { return physical[k / 2 + j]; }, n, pass);
#else
#ifdef SHORT_TIMING
            const auto start = measure ? gather_stamp() : 0;
#endif
#ifdef NEMO_KV_SLOTS
            // Request one page ahead, counting the previously issued
            // but not yet visible page against the queue capacity.
            cb_reserve_back(input, pending ? 16 : 8);
            noc_async_read_set_trid(slot + 1);
            const auto dst = base + slot * 16384;
#else
            cb_reserve_back(input, 8);
            const auto dst = get_write_ptr(input) + Half * 8192;
#endif
#ifdef SHORT_TIMING
            const auto ready = measure ? gather_stamp() : 0;
#endif
            for (uint32_t j = 0; j < n; ++j) {
#ifdef LOCAL_KV
                const uint64_t src = physical[k / 2 + j] | (uint64_t(high[k / 2 + j]) << 32);
#else
                const auto src = kv.get_noc_addr(physical[k / 2 + j]);
#endif
#ifdef NEMO_KV_SLOTS
                noc_async_read_one_packet(src + pass * 512, dst + j * 512, 512);
#else
                noc_async_read(src + pass * 512, dst + j * 512, 512);
#endif
            }
            zero(dst + n * 512, (16 - n) * 512);
#ifdef NEMO_PIPE_KV
            if (!pass && k + 32 < valid) {
                prepare(k + 32);
            }
#endif
#ifdef SHORT_TIMING
            const auto sent = measure ? gather_stamp() : 0;
#endif
#ifdef NEMO_KV_SLOTS
            noc_async_read_set_trid(0);
            if (pending) {
                publish();
            }
            pending = slot + 1;
            slot = (slot + 1) % slots;
            if (k + 32 == bound) {
                publish();
            }
#else
            noc_async_read_barrier();
#endif
#ifdef SHORT_TIMING
            if constexpr (measure) {
                credit[pass] += ready - start;
                issue += sent - ready;
                barrier += gather_stamp() - sent;
            }
#endif
#ifndef NEMO_KV_SLOTS
            cb_push_back(input, 8);
#endif
#endif
        }
#if defined(SHORT_TIMING) && !defined(BFP8_CACHE)
        if (measure && !pass) {
            key_end = gather_stamp();
        }
#endif
    }
#if defined(SHORT_TIMING) && !defined(BFP8_CACHE)
    if constexpr (measure) {
        auto record = words(get_read_ptr(INFO) + 256);
        record[0] = credit[0];
        record[1] = credit[1];
        record[2] = issue;
        record[3] = barrier;
        record[4] = key_end - begin;
    }
#endif
}
#endif
}  // namespace pf
