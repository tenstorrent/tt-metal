// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "sample_math.hpp"

#if defined(NEAR_PEAK) && (!defined(FUSE_HISTOGRAM) || defined(SHARD_VOCAB))
#error "Near-peak selection requires one full row per rank and fused weights"
#endif

#if defined(COUNT_KEYS) && (!defined(FUSE_HISTOGRAM) || defined(SHARD_VOCAB) || defined(ROW_LUT) || defined(NEAR_PEAK))
#error "Counted thresholds need one full row per rank and the general radix fallback"
#endif

namespace cascade_sample {
#ifdef SHARD_VOCAB
constexpr uint32_t N = 512;
#else
constexpr uint32_t N = 2048;
#endif
struct alignas(32) Packet {
    uint64_t mass;
    uint64_t tied;
    uint32_t count;
    uint32_t token;
    uint32_t key;
    uint32_t owner;
};
struct alignas(32) Scratch {
    Packet here, result, peers[64];
#ifdef SAMPLE_GROUPS
    uint32_t group_max[N / 16];
#endif
    uint64_t hist[64], merged[64][64];
    uint64_t weight[N];
    uint32_t keys[N];
    uint32_t lut[4096];
    uint32_t params[16][4], meta[32], ids[16];
    uint32_t tiles[16 * 512];
#ifdef ROW_LUT
    uint64_t common[2560];
#elif defined(COUNT_KEYS)
    uint16_t counts[4096];
#endif
#ifdef SAMPLE_PROFILE
    uint32_t timing[32];
#endif
#if defined(SHARD_VOCAB) && (BATCH_SIZE > 2 || defined(BOUND_SUM))
    uint32_t sequence;
#endif
};
static_assert(sizeof(Scratch) <= 128 * 1024);
static_assert(__builtin_offsetof(Scratch, hist) % 32 == 0);
static_assert(__builtin_offsetof(Scratch, merged) % 32 == 0);
static_assert(__builtin_offsetof(Scratch, params) % 32 == 0);
static_assert(__builtin_offsetof(Scratch, ids) % 32 == 0);
static_assert(__builtin_offsetof(Scratch, tiles) % 32 == 0);

// A face row stays contiguous in sharded and dense input. Cache its
// maximum during argmax. Later scans can discard the whole row as soon
// as its maximum falls strictly below the current cutoff.
#ifdef SAMPLE_GROUPS
constexpr uint32_t span = 16;
#else
constexpr uint32_t span = N;
#endif

inline bool below(volatile Scratch* s, uint32_t block, uint32_t key) {
#ifdef SAMPLE_GROUPS
    return s->group_max[block / span] < key;
#else
    return false;
#endif
}

inline uint32_t x(uint32_t i) { return get_arg_val<uint32_t>(8 + i % 8) & 255; }
inline uint32_t y(uint32_t i) { return get_arg_val<uint32_t>(8 + i / 8) >> 8; }
inline uint64_t peer(uint32_t i, uint32_t offset) { return get_noc_addr(x(i), y(i), offset); }
inline uint64_t multicast(uint32_t offset) {
    return noc_index ? get_noc_multicast_addr(x(63), y(63), x(0), y(0), offset)
                     : get_noc_multicast_addr(x(0), y(0), x(63), y(63), offset);
}
inline uint32_t addr(const volatile void* p) { return reinterpret_cast<uint32_t>(p); }

inline void mark(volatile Scratch* s, uint32_t stage) {
#ifdef SAMPLE_PROFILE
    s->timing[stage] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
}

#ifdef SAMPLE_COMPANION
constexpr uint32_t lane = 1;
#else
constexpr uint32_t lane = 0;
#endif
inline void barrier(uint32_t core) {
    noc_async_write_barrier();
    auto* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(lane * 2));
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(lane * 2 + 1));
    if (!core) {
        noc_semaphore_wait(count, 63);
        noc_semaphore_set(count, 0);
        noc_semaphore_set(ready, 1);
        noc_semaphore_set_multicast(get_semaphore(lane * 2 + 1), multicast(get_semaphore(lane * 2 + 1)), 63);
        noc_async_write_barrier();
    } else {
        noc_semaphore_inc(peer(0, get_semaphore(lane * 2)), 1);
        noc_semaphore_wait(ready, 1);
        noc_semaphore_set(ready, 0);
    }
}

inline void send_root(uint32_t core, volatile Scratch* s) {
    noc_async_write(addr(&s->here), peer(0, addr(&s->peers[core])), sizeof(Packet));
    barrier(core);
}
inline void broadcast(uint32_t core, volatile Scratch* s) {
    if (!core) {
        noc_async_write_multicast(addr(&s->result), multicast(addr(&s->result)), sizeof(Packet), 63);
    }
    barrier(core);
}

#ifdef SHARD_VOCAB
#include "sample_shard.hpp"
#endif

inline void relay(uint32_t core, volatile Scratch* s) {
    // Each worker reads 16 full tiles to amortize DRAM page access and
    // extracts only active face rows for its assigned 512 local tokens.
    const InterleavedAddrGen<true> logits = {.bank_base_address = get_arg_val<uint32_t>(1), .page_size = 2048};
    for (uint32_t i = 0; i < 16; ++i) {
        noc_async_read_page(core * 16 + i, logits, addr(&s->tiles[i * 512]));
    }
    noc_async_read_barrier();
#ifndef SHARD_VOCAB
    const uint32_t helper = get_arg_val<uint32_t>(16 + core / 32);
    for (uint32_t b = 0; b < BATCH_SIZE; ++b) {
        uint32_t offset = get_write_ptr(0) + ((b * 32) + (core % 32)) * 1024;
        for (uint32_t i = 0; i < 32; ++i) {
            noc_async_write(
                addr(&s->tiles[(i / 2) * 512 + (i % 2) * 128 + b * 8]),
                get_noc_addr(helper & 255, helper >> 8, offset + i * 32),
                32);
        }
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(helper & 255, helper >> 8, get_semaphore(2)), 1);
#endif
}

#ifdef ROW_LUT
static_assert(__builtin_offsetof(Scratch, common) % 32 == 0);
// BF16 logits with 1/16 <= abs(x) < 64 have ordered key bits [14:0]
// in [0x3d80, 0x4280) for either sign. Divide these 2560 values among
// the eight workers in each physical row. Both RISCs use separate CBs.
inline void share_weights(uint32_t core, volatile Scratch* s, int32_t max_q, uint32_t scale) {
    const uint32_t col = core & 7;
    const uint32_t base = col * 320;
    const uint32_t first = 0x3d80 + (col % 4) * 320 + ((col >> 2) << 15);
    for (uint32_t i = 0; i < 320; ++i) {
        s->common[base + i] = weight(first + i, max_q, scale, s->lut);
    }
    const uint32_t address = addr(&s->common[base]);
    const uint32_t row = y(core);
    const uint64_t peers = noc_index ? get_noc_multicast_addr(x(7), row, x(0), row, address)
                                     : get_noc_multicast_addr(x(0), row, x(7), row, address);
    noc_async_write_multicast(address, peers, 320 * sizeof(uint64_t), 7);
    barrier(core);
}
#endif

#ifdef COUNT_KEYS
#include "sample_counts.hpp"
#endif
#ifdef BOUND_SUM
#include "sample_bound.hpp"
#endif

inline void row_sample(uint32_t core, uint32_t row, volatile Scratch* s, const volatile uint16_t* data) {
#ifdef SHARD_VOCAB
    const uint32_t rank = get_arg_val<uint32_t>(18);
    const uint32_t offset = rank * 32768;
    uint32_t selected_rank = 0;
    // BRISC reads each logit tile once. Both lanes can address the
    // primary tile array after the local launch handshake.
    const uint32_t source_row = (s->meta[0] >> 16) == 1 ? s->meta[0] & 31 : row;
    const auto* primary = lane ? reinterpret_cast<volatile tt_l1_ptr Scratch*>(get_write_ptr(1)) : s;
    const auto* raw = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(primary->tiles) + (source_row >> 4) * 512 +
                      (source_row & 15) * 16;
#else
    constexpr uint32_t offset = 0;
#endif
    mark(s, 3);
    uint32_t best = 0, token = 0;
    for (uint32_t block = 0; block < N; block += span) {
        uint32_t peak = 0, position = 0;
        for (uint32_t i = block; i < block + span; ++i) {
#ifdef SHARD_VOCAB
            const uint32_t key = ordered(raw[(i >> 5) * 1024 + ((i >> 4) & 1) * 256 + (i & 15)]);
#else
            const uint32_t key = ordered(data[i]);
#endif
            s->keys[i] = key;
            if (key > peak) {
                peak = key;
                position = i;
            }
        }
#ifdef SAMPLE_GROUPS
        s->group_max[block / span] = peak;
#endif
        if (peak > best) {
            best = peak;
            token = position;
        }
    }
    mark(s, 4);
    s->here.key = best;
    s->here.token = offset + core * N + token;
    send_root(core, s);
    if (!core) {
        uint32_t peak = 0;
        for (uint32_t i = 0; i < 64; ++i) {
            if (s->peers[i].key > peak) {
                peak = s->peers[i].key;
                s->result.token = s->peers[i].token;
            }
        }
        s->result.key = peak;
#ifdef SHARD_VOCAB
        reduce_max(s);
#endif
    }
    broadcast(core, s);
    mark(s, 5);
    const uint32_t scale = s->params[row][0];
    const uint32_t p = s->params[row][1];
    if (!scale) {
        if (!core) {
            s->ids[row] = s->result.token;
        }
        return;
    }
    const int32_t max_q = q16(s->result.key);
#ifdef BOUND_SUM
    if (certify_peak(core, s, best, max_q, scale, p)) {
        if (!core) {
            s->ids[row] = s->result.token;
        }
        return;
    }
#endif
#ifdef ROW_LUT
    share_weights(core, s, max_q, scale);
    const uint64_t zero = weight(32768, max_q, scale, s->lut);
#endif
    const auto score = [&](uint32_t key) -> uint64_t {
#ifdef ROW_LUT
        const uint32_t index = (key & 32767) - 0x3d80;
        if (index < 1280) {
            return s->common[index + (key >> 15) * 1280];
        }
        if (key == 32768) {
            return zero;
        }
#endif
        return weight(key, max_q, scale, s->lut);
    };
#ifndef FUSE_HISTOGRAM
    for (uint32_t i = 0; i < N; ++i) {
        s->weight[i] = score(s->keys[i]);
    }

#endif
    mark(s, 6);
    // Find the nucleus boundary in three radix passes (6,5,5). Every worker
    // owns one histogram column and independently sums it over all 64 ranges.
    uint32_t prefix = 0, mask = 0;
    uint64_t need = 0;
    uint64_t mass = 0;
    uint32_t ties = 0;
#ifdef NEAR_PEAK
    // First try exact bins for the peak and the 62 preceding BF16
    // keys. Bin zero holds all remaining mass, in its correct order
    // below bin 1. If it contains the boundary, repeat the ordinary
    // three radix passes on all keys using the cached Q40 weights.
    const uint32_t base = s->result.key > 63 ? s->result.key - 63 : 0;
    bool near_peak = true;
#endif
#ifdef COUNT_KEYS
    const uint32_t peak_key = s->result.key;
    counted_threshold(core, s, max_q, scale, p);
    if (s->result.key == 65536) {
        if (!core) {
            s->ids[row] = s->result.token;
        }
        return;
    }
    const bool counted = s->result.key != 0;
    if (counted) {
        prefix = s->result.key;
        need = s->result.mass;
#ifdef SAMPLE_PROFILE
        for (uint32_t i = 7; i <= 18; ++i) {
            mark(s, i);
        }
#endif
    }
#else
    constexpr bool counted = false;
#endif
    for (uint32_t pass = counted ? 3 : 0; pass < 3;) {
        const uint32_t shift = 10 - pass * 5;
        const uint32_t bins = pass == 0 ? 64 : 32;
        for (uint32_t i = 0; i < bins; ++i) {
            s->hist[i] = 0;
        }
#ifdef FUSE_HISTOGRAM
#ifdef NEAR_PEAK
        if (near_peak) {
#else
        if (!pass) {
#endif
            for (uint32_t i = 0; i < N; ++i) {
                const uint32_t key = s->keys[i];
                const uint64_t w = score(key);
                s->weight[i] = w;
#ifdef NEAR_PEAK
                s->hist[key > base ? key - base : 0] += w;
#else
                s->hist[key >> 10] += w;
#endif
            }
        } else
#endif
        {
            for (uint32_t block = 0; block < N; block += span) {
                if (below(s, block, prefix)) {
                    continue;
                }
                for (uint32_t i = block; i < block + span; ++i) {
                    uint32_t key = s->keys[i];
                    if ((key & mask) == prefix) {
                        const uint32_t bin = (key >> shift) & (bins - 1);
                        s->hist[bin] += s->weight[i];
                    }
                }
            }
        }
        mark(s, 7 + pass * 4);
#ifdef SCATTER_BINS
        // Each column has exactly one consumer. Rotate the issue order and
        // preserve the low address bits on both ends of each 8-byte write.
        for (uint32_t i = 0; i < bins; ++i) {
            const uint32_t bin = (i + core) & (bins - 1);
            noc_async_write(addr(&s->hist[bin]), peer(bin, addr(&s->merged[core][bin])), 8);
        }
#else
        noc_async_write_multicast_loopback_src(addr(s->hist), multicast(addr(s->merged[core])), bins * 8, 64);
#endif
        barrier(core);
        mark(s, 8 + pass * 4);
        uint64_t local = 0;
        if (core < bins) {
            for (uint32_t i = 0; i < 64; ++i) {
                local += s->merged[i][core];
            }
        }
        s->here.mass = local;
        send_root(core, s);
        mark(s, 9 + pass * 4);
        if (!core) {
#ifdef SHARD_VOCAB
            reduce_histogram(pass, bins, s);
#endif
            if (!pass) {
                uint64_t total = 0;
                for (uint32_t i = 0; i < 64; ++i) {
                    total += s->peers[i].mass;
                }
                need = threshold(total, p);
            }
#ifdef FAST_PEAK
            // Every maximum has exactly one unit of Q40 mass. When that
            // covers the entire nucleus, stable truncation always keeps the
            // first maximum ID selected above. No mutable RNG state to skip.
            if (!pass && need <= (uint64_t(1) << 40)) {
                s->result.key = 65536;  // outside all BF16 sort keys
#if defined(SHARD_VOCAB) && BATCH_SIZE <= 2 && !defined(BOUND_SUM)
                command_sender(3, 64);
#endif
            } else
#endif
            {
                for (uint32_t i = bins; i > 0; --i) {
                    const uint64_t mass = s->peers[i - 1].mass;
                    if (mass >= need) {
                        s->result.key = prefix | ((i - 1) << shift);
                        break;
                    }
                    need -= mass;
                }
            }
        }
        broadcast(core, s);
        mark(s, 10 + pass * 4);
#ifdef FAST_PEAK
        if (s->result.key == 65536) {
            if (!core) {
                s->ids[row] = s->result.token;
            }
            return;
        }
#endif
#ifdef NEAR_PEAK
        if (near_peak) {
            const uint32_t bin = s->result.key >> 10;
            if (!bin) {
                near_peak = false;
                continue;
            }
            prefix = base + bin;
            // Owner-only rows leave each local histogram intact. The
            // selected bin has strictly positive global mass. Divide
            // its local mass by one Q40 weight to recover the exact
            // local tie count without rescanning all 2,048 entries.
            for (uint32_t i = bin + 1; i < bins; ++i) {
                mass += s->hist[i];
            }
            const uint64_t tied = s->hist[bin];
            if (tied) {
                const uint64_t w = score(prefix);
                for (uint32_t bit = N; bit; bit >>= 1) {
                    if (uint64_t(ties | bit) * w <= tied) {
                        ties |= bit;
                    }
                }
            }
#ifdef SAMPLE_PROFILE
            for (uint32_t i = 11; i <= 18; ++i) {
                mark(s, i);
            }
#endif
            break;
        }
#endif
        prefix = s->result.key;
        mask |= (bins - 1) << shift;
        ++pass;
    }
#ifdef NEAR_PEAK
    if (!near_peak)
#endif
    {
        for (uint32_t block = 0; block < N; block += span) {
            if (below(s, block, prefix)) {
                continue;
            }
            for (uint32_t i = block; i < block + span; ++i) {
                uint32_t key = s->keys[i];
#ifdef COUNT_KEYS
                if (counted && key >= prefix) {
                    s->weight[i] = key == peak_key ? (uint64_t(1) << 40) : score(key);
                }
#endif
                if (key > prefix) {
                    mass += s->weight[i];
                }
                if (key == prefix) {
                    ++ties;
                }
            }
        }
    }
    mark(s, 19);
    s->here.mass = mass;
    s->here.count = ties;
    send_root(core, s);
    mark(s, 20);
    if (!core) {
        const uint64_t w = weight(prefix, max_q, scale, s->lut);
        // Keep the smallest number of tied IDs that covers the remaining mass.
        uint32_t take = 0;
        for (uint32_t bit = 1u << 17; bit; bit >>= 1) {
            if (uint64_t(take + bit) * w < need) {
                take += bit;
            }
        }
        ++take;
        const uint32_t random = draw(s->params[row][2], s->params[row][3], s->meta[2 * row + 1]);
#ifdef SHARD_VOCAB
        uint64_t target;
        selected_rank = rank_draw(s, w, take, random, target);
        s->result.owner = 64;
        if (rank == selected_rank) {
#endif
            uint64_t total = 0;
            for (uint32_t i = 0; i < 64; ++i) {
                uint32_t n = s->peers[i].count;
                if (n > take) {
                    n = take;
                }
                take -= n;
                s->peers[i].count = n;
                s->peers[i].mass += n * w;
                total += s->peers[i].mass;
            }
#ifndef SHARD_VOCAB
            uint64_t target = fraction(total, random);
#endif
            for (uint32_t i = 0; i < 64; ++i) {
                if (target < s->peers[i].mass) {
                    s->result.owner = i;
                    s->result.mass = target;
                    s->result.count = s->peers[i].count;
                    break;
                }
                target -= s->peers[i].mass;
            }
#ifdef SHARD_VOCAB
        }
#endif
    }
    broadcast(core, s);
    mark(s, 21);
    if (core == s->result.owner) {
        uint64_t draw_mass = s->result.mass;
        uint32_t take = s->result.count;
        bool found = false;
        for (uint32_t block = 0; block < N; block += span) {
            if (below(s, block, prefix)) {
                continue;
            }
            for (uint32_t i = block; i < block + span; ++i) {
                uint32_t key = s->keys[i];
                if (key < prefix || (key == prefix && !take)) {
                    continue;
                }
                if (key == prefix) {
                    --take;
                }
                if (draw_mass < s->weight[i]) {
                    s->here.token = offset + core * N + i;
                    noc_async_write(addr(&s->here), peer(0, addr(&s->result)), sizeof(Packet));
                    found = true;
                    break;
                }
                draw_mass -= s->weight[i];
            }
            if (found) {
                break;
            }
        }
    }
    barrier(core);
    mark(s, 22);
    if (!core) {
#ifdef SHARD_VOCAB
        const uint32_t base = exchange(5, &s->result, sizeof(Packet));
        s->ids[row] = reinterpret_cast<volatile tt_l1_ptr Packet*>(base + 512 * selected_rank)->token;
#else
        s->ids[row] = s->result.token;
#endif
    }
}
}  // namespace cascade_sample

void kernel_main() {
    using namespace cascade_sample;
    uint32_t core = get_arg_val<uint32_t>(0);
    // The helpers use CB0 for the incoming logits. On a worker it is
    // unused and large enough at B16 for a private NCRISC scratch page.
#ifdef PARALLEL_ROWS
#ifdef SHARD_VOCAB
    static_assert(BATCH_SIZE % 2 == 0 && BATCH_SIZE <= 8 && sizeof(Scratch) <= 128 * 1024);
#else
    static_assert(BATCH_SIZE == 6 || BATCH_SIZE == 8 || BATCH_SIZE == 16);
    static_assert(sizeof(Scratch) <= 32 * 1024 * BATCH_SIZE);
#endif
    auto* launch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    auto* finished = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
#endif
    auto* s = reinterpret_cast<volatile tt_l1_ptr Scratch*>(get_write_ptr(1 - lane));
    mark(s, 0);
    if constexpr (!lane) {
        relay(core, s);
    }
    mark(s, 1);
    const InterleavedAddrGen<true> ids = {.bank_base_address = get_arg_val<uint32_t>(2), .page_size = 64};
    const InterleavedAddrGen<true> meta = {.bank_base_address = get_arg_val<uint32_t>(3), .page_size = 128};
    const InterleavedAddrGen<true> params = {.bank_base_address = get_arg_val<uint32_t>(4), .page_size = 256};
    const InterleavedAddrGen<true> lut = {.bank_base_address = get_arg_val<uint32_t>(5), .page_size = 16384};
    noc_async_read_page(0, meta, addr(s->meta));
    noc_async_read_page(0, params, addr(s->params));
#ifdef BANK_LUT
    noc_async_read_page(core % 8, lut, addr(s->lut));
#else
    noc_async_read_page(0, lut, addr(s->lut));
#endif
    noc_async_read_barrier();
#ifdef SHARD_VOCAB
    // 0x10000 | row is outside the valid decode slot range. Prefill carries
    // its own draw parameters in unused slots so a resident decode group
    // can resume after the prompt with its original parameters intact.
    if ((s->meta[0] >> 16) == 1) {
        for (uint32_t i = 0; i < 4; ++i) {
            s->params[0][i] = s->meta[2 + i];
        }
    }
#ifdef PARALLEL_ROWS
    if constexpr (lane) {
        noc_semaphore_wait(launch, 1);
        noc_semaphore_set(launch, 0);
        barrier(core);
    } else {
        noc_semaphore_set(launch, 1);
    }
#endif
    if (!core) {
#if (BATCH_SIZE > 2 || defined(BOUND_SUM))
        s->sequence = 0;
#else
        command_sender(2, s->meta[2 * lane + 1] == 0xffffffffu ? 1 : s->params[lane][0] ? 3 : 2);
#endif
    }
#elif defined(SAMPLE_COMPANION)
    noc_semaphore_wait(launch, 1);
    noc_semaphore_set(launch, 0);
    // Even an all-padding launch must finish reading metadata on every
    // core before the primary root returns the advanced positions.
    barrier(core);
#else
    auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(7));
#ifdef OWNER_ONLY
    noc_semaphore_wait(sem, (BATCH_SIZE + 3 - get_arg_val<uint32_t>(18)) / 4);
#else
    noc_semaphore_wait(sem, BATCH_SIZE);
#endif
    noc_semaphore_set(sem, 0);
    // A rank with no live rows must still wait for every rank to enter
    // this program before its helper can send the ID completion packet.
    barrier(core);
#ifdef PARALLEL_ROWS
    noc_semaphore_set(launch, 1);
#endif
#endif
    mark(s, 2);
    const auto* data = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_arg_val<uint32_t>(6));
    for (uint32_t row = 0; row < BATCH_SIZE; ++row) {
        if (s->meta[2 * row + 1] != 0xffffffffu) {
#ifdef SHARD_VOCAB
            const bool assigned = (row % 2) == lane;
#else
#ifdef PARALLEL_ROWS
            const bool mine = ((row / 4) & 1) == lane;
#else
            constexpr bool mine = true;
#endif
            const bool assigned = mine && (BATCH_SIZE == 1 || (row % 4) == get_arg_val<uint32_t>(18));
#endif
            if (assigned) {
#ifdef OWNER_ONLY
                row_sample(core, row, s, data + (row / 4) * N);
#else
                row_sample(core, row, s, data + row * N);
#endif
            }
            ++s->meta[2 * row + 1];
        } else if (!core) {
            s->ids[row] = 0;
        }
    }
#if defined(SHARD_VOCAB) && (BATCH_SIZE > 2 || defined(BOUND_SUM))
    if (!core) {
        // Both lanes finish even when all rows were padding.
        noc_async_atomic_barrier();
        command_sender(3, 128);
    }
#endif
#ifdef SAMPLE_COMPANION
    if (!core) {
        noc_semaphore_set(finished, 1);
    }
    return;
#elif defined(PARALLEL_ROWS)
    if (!core) {
        noc_semaphore_wait(finished, 1);
        noc_semaphore_set(finished, 0);
        const auto* other = reinterpret_cast<volatile tt_l1_ptr Scratch*>(get_write_ptr(0));
#ifdef SHARD_VOCAB
        for (uint32_t row = 1; row < BATCH_SIZE; row += 2) {
            s->ids[row] = other->ids[row];
        }
#else
        for (uint32_t row = 4 + get_arg_val<uint32_t>(18); row < BATCH_SIZE; row += 8) {
            s->ids[row] = other->ids[row];
        }
#endif
    }
#endif
    mark(s, 23);
    if (!core) {
#ifdef SHARD_VOCAB
        constexpr bool local_ids = true;
#else
        constexpr bool local_ids = BATCH_SIZE == 1;
#endif
        if constexpr (local_ids) {
            // Publish a complete ID page. Scratch beyond this bucket can
            // contain arbitrary words, including invalid embedding shards.
            for (uint32_t row = BATCH_SIZE; row < 16; ++row) {
                s->ids[row] = 0;
            }
            noc_async_write_page(0, ids, addr(s->ids));
        } else {
            uint32_t helper = get_arg_val<uint32_t>(16);
            uint32_t rank = get_arg_val<uint32_t>(18);
            noc_async_write(addr(s->ids), get_noc_addr(helper & 255, helper >> 8, get_write_ptr(1) + rank * 64), 64);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(helper & 255, helper >> 8, get_semaphore(3)), 1);
        }
        noc_async_write_page(0, meta, addr(s->meta));
        noc_async_write_barrier();
    }
#ifdef SAMPLE_PROFILE
    mark(s, 24);
    constexpr uint32_t stage_arg =
#ifdef SHARD_VOCAB
        20;
#else
        19;
#endif
    const InterleavedAddrGen<true> timing = {.bank_base_address = get_arg_val<uint32_t>(stage_arg), .page_size = 128};
    noc_async_write_page(core, timing, addr(s->timing));
    noc_async_write_barrier();
#endif
}
