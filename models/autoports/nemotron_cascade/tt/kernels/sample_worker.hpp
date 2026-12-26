// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "sample_math.hpp"

namespace cascade_sample {
constexpr uint32_t N = 2048;
struct alignas(32) Packet {
    uint64_t mass;
    uint64_t tied;
    uint32_t count;
    uint32_t token;
    uint32_t key;
    uint32_t owner;
};
struct alignas(32) Scratch {
    Packet here, result, peers[64], upper;
    uint64_t side_hist[64], group_mass[16];
    uint32_t group_ties[16];
    uint64_t hist[64], merged[64][64];
    uint64_t weight[N];
    uint32_t keys[N];
    uint32_t lut[4096];
    uint32_t params[16][4], meta[32], ids[16];
    uint32_t tiles[16 * 512];
    // Scalars follow all page buffers so every NoC transfer stays aligned.
    uint32_t row;
};
static_assert(sizeof(Scratch) <= 128 * 1024);
static_assert(__builtin_offsetof(Scratch, hist) % 32 == 0);
static_assert(__builtin_offsetof(Scratch, merged) % 32 == 0);
static_assert(__builtin_offsetof(Scratch, lut) % 32 == 0);
static_assert(__builtin_offsetof(Scratch, params) % 32 == 0);
static_assert(__builtin_offsetof(Scratch, meta) % 32 == 0);
static_assert(__builtin_offsetof(Scratch, ids) % 32 == 0);
static_assert(__builtin_offsetof(Scratch, tiles) % 32 == 0);

inline uint32_t x(uint32_t i) { return get_arg_val<uint32_t>(8 + i % 8) & 255; }
inline uint32_t y(uint32_t i) { return get_arg_val<uint32_t>(8 + i / 8) >> 8; }
inline uint64_t peer(uint32_t i, uint32_t offset) { return get_noc_addr(x(i), y(i), offset); }
inline uint64_t multicast(uint32_t offset) { return get_noc_multicast_addr(x(0), y(0), x(63), y(63), offset); }
inline uint32_t addr(const volatile void* p) { return reinterpret_cast<uint32_t>(p); }

inline void barrier(uint32_t core) {
    noc_async_write_barrier();
    auto* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    if (!core) {
        noc_semaphore_wait(count, 63);
        noc_semaphore_set(count, 0);
        noc_semaphore_set(ready, 1);
        noc_semaphore_set_multicast(get_semaphore(1), multicast(get_semaphore(1)), 63);
        noc_async_write_barrier();
    } else {
        noc_semaphore_inc(peer(0, get_semaphore(0)), 1);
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

inline void relay(uint32_t core, volatile Scratch* s) {
    // Each worker reads 16 full tiles to amortize DRAM page access and
    // extracts only active face rows for its assigned 512 local tokens.
    const InterleavedAddrGen<true> logits = {.bank_base_address = get_arg_val<uint32_t>(1), .page_size = 2048};
    for (uint32_t i = 0; i < 16; ++i) {
        noc_async_read_page(core * 16 + i, logits, addr(&s->tiles[i * 512]));
    }
    noc_async_read_barrier();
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
}

// BRISC owns the NoC reductions. NCRISC owns the upper 1,024 vocabulary
// entries in each local range. Semaphore 5 is a local command mailbox.
// A cleared mailbox acknowledges that all upper-half writes are visible.
enum Command : uint32_t { Idle, FindMax, HighBits, MiddleBits, LowBits, Count, Finish };

inline volatile tt_l1_ptr uint32_t* command() {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
}

template <uint32_t Half>
inline void find_max(volatile Scratch* s, const volatile uint16_t* data) {
    uint32_t best = 0, token = 0;
    for (uint32_t i = Half * (N / 2); i < (Half + 1) * (N / 2); ++i) {
        const uint32_t key = ordered(data[i]);
        s->keys[i] = key;
        if (key > best) {
            best = key;
            token = i;
        }
    }
    auto& result = Half ? s->upper : s->here;
    result.key = best;
    result.token = token;
}

template <uint32_t Half>
inline void histogram(volatile Scratch* s, uint32_t pass) {
    const uint32_t shift = 10 - pass * 5;
    const uint32_t bins = pass ? 32 : 64;
    const uint32_t mask = pass == 1 ? 0xfc00 : 0xffe0;
    const uint32_t target = s->result.key;
    volatile uint64_t* hist = Half ? s->side_hist : s->hist;
    for (uint32_t i = 0; i < bins; ++i) {
        hist[i] = 0;
    }
    if (pass == 0) {
        const int32_t peak = q16(target);
        const uint32_t scale = s->params[s->row][0];
        for (uint32_t i = Half * (N / 2); i < (Half + 1) * (N / 2); ++i) {
            const uint32_t key = s->keys[i];
            const uint64_t w = weight(key, peak, scale, s->lut);
            s->weight[i] = w;
            hist[key >> 10] += w;
        }
    } else {
        for (uint32_t i = Half * (N / 2); i < (Half + 1) * (N / 2); ++i) {
            const uint32_t key = s->keys[i];
            if ((key & mask) == target) {
                hist[(key >> shift) & 31] += s->weight[i];
            }
        }
    }
}

template <uint32_t Half>
inline void count(volatile Scratch* s) {
    const uint32_t prefix = s->result.key;
    uint64_t total = 0;
    uint32_t tied = 0;
    for (uint32_t group = Half * 8; group < (Half + 1) * 8; ++group) {
        uint64_t mass = 0;
        uint32_t ties = 0;
        for (uint32_t i = group * 128; i < (group + 1) * 128; ++i) {
            const uint32_t key = s->keys[i];
            if (key > prefix) {
                mass += s->weight[i];
            }
            if (key == prefix) {
                ++ties;
            }
        }
        s->group_mass[group] = mass;
        s->group_ties[group] = ties;
        total += mass;
        tied += ties;
    }
    auto& result = Half ? s->upper : s->here;
    result.mass = total;
    result.count = tied;
}

inline void row_sample(uint32_t core, uint32_t row, volatile Scratch* s, const volatile uint16_t* data) {
    s->row = row;
    noc_semaphore_set(command(), FindMax);
    find_max<0>(s, data);
    noc_semaphore_wait(command(), Idle);
    if (s->upper.key > s->here.key) {
        s->here.key = s->upper.key;
        s->here.token = s->upper.token;
    }
    s->here.token += core * N;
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
    }
    broadcast(core, s);
    const uint32_t scale = s->params[row][0];
    const uint32_t p = s->params[row][1];
    if (!scale) {
        if (!core) {
            s->ids[row] = s->result.token;
        }
        return;
    }
    const int32_t max_q = q16(s->result.key);
    // Find the nucleus boundary in three radix passes (6,5,5). Every worker
    // owns one histogram column and independently sums it over all 64 ranges.
    uint32_t prefix = 0;
    uint64_t need = 0;
    for (uint32_t pass = 0; pass < 3; ++pass) {
        const uint32_t shift = 10 - pass * 5;
        const uint32_t bins = pass == 0 ? 64 : 32;
        noc_semaphore_set(command(), HighBits + pass);
        histogram<0>(s, pass);
        noc_semaphore_wait(command(), Idle);
        for (uint32_t i = 0; i < bins; ++i) {
            s->hist[i] += s->side_hist[i];
        }
        noc_async_write_multicast_loopback_src(addr(s->hist), multicast(addr(s->merged[core])), bins * 8, 64);
        barrier(core);
        uint64_t local = 0;
        if (core < bins) {
            for (uint32_t i = 0; i < 64; ++i) {
                local += s->merged[i][core];
            }
        }
        s->here.mass = local;
        send_root(core, s);
        if (!core) {
            if (!pass) {
                uint64_t total = 0;
                for (uint32_t i = 0; i < 64; ++i) {
                    total += s->peers[i].mass;
                }
                need = threshold(total, p);
            }
            for (uint32_t i = bins; i > 0; --i) {
                const uint64_t mass = s->peers[i - 1].mass;
                if (mass >= need) {
                    s->result.key = prefix | ((i - 1) << shift);
                    break;
                }
                need -= mass;
            }
        }
        broadcast(core, s);
        prefix = s->result.key;
    }
    noc_semaphore_set(command(), Count);
    count<0>(s);
    noc_semaphore_wait(command(), Idle);
    s->here.mass += s->upper.mass;
    s->here.count += s->upper.count;
    send_root(core, s);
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
        const uint32_t random = draw(s->params[row][2], s->params[row][3], s->meta[2 * row + 1]);
        uint64_t target = fraction(total, random);
        for (uint32_t i = 0; i < 64; ++i) {
            if (target < s->peers[i].mass) {
                s->result.owner = i;
                s->result.mass = target;
                s->result.count = s->peers[i].count;
                break;
            }
            target -= s->peers[i].mass;
        }
    }
    broadcast(core, s);
    if (core == s->result.owner) {
        uint64_t draw_mass = s->result.mass;
        uint32_t take = s->result.count;
        const uint64_t tie_weight = weight(prefix, max_q, scale, s->lut);
        uint32_t group = 0;
        for (; group < 15; ++group) {
            uint32_t ties = s->group_ties[group];
            if (ties > take) {
                ties = take;
            }
            const uint64_t mass = s->group_mass[group] + ties * tie_weight;
            if (draw_mass < mass) {
                break;
            }
            draw_mass -= mass;
            take -= ties;
        }
        for (uint32_t i = group * 128; i < (group + 1) * 128; ++i) {
            uint32_t key = s->keys[i];
            if (key < prefix || (key == prefix && !take)) {
                continue;
            }
            if (key == prefix) {
                --take;
            }
            if (draw_mass < s->weight[i]) {
                s->here.token = core * N + i;
                noc_async_write(addr(&s->here), peer(0, addr(&s->result)), sizeof(Packet));
                break;
            }
            draw_mass -= s->weight[i];
        }
    }
    barrier(core);
    if (!core) {
        s->ids[row] = s->result.token;
    }
}
}  // namespace cascade_sample

void kernel_main() {
    using namespace cascade_sample;
    uint32_t core = get_arg_val<uint32_t>(0);
    auto* s = reinterpret_cast<volatile tt_l1_ptr Scratch*>(get_write_ptr(1));
#ifdef UPPER_HALF
    const auto* data = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_arg_val<uint32_t>(6));
    while (true) {
        noc_semaphore_wait_min(command(), FindMax);
        const uint32_t action = *command();
        if (action == Finish) {
            break;
        }
        if (action == FindMax) {
            find_max<1>(s, data + s->row * N);
        } else if (action == Count) {
            count<1>(s);
        } else {
            histogram<1>(s, action - HighBits);
        }
        noc_semaphore_set(command(), Idle);
    }
#else
    relay(core, s);
    const InterleavedAddrGen<true> ids = {.bank_base_address = get_arg_val<uint32_t>(2), .page_size = 64};
    const InterleavedAddrGen<true> meta = {.bank_base_address = get_arg_val<uint32_t>(3), .page_size = 128};
    const InterleavedAddrGen<true> params = {.bank_base_address = get_arg_val<uint32_t>(4), .page_size = 256};
    const InterleavedAddrGen<true> lut = {.bank_base_address = get_arg_val<uint32_t>(5), .page_size = 16384};
    noc_async_read_page(0, meta, addr(s->meta));
    noc_async_read_page(0, params, addr(s->params));
    noc_async_read_page(0, lut, addr(s->lut));
    noc_async_read_barrier();
    auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(7));
    noc_semaphore_wait(sem, BATCH_SIZE);
    noc_semaphore_set(sem, 0);
    // A rank with no live rows must still wait for every rank to enter
    // this program before its helper can send the ID completion packet.
    barrier(core);
    const auto* data = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_arg_val<uint32_t>(6));
    for (uint32_t row = 0; row < BATCH_SIZE; ++row) {
        if (s->meta[2 * row + 1] != 0xffffffffu) {
            if (BATCH_SIZE == 1 || (row % 4) == get_arg_val<uint32_t>(18)) {
                row_sample(core, row, s, data + row * N);
            }
            ++s->meta[2 * row + 1];
        } else if (!core) {
            s->ids[row] = 0;
        }
    }
    if (!core) {
        if constexpr (BATCH_SIZE == 1) {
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
    noc_semaphore_set(command(), Finish);
#endif
}
