// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../layout.hpp"

namespace ink::moe::prefill::resident {
// 108 workers. W13 uses 12 groups of 9 stripes. W2 uses groups of three
// workers sharing two output stripes, each worker owning every third tile row.
constexpr uint32_t teams = 12;
constexpr uint32_t workers = 108;
#ifdef INK_MOE_FOLD_COLUMNS
// Four groups produce adjacent column pairs. The remaining workers
// produce just column eight. Each group partitions the same sorted
// slot list and publishes into the original nine-stripe stash.
struct ColumnSpan {
    static constexpr unsigned singles = INK_MOE_FOLD_COLUMNS;
    static constexpr unsigned width = (workers - singles) / 4;
    static constexpr unsigned cutoff = 4 * width;
    static_assert((singles == 16 || singles == 20 || singles == 24) && cutoff + singles == workers);
    const unsigned worker;
    unsigned columns() const { return worker < cutoff ? 2 : 1; }
    unsigned column() const { return worker < cutoff ? worker / width * 2 : 8; }
    unsigned boundary(unsigned total, unsigned side) const {
        const bool pair = worker < cutoff;
        const auto index = pair ? worker % width : worker - cutoff;
        return (index + side) * total / (pair ? width : singles);
    }
};
#endif
constexpr uint32_t partitions = 3;
#ifdef INK_MOE_W13_ROWS
// CB7/48 owns one raw slab. CB57 owns the other half of the
// original allocation and holds the 32 low input rows during W13.
constexpr uint32_t down_slots = 4;
#else
constexpr uint32_t down_slots = 8;
#endif
constexpr uint32_t max_span = 116;
constexpr uint32_t max_slots = teams * max_span;
#ifdef INK_MOE_FOLD_WORK
struct FoldSpan {
    unsigned start;
    unsigned waves;
};
// A gate tile group processes up to three tokens. Include one fixed
// cost per activation and a cold weight cost when the expert changes.
// Short prompts spend a larger fraction of their time on weight reads.
inline FoldSpan fold_span(
    const volatile tt_l1_ptr uint8_t* length,
    const volatile tt_l1_ptr uint8_t* expert,
    unsigned total,
    unsigned blocks,
    unsigned groups,
    unsigned rank) {
    const unsigned cold = blocks <= 16 ? 3 : 1;
    const auto units = [&](unsigned b) {
        const unsigned n = length[b];
        return 1 + (n ? (n + 2) / 3 : 1) + (b && expert[b - 1] == expert[b] ? 0 : cold);
    };
    unsigned cost = 0;
    for (unsigned j = 0; j < total; ++j) {
        cost += units(j);
    }
    unsigned next = 0, done = 0, start = 0;
    for (unsigned p = 0; p <= rank; ++p) {
        start = next;
        const unsigned target = (cost * (p + 1) + groups / 2) / groups;
        const unsigned remaining = groups - p - 1;
        // Ensure a nonempty prefix and at least one slot per suffix
        // group, with no more than max_span slots per worker.
        while (next < total - remaining && next - start < max_span) {
            const unsigned step = units(next);
            if (next > start && total - next <= remaining * max_span && 2 * done + step > 2 * target) {
                break;
            }
            done += step;
            ++next;
        }
    }
    return {start, next - start};
}
#endif
#ifdef INK_MOE_W13_ROWS
// Two adjacent 16-row slots from one expert can share a set of
// masked weights. Never borrow a slot from another team's slice.
inline uint32_t row_slots(const volatile tt_l1_ptr uint8_t* ids, uint32_t i, uint32_t end) {
    return i + 1 < end && ids[i] == ids[i + 1] ? 2u : 1u;
}

// Divide the original contiguous list by the number of products.
// A clipped boundary may split a pair. Each team then groups the
// remaining slots independently, without shifting any stash address.
inline void divide_rows(const volatile tt_l1_ptr uint8_t* ids, uint32_t total, volatile tt_l1_ptr uint32_t* cuts) {
    uint32_t products = 0;
    for (uint32_t i = 0; i < total; i += row_slots(ids, i, total)) {
        ++products;
    }
    uint32_t cursor = 0;
    uint32_t done = 0;
    uint32_t previous = 0;
    cuts[0] = 0;
    for (uint32_t j = 1; j < teams; ++j) {
        const uint32_t goal = j * products / teams;
        while (done < goal) {
            cursor += row_slots(ids, cursor, total);
            ++done;
        }
        const uint32_t left = teams - j;
        uint32_t end = cursor;
        if (end <= previous) {
            end = previous + 1;
        }
        if (total - end > left * max_span) {
            end = total - left * max_span;
        }
        if (end > previous + max_span) {
            end = previous + max_span;
        }
        if (total - end < left) {
            end = total - left;
        }
        cuts[j] = previous = end;
    }
    cuts[teams] = total;
}
#endif

constexpr uint32_t max_partition = 480;
constexpr uint32_t factors_flags = 768;
constexpr uint32_t x_pages = 88;
constexpr uint32_t output_pages = x_pages / 2;
#ifdef INK_MOE_ROUTER_PAIR
constexpr uint32_t compact_pages = 16;
#else
constexpr uint32_t compact_pages = 15;
#endif
constexpr uint32_t flags_base = 896;
static_assert(max_slots * 16 >= 2048 * 8 + 3 * 128 * 15);
static_assert(max_partition * 16 >= 22 * 32 * 8 + 128 * 15);
static_assert(19 * 9216 <= x_pages * 2048);
static_assert(flags_base + max_partition / 4 <= 1024);

template <uint32_t WeightBlocks>
struct Layout {
    uint32_t waves;
    uint32_t count[partitions];
    uint32_t pad[20];
#ifdef INK_MOE_SHARE_W2
    uint32_t destinations[128];
#endif
    uint8_t expert[max_slots];
    uint8_t length[max_slots];
    uint16_t list[partitions][max_partition];
    uint16_t token[max_slots][16];
    uint32_t weight[WeightBlocks][16];
};
using Full = Layout<max_slots>;
using Compact = Layout<max_span>;
#ifdef INK_MOE_SHARE_W2
constexpr uint32_t destination_bytes = 512;
#else
constexpr uint32_t destination_bytes = 0;
#endif
constexpr uint32_t header = 96 + 2 * max_slots + 2 * partitions * max_partition + destination_bytes;
constexpr uint32_t prefix = header + 32 * max_slots;
static_assert(sizeof(Full) == prefix + max_slots * 64 && sizeof(Full) <= plan_pages * 4096);
static_assert(sizeof(Compact) <= compact_pages * 4096);
static_assert(header % 64 == 0);

inline uint32_t partition(uint32_t b, [[maybe_unused]] uint32_t blocks) {
#ifdef INK_MOE_CONTIGUOUS
    return uint32_t(b >= (blocks + 2) / 3) + uint32_t(b >= (2 * blocks + 2) / 3);
#else
    return b % 3;
#endif
}

inline uint32_t global_block(uint32_t b, uint32_t part, [[maybe_unused]] uint32_t blocks) {
#ifdef INK_MOE_CONTIGUOUS
    return b + (part * blocks + 2) / 3;
#else
    return b * 3 + part;
#endif
}

inline uint32_t local_block(uint32_t token, [[maybe_unused]] uint32_t part, [[maybe_unused]] uint32_t blocks) {
#ifdef INK_MOE_CONTIGUOUS
    return token / 32 - (part * blocks + 2) / 3;
#else
    return token / 96;
#endif
}

// A 16-bit field can store the dense partial offset in FP32 elements
// and the output partition. Each row starts on a 16-element boundary.
inline uint32_t pack_token(uint32_t token, [[maybe_unused]] uint32_t blocks) {
#ifdef INK_MOE_PLAN_ADDR
    const auto part = partition(token / 32, blocks);
    return local_block(token, part, blocks) * 2048 + token % 32 / 16 * 512 + token % 16 * 16 + part;
#else
    return token;
#endif
}
inline uint32_t unpack_token(uint32_t address, [[maybe_unused]] uint32_t blocks) {
#ifdef INK_MOE_PLAN_ADDR
    return 32 * global_block(address / 2048, address & 3, blocks) + ((address >> 5) & 16) + ((address >> 4) & 15);
#else
    return address;
#endif
}

// Rotate each team's nine W13 columns independently. Every column
// still writes the correct stripe of the original global slot.
inline uint32_t wave_index(uint32_t i, [[maybe_unused]] uint32_t worker, [[maybe_unused]] uint32_t waves) {
#ifdef INK_MOE_ROTATE
    const uint32_t rotated = i + worker % 9 * waves / 9;
    return rotated < waves ? rotated : rotated - waves;
#else
    return i;
#endif
}

// Timing slots 16..711 belong to the 116 W13 iterations. Record
// cumulative PACK ticks after them, including waits on the other RISCs.
template <uint32_t Stage>
inline void lap() {
#if defined(INK_MOE_PHASES) && defined(TRISC_PACK)
    auto* clock = reinterpret_cast<volatile uint32_t*>(DataflowBuffer(53).get_write_ptr() << 4) + 720;
    if constexpr (Stage == 0) {
        for (uint32_t i = 1; i <= 11; ++i) {
            clock[i] = 0;
        }
        clock[0] = get_timestamp_32b();
    } else {
        const auto now = get_timestamp_32b();
        clock[Stage] += now - clock[0];
        clock[0] = now;
    }
#endif
}

inline uint32_t local_pages(uint32_t blocks, uint32_t part) { return 2 * ((blocks + 2 - part) / 3); }
}  // namespace ink::moe::prefill::resident
