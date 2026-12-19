// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common.hpp"

namespace pf::split_feed {
// Loaders on even shards read on NoC1 and publish on NoC0. Use
// the latter for the final four raw pages of each complete block.
// Keep the regular loader on short streams and all partial blocks.
constexpr uint32_t SIDE = 44, WIDTH = 4, PRIMARY_PAGES = READERS - WIDTH;
static_assert(READERS == 16 && SHARDS == 6 && RING_PAIRS == 3 && PRIMARY_PAGES == 3 * WIDTH);
static_assert(2 * WIDTH * 8192 <= 16 * 4096);

struct Plan {
    uint32_t blocks;
    constexpr Plan(uint32_t shard, uint32_t pages) : blocks((shard & 1) || pages < 2048 ? 0 : pages / READERS) {}

    constexpr uint32_t primary(uint32_t pages) const { return pages - WIDTH * blocks; }

    constexpr uint32_t original(uint32_t page) const {
        const auto skip = page / PRIMARY_PAGES;
        return page + WIDTH * (skip < blocks ? skip : blocks);
    }
    constexpr uint32_t secondary(uint32_t block) const { return block * READERS + PRIMARY_PAGES; }

    // One input choice per tilizer pair. The output still rotates
    // through exactly the same three groups of sixteen pages.
    constexpr uint32_t source(uint32_t pair) const {
        return 2 * pair < blocks * READERS && 2 * pair % READERS >= PRIMARY_PAGES ? SIDE : SOURCE_RM;
    }
};

// The tagged raw ring rotates over compacted input pages. Remap
// only the logical page passed to its ordinary bank-address lookup.
struct PrimaryStream {
    SharedStream stream;
    Plan plan;
    constexpr PrimaryStream(uint32_t shard, SharedStream all) : stream(all), plan(shard, all.size() / 32) {}
    constexpr uint32_t size() const { return plan.primary(stream.size() / 32) * 32; }
    constexpr uint32_t logical(uint32_t offset) const {
        return stream.logical(32 * plan.original(offset / 32) + offset % 32);
    }
};
}  // namespace pf::split_feed
