// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "common.hpp"

namespace pf::sparse_table {
// Byte offsets into the original DRAM row and local TEMP table. Keep
// original page indices so ring::save_suffix and private IK addresses
// need no adjustments. An empty plan means use the full reference read.
struct Span {
    uint32_t first, last;
};
struct Plan {
    Span spans[4];
    uint32_t count;

    inline void add(uint32_t begin, uint32_t end, uint32_t block) {
        if (begin >= end) {
            return;
        }
        const auto first = (begin / block / 16) * 64;
        const auto last = ((end - 1) / block / 16 + 1) * 64;
        uint32_t i = count++;
        while (i && spans[i - 1].first > first) {
            spans[i] = spans[i - 1];
            --i;
        }
        spans[i] = {first, last};
    }

    inline void combine() {
        uint32_t used = 0;
        for (uint32_t j = 0; j < count; ++j) {
            if (used && spans[j].first <= spans[used - 1].last) {
                if (spans[j].last > spans[used - 1].last) {
                    spans[used - 1].last = spans[j].last;
                }
            } else {
                spans[used++] = spans[j];
            }
        }
        count = used;
    }
};

inline Plan initial(uint32_t id, uint32_t rank, uint32_t start, uint32_t live, uint32_t block, uint32_t bytes) {
    static_assert(ALL_HEADS && EPOCH == TOKENS && TOKENS == 512 && QUERIES == 8 && SHARDS == 6);
    Plan plan{};
    if (live != TOKENS || start < 32768 || bytes % 64 || (start + TOKENS - 1) / block >= bytes / 4) {
        return plan;
    }
    const auto shard = id % SHARDS;
    const auto full = scan(id, group_start(0, id) + rank * QUERIES, start, live);
    const auto stream = shared_stream(start, live, shard);
    const auto end = start + full.mine + full.count;
    if (full.early || full.count != QUERIES || stream.lo >= stream.hi || stream.width || stream.lo < full.lo ||
        stream.hi > full.hi) {
        return plan;
    }
    const auto n = sample_keys(end, full.count);
    if (n) {
        const auto first = pilot_origin(end, shard, n);
        if (first > end - n) {
            return plan;
        }
        plan.add(first, first + n, block);
    }
    plan.add(start, start + TOKENS, block);
    plan.add(full.lo, stream.lo, block);
    plan.add(stream.hi, full.hi, block);
    plan.combine();
    return plan;
}
}  // namespace pf::sparse_table
