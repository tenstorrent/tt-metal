// SPDX-License-Identifier: Apache-2.0
// Standalone host audit. Compile with and without -DRELAY_SKEW.
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <random>
constexpr uint32_t args[] = {512, 96, 6144, 0, 131200, 32, 0, 0, 8, 4, 6};
#define get_compile_time_arg_val(n) args[n]
#define MULTICAST_INDEX
#define WINDOW_STREAM
#define RING_PAIRS 3
#define OWN_QUERIES
#define SPLIT_INDEX
#define SAMPLE_THRESHOLD 4
#define PILOT_TAIL 81920
#define EARLY_DIRECT
#define THIRD_DIRECT
#include "sparse_table.hpp"

namespace {
using namespace pf;
uint64_t workers = 0, original = 0, sparse = 0;
uint32_t check(uint32_t id, uint32_t rank, uint32_t start, uint32_t live, uint32_t block) {
    const auto bytes = ((1049600 - 1) / block / 16 + 1) * 64;
    const auto plan = sparse_table::initial(id, rank, start, live, block, bytes);
    ++workers;
    if (live < TOKENS || start < 32768) {
        assert(!plan.count);
        return 0;
    }
    const auto first = group_start(0, id) + rank * QUERIES;
    const auto scan_row = scan(id, first, start, live);
    const auto stream = shared_stream(start, live, id % SHARDS);
    const auto end = start + first + QUERIES;
    const auto limit = ((start + live - 1) / block / 16 + 1) * 64;
    assert(plan.count && plan.count <= 4 && stream.size() && !scan_row.early && end <= start + TOKENS);
    uint32_t n = 0;
    for (uint32_t j = 0; j < plan.count; ++j) {
        const auto span = plan.spans[j];
        assert(span.first % 64 == 0 && span.last % 64 == 0 && span.first < span.last);
        assert(!j || plan.spans[j - 1].last < span.first);
        assert(span.last <= limit && limit <= bytes);
        n += span.last - span.first;
    }
    // Containment of an entire byte interval proves coverage of every
    // intervening virtual page, including a partial page at either end.
    auto covered = [&](uint32_t first_key, uint32_t last_key) {
        if (first_key == last_key) {
            return;
        }
        assert(first_key < last_key && last_key <= start + live);
        for (uint32_t j = 0; j < plan.count; ++j) {
            const auto span = plan.spans[j];
            if (span.first <= (first_key / block) * 4 && ((last_key - 1) / block + 1) * 4 <= span.last) {
                return;
            }
        }
        assert(false);
    };
    for (uint32_t row = id; row < live; row += WORKERS) {
        covered(start + row, start + row + 1);
    }
    if (const auto pilot = sample_keys(end, QUERIES)) {
        const auto first_key = pilot_origin(end, id % SHARDS, pilot);
        covered(first_key, first_key + pilot);
    }
    covered(scan_row.lo, stream.lo);
    covered(stream.hi, scan_row.hi);
    assert((stream.lo - scan_row.lo) % 32 == 0 && stream.size() % 64 == 0);
    assert((scan_row.hi + block - 1) / block - stream.hi / block <= TOKENS / 32 + 4);
    original += limit;
    sparse += n;
    return n;
}
}  // namespace

int main() {
    std::mt19937 random(7183);
    for (uint32_t block : {32, 64, 96, 128}) {
        for (uint32_t start = 0; start <= 1049600 - TOKENS; start += TOKENS) {
            uint32_t total = 0;
            for (uint32_t rank = 0; rank < RANKS; ++rank) {
                for (uint32_t id = 0; id < WORKERS; ++id) {
                    total += check(id, rank, start, TOKENS, block);
                }
            }
            if (block == 32 && (start == 811008 || start == 1044480 || start == 262144)) {
                printf(
                    "prefix %u mean bytes/rank before %u after %u\n",
                    start,
                    (start + TOKENS) / 8 * WORKERS,
                    total / RANKS);
            }
        }
        for (uint32_t start = 0; start <= 1049600 - TOKENS; ++start) {
            check(random() % WORKERS, random() % RANKS, start, TOKENS, block);
            check(random() % WORKERS, random() % RANKS, start, random() % TOKENS, block);
        }
    }
    printf(
        "workers %llu full %llu sparse %llu\n",
        (unsigned long long)workers,
        (unsigned long long)original,
        (unsigned long long)sparse);
}
