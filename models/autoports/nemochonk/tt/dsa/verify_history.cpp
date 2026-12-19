// SPDX-License-Identifier: Apache-2.0
// Standalone host check of the four TP slices and 64 local history readers.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include "common.hpp"

int main() {
    using namespace dsa;
    uint64_t checked = 0;
    for (uint32_t pages = TP_MINIMUM / 32; pages <= 32800; ++pages) {
        // The inner test removes the newest page even if all 32 slots are live.
        for (uint32_t used : {1u, 17u, 32u}) {
            uint32_t count = 32 * (pages - 1) + used;
            if (count < TP_MINIMUM) {
                continue;
            }
            uint32_t expected = 0;
            for (uint32_t rank = 0; rank < 4; ++rank) {
                const uint32_t start = boundary(count, rank);
                const uint32_t size = boundary(count, rank + 1) - start;
                for (uint32_t id = 0; id < N; ++id) {
                    auto stripe = history_stripe(count, rank, id);
                    assert(stripe.first == 32 * expected);
#ifdef NEMO_TP_BALANCE
                    assert(stripe.tiles * 32 <= history_capacity());
                    if (size < 131072) {
                        assert(stripe.first == start + (((size + 31) / 32 * id) / N) * 32);
                    }
                    if (count == 1048576) {
                        assert(stripe.first == start + history_cuts.pages[id] * 32);
                    }
#else
                    assert(stripe.tiles <= 129);
#endif
                    const uint32_t last = start + stripe_start(size, id + 1);
                    expected += stripe.tiles;
                    assert(last == 32 * expected && expected <= pages);
                    for (uint32_t depth : {4u, 8u, 12u, 16u}) {
                        auto early = std::min(depth, stripe.tiles);
                        while (early && stripe.first + 32 * early > count - 1) {
                            --early;
                        }
                        assert(early == std::min(depth, std::min(expected, pages - 1) - stripe.first / 32));
                        assert(stripe.first + 32 * early <= count - 1);
                        assert(last - 32 * (stripe.tiles - early) == stripe.first + 32 * early);
                        ++checked;
                    }
                }
            }
            assert(expected == pages);
        }
    }
    printf("checked %llu stripes and depths\n", static_cast<unsigned long long>(checked));
}
