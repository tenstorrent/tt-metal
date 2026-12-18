// SPDX-License-Identifier: Apache-2.0
// Host test of the device position functions used in a four-prompt window.
#include <array>
#include <cassert>
#include <cstdio>
#include "../tt/dsa/prefill/cold.hpp"

int main() {
    using namespace pf::cold;
    uint64_t queries_seen = 0, items = 0;
    for (uint32_t n = 0; n <= 128; ++n) {
        const std::array<uint32_t, 4> lengths{n, 128 - n, n * 17 % 129, n * 61 % 129};
        bool live[512] = {};
        auto slot = [](uint32_t page, uint32_t token) { return ((page * 7) % 16) * 32 + token % 32; };
        for (uint32_t worker = 0; worker < 64; ++worker) {
            for (uint32_t i = worker; i < 512; i += 64) {
                if (position(i) < lengths[segment(i)]) {
                    const auto dst = slot(i / 32, i);
                    assert(!live[dst]);
                    live[dst] = true;
                }
            }
        }
        for (uint32_t worker = 0; worker < 64; ++worker) {
            const auto lane = worker / 16;
            const auto count = queries(worker, lengths[lane]);
            for (uint32_t q = 0; q < 8; ++q) {
                const auto row = worker * 8 + q;
                const auto expected = row - lane * 128;
                assert((q < count) == (expected < lengths[lane]));
                if (q >= count) {
                    continue;
                }
                ++queries_seen;
                const auto last = causal(worker * 8 + count);
                for (uint32_t k = 0; k < last; ++k) {
                    const auto dst = slot(pages(worker) + k / 32, k);
                    assert(live[dst] && dst == slot(lane * 4 + k / 32, k));
                    const auto visible = k / 32 < (last - 1) / 32 || k % 32 <= worker * 8 % 32 + q;
                    assert(visible == (k <= expected));
                    ++items;
                }
            }
        }
    }
    printf(
        "checked %llu queries and %llu masked or visible keys\n",
        (unsigned long long)queries_seen,
        (unsigned long long)items);
}
