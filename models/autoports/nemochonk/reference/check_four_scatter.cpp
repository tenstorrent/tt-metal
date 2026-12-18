// SPDX-License-Identifier: Apache-2.0
// c++ -std=c++17 -O2 -fsanitize=address,undefined check_four_scatter.cpp -o /tmp/nemo-check-quarters
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
#include "../tt/dsa/prefill/four_scatter.hpp"

int main() {
    using namespace pf::quarters;
    std::mt19937 engine(17);
    uint64_t positions = 0;
    uint32_t full = 0;
    for (uint32_t i = 0; i < 4096; ++i) {
        const uint32_t end = i < 16 ? (i < 8 ? 2052 : 32768) : 2052 + engine() % (32769 - 2052);
        const uint32_t n = end - i % 4;
        auto boundary = [&](uint32_t j) { return j == 4 ? n : (end + 31) / 32 * j / 4 * 32; };
        std::vector<uint32_t> keys(n);
        std::array<uint32_t, 4 * bins> counts{};
        for (uint32_t j = 0; j < 4; ++j) {
            for (uint32_t k = boundary(j); k < boundary(j + 1); ++k) {
                const uint32_t key = engine();
                switch (i % 8) {
                    case 0: keys[k] = 0; break;
                    case 1: keys[k] = UINT32_MAX; break;
                    case 2: keys[k] = k < take ? 0xffffffffu : 0; break;
                    case 3: keys[k] = (k % 4 ? 0u : 0x7fffffffu); break;
                    case 4: keys[k] = 0x80000000u | (key & 0x1fffffu); break;
                    case 5: keys[k] = key & 0x1ffffffu; break;
                    case 6: keys[k] = k >= n - take ? 0xc0000000u : 0x80000000u; break;
                    default: keys[k] = key; break;
                }
                ++counts[bins * j + (keys[k] >> 21)];
            }
        }
        uint32_t winner[4], tie[4];
        auto p = divide(counts.data(), winner, tie);
        std::vector<uint32_t> picked(take, UINT32_MAX);
        std::vector<uint16_t> tied(n, UINT16_MAX);
        std::array<uint32_t, 256> combined{}, wanted{};
        std::array<uint32_t, 4> order{0, 1, 2, 3};
        std::shuffle(order.begin(), order.end(), engine);
        for (auto j : order) {
            auto hist = counts.data() + bins * j;
            scatter(
                keys.data(),
                picked.data(),
                tied.data(),
                hist,
                boundary(j),
                boundary(j + 1),
                winner[j],
                tie[j],
                p.digit,
                p.exact);
            if (!p.exact) {
                for (unsigned k = 0; k < 256; ++k) {
                    combined[k] += hist[k];
                }
            }
        }
        uint32_t wins = 0, same = 0;
        for (uint32_t k = 0; k < n; ++k) {
            const auto d = keys[k] >> 21;
            if (d > p.digit || (p.exact && d == p.digit)) {
                assert(picked.at(wins++) == k);
            } else if (d == p.digit) {
                assert(tied.at(same++) == k);
                ++wanted[(keys[k] >> 13) & 255];
            }
        }
        assert(p.wins < take && p.wins + p.ties >= take);
        assert(p.exact == (p.wins + p.ties == take));
        assert(p.exact ? wins == take : (wins == p.wins && same == p.ties));
        assert(combined == wanted);
        full += p.exact;
        positions += n;
    }
    assert(full > 0 && full < 4096);
    printf("4096 cases, %u exact cutoffs, %llu positions\n", full, (unsigned long long)positions);
}
