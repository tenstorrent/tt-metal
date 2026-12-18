// SPDX-License-Identifier: Apache-2.0
// g++ -std=c++17 -O2 -DNEMO_FOURTH_START=384 check_fourth.cpp
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <array>

#define MOE_LANES 3
#define MOE_BALANCE 0
#define MOE_PAIRS 0
#include "../tt/moe/prompt/assignment.hpp"

int main() {
    unsigned long long visits = 0;
    for (uint32_t groups = 1280; groups <= fourth::max_groups; ++groups) {
        std::array<bool, fourth::max_groups> seen{};
        for (uint32_t lane = 0; lane != 4; ++lane) {
            const auto n = assignment::size(lane, groups);
            uint32_t previous = 0;
            for (uint32_t i = 0; i < n; ++i) {
                auto g = assignment::index(lane, i);
                assert(g < groups && !seen[g]);
                seen[g] = true;
                assert(!i || g > previous);
                previous = g;
                // Announcing a watermark W is safe exactly when no item
                // less than W remains in this lane's scatter stream.
                assert(g < assignment::index(lane, i + 1));
                ++visits;
            }
            assert(assignment::index(lane, n) >= groups);
        }
        for (uint32_t i = 0; i < groups; ++i) {
            assert(seen[i]);
        }
    }
    std::printf("start %u visits %llu\n", fourth::cut, visits);
}
