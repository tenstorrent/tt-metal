// SPDX-License-Identifier: Apache-2.0
// Standalone CPU differential for the single-token router. Run with
// g++ -std=c++17 -O3 reference/check_quotient.cpp -o .work/check_quotient.
#include "../tt/moe/quotient.hpp"
#include <cstdio>

int main() {
    constexpr uint32_t maximum = 10u << 25;
    uint32_t state = 978311;
    for (uint32_t sum = 4; sum <= maximum; sum += 4) {
        const uint32_t divisor = (sum >> 2) * 25;
        const ExpertQuotient division(sum);
        state = 1664525u * state + 1013904223u;
        const uint32_t a = (uint64_t(state) * divisor) >> 32;
        const auto check = [&](uint32_t remainder) {
            return division.fraction(remainder) == (uint64_t(remainder) << 23) / divisor;
        };
        if (!check(0) || !check(divisor - 1) || !check(divisor / 2) || !check(a)) {
            std::printf("failed at %u %u\n", sum, a);
            return 1;
        }
    }
    std::printf("verified %u remainders across %u denominators\n", maximum, maximum / 4);
}
