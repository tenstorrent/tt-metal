// SPDX-License-Identifier: Apache-2.0
// Host differential for the packed intermediate histogram on the Q8 path.
#include "../tt/dsa/prefill/paired_counts.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>

int main() {
    std::mt19937 rng(512);
    std::array<uint32_t, 4096> input{};
    uint64_t keys = 0;
    for (unsigned n = 0; n <= 4096; ++n) {
        for (unsigned shift : {0u, 13u, 25u, 31u}) {
            auto base = uint32_t(rng());
            std::array<uint16_t, 4096> bins{};
            std::array<uint32_t, 2048> exact{};
            for (unsigned i = 0; i < n; ++i) {
                input[i] = base ^ (uint32_t(rng()) >> shift);
                ++exact[input[i] >> 21];
            }
            paired_counts::build(input.data(), bins.data(), n);
            for (unsigned i = 0; i < 2048; ++i) {
                uint32_t packed;
                std::memcpy(&packed, bins.data() + 2 * i, sizeof packed);
                assert(paired_counts::sum(packed) == exact[i]);
            }
            keys += n;
        }
    }
    std::printf("%llu histogram entries verified\n", static_cast<unsigned long long>(keys));
}
