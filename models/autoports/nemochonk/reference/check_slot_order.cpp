// SPDX-License-Identifier: Apache-2.0
// Host-only test of physical stripe reuse and ordered reduction deadlines.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
#include "../tt/moe/prompt/slot_order.hpp"

template <uint32_t Window, uint32_t Tail, uint32_t Extra, uint32_t Balance = 5>
void exercise(std::mt19937& random, uint32_t n, uint32_t experts) {
    using namespace slot_order;
    constexpr uint32_t panels = Extra ? 64 : 32;
    std::vector<uint16_t> storage((capacity + 1) * stride + Extra / 2 + capacity, 65535);
    auto* base = storage.data();
    auto* marks = Extra ? base + (capacity + 1) * stride : base + 1;
    auto* indices = offsets<Extra>(base);
    std::vector<uint32_t> chain(capacity), first(512), needed(panels);
    for (uint32_t i = 0; i < n; ++i) {
        base[(i + 1) * stride] = random() % experts;
    }
    for (auto& m : needed) {
        m = 1 + random() % n;
    }
    needed.back() = n;
    std::sort(needed.begin(), needed.end());
    std::copy(needed.begin(), needed.end(), marks);
    plan<Window, Tail, Balance>(n, base, indices, marks, panels, chain.data(), first.data());

    // Independent earliest-deadline schedule using a sequential scan.
    std::vector<bool> done(n);
    uint32_t last[3][2] = {{512, 512}, {512, 512}, {512, 512}};
    uint32_t count[3] = {}, low = 0, p = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t lane = Balance ? (i % 16) % 3 : i % 3;
        auto& weight = last[lane][count[lane]++ % 2];
        uint32_t want = low;
        const auto ahead = std::min(Window, n > Tail + low ? n - Tail - low : 0u);
        if (i - low <= ahead / 2) {
            for (uint32_t j = low; j < n && j <= low + ahead; ++j) {
                if (!done[j] && base[(j + 1) * stride] == weight) {
                    want = j;
                    break;
                }
            }
        }
        assert(indices[i] == stride * (want + 1));
        weight = base[indices[i]];
        done[want] = true;
        while (low < n && done[low]) {
            ++low;
        }
        while (p < panels && needed[p] <= low) {
            assert(marks[p] == i + 1);
            ++p;
        }
    }
    assert(p == panels && low == n);
    assert(n == capacity || indices[n] == 65535);
}

int main() {
    std::mt19937 random(42413);
    for (uint32_t n = 1; n <= slot_order::capacity; ++n) {
        for (uint32_t experts : {1u, 7u, 32u, 512u}) {
            exercise<128, 192, 128>(random, n, experts);
            exercise<256, 384, 0>(random, n, experts);
            exercise<128, 192, 0, 0>(random, n, experts);
            exercise<256, 384, 128, 0>(random, n, experts);
        }
    }
    std::cout << 16 * slot_order::capacity << " slot and deadline tests passed\n";
}
