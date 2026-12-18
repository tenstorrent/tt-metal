// SPDX-License-Identifier: Apache-2.0
// CPU-only test. Compile with each NEMO_LANE_BIAS and without for equal lanes.
#include <cassert>
#include <cstdint>
#include <cstdio>

#define MOE_PAIRS 0
#define MOE_LANES 3
#define MOE_BALANCE 0
#define NEMO_LANE_PLAN 3
#include "../tt/moe/prompt/assignment.hpp"
#include "../tt/moe/prompt/lane_plan.hpp"

int main() {
    using namespace lane_plan;
    Cursor cursor;
    uint32_t counts[3] = {};
    uint16_t storage[3 * words] = {};
    for (uint32_t g = 0; g <= capacity; ++g) {
        // Every prefix can be the last group count, or an intermediate
        // reduction mark. No lane may release a later group before it.
        for (uint32_t lane = 0; lane < 3; ++lane) {
            const auto n = assignment::size(lane, g);
            assert(n == counts[lane]);
            assert(assignment::index(lane, n) >= g);
            assert(!n || assignment::index(lane, n - 1) < g);
        }
        if (g == capacity) {
            break;
        }
        const auto word = cursor.take();
        const auto owner = word / words;
        assert(owner < 3);
        const auto index = counts[owner]++;
        assert(word == owner * words + (header + index) * stride);
        assert(word + stride <= (owner + 1) * words);
        assert(word == offset(g) && assignment::index(owner, index) == g);
        for (uint32_t j = 0; j < stride; ++j) {
            assert(!storage[word + j]);
            storage[word + j] = g + 1;
        }
    }
    for (uint32_t i = 0; i < marks; ++i) {
        storage[i] = capacity - i;
    }
    replicate_header(storage);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        for (uint32_t i = 0; i < marks; ++i) {
            assert(storage[lane * words + i] == capacity - i);
        }
    }
    printf("rounds=%u groups=%u,%u,%u bytes=%u\n", assignment::rounds, counts[0], counts[1], counts[2], words * 2);
}
