// SPDX-License-Identifier: Apache-2.0
// Standalone host verification of the paired relay boundary schedule.
#include <cassert>
#include <cstdio>
#include <cstdint>
constexpr uint32_t args[] = {512, 96, 6144, 0, 131072, 32, 0, 0, 8, 4, 6};
#define get_compile_time_arg_val(n) args[n]
#define MULTICAST_INDEX
#define WINDOW_STREAM
#define RING_PAIRS 3
#define OWN_QUERIES
#define SPLIT_INDEX
#define SAMPLE_THRESHOLD 4
#define PILOT_TAIL 81920
#define RELAY_SKEW
#include "common.hpp"
int main() {
    using namespace pf;
    unsigned cases = 0, max_diff = 0, max_span = 0;
    for (unsigned e = 523776; e <= 1048576; e++) {
        assert(boundary(e, 0) == 0 && boundary(e, 6) == e);
        for (unsigned i = 0; i < 6; ++i) {
            unsigned a = boundary(e, i), b = boundary(e, i + 1);
            assert(a % 32 == 0 && b > a + FINAL_CUTOFF + 1024);
            auto n = sample_keys(e, 8);
            auto k = pilot_origin(e, i, n);
            if (i) {
                assert(k >= boundary(e, 5) && k + n <= e && (i == 1 || k == pilot_origin(e, i - 1, n) + n));
            } else {
                assert(k >= boundary(e, 4) && k + n == boundary(e, 5));
            }
            if (e >= 811008 && i == 5) {
                assert(a + FINAL_CUTOFF + 5 * n <= ((e - 8) & ~31u));
            }
            auto begin = shared_begin(e - 512, i), end = shared_end(e - 512, 512, i);
            assert(begin < end && end - a >= 2112 && end <= boundary(e - 512, i + 1));
            unsigned diff = a - boundary(e - 512, i);
            assert(diff <= 448 && (end - begin) % 64 == 0);
            max_diff = diff > max_diff ? diff : max_diff;
            max_span = b - a > max_span ? b - a : max_span;
            ++cases;
        }
    }
    printf("%u cases, %u skew, %u span\n", cases, max_diff, max_span);
}
