// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host run of kernels/attn_order.hpp stage_placed (tests/test_order_host.py): a stage of X4's merge core that reads
// every partner's partial into its place when it lands and hands the places over in the fixed order, against EVERY
// order of arrival of its partners, with and without partners that never land.
//   host_placed <number of partners: 1 .. 7>
// Checked for every permutation of the partners as their order of arrival, three gap patterns of the arrivals and
// every subset of partners that never lands:
//   - the places handed over add up to the count, always (what the merge kernel's unpack side waits for);
//   - a partner is fetched once, never before it has landed, and every partner that lands within the bound is;
//   - while the stage runs, place p is handed over only when places 0 .. p are all fetched (the fixed order: the
//     merge kernel never sees a place before its partial is there); what is left when the bound runs out is handed
//     over in one piece at the end;
//   - when every partner lands nothing is handed over blank and the stage ends with the last fetch;
//   - the stage returns exactly the partners that never landed, and gives up `limit` polls after its last progress.
// Prints: cases run, the longest stage in polls.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../kernels/attn_order.hpp"

namespace {
constexpr uint32_t LIMIT = 64;

bool run(
    const std::vector<uint32_t>& order,
    const std::vector<uint32_t>& gap,
    uint32_t never,
    uint32_t n,
    uint64_t& longest) {
    const uint32_t mask = (1u << n) - 1u;
    std::vector<uint32_t> at(32, 0xFFFFFFFFu);
    uint32_t t = 0;
    for (size_t i = 0; i < order.size(); ++i) {
        t += gap[i];
        if (!((never >> order[i]) & 1u)) {
            at[order[i]] = t;
        }
    }
    uint32_t now = 0, fetched = 0, handed = 0;
    bool ok = true, flushed = false;
    const uint32_t missing = attn_order::stage_placed(
        mask,
        n,
        LIMIT,
        [&]() {
            uint32_t word = 0;
            for (uint32_t b = 0; b < 32; ++b) {
                if (at[b] <= now) {
                    word |= 1u << b;
                }
            }
            ++now;
            return word | ~mask;
        },
        [&](uint32_t fresh) {
            ok = ok && fresh != 0 && (fresh & fetched) == 0 && (fresh & ~mask) == 0;
            for (uint32_t b = 0; b < n; ++b) {
                if (((fresh >> b) & 1u) && at[b] > now - 1) {
                    ok = false;
                }
            }
            fetched |= fresh;
        },
        [&](uint32_t k) {
            ok = ok && k != 0 && !flushed;
            const uint32_t upto = handed + k;
            const uint32_t need = upto >= 32 ? 0xFFFFFFFFu : ((1u << upto) - 1u);
            if ((fetched & need) != need) {
                flushed = true;  // places without their partial: only the hand-over that ends a stage that gave up
            }
            handed = upto;
        });
    longest = std::max<uint64_t>(longest, now);
    ok = ok && handed == n && missing == (mask & never) && fetched == (mask & ~never);
    if (never == 0) {
        ok = ok && !flushed;
    } else {
        ok = ok && flushed && now >= LIMIT;
    }
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    const uint32_t n = static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 0));
    if (n < 1 || n > 7) {
        return 2;
    }
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) {
        order[i] = i;
    }
    uint64_t cases = 0, longest = 0;
    const uint32_t gaps[3] = {0, 1, 3};
    do {
        for (uint32_t pattern = 0; pattern < 3; ++pattern) {
            std::vector<uint32_t> gap(n);
            for (size_t i = 0; i < n; ++i) {
                gap[i] = gaps[(pattern + i * (pattern + 1)) % 3];
            }
            for (uint32_t never = 0; never < (1u << n); ++never) {
                if (!run(order, gap, never, n, longest)) {
                    std::printf("FAILED partners %u never %#x pattern %u\n", n, never, pattern);
                    return 1;
                }
                ++cases;
            }
        }
    } while (std::next_permutation(order.begin(), order.end()));
    std::printf("%llu %llu\n", static_cast<unsigned long long>(cases), static_cast<unsigned long long>(longest));
    return 0;
}
