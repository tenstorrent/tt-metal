// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host run of kernels/attn_live.hpp (tests/test_live_host.py): X4 of an 8-row pass cut to the rows in use, the
// coordinator's side against the merge cores' side for all 256 live masks.
//   host_live <sources: partners that land on a merge core's landing, e.g. 7>
// Per mask and source: the coordinator fills a payload as attn_coord.cpp does (for_each_sent: the partial of row u
// of that source at place k) and hands it over with count x PART bytes; the landing holds exactly those bytes, the
// rest is what an earlier pass left (marked stale). Every merge core then takes its partials as attn_merge_dm.cpp
// does (a sent row: its place in the landing; a row that is not sent: this chip's own partial of the row). Checked:
//   - a payload has between 1 and 8 partials, and exactly popcount(mask) when a row is live;
//   - a live row reads, from every source, that source's partial of THAT row, inside the bytes handed over;
//   - a row that is not live never reads a landing (nothing stale, nothing of another row);
//   - the row staging: the sent rows write disjoint slots that cover exactly the bytes handed over; no other row
//     writes;
//   - the places are a bijection of the sent rows onto 0 .. count - 1 in row order.
// Prints the masks run and the partials read from landings.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../kernels/attn_live.hpp"

namespace {
constexpr uint32_t PART = 8704, USERS = 8, STALE = 0xFFFFFFFFu;

int fail(const char* what, uint32_t mask, uint32_t a, uint32_t b) {
    std::printf("FAILED %s: mask 0x%02x, %u, %u\n", what, mask, a, b);
    return 1;
}
}  // namespace

int main(int argc, char** argv) {
    const uint32_t sources = argc > 1 ? static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 0)) : 7;
    uint64_t read = 0;
    for (uint32_t mask = 0; mask < 256; ++mask) {
        const uint32_t n = hy4v::count(mask);
        const uint32_t live = hy4v::popcount(mask);
        if (n < 1 || n > USERS || (live != 0 && n != live) || (live == 0 && n != 1)) {
            return fail("count", mask, n, live);
        }
        // the coordinator of every source: a landing of 8 slots, each tagged (source, row) or stale
        std::vector<std::vector<uint32_t>> landing(sources, std::vector<uint32_t>(USERS, STALE));
        for (uint32_t s = 0; s < sources; ++s) {
            uint32_t filled = 0;
            hy4v::for_each_sent(mask, [&](uint32_t u, uint32_t k) {
                if (k != filled || k >= n) {
                    std::exit(fail("fill order", mask, u, k));
                }
                landing[s][k] = (s << 8) | u;  // the staging slot k, sent as bytes [k PART, (k + 1) PART)
                ++filled;
            });
            if (filled * PART != n * PART) {
                return fail("bytes handed over", mask, filled, n);
            }
        }
        // the merge cores
        std::vector<uint32_t> staging(USERS, STALE);
        for (uint32_t u = 0; u < USERS; ++u) {
            const bool sent = hy4v::is_sent(mask, u);
            if (((mask >> u) & 1u) != 0 && !sent) {
                return fail("a live row is not sent", mask, u, 0);
            }
            if (!sent) {
                continue;  // (reads its own partial: no landing, no staging)
            }
            const uint32_t k = hy4v::place(mask, u);
            if (k >= n) {
                return fail("place beyond the bytes handed over", mask, u, k);
            }
            for (uint32_t s = 0; s < sources; ++s) {
                if (landing[s][k] != ((s << 8) | u)) {
                    return fail("a row read another row's partial", mask, u, landing[s][k]);
                }
                ++read;
            }
            if (staging[k] != STALE) {
                return fail("two rows in one staging slot", mask, u, k);
            }
            staging[k] = u;
        }
        for (uint32_t k = 0; k < USERS; ++k) {
            if ((k < n) != (staging[k] != STALE)) {
                return fail("row staging does not cover the bytes handed over", mask, k, n);
            }
            if (k + 1 < n && staging[k] >= staging[k + 1]) {
                return fail("row staging out of row order", mask, k, staging[k]);
            }
        }
    }
    std::printf("masks 256 sources %u read %llu\n", sources, static_cast<unsigned long long>(read));
    return 0;
}
