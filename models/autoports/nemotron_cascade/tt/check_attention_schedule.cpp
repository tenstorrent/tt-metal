// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Standalone host check for GQA_SHARE with Q_HEADS=4 and KV_LANES=12.
#include <initializer_list>
#include <cstdint>
#include <cassert>
#include <cstdio>
#include "kernels/attention_prefill_common.hpp"
int main() {
    using namespace cascade_prefill;
    int cases = 0;
    for (auto capacity : {128, 256, 512, 1024}) {
        if (extra && capacity != 1024) {
            continue;
        }
        for (unsigned length = 1; length <= capacity; length++) {
            if (capacity != 128 && length <= 128) {
                continue;
            }
            for (unsigned start : {0u, 1u, 126u, 127u, 128u, 641u, 32768u, 1048576u - length}) {
                if (start + length > 1048576) {
                    continue;
                }
                ++cases;
                const bool solo = single_page(start, length);
                const unsigned total = solo ? (length + 31) / 32 * 8 : count(length);
                const unsigned groups = solo ? 1 : lanes;
                unsigned visits[70] = {};
                if (extra) {
                    visits[0] = lanes;
                }
                unsigned sequence[110] = {}, parity[110] = {};
                for (unsigned w = 0; w < work_limit(total, groups); ++w) {
                    const unsigned core = w % wave;
                    const unsigned i = w / groups;
                    const unsigned item = work_item(core, i, total);
                    assert(item < total);
                    visits[item]++;
                    if (solo) {
                        continue;
                    }
                    const unsigned lane = w % groups;
                    const unsigned end = start + minimum(length, end_row(item));
                    const unsigned n = active(start + first_row(item));
                    if (lane >= n) {
                        continue;
                    }
                    if (paired(i, total)) {
                        assert(core < 96);
                        const unsigned peer = core / 12 % 2 ? core - 12 : core + 12;
                        const unsigned op = w - core + peer;
                        assert(op < work_limit(total, groups));
                        const unsigned other = op / groups;
                        assert(paired(other, total) && op % groups == lane);
                        assert(work_item(peer, other, total) == (item ^ 1));
                        assert(first_row(item) == first_row(item ^ 1) && end_row(item) == end_row(item ^ 1));
                        if (core < peer) {
                            assert(sequence[core] == sequence[peer]);
                            assert(parity[core] == parity[peer]);
                        }
                    }
                    const unsigned pages = (end + 127) / 128;
                    const unsigned cnt = 1 + (pages - 1 - lane) / n;
                    parity[core] ^= cnt & 1;
                    if (paired(i, total)) {
                        sequence[core] += cnt;
                    }
                }
                for (unsigned item = 0; item < total; item++) {
                    assert(visits[item] == groups);
                }
                for (unsigned c = 0; c < 96; c++) {
                    if (c / 12 % 2 == 0) {
                        assert(sequence[c] == sequence[c + 12]);
                    }
                }
            }
        }
    }
    printf("%d schedules passed for %u workers\n", cases, worker_count);
}
