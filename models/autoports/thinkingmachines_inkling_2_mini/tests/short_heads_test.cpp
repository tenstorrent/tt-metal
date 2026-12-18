// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Check that each reducer can read exactly its own pages, including
// transitions in and out of the short context assignment.
#ifdef NDEBUG
#error "Schedule validation requires assertions"
#endif
#define INK_HEAD_SHORT 1
#define INKLING_FIXED_SPLITS 1
#include "../tt/attention/sdpa.hpp"

#include <cassert>
#include <initializer_list>
int main() {
    using namespace ink::attn;
    for (bool full : {false, true}) {
        for (unsigned pos = 0; pos < (1u << 20); ++pos) {
            bool separate = split_heads(1, full, pos);
            assert(separate == (pos < 384));
            for (unsigned split = 0; split < active_splits(pos, full); ++split) {
                for (unsigned h = 0; h < 3; ++h) {
                    unsigned worker = separate ? 3 * split + h : split;
                    assert(worker < 32);
                    Schedule plan(pos, worker, 1, full);
                    assert(plan.step == 32 && plan.count >= 1);
                    assert(plan.page(0) == pos / 128 - split);
                    if (separate) {
                        assert(worker % 3 == h);
                        assert(plan.count == 1);
                    }
                }
            }
        }
        assert(!split_heads(1, full, UINT32_MAX));
        for (unsigned batch = 2; batch <= max_users; ++batch) {
            for (unsigned pos = 0; pos <= 384; ++pos) {
                assert(!split_heads(batch, full, pos));
            }
        }
    }
}
