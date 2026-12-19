// SPDX-License-Identifier: Apache-2.0
// Tournament (winner tree) merge of NH sorted candidate records (router_stage.hpp layout: ord[16] | id[16] | pb[16],
// best first, zero-terminated) into the top K, for the router's finalize (moe_router_role.cpp, NEMO_MOE_FINAL2).
// Same result as the linear k-way merge (router_finalize): the best head by (ord desc, id asc), heads with ord 0 are
// exhausted, and a full tie (never happens: expert ids are distinct) goes to the lower record index, as the linear
// scan's first maximum. Per pick log2(NH) node replays instead of NH head compares (NH = 16 at B = 1: 4 vs 16).
// No device headers: tests/host_merge_tree.cpp checks it on the host against the linear merge.
#pragma once

#include <cstdint>

namespace nemo_moe {

// rec(h): pointer (plain or volatile) to record h. Writes ord/id/pb[0..cnt), returns cnt (<= K).
template <uint32_t NH, uint32_t K, typename RecFn>
inline __attribute__((always_inline)) uint32_t merge_tree(RecFn rec, uint32_t* ord, uint32_t* id, uint32_t* pb) {
    static_assert(NH >= 2 && (NH & (NH - 1)) == 0, "NH: power of two");
    uint32_t ho[NH], hi[NH], head[NH], w[NH];  // w[n], n in [1, NH): winning record of internal node n
    for (uint32_t q = 0; q < NH; ++q) {
        head[q] = 0;
        ho[q] = rec(q)[0];
        hi[q] = rec(q)[16];
    }
    // a: left (lower indices), b: right. Exhausted (ord 0) loses; full tie -> left.
    auto better = [&](uint32_t a, uint32_t b) -> uint32_t {
        const uint32_t oa = ho[a], ob = ho[b];
        if (ob == 0) {
            return a;
        }
        if (oa == 0) {
            return b;
        }
        return (oa > ob || (oa == ob && hi[a] <= hi[b])) ? a : b;
    };
    auto node = [&](uint32_t n) {
        const uint32_t l = 2 * n, r = 2 * n + 1;
        w[n] = better(l >= NH ? l - NH : w[l], r >= NH ? r - NH : w[r]);
    };
    for (uint32_t n = NH - 1; n >= 1; --n) {
        node(n);
    }
    uint32_t cnt = 0;
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t q = w[1];
        const uint32_t o = ho[q];
        if (o == 0) {
            break;
        }
        const auto c = rec(q);
        ord[k] = o;
        id[k] = hi[q];
        pb[k] = c[32 + head[q]];
        cnt = k + 1;
        const uint32_t h = ++head[q];
        ho[q] = h < K ? c[h] : 0;
        hi[q] = h < K ? c[16 + h] : 0;
        for (uint32_t n = (NH + q) >> 1; n >= 1; n >>= 1) {
            node(n);
        }
    }
    return cnt;
}

}  // namespace nemo_moe
