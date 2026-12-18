// SPDX-License-Identifier: Apache-2.0
// Router stage (NemoChonk latent shortcut MoE, ARCH.md §5.1), reusable inside a fused program.
//
//   p = sigmoid(r) (fp32), key = p + router_bias (fp32), ids = top-10(key) (ties -> lower expert index, NaN -> +inf),
//   wts = p[ids] / sum(p[ids]) * 3.16
//
// Split for TP: each chip holds the gate logits of its 128 experts (gate column-split). Exact two-level selection:
//   1. TRISC  router_scores<>()     sigmoid + bias of the chip's logits on the SFPU (fp32 DEST, unpack-to-dest fp32)
//   2. DM     router_local_topk()   top-10 of the chip's 128 keys -> 10 candidates (key order, global id, p)
//   3. (framework) all-gather the candidate records over the 4 chips (4 x 192 B)
//   4. DM     router_finalize()     top-10 of the 40 candidates (same on every chip: identical inputs, same order)
//                                   -> route record {uint32 ids[16], fp32 wts[16]} for the expert workers
// The global top-10 is always inside the union of per-chip top-10s, so this equals top-10 over all 512 keys.
// A single chip with all 512 logits can call router_local_topk once with n = 512 instead.
#pragma once

#include <cstdint>

namespace nemo_moe {

constexpr uint32_t TOPK = 10;
constexpr uint32_t CAND_WORDS = 48;  // candidate record: ord[16], id[16], pbits[16] (uint32), 192 B
constexpr float ROUTED_SCALE = 3.16f;

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)

// fp32 bits -> unsigned key with the same order as the float value; NaN -> +inf.
FORCE_INLINE uint32_t f32_order(uint32_t b) {
    if ((b & 0x7fffffffu) > 0x7f800000u) {
        b = 0x7f800000u;
    }
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Keeps the k best (ord desc, id asc) in ord[0..k-1]/id/pb, sorted best first. Returns the new count.
FORCE_INLINE uint32_t topk_insert(
    uint32_t* ord, uint32_t* id, uint32_t* pb, uint32_t cnt, uint32_t k, uint32_t o, uint32_t i, uint32_t p) {
    if (cnt == k) {
        // reject unless strictly better than the current worst
        if (o < ord[k - 1] || (o == ord[k - 1] && i > id[k - 1])) {
            return cnt;
        }
        cnt = k - 1;
    }
    uint32_t pos = cnt;
    while (pos > 0 && (o > ord[pos - 1] || (o == ord[pos - 1] && i < id[pos - 1]))) {
        ord[pos] = ord[pos - 1];
        id[pos] = id[pos - 1];
        pb[pos] = pb[pos - 1];
        --pos;
    }
    ord[pos] = o;
    id[pos] = i;
    pb[pos] = p;
    return cnt + 1;
}

// keys/p: n fp32 values in L1 (contiguous, e.g. [1,32] fp32 tiles back to back). Writes a candidate record
// (ord[16] | id[16] | pbits[16], entries >= TOPK zero) to cand. Expert ids are id_base + index.
FORCE_INLINE void router_local_topk(
    volatile tt_l1_ptr uint32_t* keys, volatile tt_l1_ptr uint32_t* p, uint32_t n, uint32_t id_base,
    volatile tt_l1_ptr uint32_t* cand) {
    uint32_t ord[TOPK], id[TOPK], pb[TOPK];
    uint32_t cnt = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t o = f32_order(keys[i]);
        if (cnt == TOPK && o < ord[TOPK - 1]) {
            continue;  // fast reject (ids increase, so equal keys also lose)
        }
        cnt = topk_insert(ord, id, pb, cnt, TOPK, o, id_base + i, p[i]);
    }
    for (uint32_t j = 0; j < 16; ++j) {
        cand[j] = j < cnt ? ord[j] : 0;
        cand[16 + j] = j < cnt ? id[j] : 0;
        cand[32 + j] = j < cnt ? pb[j] : 0;
    }
}

union F32U {
    float f;
    uint32_t u;
};

// cands: n_rec candidate records back to back (CAND_WORDS each). Writes the route record
// {uint32 ids[16], fp32 wts[16]} (entries >= TOPK zero).
FORCE_INLINE void router_finalize(
    volatile tt_l1_ptr uint32_t* cands, uint32_t n_rec, volatile tt_l1_ptr uint32_t* route) {
    uint32_t ord[TOPK], id[TOPK], pb[TOPK];
    uint32_t cnt = 0;
    for (uint32_t r = 0; r < n_rec; ++r) {
        volatile tt_l1_ptr uint32_t* c = cands + r * CAND_WORDS;
        for (uint32_t j = 0; j < TOPK; ++j) {
            cnt = topk_insert(ord, id, pb, cnt, TOPK, c[j], c[16 + j], c[32 + j]);
        }
    }
    F32U s;
    s.f = 0.0f;
    for (uint32_t j = 0; j < cnt; ++j) {
        F32U v;
        v.u = pb[j];
        s.f += v.f;
    }
    for (uint32_t j = 0; j < 16; ++j) {
        F32U w;
        w.f = 0.0f;
        if (j < cnt) {
            F32U v;
            v.u = pb[j];
            w.f = v.f / s.f * ROUTED_SCALE;
        }
        route[j] = j < cnt ? id[j] : 0;
        route[16 + j] = w.u;
    }
}

#endif  // NCRISC / BRISC

}  // namespace nemo_moe

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

namespace nemo_moe {
using namespace ckernel;

// cb_logit, cb_bias: n_tiles fp32 [1,32] tiles each, both unpacked to DEST as fp32 (UnpackToDestFp32 on both CBs);
// pushes n_tiles fp32 tiles to cb_p (sigmoid) and cb_key (sigmoid + bias). Needs fp32_dest_acc_en.
template <uint32_t cb_logit, uint32_t cb_bias, uint32_t cb_p, uint32_t cb_key>
ALWI void router_scores(uint32_t n_tiles) {
    cb_wait_front(cb_logit, n_tiles);
    cb_wait_front(cb_bias, n_tiles);
    cb_reserve_back(cb_p, n_tiles);
    cb_reserve_back(cb_key, n_tiles);
    for (uint32_t t = 0; t < n_tiles; ++t) {
        tile_regs_acquire();
        copy_init(cb_logit);
        copy_tile(cb_logit, t, 0);
        sigmoid_tile_init<false>();
        sigmoid_tile<VectorMode::RC, false>(0);
        copy_init(cb_bias);
        copy_tile(cb_bias, t, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_p, t);
        pack_tile<true>(1, cb_key, t);
        tile_regs_release();
    }
    cb_push_back(cb_p, n_tiles);
    cb_push_back(cb_key, n_tiles);
    cb_pop_front(cb_logit, n_tiles);
    cb_pop_front(cb_bias, n_tiles);
}

}  // namespace nemo_moe
#endif  // TRISC
