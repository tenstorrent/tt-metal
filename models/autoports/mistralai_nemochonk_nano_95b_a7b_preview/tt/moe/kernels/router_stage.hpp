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

// fp32 bits -> unsigned key with the same order as the float value; NaN -> +inf. Branch-free; never 0.
FORCE_INLINE uint32_t f32_order(uint32_t b) {
    b = ((b & 0x7fffffffu) > 0x7f800000u) ? 0x7f800000u : b;
    return b ^ ((uint32_t)((int32_t)b >> 31) | 0x80000000u);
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

// Top-k state of one token: running threshold = order key of the current k-th (0 until k are held; keys are never
// 0). Elements must be offered in increasing id order: then an element equal to the threshold loses the tie.
struct TopK {
    uint32_t ord[TOPK], id[TOPK], pb[TOPK];
    uint32_t cnt = 0, thr = 0;
    // n consecutive elements, ids id0.. (keys/p plain L1 pointers, read after the producing CB was waited on)
    FORCE_INLINE void scan(const uint32_t* keys, const uint32_t* p, uint32_t n, uint32_t id0) {
        uint32_t i = 0;
        // 8 loads issued back to back, one branch per 8 when nothing beats the threshold (the common case)
        for (; i + 8 <= n; i += 8) {
            uint32_t o[8];
#pragma GCC unroll 8
            for (uint32_t j = 0; j < 8; ++j) {
                o[j] = keys[i + j];
            }
            uint32_t m = 0;
#pragma GCC unroll 8
            for (uint32_t j = 0; j < 8; ++j) {
                o[j] = f32_order(o[j]);
                m = o[j] > m ? o[j] : m;
            }
            if (m <= thr) {
                continue;
            }
            for (uint32_t j = 0; j < 8; ++j) {
                if (o[j] > thr) {
                    cnt = topk_insert(ord, id, pb, cnt, TOPK, o[j], id0 + i + j, p[i + j]);
                    thr = cnt == TOPK ? ord[TOPK - 1] : 0;
                }
            }
        }
        for (; i < n; ++i) {
            const uint32_t o = f32_order(keys[i]);
            if (o > thr) {
                cnt = topk_insert(ord, id, pb, cnt, TOPK, o, id0 + i, p[i]);
                thr = cnt == TOPK ? ord[TOPK - 1] : 0;
            }
        }
    }
    // already-ordered candidate (from another record): full tie rule
    FORCE_INLINE void offer(uint32_t o, uint32_t i, uint32_t pbits) {
        cnt = topk_insert(ord, id, pb, cnt, TOPK, o, i, pbits);
        thr = cnt == TOPK ? ord[TOPK - 1] : 0;
    }
};

// keys/p: n fp32 values in L1 (contiguous, e.g. [1,32] fp32 tiles back to back). Writes a candidate record
// (ord[16] | id[16] | pbits[16], entries >= TOPK zero) to cand. Expert ids are id_base + index.
FORCE_INLINE void router_local_topk(
    volatile tt_l1_ptr uint32_t* keys, volatile tt_l1_ptr uint32_t* p, uint32_t n, uint32_t id_base,
    volatile tt_l1_ptr uint32_t* cand) {
    asm volatile("" ::: "memory");
    TopK t;
    t.scan(const_cast<const uint32_t*>(keys), const_cast<const uint32_t*>(p), n, id_base);
    for (uint32_t j = 0; j < TOPK; ++j) {
        cand[j] = j < t.cnt ? t.ord[j] : 0;
        cand[16 + j] = j < t.cnt ? t.id[j] : 0;
        cand[32 + j] = j < t.cnt ? t.pb[j] : 0;
    }
    for (uint32_t j = TOPK; j < 16; ++j) {
        cand[j] = 0;
        cand[16 + j] = 0;
        cand[32 + j] = 0;
    }
}

union F32U {
    float f;
    uint32_t u;
};

// route record {ids[16], wts[16]} from a finished top-k: wts = p / sum(p) * 3.16 (softfloat; one division)
FORCE_INLINE void route_weights(const TopK& t, volatile tt_l1_ptr uint32_t* route) {
    F32U s;
    s.f = 0.0f;
    for (uint32_t j = 0; j < t.cnt; ++j) {
        F32U v;
        v.u = t.pb[j];
        s.f += v.f;
    }
    const float scale = ROUTED_SCALE / s.f;
    for (uint32_t j = 0; j < TOPK; ++j) {
        F32U w;
        w.f = 0.0f;
        if (j < t.cnt) {
            F32U v;
            v.u = t.pb[j];
            w.f = v.f * scale;
        }
        route[j] = j < t.cnt ? t.id[j] : 0;
        route[16 + j] = w.u;
    }
    for (uint32_t j = TOPK; j < 16; ++j) {
        route[j] = 0;
        route[16 + j] = 0;
    }
}

// cands: n_rec (<= MAX_REC) candidate records back to back (CAND_WORDS each), each sorted best first (ord desc, id
// asc) and zero-padded, as router_local_topk writes them. k-way merge of the record heads (TOPK steps x n_rec
// compares, no insertion shifts). Writes the route record {uint32 ids[16], fp32 wts[16]} (entries >= TOPK zero).
constexpr uint32_t MAX_REC = 16;
FORCE_INLINE void router_finalize(
    volatile tt_l1_ptr uint32_t* cands, uint32_t n_rec, volatile tt_l1_ptr uint32_t* route) {
    uint32_t head[MAX_REC], ho[MAX_REC], hi[MAX_REC];
    for (uint32_t r = 0; r < n_rec; ++r) {
        head[r] = 0;
        ho[r] = cands[r * CAND_WORDS];
        hi[r] = cands[r * CAND_WORDS + 16];
    }
    TopK t;
    for (uint32_t k = 0; k < TOPK; ++k) {
        uint32_t best = MAX_REC, bo = 0, bi = 0;
        for (uint32_t r = 0; r < n_rec; ++r) {
            const uint32_t o = ho[r];
            if (o != 0 && (o > bo || (o == bo && hi[r] < bi))) {
                best = r;
                bo = o;
                bi = hi[r];
            }
        }
        if (best == MAX_REC) {
            break;
        }
        volatile tt_l1_ptr uint32_t* c = cands + best * CAND_WORDS;
        t.ord[k] = bo;
        t.id[k] = bi;
        t.pb[k] = c[32 + head[best]];
        t.cnt = k + 1;
        const uint32_t h = ++head[best];
        ho[best] = h < TOPK ? c[h] : 0;
        hi[best] = h < TOPK ? c[16 + h] : 0;
    }
    route_weights(t, route);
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
