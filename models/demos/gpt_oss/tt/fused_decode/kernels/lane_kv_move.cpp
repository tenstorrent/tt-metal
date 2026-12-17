// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// (DFLASH_LANE_TREE, dflash/batched.py _lane_kv_move) after the tree walk (lane_tree_walk.cpp): each tree user's
// accepted off-chain slots' K / V rows move to their logical positions (record [n, (src, dst) x n] per user), in every
// target layer (BFP8_b caches; full-attention layers by the page table, sliding ones by the sliding page table) and
// every drafter layer (BF16 caches, the drafter's page table): per (kv head, head tile) the source and destination
// tiles read, the row copied (BFP8_b: its face rows' shared exponent and mantissas; BF16: its face rows), the
// destination written back; moves in record order (no move reads an earlier move's destination). Units (layer l, user
// u) = l U + u, layers 0 .. NT - 1 the target's, NT .. NT + ND - 1 the drafter's; a core runs units [lo, hi).
//
// runtime args: [lo, hi]; common runtime args: [mv, pt, pt_swa, pt_draft, swa mask (bit l: target layer l sliding),
// (k, v) x NT target caches, (k, v) x ND drafter caches]
// compile-time args: [U, NT, ND, nkv_t, nkv_d, block_t, block_d, pt_page_t, pt_page_d, cb, accessors (mv, target kv,
// target pt, drafter kv, drafter pt)]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace {
template <bool BFP8>
inline void copy_row(uint32_t S, uint32_t Dst, uint32_t rs, uint32_t rd) {
    for (uint32_t hh = 0; hh < 2; ++hh) {
        const uint32_t fs = (rs >> 4) * 2 + hh, fd = (rd >> 4) * 2 + hh;
        if constexpr (BFP8) {
            reinterpret_cast<volatile tt_l1_ptr uint8_t*>(Dst)[fd * 16 + (rd & 15)] =
                reinterpret_cast<volatile tt_l1_ptr uint8_t*>(S)[fs * 16 + (rs & 15)];
            volatile tt_l1_ptr uint32_t* ms =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(S + 64 + fs * 256 + (rs & 15) * 16);
            volatile tt_l1_ptr uint32_t* md =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(Dst + 64 + fd * 256 + (rd & 15) * 16);
            for (uint32_t q = 0; q < 4; ++q) {
                md[q] = ms[q];
            }
        } else {
            volatile tt_l1_ptr uint32_t* ms =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(S + fs * 512 + (rs & 15) * 32);
            volatile tt_l1_ptr uint32_t* md =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(Dst + fd * 512 + (rd & 15) * 32);
            for (uint32_t q = 0; q < 8; ++q) {
                md[q] = ms[q];
            }
        }
    }
}

// the page-table entry e of row u (a 64-byte aligned read into scr)
template <typename PT>
inline uint32_t pt_entry(const PT& s_pt, uint32_t u, uint32_t e, uint32_t scr) {
    noc_async_read(s_pt.get_noc_addr(u) + ((e * 4) & ~63u), scr, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr)[e & 15];
}

// one move (position src -> dst) of one layer's K and V caches (nkv heads x 2 head tiles each)
template <bool BFP8, typename KV>
inline void move_layer(
    const KV& s_k,
    const KV& s_v,
    uint32_t nkv,
    uint32_t tpb,
    uint32_t bs,
    uint32_t bd,
    uint32_t src,
    uint32_t dst,
    uint32_t block,
    uint32_t tl) {
    constexpr uint32_t tb = BFP8 ? 1088 : 2048;
    const uint32_t trs = (src % block) / 32, trd = (dst % block) / 32;
    const bool same = bs == bd && trs == trd;
    uint32_t i = 0;
    for (uint32_t kv = 0; kv < 2; ++kv) {
        for (uint32_t h = 0; h < nkv; ++h) {
            for (uint32_t t = 0; t < 2; ++t) {
                const uint32_t ids = ((bs * nkv + h) * tpb + trs) * 2 + t, idd = ((bd * nkv + h) * tpb + trd) * 2 + t;
                noc_async_read((kv ? s_v : s_k).get_noc_addr(ids), tl + (2 * i) * tb, tb);
                if (!same) {
                    noc_async_read((kv ? s_v : s_k).get_noc_addr(idd), tl + (2 * i + 1) * tb, tb);
                }
                ++i;
            }
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t j = 0; j < i; ++j) {
        const uint32_t S = tl + 2 * j * tb, D = same ? S : S + tb;
        copy_row<BFP8>(S, D, src % 32, dst % 32);
    }
    i = 0;
    for (uint32_t kv = 0; kv < 2; ++kv) {
        for (uint32_t h = 0; h < nkv; ++h) {
            for (uint32_t t = 0; t < 2; ++t) {
                const uint32_t idd = ((bd * nkv + h) * tpb + trd) * 2 + t;
                noc_async_write(tl + (2 * i + (same ? 0 : 1)) * tb, (kv ? s_v : s_k).get_noc_addr(idd), tb);
                ++i;
            }
        }
    }
    noc_async_write_barrier();  // (the next move may read these tiles)
}
}  // namespace

void kernel_main() {
    constexpr uint32_t U = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t ND = get_compile_time_arg_val(2);
    constexpr uint32_t nkv_t = get_compile_time_arg_val(3);
    constexpr uint32_t nkv_d = get_compile_time_arg_val(4);
    constexpr uint32_t block_t = get_compile_time_arg_val(5);
    constexpr uint32_t block_d = get_compile_time_arg_val(6);
    constexpr uint32_t pt_page_t = get_compile_time_arg_val(7);
    constexpr uint32_t pt_page_d = get_compile_time_arg_val(8);
    constexpr uint32_t cb = get_compile_time_arg_val(9);
    constexpr auto a_mv = TensorAccessorArgs<10>();
    constexpr auto a_kt = TensorAccessorArgs<a_mv.next_compile_time_args_offset()>();
    constexpr auto a_pt = TensorAccessorArgs<a_kt.next_compile_time_args_offset()>();
    constexpr auto a_kd = TensorAccessorArgs<a_pt.next_compile_time_args_offset()>();
    constexpr auto a_pd = TensorAccessorArgs<a_kd.next_compile_time_args_offset()>();
    const uint32_t lo = get_arg_val<uint32_t>(0), hi = get_arg_val<uint32_t>(1);

    cb_reserve_back(cb, 1);
    const uint32_t base = (get_write_ptr(cb) + 63) & ~63u;
    constexpr uint32_t MB = (U * 64 + 63) / 64 * 64;
    const uint32_t mvb = base, scr = mvb + MB, tl = scr + 64;  // [records | pt scratch | tiles]
    noc_async_read(TensorAccessor(a_mv, get_common_arg_val<uint32_t>(0), U * 64).get_noc_addr(0), mvb, U * 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr int32_t* MV = reinterpret_cast<volatile tt_l1_ptr int32_t*>(mvb);
    const auto s_pt = TensorAccessor(a_pt, get_common_arg_val<uint32_t>(1), pt_page_t);
    const auto s_ps = TensorAccessor(a_pt, get_common_arg_val<uint32_t>(2), pt_page_t);
    const auto s_pd = TensorAccessor(a_pd, get_common_arg_val<uint32_t>(3), pt_page_d);
    const uint32_t swa = get_common_arg_val<uint32_t>(4);
    for (uint32_t unit = lo; unit < hi; ++unit) {
        const uint32_t l = unit / U, u = unit % U;
        const int32_t n = MV[16 * u];
        if (n <= 0 || n > 7) {
            continue;
        }
        const bool target = l < NT;
        const uint32_t kc = get_common_arg_val<uint32_t>(5 + 2 * l), vc = get_common_arg_val<uint32_t>(6 + 2 * l);
        for (int32_t m = 0; m < n; ++m) {
            const uint32_t src = static_cast<uint32_t>(MV[16 * u + 1 + 2 * m]);
            const uint32_t dst = static_cast<uint32_t>(MV[16 * u + 2 + 2 * m]);
            if (target) {
                const auto& s_p = ((swa >> l) & 1) ? s_ps : s_pt;
                const uint32_t bs = pt_entry(s_p, u, src / block_t, scr), bd = pt_entry(s_p, u, dst / block_t, scr);
                const auto s_k = TensorAccessor(a_kt, kc, 1088), s_v = TensorAccessor(a_kt, vc, 1088);
                move_layer<true>(s_k, s_v, nkv_t, block_t / 32, bs, bd, src, dst, block_t, tl);
            } else {
                const uint32_t bs = pt_entry(s_pd, u, src / block_d, scr), bd = pt_entry(s_pd, u, dst / block_d, scr);
                const auto s_k = TensorAccessor(a_kd, kc, 2048), s_v = TensorAccessor(a_kd, vc, 2048);
                move_layer<false>(s_k, s_v, nkv_d, block_d / 32, bs, bd, src, dst, block_d, tl);
            }
        }
    }
}
