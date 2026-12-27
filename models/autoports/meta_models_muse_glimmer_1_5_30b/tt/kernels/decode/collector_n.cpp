// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Hub 1 NCRISC (NoC1): gathers the stream cores' activation slices and multicasts them to both strips in stream order, GRP
// slices at a time (tests/probe/gather.py: every multicast costs ~0.5 us of path set-up, so few large ones win). At the start
// of a launch it sends the users' positions and tokens to every core.
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/common.hpp"
namespace {
uint32_t sync, n_act, n_out, n_att;
uint64_t rect[2], all;
// len bytes and then word f to the n cores of a rectangle. Linked: a multicast sets up its path first (~0.3 us), one of more than 16 KB for each
// packet; so all of them and the word travel on one
void cast(uint64_t to, uint32_t src, uint32_t dst, uint32_t len, uint32_t f, uint32_t n) {
    noc_async_write_multicast(src, to | dst, len, n, true);
    noc_async_write_multicast(f, to | f, 4, n);
}
// the same to both strips. A core that has everything may send its next slice, to the same place here: not before both strips' data has left
void cast_all(uint32_t src, uint32_t dst, uint32_t len, uint32_t f) {
    noc_async_write_multicast(src, rect[0] | dst, len, 30);
    cast(rect[1], src, dst, len, f, 30);
    noc_async_writes_flushed();
    noc_async_write_multicast(f, rect[0] | f, 4, 30);
}
// `tiles` per slice, to address dst of every strip core; `wide`: the slices the helpers need to every core; `together`: start when every
// slice is in, because they land where a stream or a helper may still read
void gather(uint32_t dst, uint32_t tiles, bool wide = false, bool together = false) {
    const uint32_t len = tiles * d::TB16, buf = get_write_ptr(d::COL), f = sync + 16 * d::F_COL;
    ++n_act;
    for (uint32_t s = 0; together && s < d::STREAMS; ++s) {
        d::wait_ge(d::word(sync, d::F_ACT + s), n_act);
    }
    for (uint32_t s = 0; s < d::STREAMS; s += GRP) {
        const uint32_t n = s + GRP > d::STREAMS ? d::STREAMS - s : GRP;
        for (uint32_t k = s; k < s + n; ++k) {
            d::wait_ge(d::word(sync, d::F_ACT + k), n_act);
        }
        noc_async_writes_flushed();  // the counter's previous value has left
        n_out += n;
        *d::word(sync, d::F_COL) = n_out;
        if (HELP && wide && s >= d::WIDE) {
            cast(all, buf + s * len, dst + s * len, n * len, f, 109);
        } else if (s + n == d::STREAMS) {
            cast_all(buf + s * len, dst + s * len, n * len, f);
        } else {
            cast(rect[0], buf + s * len, dst + s * len, n * len, f, 30);
            cast(rect[1], buf + s * len, dst + s * len, n * len, f, 30);
        }
    }
}
// the users' rows of the gated attention output, written here by the prep cores
void gather_attention() {
    ++n_att;
    for (uint32_t u = 0; u < NV; ++u) {
        d::wait_ge(d::word(sync, d::F_OUT + u), n_att);
    }
    const uint32_t f = sync + 16 * d::F_COLO;
    noc_async_writes_flushed();
    *d::word(sync, d::F_COLO) = n_att;
    cast_all(A_COL, A_ACT_O, 32 * d::TB16, f);
}
}  // namespace
void kernel_main() {
    uint32_t a = 0;
    sync = get_arg_val<uint32_t>(a++);
    for (auto& r : rect) {
        const uint32_t x0 = get_arg_val<uint32_t>(a++), y0 = get_arg_val<uint32_t>(a++);
        const uint32_t x1 = get_arg_val<uint32_t>(a++), y1 = get_arg_val<uint32_t>(a++);
        r = get_noc_multicast_addr(x0, y0, x1, y1, 0);
    }
    volatile tt_l1_ptr uint32_t* st = d::word(sync, d::STATE);
    {
        const uint32_t x0 = get_arg_val<uint32_t>(a++), y0 = get_arg_val<uint32_t>(a++);
        const uint32_t x1 = get_arg_val<uint32_t>(a++), y1 = get_arg_val<uint32_t>(a++);
        all = get_noc_multicast_addr(x0, y0, x1, y1, 0);
        const uint32_t state = get_arg_val<uint32_t>(a++), tx = get_arg_val<uint32_t>(a++), ty = get_arg_val<uint32_t>(a++);
        const uint32_t tokens = get_arg_val<uint32_t>(a++);
        noc_async_read(get_noc_addr(tx, ty, tokens), POS + 4 * d::PLACES, 4 * d::PLACES);  // written by the sampler, or by the host
        invalidate_l1_cache();
        for (uint32_t u = 0; u < d::PLACES; ++u) {  // positions: resident here, one further every launch
            volatile tt_l1_ptr int32_t* p = reinterpret_cast<volatile tt_l1_ptr int32_t*>(state) + u;
            const int32_t v = *p;
            reinterpret_cast<volatile tt_l1_ptr int32_t*>(POS)[u] = v;
            *p = v < 0 ? v : v + 1;
        }
        if constexpr (GROUPS) {
            for (uint32_t u = 0; u < d::PLACES; ++u) {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(POS)[2 * d::PLACES + u] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(state)[d::PLACES + u];
            }
        }
        noc_async_read_barrier();
        noc_async_write_multicast(POS, all | POS, (GROUPS ? 12 : 8) * d::PLACES, 109);
        const uint32_t f = SYNC + 16 * d::F_POS;
        *d::word(SYNC, d::F_POS) = ++st[12];
        noc_semaphore_set_multicast(f, all | f, 109);
    }
    n_act = st[0], n_out = st[4];
    n_att = st[8];
    d::check(d::COL, A_COL);
    d::check(d::HUBIN, A_HUBIN);
    for (uint32_t l = 0; l < LAYERS; ++l) {
        if constexpr (HALVES & 1) {
            gather(A_ACT_H, d::HC, true);
            gather_attention();
        }
        if constexpr (HALVES & 2) {
            gather(A_ACT_H, d::HC, true);
            gather(A_ACT_F, d::FC, false, d::TWO);  // 32 rows: ACT_F lies in ACT_H
        }
    }
    if constexpr (HEAD) {
        gather(A_ACT_H, d::HC);
    }
    noc_async_full_barrier();
    st[0] = n_act, st[4] = n_out, st[8] = n_att;
}
