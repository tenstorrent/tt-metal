// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Hub 1 NCRISC (NoC1): gathers the stream cores' activation slices and multicasts them to both strips in stream order, GRP
// slices at a time (tests/probe/gather.py: every multicast costs ~0.5 us of path set-up, so few large ones win).
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/common.hpp"
namespace {
uint32_t sync, n_act, n_out, n_att;
uint64_t rect[2];
void gather(uint32_t dst, uint32_t tiles) {  // `tiles` per slice, to address dst of every strip core
    const uint32_t len = tiles * d::TB16, buf = get_write_ptr(d::COL), f = sync + 16 * d::F_COL;
    ++n_act;
    for (uint32_t s = 0; s < d::STREAMS; s += GRP) {
        const uint32_t n = s + GRP > d::STREAMS ? d::STREAMS - s : GRP;
        for (uint32_t k = s; k < s + n; ++k) {
            d::wait_ge(d::word(sync, d::F_ACT + k), n_act);
        }
        noc_async_writes_flushed();  // the counter's previous value has left
        n_out += n;
        *d::word(sync, d::F_COL) = n_out;
        for (uint32_t r = 0; r < 2; ++r) {
            noc_async_write_multicast(buf + s * len, rect[r] | (dst + s * len), n * len, 30);
            noc_semaphore_set_multicast(f, rect[r] | f, 30);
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
    for (uint32_t r = 0; r < 2; ++r) {
        for (uint32_t o = 0; o < 32 * d::TB16; o += 16384) {
            const uint32_t n = 32 * d::TB16 - o < 16384 ? 32 * d::TB16 - o : 16384;
            noc_async_write_multicast(A_COL + o, rect[r] | (A_ACT_O + o), n, 30);
        }
        noc_semaphore_set_multicast(f, rect[r] | f, 30);
    }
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
    n_act = st[0], n_out = st[4];
    n_att = st[8];
    d::check(d::COL, A_COL);
    d::check(d::HUBIN, A_HUBIN);
    for (uint32_t l = 0; l < LAYERS; ++l) {
        if constexpr (HALVES & 1) {
            gather(A_ACT_H, d::HC);
            gather_attention();
        }
        if constexpr (HALVES & 2) {
            gather(A_ACT_H, d::HC);
            gather(A_ACT_F, d::FC);
        }
    }
    noc_async_full_barrier();
    st[0] = n_act, st[4] = n_out, st[8] = n_att;
}
