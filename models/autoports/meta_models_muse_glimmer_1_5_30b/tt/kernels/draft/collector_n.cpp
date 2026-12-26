// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Hub 1 NCRISC (NoC1): sends the launch's inputs to every core, then gathers activations and multicasts them to both strips, from the
// address they landed at here to the same address there (kernels/decode/collector_n.cpp says why few large multicasts).
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/common.hpp"
namespace {
uint32_t n_act, n_out, n_att, marks = 1;
uint64_t rect[2], all;
// len bytes at a and then word f to the n cores of a rectangle, on one path (kernels/decode/collector_n.cpp)
void cast(uint64_t to, uint32_t a, uint32_t len, uint32_t f, uint32_t n) {
    noc_async_write_multicast(a, to | a, len, n, true);
    noc_async_write_multicast(f, to | f, 4, n);
}
// the same to both strips. A stream that has everything may send its next slice, to the same place here: not before both strips' data has left
void cast_all(uint32_t a, uint32_t len, uint32_t f) {
    noc_async_write_multicast(a, rect[0] | a, len, 30);
    cast(rect[1], a, len, f, 30);
    noc_async_writes_flushed();
    noc_async_write_multicast(f, rect[0] | f, 4, 30);
}
// `tiles` per slice, to arena unit `to`. together: start when every slice is in, because the slices land where some stream may still read
void gather(uint32_t to, uint32_t tiles, bool together) {
    constexpr uint32_t GRP = 2;
    const uint32_t len = tiles * d::TB16, buf = d::addr(to), f = SYNC + 16 * d::F_COL;
    ++n_act;
    for (uint32_t s = 0; together && s < d::STREAMS; ++s) {
        d::wait_ge(d::F_ACT + s, n_act);
    }
    for (uint32_t s = 0; s < d::STREAMS; s += GRP) {
        for (uint32_t k = s; k < s + GRP; ++k) {
            d::wait_ge(d::F_ACT + k, n_act);
        }
        noc_async_writes_flushed();  // the counter's previous value has left
        n_out += GRP;
        *d::word(d::F_COL) = n_out;
        const uint32_t a = buf + s * len;
        if (s + GRP < d::STREAMS) {
            cast(rect[0], a, GRP * len, f, 30);
            cast(rect[1], a, GRP * len, f, 30);
        } else {
            cast_all(a, GRP * len, f);
        }
    }
    d::mark(marks++);
}
// the queries, 4 tiles from each head's prep core, to every core: one flight, because eight multicasts from the prep cores block each other
// (up to 55 us) where they cross the SDPA cores' results
void gather_queries() {
    for (uint32_t h = 0; h < 8; ++h) {
        d::wait_ge(d::F_Q + h, n_att + 1);
    }
    const uint32_t f = SYNC + 16 * d::F_QALL, a = d::addr(d::Q);
    noc_async_writes_flushed();
    *d::word(d::F_QALL) = n_att + 1;
    cast(all, a, 32 * d::TB16, f, 109);
    d::mark(marks++);
}
// the attention output, 4 tiles from each head's prep core
void gather_attention() {
    ++n_att;
    for (uint32_t h = 0; h < 8; ++h) {
        d::wait_ge(d::F_OUT + h, n_att);
    }
    const uint32_t f = SYNC + 16 * d::F_COLO, a = d::addr(d::ACT_F);
    noc_async_writes_flushed();
    *d::word(d::F_COLO) = n_att;
    cast_all(a, 32 * d::TB16, f);
    d::mark(marks++);
}
uint64_t box(uint32_t a) {
    return get_noc_multicast_addr(get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_arg_val<uint32_t>(a + 2), get_arg_val<uint32_t>(a + 3), 0);
}
}  // namespace
void kernel_main() {
    rect[0] = box(0), rect[1] = box(4), all = box(8);
    const uint32_t wx = get_arg_val<uint32_t>(12), wy = get_arg_val<uint32_t>(13), next = get_arg_val<uint32_t>(14), tokens = get_arg_val<uint32_t>(15);
    const uint32_t first = get_arg_val<uint32_t>(16), leaders = get_arg_val<uint32_t>(17);
    const uint32_t n = d::launch(), in = SYNC + d::INPUTS;
    d::mark(0);
    // next positions and tokens: fields of the record (tt/spec.py); the verified rows' positions: the verify's inputs, on every core; the
    // leaders: its state, here (valid before the first verify too)
    constexpr uint32_t PLACES = d::TWO ? 32 : 16, FIELD = 4 * d::PLACES;
    noc_async_read(get_noc_addr(wx, wy, next), in + FIELD, 4 * PLACES);
    noc_async_read(get_noc_addr(wx, wy, tokens), in + 2 * FIELD, 4 * PLACES);
    invalidate_l1_cache();
    for (uint32_t r = 0; r < PLACES; ++r) {
        d::at(in)[r] = d::at(POSV)[r];
        d::at(in + 3 * FIELD)[r] = d::at(leaders)[r];
        d::at(in + 4 * FIELD)[r] = d::at(first)[r];
    }
    noc_async_read_barrier();
    noc_async_write_multicast(in, all | in, 5 * FIELD, 109);
    *d::word(d::F_POS) = n;
    noc_semaphore_set_multicast(SYNC + 16 * d::F_POS, all | (SYNC + 16 * d::F_POS), 109);
    n_act = d::counted(n, STAGE_B * (5 * LAYERS - 3 * (HALVES == 1) + HEAD), 2), n_out = n_act * d::STREAMS, n_att = (n - 1) * LAYERS * STAGE_B;
    if constexpr (STAGE_A) {
        gather(0, d::TC, false);
        gather(d::ACT_H, d::HC, true);
    }
    if constexpr (STAGE_B) {
        for (uint32_t l = 0; l < LAYERS; ++l) {
            gather(d::ACT_H, d::HC, d::TWO || l == 0);  // 32 rows: ACT_F lies in ACT_H
            gather(d::ACT_H, d::HC, true);
            gather_queries();
            gather_attention();
            if (HALVES == 1 && l + 1 == LAYERS) {
                break;
            }
            gather(d::ACT_H, d::HC, d::TWO);
            gather(d::ACT_H, d::HC, true);
            gather(d::ACT_F, d::FC, d::TWO);
        }
    }
    if constexpr (HEAD) {
        gather(d::ACT_H, d::HC, d::TWO);
    }
    noc_async_full_barrier();
}
