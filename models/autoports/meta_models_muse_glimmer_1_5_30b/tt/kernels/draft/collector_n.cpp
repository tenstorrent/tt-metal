// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Hub 1 NCRISC (NoC1): sends the launch's inputs to every core, then gathers activations and multicasts them to both strips, from the
// address they landed at here to the same address there (kernels/decode/collector_n.cpp says why few large multicasts).
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/common.hpp"
namespace {
uint32_t n_act, n_out, n_att, marks = 1;
uint64_t rect[2], all;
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
        const bool last = s + GRP == d::STREAMS;
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t o = 0; o < GRP * len; o += 16384) {
                const uint32_t n = GRP * len - o < 16384 ? GRP * len - o : 16384;
                noc_async_write_multicast(buf + s * len + o, rect[r] | (buf + s * len + o), n, 30);
            }
            if (!last) {
                noc_semaphore_set_multicast(f, rect[r] | f, 30);
            }
        }
        if (last) {  // a stream that has every slice may send its next one, to the same place here: not before both strips' data has left
            noc_async_writes_flushed();
            for (uint32_t r = 0; r < 2; ++r) {
                noc_semaphore_set_multicast(f, rect[r] | f, 30);
            }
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
    for (uint32_t o = 0; o < 32 * d::TB16; o += 16384) {
        const uint32_t n = 32 * d::TB16 - o < 16384 ? 32 * d::TB16 - o : 16384;
        noc_async_write_multicast(a + o, all | (a + o), n, 109);
    }
    noc_semaphore_set_multicast(f, all | f, 109);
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
    for (uint32_t r = 0; r < 2; ++r) {
        for (uint32_t o = 0; o < 32 * d::TB16; o += 16384) {
            const uint32_t n = 32 * d::TB16 - o < 16384 ? 32 * d::TB16 - o : 16384;
            noc_async_write_multicast(a + o, rect[r] | (a + o), n, 30);
        }
        noc_semaphore_set_multicast(f, rect[r] | f, 30);
    }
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
    // next positions and tokens: fields of the record (tt/spec.py), of a lane of 32 rows this half of each; the verified rows' positions: the verify's inputs, on
    // every core; the leaders: its state, here (valid before the first verify too)
    noc_async_read(get_noc_addr(wx, wy, next), in + 64, 64);
    noc_async_read(get_noc_addr(wx, wy, tokens), in + 128, 64);
    invalidate_l1_cache();
    for (uint32_t r = 0; r < 16; ++r) {
        d::at(in)[r] = d::at(POSV)[r];
        d::at(in + 192)[r] = d::at(leaders)[r] - ROW0;
        d::at(in + 256)[r] = d::at(first)[r];
    }
    noc_async_read_barrier();
    noc_async_write_multicast(in, all | in, 320, 109);
    *d::word(d::F_POS) = n;
    noc_semaphore_set_multicast(SYNC + 16 * d::F_POS, all | (SYNC + 16 * d::F_POS), 109);
    n_act = d::counted(n, STAGE_B * (5 * LAYERS - 3 * (HALVES == 1) + HEAD), 2), n_out = n_act * d::STREAMS, n_att = (n - 1) * LAYERS * STAGE_B;
    if constexpr (STAGE_A) {
        gather(0, d::TC, false);
        gather(d::ACT_H, d::HC, true);
    }
    if constexpr (STAGE_B) {
        for (uint32_t l = 0; l < LAYERS; ++l) {
            gather(d::ACT_H, d::HC, l == 0);
            gather(d::ACT_H, d::HC, true);
            gather_queries();
            gather_attention();
            if (HALVES == 1 && l + 1 == LAYERS) {
                break;
            }
            gather(d::ACT_H, d::HC, false);
            gather(d::ACT_H, d::HC, true);
            gather(d::ACT_F, d::FC, false);
        }
    }
    if constexpr (HEAD) {
        gather(d::ACT_H, d::HC, false);
    }
    noc_async_full_barrier();
}
