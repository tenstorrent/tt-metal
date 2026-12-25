// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// One row's owner. Of the chip's tile maxima the row's top_k best tiles hold all of its top_k best values: read just
// those, keep the best top_k, exchange them through the hub, merge the four chips' lists, draw, write the token.
#include "api/dataflow/dataflow_api.h"
#include "common.hpp"

static void wait_and_clear(uint32_t address, uint32_t n) {
    auto* w = sampler::at(address);
    do {
        invalidate_l1_cache();
    } while (*w != n);
    *w = 0;
}

void kernel_main() {
    using namespace sampler;
    const uint32_t scratch = get_arg_val<uint32_t>(0), row = get_arg_val<uint32_t>(1), logits = get_arg_val<uint32_t>(2);
    const uint32_t face = get_arg_val<uint32_t>(3), params = get_arg_val<uint32_t>(4), position = get_arg_val<uint32_t>(5);
    const uint32_t hub_x = get_arg_val<uint32_t>(6), hub_y = get_arg_val<uint32_t>(7), hub = get_arg_val<uint32_t>(8);
    const uint32_t hub_list = get_arg_val<uint32_t>(9), hub_stride = get_arg_val<uint32_t>(10);  // + parity * stride
    const uint32_t token = get_arg_val<uint32_t>(11), sources = get_arg_val<uint32_t>(12);
    const uint32_t values = get_arg_val<uint32_t>(13);  // scratch after the maxima: values, own list, the four lists
    const uint32_t source = get_arg_addr(14);  // per logits core: x, y, tiles, first id; ascending ids
    const auto src = [&](uint32_t s, uint32_t i) { return at(source)[4 * s + i]; };
    const uint32_t maxima = scratch + DATA, own = values + K * 128, lists = own + LIST;

    invalidate_l1_cache();
    Params par;
    for (uint32_t i = 0; i < 8; i++) reinterpret_cast<uint32_t*>(&par)[i] = at(params)[i];
    const int32_t pos = *at<int32_t>(position);
    const uint32_t run = *at(scratch + SEQ) + 1;
    *at(scratch + SEQ) = run;

    const uint64_t t0 = get_timestamp();
    const auto clock = [&]() { return uint32_t(get_timestamp() - t0); };
    uint32_t time[4] = {};  // after the maxima arrived: tiles chosen / values chosen / sorted; weights and draw
    wait_and_clear(scratch + ARRIVED, sources);
    time[3] = clock();
    static constinit Best best(1);  // too large for the stack
    best.cap = par.k;
    best.n = 0;
    if (pos >= 0) {
        static uint32_t count[256];
        const auto maxima_of = [&](uint32_t s) { return reinterpret_cast<const int32_t*>(maxima + s * MAXIMA); };
        const auto tiles_of = [&](uint32_t s) { return src(s, 2); };
        const int32_t enough = threshold(maxima_of, tiles_of, sources, best.cap, count);
        for (uint32_t s = 0; s < sources; s++) {
            const auto* m = maxima_of(s);
            for (uint32_t t = 0, n = tiles_of(s); t < n; t++) {
                if (m[t] >= enough && (best.n < best.cap || m[t] > best.h[0].key)) best.add({m[t], s << 8 | t});
            }
        }
        time[0] = clock();
        const uint32_t n = best.n;
        const int32_t floor = best.floor();  // `top_k` values reach it: nothing below can be among the best
        uint32_t first[K];
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t s = best.h[i].id >> 8, t = best.h[i].id & 0xFF;
            const uint64_t from = get_noc_addr(src(s, 0), src(s, 1), logits + 2 * face * t + 64 * row);
            noc_async_read(from, values + 128 * i, 64);
            noc_async_read(from + face, values + 128 * i + 64, 64);
            first[i] = src(s, 3) + 32 * t;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        best.n = 0;
        for (uint32_t i = 0; i < n; i++) {
            const auto* v = reinterpret_cast<const int32_t*>(values + 128 * i);
            if (floor > 0) {  // positive values: the raw bits are in order, and no negative one passes
                for (uint32_t j = 0; j < 32; j++) {
                    if (v[j] >= floor) best.add({v[j], first[i] + j});
                }
            } else {
                for (uint32_t j = 0; j < 32; j++) {
                    const int32_t k = key_of(v[j]);
                    if (k >= floor) best.add({k, first[i] + j});
                }
            }
        }
        time[1] = clock();
        best.sort();
    }
    time[2] = clock();
    auto* list = at<int32_t>(own);
    for (uint32_t i = 0; i < K; i++) {
        list[2 * i] = i < best.n ? best.h[i].key : LOWEST;
        list[2 * i + 1] = i < best.n ? int32_t(best.h[i].id) : 0;
    }
    noc_async_write(own, get_noc_addr(hub_x, hub_y, hub_list + (run & 1) * hub_stride), LIST);
    noc_async_writes_flushed();  // an increment leaves by another command buffer and would overtake the write
    noc_semaphore_inc(get_noc_addr(hub_x, hub_y, hub + ARRIVED), 1);

    wait_and_clear(scratch + LISTS, 1);
    const uint32_t t1 = clock();
    uint32_t out = 0;
    if (pos >= 0) {
        const Cand* l[4];
        for (uint32_t c = 0; c < 4; c++) l[c] = reinterpret_cast<const Cand*>(lists + c * LIST);
        const uint32_t n = merge(l, 4, par.k, best.h);
        uint32_t drawn = 0;
        if (n > 1) {  // the weights take five RISCs: the list goes where all can read it
            auto* merged = reinterpret_cast<Cand*>(lists);
            for (uint32_t i = 0; i < n; i++) merged[i] = best.h[i];
            for (uint32_t i = 1; i < PARTS; i++) *at(scratch + GO + 16 * i) = 1 + n;
            auto* w = reinterpret_cast<uint32_t*>(lists + LIST);
            weights(best.h, n, par, w, 0, PARTS);
            for (uint32_t i = 1; i < PARTS; i++) wait_and_clear(scratch + DONE + 16 * i, 1);
            drawn = draw(w, n, par, pos + 1);
        } else {
            for (uint32_t i = 1; i < PARTS; i++) *at(scratch + GO + 16 * i) = 1;
        }
        out = best.h[drawn].id;
        *at<int32_t>(position) = pos + 1;
    } else {
        for (uint32_t i = 1; i < PARTS; i++) *at(scratch + GO + 16 * i) = 1;
    }
    for (uint32_t i = 0; i < 3; i++) at(scratch + TIMES)[i] = time[i] - time[3];
    at(scratch + TIMES)[3] = clock() - t1;
    const uint32_t word = own + (token & 15);  // same alignment on both sides; the list is not needed any more
    *at(word) = out;
    noc_async_write(word, get_noc_addr(hub_x, hub_y, token), 4);
    noc_async_writes_flushed();
    noc_semaphore_inc(get_noc_addr(hub_x, hub_y, hub + TOKENS), 1);
    noc_async_full_barrier();
}
