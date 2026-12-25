// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// What the two data movement kernels of a spare core share: where the keys and values of a head are.
// Compile-time args: St, M, Kc
// Runtime args: x, y of the group cores [head][M]

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "layout.h"

using namespace layout;

constexpr uint32_t St = get_compile_time_arg_val(0);
constexpr uint32_t M = get_compile_time_arg_val(1);
constexpr uint32_t Kc = get_compile_time_arg_val(2);
using P = Keep<Kc>;

inline uint64_t group_core(uint32_t h, uint32_t j, uint32_t addr) {
    const uint32_t a = 2 * (h * M + j);
    return get_noc_addr(get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), addr);
}

// Waits until all cores of the head have filled their buffer; returns its address.
inline uint32_t wait_kept(uint32_t h) {
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(h)), M);
    return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_base));
}

// Goes through the keys of a head in order: f(core, first key in its chunk, keys, place in the unit) per run of one core.
struct Keys {
    uint32_t j = 0, at = 0;
    template <class F>
    void take(uint32_t n, F f) {
        for (uint32_t done = 0; done < n;) {
            const uint32_t left = St / M + (j >= M - St % M ? 1 : 0) - at;
            const uint32_t run = left < n - done ? left : n - done;
            f(j, at, run, done);
            done += run;
            at += run;
            if (run == left) {
                ++j;
                at = 0;
            }
        }
    }
};
