// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The relay of a landing core of X4 in its four-link form (fused/layer_attn/program.py _p2_quad): the pieces of one
// op of another chip land here, one hand-over after the other, and only this core sees its arrival counter (the
// sender's last packet of a hand-over counts it). The n-th arrival is told to at most two cores: a bit in one of
// their mask words (the chain cores that read the piece: attn_x4q_dm.cpp). The count is taken off at the end.
// The wait is bounded (HY4L_WAIT_LIMIT polls without progress): the code and how many arrivals were seen go into this
// core's status word and the kernel ends; the readers run into their own bounded waits.
//
// A piece arrives in `per` hand-overs (attn_x4q_coord.cpp): it is told when its last one has been counted.
//
// Runtime args: the counter's word, pieces expected, hand-overs a piece, then per piece two targets: core (NoC
// x | y << 16; 0xFFFFFFFF: none), mask word | bit << 8.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#include "attn_common.hpp"

void kernel_main() {
    const uint32_t w = get_arg_val<uint32_t>(0);
    const uint32_t expected = get_arg_val<uint32_t>(1);
    const uint32_t per = get_arg_val<uint32_t>(2);
    constexpr uint32_t TARGETS = 2, HEAD = 3;
    uint32_t told = 0, polls = 0;
    while (told < expected) {
        invalidate_l1_cache();
        const uint32_t have = hy4a::word(w)[0] / per;
        if (have > told) {
            for (; told < have && told < expected; ++told) {
                for (uint32_t i = 0; i < TARGETS; ++i) {
                    const uint32_t core = get_arg_val<uint32_t>(HEAD + 2 * (TARGETS * told + i));
                    const uint32_t where = get_arg_val<uint32_t>(HEAD + 2 * (TARGETS * told + i) + 1);
                    if (core != 0xFFFFFFFFu) {
                        noc_semaphore_inc(
                            get_noc_addr(core & 0xFFFF, core >> 16, hy4a::word_addr(where & 0xFFu)),
                            1u << ((where >> 8) & 0x1Fu));
                    }
                }
            }
            polls = 0;
        } else if (++polls >= HY4L_WAIT_LIMIT) {
            hy4a::fail(hy4a::ST_QARR, 0xA000u | told);
            break;
        }
    }
    noc_async_atomic_barrier();
    if (told != 0) {
        hy4a::take_word(w, told * per);
    }
}
