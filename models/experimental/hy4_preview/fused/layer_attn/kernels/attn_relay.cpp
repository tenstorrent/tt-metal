// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The relay on a merge core in program P2 of the attention half (fused/layer_attn/program.py; PLAN.md section 5):
// merge core i is the landing core of three cross-chip payloads, whose arrival only this core can see (a sender's
// last packet counts a word of the core it lands on). The relay turns each arrival into a go for the cores that
// read the landing:
//   X3          A_QARR reached `q_need` (the chips of head group i that take part): A_QGO + 1 on the 8 attention
//               cores of group i (one per S-block), which then assemble their query pages from this core's landing
//   X4 column   A_COLARR counted (the chip of mesh row i in this chip's column has landed its partials of this
//               chip's head group): bit i of A_COLMASK on the 8 merge cores
//   X4 row      A_ROWARR counted (the chip of mesh column i in this chip's row): bit i of A_ROWMASK on the 8 merge
//               cores
// HY4A_EARLY_Q (program.py AttnLayer(early_queries=True)): X3's arrivals are counted per SOURCE, the chip of mesh
// column j of head group i's row in this core's word j (words 0..3 of a merge core, which has no other use for
// them; the sender reports an op that was never handed over 12 words behind its counter, words 12..15, which are
// free here as well). The relay turns each into bit j of A_QGO on the group's attention cores as it comes, so that
// they read that chip's pieces of their query pages while the other chips' queries are still on the fabric
// (sm_attn_io.cpp SM_LAYER_EARLY: a page is 288 reads of 32 B, 68 ns each, 20 us after the last landing otherwise).
// The first argument is then the mask of the sources that take part; the bits of the others (their queries are the
// host's) go out at the start.
// The three are polled in one loop. The wait is bounded (HY4L_WAIT_LIMIT polls without progress): a relay that
// gives up leaves its code and what was still missing in this core's status word and ends; the readers run into
// their own bounded waits.
//
// Runtime args: q_need, expect a column arrival (0 / 1), expect a row arrival (0 / 1), this core's index, then the 8
// attention cores of group i (NoC x | y << 16), then the 8 merge cores.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#include "attn_common.hpp"

void kernel_main() {
    const uint32_t q_need = get_arg_val<uint32_t>(0);
    bool col = get_arg_val<uint32_t>(1) != 0;
    bool row = get_arg_val<uint32_t>(2) != 0;
    const uint32_t index = get_arg_val<uint32_t>(3);
    constexpr uint32_t ATT = 4, MERGE = 12, N = 8;
    bool q = true;

    auto to_all = [&](uint32_t first, uint32_t word, uint32_t value) {
        for (uint32_t i = 0; i < N; ++i) {
            const uint32_t core = get_arg_val<uint32_t>(first + i);
            noc_semaphore_inc(get_noc_addr(core & 0xFFFF, core >> 16, hy4a::word_addr(word)), value);
        }
    };
#ifdef HY4A_EARLY_Q
    constexpr uint32_t SOURCES = 4;
    uint32_t q_left = q_need & 0xFu;  // the sources still to land
    if ((~q_need & 0xFu) != 0) {
        to_all(ATT, hy4a::A_QGO, ~q_need & 0xFu);
    }
    q = q_left != 0;
#endif

    [[maybe_unused]] uint32_t col_seen = 0;
    uint32_t polls = 0;
    while (q || col || row) {
        invalidate_l1_cache();
        bool progress = false;
#ifdef HY4A_EARLY_Q
#ifndef HY4A_Q_PARTS
#define HY4A_Q_PARTS 1u  // (program.py link2 >= 5: a source's queries come as two ops, one a fabric link)
#endif
        for (uint32_t j = 0; q && j < SOURCES; ++j) {
            if (((q_left >> j) & 1u) != 0 && hy4a::word(j)[0] >= HY4A_Q_PARTS) {
                hy4a::take_word(j, HY4A_Q_PARTS);
                to_all(ATT, hy4a::A_QGO, 1u << j);
                q_left &= ~(1u << j);
                q = q_left != 0;
                progress = true;
            }
        }
#else
        if (q && hy4a::word(hy4a::A_QARR)[0] >= q_need) {
            if (q_need != 0) {
                hy4a::take_word(hy4a::A_QARR, q_need);
            }
            to_all(ATT, hy4a::A_QGO, 1);
            q = false;
            progress = true;
        }
#endif
#ifdef HY4A_X4Q
        // X4's four-link form (program.py _p2_quad): the column partner of mesh row `index` lands two pieces here,
        // the first for the two opposite-chain cores, the second for the two final-chain cores (4 arguments behind
        // the merge cores; 0xFFFFFFFF: none): bit `index` of their A_COLMASK
        // (a piece arrives in `per` hand-overs, the argument behind the four cores)
        if (col && hy4a::word(hy4a::A_COLARR)[0] >= (col_seen + 1) * get_arg_val<uint32_t>(MERGE + N + 4)) {
            for (uint32_t i = 0; i < 2; ++i) {
                const uint32_t core = get_arg_val<uint32_t>(MERGE + N + 2 * col_seen + i);
                if (core != 0xFFFFFFFFu) {
                    noc_semaphore_inc(
                        get_noc_addr(core & 0xFFFF, core >> 16, hy4a::word_addr(hy4a::A_COLMASK)), 1u << index);
                }
            }
            if (++col_seen == 2) {
                hy4a::take_word(hy4a::A_COLARR, 2 * get_arg_val<uint32_t>(MERGE + N + 4));
                col = false;
            }
            progress = true;
        }
#else
#ifndef HY4A_COL_PARTS
#define HY4A_COL_PARTS 1u  // (program.py x4="col2": the column partner's payload comes in this many hand-overs)
#endif
        if (col && hy4a::word(hy4a::A_COLARR)[0] >= HY4A_COL_PARTS) {
            hy4a::take_word(hy4a::A_COLARR, HY4A_COL_PARTS);
            to_all(MERGE, hy4a::A_COLMASK, 1u << index);
            col = false;
            progress = true;
        }
#endif
#ifndef HY4A_ROW_PARTS
#define HY4A_ROW_PARTS 1u  // (program.py link2 >= 2: the row partner's payload comes as two ops, one a fabric link)
#endif
        if (row && hy4a::word(hy4a::A_ROWARR)[0] >= HY4A_ROW_PARTS) {
            hy4a::take_word(hy4a::A_ROWARR, HY4A_ROW_PARTS);
            to_all(MERGE, hy4a::A_ROWMASK, 1u << index);
            row = false;
            progress = true;
        }
        if (progress) {
            polls = 0;
        } else if (++polls >= HY4L_WAIT_LIMIT) {
            hy4a::fail(hy4a::ST_QARR, (q ? 1u : 0u) | (col ? 2u : 0u) | (row ? 4u : 0u));
            break;
        }
    }
    noc_async_atomic_barrier();
}
