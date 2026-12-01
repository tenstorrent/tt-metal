// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The head's routing exchange (included by head_route.cpp; NCRISC, NOC1: L1-to-L1 writes and posted DRAM writes, no
// DRAM reads). After the main loop every core of the chip holds records t | k << 16 | e << 20 (token t, its k-th
// pick, expert e) for the tokens it owns. Every core is a source; core ids below NOWN are also owners, owner o of the
// experts [EPO o, EPO (o + 1)). exchange() turns the records into the head's outputs:
//   B. Each source sorts its records by owner (stable) into a scratch list, each owner's run padded with PAD to a
//      multiple of 4 records (16 B), and sends every owner its padded count (word me of the owner's counts_in, + 1 so
//      that 0 means "not yet written"). An owner turns the NC counts into offsets (sources in core order) and returns
//      them (word o of each source's offsets_in, + 1 likewise); each source writes its runs into the owners' record
//      buffers, then + 1 on each owner's arrival semaphore once the writes are acknowledged. Every counts_in /
//      offsets_in word is written once a launch and cleared once read, so the words are zero again for the next one.
//   C. Each owner sorts its records by expert (stable) into per-expert lists, each padded to a multiple of 32
//      entries: token list entries t (padding T, x's zero row) and result-row list entries t S + k (padding T S).
//      Each list goes to its expert's page of the token / result-row list tensors (posted). The owner writes its
//      experts' counts into core 0's all_counts, then + 1 on core 0's done semaphore; core 0 writes the counts page
//      (posted). An owner whose records exceed CAP writes no lists and count 0xFFFFFFFF for its experts (the host
//      raises on it).
//   Fence: after the posted writes, an acknowledged 4-B write into every DRAM bank (one page of the fence tensor a
//   bank), same NoC and VC: every earlier posted write has landed when the kernel exits.
//
// The including kernel's CT args, first in its list (its own follow at ct_end):
//   0 K (picks a token), 1 NE (experts), 2 S (result rows a token), 3 EPO (experts an owner), 4 NOWN (owner cores),
//   5 NC (cores of the chip), 6 CAP (records an owner takes), 7 RS (entries a list page),
//   8 w_staging (32 rows of 16 fp32 words: the gate-weight rows before their DRAM writes), 9 records, 10 sorted
//   (records by owner, padded), 11 counts_in (NC words), 12 offsets_in (NOWN words), 13 owner_records (CAP words; in
//   W_r^T's L1, free after the chip barrier), 14 token_lists, 15 row_lists (the owner's lists), 16 all_counts (NE
//   words, core 0), 17 scratch (3 x 256 words: per-owner counts, run starts, fill cursors - off the small stack), then
//   TensorAccessorArgs of w, the token lists, the result-row lists, the counts, the fence tensor.
// Semaphores 0 (owner: arrivals from the sources) and 1 (core 0: owners done).
#pragma once

#include "api/dataflow/dataflow_api.h"

namespace wsr {

constexpr uint32_t PAD = 0xFFFFFFFFu;  // (padding record; also the overflow count)

template <typename T>
FORCE_INLINE volatile tt_l1_ptr T* p(uint32_t a) {
    return reinterpret_cast<volatile tt_l1_ptr T*>(a);
}

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

// the index of a 32 x 32 tile's element (r, c), 4-byte elements, faces of 16 x 16
FORCE_INLINE uint32_t at(uint32_t r, uint32_t c) { return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15); }

constexpr uint32_t K = get_compile_time_arg_val(0);
constexpr uint32_t NE = get_compile_time_arg_val(1);
constexpr uint32_t S = get_compile_time_arg_val(2);
constexpr uint32_t EPO = get_compile_time_arg_val(3);
constexpr uint32_t NOWN = get_compile_time_arg_val(4);
constexpr uint32_t NC = get_compile_time_arg_val(5);
constexpr uint32_t CAP = get_compile_time_arg_val(6);
constexpr uint32_t RS = get_compile_time_arg_val(7);
constexpr uint32_t w_staging = get_compile_time_arg_val(8);
constexpr uint32_t records = get_compile_time_arg_val(9);
constexpr uint32_t sorted = get_compile_time_arg_val(10);
constexpr uint32_t counts_in = get_compile_time_arg_val(11);
constexpr uint32_t offsets_in = get_compile_time_arg_val(12);
constexpr uint32_t owner_records = get_compile_time_arg_val(13);
constexpr uint32_t token_lists = get_compile_time_arg_val(14);
constexpr uint32_t row_lists = get_compile_time_arg_val(15);
constexpr uint32_t all_counts = get_compile_time_arg_val(16);
constexpr uint32_t scratch = get_compile_time_arg_val(17);
constexpr auto w_args = TensorAccessorArgs<18>();
constexpr auto token_list_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
constexpr auto row_list_args = TensorAccessorArgs<token_list_args.next_compile_time_args_offset()>();
constexpr auto counts_args = TensorAccessorArgs<row_list_args.next_compile_time_args_offset()>();
constexpr auto fence_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
constexpr uint32_t ct_end = fence_args.next_compile_time_args_offset();  // (the including kernel's own CT args)
static_assert(NOWN < 256);

// B, C and the fence for this core's n_records records. core_noc_addr(k, addr): core k's NoC address of L1 addr.
// token_lists_addr .. fence_addr: the outputs' DRAM addresses. Stamps 3 (B done), 4 (C done), 63 (end).
template <typename CoreNocAddr>
void exchange(
    uint32_t me,
    uint32_t n_records,
    uint32_t T,
    CoreNocAddr core_noc_addr,
    uint32_t token_lists_addr,
    uint32_t row_lists_addr,
    uint32_t counts_addr,
    uint32_t fence_addr,
    volatile tt_l1_ptr uint32_t* stamps) {
    const auto token_lists_out = TensorAccessor(token_list_args, token_lists_addr, RS * 4);
    const auto row_lists_out = TensorAccessor(row_list_args, row_lists_addr, RS * 4);
    const auto counts_out = TensorAccessor(counts_args, counts_addr, NE * 4);
    const auto fence_out = TensorAccessor(fence_args, fence_addr, 64);

    // ---- B, source: my records sorted by owner, the padded counts to the owners
    volatile tt_l1_ptr uint32_t* owner_count = p<uint32_t>(scratch);
    volatile tt_l1_ptr uint32_t* run_start = p<uint32_t>(scratch + 256 * 4);
    volatile tt_l1_ptr uint32_t* run_fill = p<uint32_t>(scratch + 512 * 4);
    for (uint32_t o = 0; o < NOWN; ++o) {
        owner_count[o] = 0;
    }
    for (uint32_t i = 0; i < n_records; ++i) {
        ++owner_count[(p<uint32_t>(records)[i] >> 20) / EPO];
    }
    run_start[0] = 0;
    for (uint32_t o = 0; o < NOWN; ++o) {
        run_start[o + 1] = run_start[o] + ((owner_count[o] + 3) & ~3u);
    }
    for (uint32_t o = 0; o < NOWN; ++o) {
        run_fill[o] = run_start[o];
    }
    for (uint32_t i = 0; i < n_records; ++i) {
        const uint32_t v = p<uint32_t>(records)[i];
        p<uint32_t>(sorted)[run_fill[(v >> 20) / EPO]++] = v;
    }
    for (uint32_t o = 0; o < NOWN; ++o) {
        for (uint32_t i = run_fill[o]; i < run_start[o + 1]; ++i) {
            p<uint32_t>(sorted)[i] = PAD;
        }
    }
    for (uint32_t o = 0; o < NOWN; ++o) {
        noc_inline_dw_write(core_noc_addr(o, counts_in + me * 4), run_start[o + 1] - run_start[o] + 1);
    }
    // ---- B, owner: every source's count -> its offset
    uint32_t total = 0;
    if (me < NOWN) {
        for (uint32_t c = 0; c < NC; ++c) {
            do {
                invalidate_l1_cache();
            } while (p<uint32_t>(counts_in)[c] == 0);
        }
        for (uint32_t c = 0; c < NC; ++c) {
            noc_inline_dw_write(core_noc_addr(c, offsets_in + me * 4), total + 1);
            total += p<uint32_t>(counts_in)[c] - 1;
            p<uint32_t>(counts_in)[c] = 0;
        }
    }
    // ---- B, source: my runs into the owners' record buffers (none past CAP)
    for (uint32_t o = 0; o < NOWN; ++o) {
        do {
            invalidate_l1_cache();
        } while (p<uint32_t>(offsets_in)[o] == 0);
        const uint32_t off = p<uint32_t>(offsets_in)[o] - 1, n = run_start[o + 1] - run_start[o];
        p<uint32_t>(offsets_in)[o] = 0;
        if (n && off + n <= CAP) {
            noc_async_write(sorted + run_start[o] * 4, core_noc_addr(o, owner_records + off * 4), n * 4);
        }
    }
    noc_async_write_barrier();
    const uint32_t arrivals = get_semaphore(0), done = get_semaphore(1);
    for (uint32_t o = 0; o < NOWN; ++o) {
        noc_semaphore_inc(core_noc_addr(o, arrivals), 1);
    }
    noc_async_atomic_barrier();
    stamps[3] = wall();

    // ---- C, owner: the records by expert -> the lists and the counts
    if (me < NOWN) {
        noc_semaphore_wait(p<uint32_t>(arrivals), NC);
        const uint32_t first_expert = me * EPO, n_experts = NE - first_expert < EPO ? NE - first_expert : EPO;
        const bool overflow = total > CAP;
        uint32_t expert_count[EPO], list_start[EPO + 1], list_fill[EPO];
        for (uint32_t j = 0; j < EPO; ++j) {
            expert_count[j] = 0;
        }
        if (!overflow) {
            for (uint32_t i = 0; i < total; ++i) {
                const uint32_t v = p<uint32_t>(owner_records)[i];
                if (v != PAD) {
                    ++expert_count[(v >> 20) - first_expert];
                }
            }
        }
        list_start[0] = 0;
        for (uint32_t j = 0; j < n_experts; ++j) {
            list_start[j + 1] = list_start[j] + ((expert_count[j] + 31) & ~31u);
            list_fill[j] = list_start[j];
        }
        if (!overflow) {
            for (uint32_t i = 0; i < total; ++i) {
                const uint32_t v = p<uint32_t>(owner_records)[i];
                if (v != PAD) {
                    const uint32_t j = (v >> 20) - first_expert, t = v & 0xFFFF;
                    p<uint32_t>(token_lists)[list_fill[j]] = t;
                    p<uint32_t>(row_lists)[list_fill[j]] = t * S + ((v >> 16) & 0xF);
                    ++list_fill[j];
                }
            }
            for (uint32_t j = 0; j < n_experts; ++j) {
                for (uint32_t i = list_fill[j]; i < list_start[j + 1]; ++i) {
                    p<uint32_t>(token_lists)[i] = T;
                    p<uint32_t>(row_lists)[i] = T * S;
                }
                const uint32_t bytes = (list_start[j + 1] - list_start[j]) * 4;
                if (bytes) {
                    noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(
                        token_lists + list_start[j] * 4, token_lists_out.get_noc_addr(first_expert + j), bytes);
                    noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(
                        row_lists + list_start[j] * 4, row_lists_out.get_noc_addr(first_expert + j), bytes);
                }
            }
        }
        for (uint32_t j = 0; j < n_experts; ++j) {
            noc_inline_dw_write(
                core_noc_addr(0, all_counts + (first_expert + j) * 4), overflow ? PAD : expert_count[j]);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(core_noc_addr(0, done), 1);
        noc_async_atomic_barrier();
    }
    stamps[4] = wall();
    if (me == 0) {
        noc_semaphore_wait(p<uint32_t>(done), NOWN);
        noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(all_counts, counts_out.get_noc_addr(0), NE * 4);
    }
    // ---- fence
    noc_async_posted_writes_flushed();
    for (uint32_t i = 0; i < NUM_DRAM_BANKS; ++i) {
        noc_async_write(w_staging, fence_out.get_noc_addr(i), 4);
    }
    noc_async_write_barrier();
    stamps[63] = wall();
}

}  // namespace wsr
