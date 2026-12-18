// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The head's routing exchange (included by head_route.cpp; NCRISC, NOC1: L1-to-L1 reads and writes, DRAM writes and
// one DRAM read a core). After the main loop every core of the chip holds records t | k << 16 | e << 20 (token t, its
// k-th pick, expert e) for the tokens it owns. The outputs: per expert e its token list (entries t) and result-row list
// (entries t S + k), in source (core) order, each source's records in its own order, padded with T / T S to a multiple
// of 32 (P_e entries), and the counts.
// Position space: the experts' padded lists concatenated, expert e at base_e = sum_{e' < e} P_e', G entries in all.
// Every core is a worker of a slice of it: core w the positions [w L, (w + 1) L), L = G / NC rounded up to a multiple
// of 32, so no core does more than ~G / NC entries whatever the routing. Core ids below NOWN are also counters, counter
// o of the experts [EPO o, EPO (o + 1)) (rows of EPOP >= EPO words, 16-B multiples, ix(e) = (e / EPO) EPOP + e % EPO).
//   1. Each source counts its records by expert (in the RISC's local memory: L1 read-modify-writes cost ~40 cycles)
//      and writes counter o's row (+ 1, so 0 means "not yet written") into row me of the counter's counts_in. Each
//      counter sums its experts' counts over the sources, writes the totals into core 0's all_counts, then + 1 on
//      core 0's done semaphore.
//   2. Core 0: base_e, L, and per core a go block (L, the first expert its slice meets, how many, the base of the
//      expert range it counts; each + 1) into the core's go_in; the counts page (posted).
//   3. Each counter, from its base: each source's start position in each of its experts (base_e + the earlier
//      sources' counts), + 1, a row into row o of the source's offsets_in.
//   4. Each source reads the start positions of the experts it has, lays its records out by expert in an L1 staging
//      area (each expert's run at a word index congruent to its start position mod 16, so L1 and DRAM addresses agree
//      mod 64), and writes each run into the record scratch at its positions (page w: slice w), split at slice ends;
//      once acknowledged, + 1 on every core's arrival semaphore. Runs of different sources may share a 64-B line
//      (sub-line writes; nothing reads the scratch before every arrival).
//   5. Each worker reads its experts' counts and bases from core 0 (L1), waits for every source, reads its slice back
//      (one DRAM read), turns the records into token / result-row entries in place (padding past each count) and
//      writes each expert's part of the slice into the expert's list pages (posted; slices and bases are multiples of
//      32 entries, so every list write is 128-B aligned).
//   counts_in / offsets_in / go_in: zeroed at the launch's start (head_route.cpp, before its start barrier), each
//   word written at most once a launch.
//   Fence: after the posted writes, an acknowledged 4-B write into every DRAM bank (one page of the fence tensor a
//   bank), same NoC and VC: every earlier posted write has landed when the kernel exits.
//
// Arguments: kernel_args.HEAD_EXCHANGE_CT, the including kernel's CT args, first in its list (its own follow at
// ct_end):
//   HX_CT_K (picks a token), HX_CT_NE (experts), HX_CT_S (result rows a token), HX_CT_EPO (experts a counter),
//   HX_CT_NOWN (counter cores), HX_CT_NC (cores of the chip), HX_CT_EPOP (a counter row's words, a multiple of 4),
//   HX_CT_RS (entries a list page), HX_CT_W_STAGING (32 rows of 16 fp32 words: the gate-weight rows before their DRAM
//   writes), HX_CT_RECORDS, HX_CT_HIST (NOWN EPOP words), HX_CT_STARTS (NE: my start positions), HX_CT_COUNTS_IN
//   (NC EPOP), HX_CT_OFFSETS_IN (NOWN EPOP), HX_CT_REGION (128-B aligned, in W_r^T's L1, free after the chip barrier:
//   the source's staging, then the worker's two slice buffers of LMAX words), HX_CT_LMAX (the record scratch's page
//   words, >= any L), HX_CT_ALL_COUNTS (NE words, core 0), HX_CT_BASES (NE, core 0), HX_CT_GO_OUT (4 NC, core 0),
//   HX_CT_GO_IN (4), HX_CT_WTAB (2 (NE + 16) words: the worker's counts, bases), then HX_CT_ACCESSORS:
//   TensorAccessorArgs of w, the token lists, the result-row lists, the counts, the fence tensor, the record scratch
//   (a page a core).
// Semaphores 0 (every core: arrivals from the sources) and 1 (core 0: counters done).
#pragma once

#include "api/dataflow/dataflow_api.h"

namespace wsr {

template <typename T>
FORCE_INLINE volatile tt_l1_ptr T* p(uint32_t a) {
    return reinterpret_cast<volatile tt_l1_ptr T*>(a);
}

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

// the index of a 32 x 32 tile's element (r, c), 4-byte elements, faces of 16 x 16
FORCE_INLINE uint32_t at(uint32_t r, uint32_t c) { return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15); }

constexpr uint32_t K = get_compile_time_arg_val(HX_CT_K);
constexpr uint32_t NE = get_compile_time_arg_val(HX_CT_NE);
constexpr uint32_t S = get_compile_time_arg_val(HX_CT_S);
constexpr uint32_t EPO = get_compile_time_arg_val(HX_CT_EPO);
constexpr uint32_t NOWN = get_compile_time_arg_val(HX_CT_NOWN);
constexpr uint32_t NC = get_compile_time_arg_val(HX_CT_NC);
constexpr uint32_t EPOP = get_compile_time_arg_val(HX_CT_EPOP);
constexpr uint32_t RS = get_compile_time_arg_val(HX_CT_RS);
constexpr uint32_t w_staging = get_compile_time_arg_val(HX_CT_W_STAGING);
constexpr uint32_t records = get_compile_time_arg_val(HX_CT_RECORDS);
constexpr uint32_t hist = get_compile_time_arg_val(HX_CT_HIST);
constexpr uint32_t starts = get_compile_time_arg_val(HX_CT_STARTS);
constexpr uint32_t counts_in = get_compile_time_arg_val(HX_CT_COUNTS_IN);
constexpr uint32_t offsets_in = get_compile_time_arg_val(HX_CT_OFFSETS_IN);
constexpr uint32_t region = get_compile_time_arg_val(HX_CT_REGION);
constexpr uint32_t LMAX = get_compile_time_arg_val(HX_CT_LMAX);
constexpr uint32_t all_counts = get_compile_time_arg_val(HX_CT_ALL_COUNTS);
constexpr uint32_t bases = get_compile_time_arg_val(HX_CT_BASES);
constexpr uint32_t go_out = get_compile_time_arg_val(HX_CT_GO_OUT);
constexpr uint32_t go_in = get_compile_time_arg_val(HX_CT_GO_IN);
constexpr uint32_t wtab = get_compile_time_arg_val(HX_CT_WTAB);
constexpr auto w_args = TensorAccessorArgs<HX_CT_ACCESSORS>();
constexpr auto token_list_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
constexpr auto row_list_args = TensorAccessorArgs<token_list_args.next_compile_time_args_offset()>();
constexpr auto counts_args = TensorAccessorArgs<row_list_args.next_compile_time_args_offset()>();
constexpr auto fence_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
constexpr auto scratch_args = TensorAccessorArgs<fence_args.next_compile_time_args_offset()>();
constexpr uint32_t ct_end = scratch_args.next_compile_time_args_offset();  // (the including kernel's own CT args)
static_assert(EPOP % 4 == 0 && EPOP >= EPO && LMAX % 32 == 0 && region % 128 == 0);
static_assert(hist % 16 == 0 && counts_in % 16 == 0 && offsets_in % 16 == 0 && go_out % 16 == 0 && go_in % 16 == 0);
static_assert(all_counts % 16 == 0 && bases % 16 == 0 && wtab % 16 == 0);
static_assert(NE <= 1024);  // (the source's uint16 cursors: 2 NE bytes of the RISC's ~4.9 KB of free stack)

FORCE_INLINE constexpr uint32_t ix(uint32_t e) { return (e / EPO) * EPOP + e % EPO; }
FORCE_INLINE constexpr uint32_t padded(uint32_t c) { return (c + 31) & ~31u; }

// (core-local arrays through plain pointers: a compiler fence before the NoC reads what the RISC stored, the L1 cache
// invalidated before the RISC reads what the NoC wrote)
FORCE_INLINE uint32_t* lp(uint32_t a) { return reinterpret_cast<uint32_t*>(a); }
FORCE_INLINE void cfence() { asm volatile("" ::: "memory"); }

// wait until the words at a + 4 idx(i), i < n, are all nonzero
template <typename Idx>
FORCE_INLINE void wait_all(uint32_t a, uint32_t n, Idx idx) {
    volatile tt_l1_ptr uint32_t* w = p<uint32_t>(a);
    for (uint32_t i = 0; i < n;) {
        invalidate_l1_cache();
        while (i < n && w[idx(i)] != 0) {
            ++i;
        }
    }
    invalidate_l1_cache();
    cfence();
}

// The exchange for this core's n_records records. core_noc_addr(k, addr): core k's NoC address of L1 addr.
// token_lists_addr .. fence_addr: the outputs' DRAM addresses. Stamps 3 (records written), 4 (slice done), 63 (end).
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
    uint32_t scratch_addr,
    uint32_t scratch_page_bytes,
    volatile tt_l1_ptr uint32_t* stamps) {
    const auto token_lists_out = TensorAccessor(token_list_args, token_lists_addr, RS * 4);
    const auto row_lists_out = TensorAccessor(row_list_args, row_lists_addr, RS * 4);
    const auto counts_out = TensorAccessor(counts_args, counts_addr, NE * 4);
    const auto fence_out = TensorAccessor(fence_args, fence_addr, 64);
    const auto scratch_out = TensorAccessor(scratch_args, scratch_addr, scratch_page_bytes);
    const uint32_t arrivals = get_semaphore(0), done = get_semaphore(1);
    uint32_t* h1 = lp(hist);
    const uint32_t* rec = lp(records);
    const uint32_t n_mine = me < NOWN ? (NE - me * EPO < EPO ? NE - me * EPO : EPO) : 0;

    // ---- 1, source: my counts by expert, + 1 (every word, so every word a counter polls is nonzero once written), to
    // the counters
    constexpr uint16_t ABSENT = 0xFFFF;
    uint16_t cur[NE];  // (in the RISC's local memory: counts, then staging cursors / ABSENT)
    for (uint32_t e = 0; e < NE; ++e) {
        cur[e] = 0;
    }
    {
        uint32_t i = 0;
        for (; i + 4 <= n_records; i += 4) {  // (the loads first: they overlap)
            const uint32_t v0 = rec[i], v1 = rec[i + 1], v2 = rec[i + 2], v3 = rec[i + 3];
            ++cur[v0 >> 20];
            ++cur[v1 >> 20];
            ++cur[v2 >> 20];
            ++cur[v3 >> 20];
        }
        for (; i < n_records; ++i) {
            ++cur[rec[i] >> 20];
        }
    }
    for (uint32_t o = 0, e = 0; o < NOWN; ++o) {
        for (uint32_t j = 0; j < EPOP; ++j) {
            h1[o * EPOP + j] = j < EPO && e < NE ? cur[e++] + 1 : 1;
        }
    }
    cfence();
    for (uint32_t o = 0; o < NOWN; ++o) {
        noc_async_write(hist + o * EPOP * 4, core_noc_addr(o, counts_in + me * EPOP * 4), EPOP * 4);
    }
    // ---- 1, counter: my experts' totals to core 0
    uint32_t tot[EPO];
    if (me < NOWN) {
        for (uint32_t j = 0; j < EPO; ++j) {
            tot[j] = 0;
        }
        volatile tt_l1_ptr uint32_t* ci = p<uint32_t>(counts_in);
        for (uint32_t c = 0; c < NC; ++c) {
            for (uint32_t j = 0; j < EPO; ++j) {
                uint32_t v;
                while ((v = ci[c * EPOP + j]) == 0) {
                    invalidate_l1_cache();
                }
                tot[j] += v - 1;
            }
        }
        for (uint32_t j = 0; j < n_mine; ++j) {
            noc_inline_dw_write(core_noc_addr(0, all_counts + (me * EPO + j) * 4), tot[j]);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(core_noc_addr(0, done), 1);
        noc_async_atomic_barrier();
    }
    // ---- 2, core 0: the bases, L, every core's go block, the counts page
    if (me == 0) {
        noc_semaphore_wait(p<uint32_t>(done), NOWN);
        invalidate_l1_cache();
        cfence();
        const uint32_t* cnt = lp(all_counts);
        uint32_t* base = lp(bases);
        uint32_t* go = lp(go_out);
        uint32_t G = 0;
        for (uint32_t e = 0; e < NE; ++e) {
            G += padded(cnt[e]);
        }
        uint32_t L = (G + 32 * NC - 1) / (32 * NC) * 32;
        L = L ? L : 32;
        for (uint32_t w = 0; w < NC; ++w) {
            go[w * 4 + 0] = L + 1;
            go[w * 4 + 1] = 1;
            go[w * 4 + 2] = 1;  // (no experts)
            go[w * 4 + 3] = 1;
        }
        // (one pass: an expert with entries is in the table of every slice it meets, from the first slice's first
        // expert on; first / last tracked in registers for the slice in hand)
        uint32_t b = 0, w = 0, slice_end = L, first = 0, last = 0;
        bool open = false;
        for (uint32_t e = 0; e < NE; ++e) {
            const uint32_t P = padded(cnt[e]);
            base[e] = b;
            if (e % EPO == 0) {
                go[(e / EPO) * 4 + 3] = b + 1;
            }
            if (P) {
                while (b >= slice_end) {  // (the slice in hand is done)
                    if (open) {
                        go[w * 4 + 1] = first + 1;
                        go[w * 4 + 2] = last - first + 2;
                        open = false;
                    }
                    ++w;
                    slice_end += L;
                }
                if (!open) {
                    first = e;
                    open = true;
                }
                last = e;
                while (b + P > slice_end) {  // (it runs into the next slices)
                    go[w * 4 + 1] = first + 1;
                    go[w * 4 + 2] = last - first + 2;
                    ++w;
                    slice_end += L;
                    first = e;
                }
                b += P;
            }
        }
        if (open) {
            go[w * 4 + 1] = first + 1;
            go[w * 4 + 2] = last - first + 2;
        }
        cfence();
        for (uint32_t k = 0; k < NC; ++k) {
            noc_async_write(go_out + k * 16, core_noc_addr(k, go_in), 16);
        }
        noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(all_counts, counts_out.get_noc_addr(0), NE * 4);
    }
    wait_all(go_in, 4, [](uint32_t i) { return i; });
    const uint32_t L = lp(go_in)[0] - 1, first_expert = lp(go_in)[1] - 1;
    const uint32_t n_experts = lp(go_in)[2] - 1, counter_base = lp(go_in)[3] - 1;
    // (my slice's experts: their counts and bases from core 0, read behind the next steps)
    const uint32_t tab0 = first_expert & ~3u, tab_words = (first_expert + n_experts - tab0 + 3) & ~3u;
    if (n_experts) {
        noc_async_read(core_noc_addr(0, all_counts + tab0 * 4), wtab, tab_words * 4);
        noc_async_read(core_noc_addr(0, bases + tab0 * 4), wtab + (NE + 16) * 4, tab_words * 4);
    }
    // ---- 3, counter: every source's start positions in my experts (from its counts, in place)
    if (me < NOWN) {
        uint32_t run[EPO];
        uint32_t b = counter_base;
        for (uint32_t j = 0; j < EPO; ++j) {
            run[j] = b;
            b += padded(tot[j]);
        }
        uint32_t* ci = lp(counts_in);
        for (uint32_t c = 0; c < NC; ++c) {
            uint32_t* row = ci + c * EPOP;
            for (uint32_t j = 0; j < EPO; ++j) {
                const uint32_t h = row[j] - 1;
                row[j] = run[j] + 1;
                run[j] += h;
            }
            cfence();
            noc_async_write(counts_in + c * EPOP * 4, core_noc_addr(c, offsets_in + me * EPOP * 4), EPOP * 4);
        }
    }
    // ---- 4, source: my records by expert into the staging area, each run to its positions in the record scratch
    // (only my experts' start positions are read: the counters' other words land unread)
    volatile tt_l1_ptr uint32_t* off = p<uint32_t>(offsets_in);
    uint32_t* start = lp(starts);
    {
        uint32_t cursor = 0;
        for (uint32_t e = 0; e < NE; ++e) {
            const uint32_t n = cur[e];
            if (n) {
                uint32_t g;
                while ((g = off[ix(e)]) == 0) {
                    invalidate_l1_cache();
                }
                start[e] = g - 1;
                cursor += (g - 1 - cursor) & 15;  // (staging word index = start position mod 16)
                cur[e] = cursor;
                cursor += n;
            } else {
                cur[e] = ABSENT;
            }
        }
    }
    {
        uint32_t* __restrict__ stg = lp(region);
        uint32_t i = 0;
        for (; i + 4 <= n_records; i += 4) {
            const uint32_t v0 = rec[i], v1 = rec[i + 1], v2 = rec[i + 2], v3 = rec[i + 3];
            stg[cur[v0 >> 20]++] = v0;
            stg[cur[v1 >> 20]++] = v1;
            stg[cur[v2 >> 20]++] = v2;
            stg[cur[v3 >> 20]++] = v3;
        }
        for (; i < n_records; ++i) {
            const uint32_t v = rec[i];
            stg[cur[v >> 20]++] = v;
        }
    }
    cfence();
    {
        uint32_t w = 0, slice_end = L;
        for (uint32_t e = 0; e < NE; ++e) {
            if (cur[e] == ABSENT) {
                continue;
            }
            uint32_t n = h1[ix(e)] - 1, pos = start[e], src = cur[e] - n;
            while (n) {  // (start positions rise with e: the slice only moves forward)
                while (pos >= slice_end) {
                    ++w;
                    slice_end += L;
                }
                const uint32_t m = slice_end - pos < n ? slice_end - pos : n;
                noc_async_write(region + src * 4, scratch_out.get_noc_addr(w, (pos - (slice_end - L)) * 4), m * 4);
                pos += m;
                src += m;
                n -= m;
            }
        }
    }
    noc_async_write_barrier();
    for (uint32_t w = 0; w < NC; ++w) {
        noc_semaphore_inc(core_noc_addr(w, arrivals), 1);
    }
    noc_async_atomic_barrier();
    stamps[3] = wall();

    // ---- 5, worker: my slice back, into token / result-row entries, to the experts' list pages
    noc_semaphore_wait(p<uint32_t>(arrivals), NC);
    if (n_experts) {
        noc_async_read_barrier();  // (the table)
        invalidate_l1_cache();
        cfence();
        const uint32_t* tc = lp(wtab);
        const uint32_t* tb = lp(wtab + (NE + 16) * 4);
        const uint32_t s0 = me * L, s1 = s0 + L;
        const uint32_t x0 = first_expert - tab0, x1 = x0 + n_experts;  // (the table's entries)
        const uint32_t lo_all = tb[x0] > s0 ? tb[x0] : s0;
        const uint32_t hi_end = tb[x1 - 1] + padded(tc[x1 - 1]), hi_all = hi_end < s1 ? hi_end : s1;
        constexpr uint32_t buf_a = region, buf_b = region + LMAX * 4;
        if (hi_all > lo_all) {
            noc_async_read(
                scratch_out.get_noc_addr(me, (lo_all - s0) * 4), buf_a + (lo_all - s0) * 4, (hi_all - lo_all) * 4);
            noc_async_read_barrier();
            invalidate_l1_cache();
            cfence();
        }
        uint32_t* __restrict__ A = lp(buf_a);  // (index: position - s0)
        uint32_t* __restrict__ B = lp(buf_b);
        for (uint32_t x = x0; x < x1; ++x) {
            const uint32_t c = tc[x], b = tb[x], P = padded(c);
            const uint32_t lo = b > s0 ? b : s0, hi = b + P < s1 ? b + P : s1;
            if (hi <= lo) {
                continue;
            }
            const uint32_t real_end = b + c < hi ? (b + c > lo ? b + c : lo) : hi;
            uint32_t q = lo - s0;
            for (; q + 4 <= real_end - s0; q += 4) {
                const uint32_t v0 = A[q], v1 = A[q + 1], v2 = A[q + 2], v3 = A[q + 3];
                A[q] = v0 & 0xFFFF;
                A[q + 1] = v1 & 0xFFFF;
                A[q + 2] = v2 & 0xFFFF;
                A[q + 3] = v3 & 0xFFFF;
                B[q] = (v0 & 0xFFFF) * S + ((v0 >> 16) & 0xF);
                B[q + 1] = (v1 & 0xFFFF) * S + ((v1 >> 16) & 0xF);
                B[q + 2] = (v2 & 0xFFFF) * S + ((v2 >> 16) & 0xF);
                B[q + 3] = (v3 & 0xFFFF) * S + ((v3 >> 16) & 0xF);
            }
            for (; q < real_end - s0; ++q) {
                const uint32_t v = A[q], t = v & 0xFFFF;
                A[q] = t;
                B[q] = t * S + ((v >> 16) & 0xF);
            }
            for (uint32_t q = real_end - s0; q < hi - s0; ++q) {
                A[q] = T;
                B[q] = T * S;
            }
            cfence();
            const uint32_t e = first_expert + (x - x0);
            noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(
                buf_a + (lo - s0) * 4, token_lists_out.get_noc_addr(e, (lo - b) * 4), (hi - lo) * 4);
            noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(
                buf_b + (lo - s0) * 4, row_lists_out.get_noc_addr(e, (lo - b) * 4), (hi - lo) * 4);
        }
    }
    stamps[4] = wall();
    // ---- fence
    noc_async_posted_writes_flushed();
    for (uint32_t i = 0; i < NUM_DRAM_BANKS; ++i) {
        noc_async_write(w_staging, fence_out.get_noc_addr(i), 4);
    }
    noc_async_write_barrier();
    stamps[63] = wall();
}

}  // namespace wsr
