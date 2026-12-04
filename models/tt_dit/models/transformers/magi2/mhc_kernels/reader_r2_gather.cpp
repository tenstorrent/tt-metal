// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a58 ring2 routing index, pass 2: the balance plan and the gather (layout in r2_common.hpp). Every core computes
// the plan from the scan's group counts (the same on every core and device): group totals over the heads, the ring
// flow (pairs of group q moved to device q + 1), and per group the token tile cut (the helper gets the tiles from the
// cut, at most the flow's share). Core u < R2_UNITS_CORES runs local experts g = u, u + cores, ... (g = h * 64 + j):
// the slot's per-chunk token lists restricted to its token range (own: before the cut, previous group: from it)
// concatenated into x_row_index [g * N ...]. The last core writes info: counts, skips (entries before the cut,
// previous group), bases (prefix of counts: y rows), cuts.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "store_fence.hpp"
#include "r2_common.hpp"

void kernel_main() {
    const uint32_t cnt_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ltab_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t list_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t xri_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t info_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t dev_addr = get_common_arg_val<uint32_t>(5);

    constexpr uint32_t cb_cnt = get_compile_time_arg_val(0);    // HL * P cnt rows + scratch rows
    constexpr uint32_t cb_lists = get_compile_time_arg_val(1);  // P list slots of LMAX words
    constexpr uint32_t cb_run = get_compile_time_arg_val(2);    // max(N, INFO_WORDS) words
    constexpr auto cnt_args = TensorAccessorArgs<3>();
    constexpr auto ltab_args = TensorAccessorArgs<cnt_args.next_compile_time_args_offset()>();
    constexpr auto list_args = TensorAccessorArgs<ltab_args.next_compile_time_args_offset()>();
    constexpr auto xri_args = TensorAccessorArgs<list_args.next_compile_time_args_offset()>();
    constexpr auto info_args = TensorAccessorArgs<xri_args.next_compile_time_args_offset()>();
    constexpr auto dev_args = TensorAccessorArgs<info_args.next_compile_time_args_offset()>();

    constexpr uint32_t ROW = r2::ROW_WORDS * 4;
    constexpr uint32_t G2 = r2::G2;
    constexpr uint32_t NROWS = IX_HL * IX_P;

    const uint32_t me = get_absolute_logical_x() * IX_GRID_Y + get_absolute_logical_y();
    if (me > R2_UNIT_CORES) {
        return;
    }
    const auto cnt_acc = TensorAccessor(cnt_args, cnt_addr, ROW);
    const auto ltab_acc = TensorAccessor(ltab_args, ltab_addr, ROW);
    const auto list_acc = TensorAccessor(list_args, list_addr, IX_LMAX * 2);
    const auto xri_acc = TensorAccessor(xri_args, xri_addr, G2 * IX_N * 4);
    const auto info_acc = TensorAccessor(info_args, info_addr, r2::INFO_WORDS * 4);
    const auto dev_acc = TensorAccessor(dev_args, dev_addr, 128);

#ifndef R2_SOFF
#define R2_SOFF 0
#endif
#if R2_SOFF  // a70 ring: per local expert the shard offsets of its list, [1, G2 * 16] uint32 (one page)
    // (R2_SOFF 2, a70 s23 MoE ring: 32 words per expert, the 2 SP + 1 half-shard boundaries)
    constexpr uint32_t SOW = R2_SOFF == 2 ? 32 : 16;
    constexpr auto soff_args = TensorAccessorArgs<dev_args.next_compile_time_args_offset()>();
    const auto soff_acc = TensorAccessor(soff_args, get_common_arg_val<uint32_t>(6), G2 * SOW * 4);
    CircularBuffer cbso(3);
    cbso.reserve_back(1);
    const uint32_t soff_l1 = cbso.get_write_ptr();
#endif
    Noc noc;
    CircularBuffer cbc(cb_cnt), cbl(cb_lists), cbr(cb_run);
    cbc.reserve_back(1);
    cbl.reserve_back(1);
    cbr.reserve_back(1);
    const uint32_t cnt_l1 = cbc.get_write_ptr();
    const uint32_t scr_l1 = cnt_l1 + NROWS * ROW;  // 2 * HL ltab rows (the cut tiles) + dev row
    const uint32_t lists_l1 = cbl.get_write_ptr();
    const uint32_t run_l1 = cbr.get_write_ptr();
#if R2_FAST  // a67: plain pointers (the reads land before the barrier + cache invalidate; stores fenced before the
             // NoC writes): the same values, the loops no longer forced through L1 one access at a time
    const uint32_t* cntv = reinterpret_cast<const uint32_t*>(cnt_l1);
    uint32_t* run = reinterpret_cast<uint32_t*>(run_l1);
#else
    volatile tt_l1_ptr uint32_t* cntv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_l1);
    volatile tt_l1_ptr uint32_t* run = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(run_l1);
#endif

    for (uint32_t r = 0; r < NROWS; ++r) {
        noc.async_read(cnt_acc, CoreLocalMem<uint32_t>(cnt_l1 + r * ROW), ROW, {.page_id = r}, {});
    }
    const uint32_t dev_l1 = scr_l1 + 2 * IX_HL * ROW;
    noc.async_read(dev_acc, CoreLocalMem<uint32_t>(dev_l1), 128, {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    R2_SYNC();
    const uint32_t own = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dev_l1)[0];
    const uint32_t prev = (own + R2_SP - 1) % R2_SP;

    // ---- plan: group totals, ring flow, cuts of the own and previous groups
    uint32_t T[R2_SP];
    for (uint32_t q = 0; q < R2_SP; ++q) {
        uint32_t s = 0;
        for (uint32_t r = 0; r < NROWS; ++r) {
            s += cntv[r * r2::ROW_WORDS + r2::GRP0 + q];
        }
        T[q] = s;
    }
    uint32_t x[R2_SP];
#if R2_BALANCE
    r2::flow(T, x);
#else
    for (uint32_t q = 0; q < R2_SP; ++q) {
        x[q] = 0;
    }
#endif
    // Whole experts move: of group q, the experts in decreasing pair count (ties: lower index first) that still fit
    // in x[q] go to the helper. Only this device's own and previous groups are needed (local slots j < 32 / >= 32).
    uint32_t tot[G2];
    for (uint32_t g = 0; g < G2; ++g) {
        const uint32_t hh = g / r2::SLOTS, j = g % r2::SLOTS;
        uint32_t s = 0;
        for (uint32_t c = 0; c < IX_P; ++c) {
            s += cntv[(hh * IX_P + c) * r2::ROW_WORDS + j];
        }
        tot[g] = s;
    }
    uint8_t moved[G2];
    for (uint32_t half = 0; half < 2; ++half) {  // 0: own group (moved away), 1: previous group (moved here)
        const uint32_t budget = x[half == 0 ? own : prev];
        uint32_t used = 0;
        // the group's experts by decreasing count, ties by index (stable insertion sort), then first fit
        uint32_t ord[IX_HL * 32], cv[IX_HL * 32];
        uint32_t m = 0;
        for (uint32_t i = 0; i < IX_HL * 32; ++i) {
            const uint32_t g = (i >> 5) * r2::SLOTS + half * 32 + (i & 31);
            moved[g] = 0;
            const uint32_t c = tot[g];
            if (c == 0 || budget == 0) {
                continue;
            }
            uint32_t p = m++;
            while (p > 0 && cv[p - 1] < c) {
                ord[p] = ord[p - 1];
                cv[p] = cv[p - 1];
                --p;
            }
            ord[p] = g;
            cv[p] = c;
        }
        for (uint32_t q = 0; q < m && used < budget; ++q) {
            if (used + cv[q] <= budget) {
                used += cv[q];
                moved[ord[q]] = 1;
            }
        }
    }
    // entries of slot j of head hh in chunk c that run here: all (own not moved, previous group moved) or none
    const auto take = [&](uint32_t hh, uint32_t j, uint32_t c, uint32_t* e0, uint32_t* e1) {
        const uint32_t g = hh * r2::SLOTS + j;
        const bool here = j < 32 ? !moved[g] : moved[g];
        *e0 = 0;
        *e1 = here ? cntv[(hh * IX_P + c) * r2::ROW_WORDS + j] : 0;
    };
    const uint32_t cut_own = x[own], cut_prev = x[prev];  // (info: the flow's shares, diagnostics)

    if (me == R2_UNIT_CORES) {  // info
        volatile tt_l1_ptr uint32_t* info = run;
        uint32_t base = 0;
        for (uint32_t g = 0; g < G2; ++g) {
            const uint32_t hh = g / r2::SLOTS, j = g % r2::SLOTS;
            uint32_t skip = 0, count = 0;
            for (uint32_t c = 0; c < IX_P; ++c) {
                uint32_t e0, e1;
                take(hh, j, c, &e0, &e1);
                skip += e0;
                count += e1 - e0;
            }
            info[r2::I_COUNTS + g] = count;
            info[r2::I_SKIP + g] = skip;
            info[r2::I_BASE + g] = base;
            base += count;
        }
        info[r2::I_CUTS + 0] = cut_own;
        info[r2::I_CUTS + 1] = cut_prev;
        info[r2::I_CUTS + 2] = base;
        info[r2::I_CUTS + 3] = own;
        info[r2::I_CUTS + 4] = prev;
        for (uint32_t w = r2::I_CUTS + 5; w < r2::INFO_WORDS; ++w) {
            info[w] = 0;
        }
        EX_STORE_FENCE();
        noc.async_write(CoreLocalMem<uint32_t>(run_l1), info_acc, r2::INFO_WORDS * 4, {}, {.page_id = 0});
        noc.async_write_barrier();
        return;
    }

    // the experts that run here with rows (own not moved, previous group moved), dealt round-robin over the cores
    // (empty ones are not written: the expert kernel reads counts[g] entries only)
    uint32_t rank = 0;
    for (uint32_t g = 0; g < G2; ++g) {
        const uint32_t hh = g / r2::SLOTS, j = g % r2::SLOTS;
        const bool here = j < 32 ? !moved[g] : moved[g];
        if (!here || tot[g] == 0) {
            continue;
        }
        if (rank++ % R2_UNIT_CORES != me) {
            continue;
        }
        // the chunks' lists (uint16 token offsets in the chunk), 64-byte aligned reads
        for (uint32_t c = 0; c < IX_P; ++c) {
            const uint32_t k = cntv[(hh * IX_P + c) * r2::ROW_WORDS + j];
            if (k > 0) {
                noc.async_read(list_acc, CoreLocalMem<uint32_t>(lists_l1 + c * IX_LMAX * 2), (k * 2 + 63) & ~63u,
                               {.page_id = (hh * IX_P + c) * r2::SLOTS + j}, {});  // fmt: skip
            }
        }
        noc.async_read_barrier();
        invalidate_l1_cache();
        R2_SYNC();
        uint32_t pos = 0;
        for (uint32_t c = 0; c < IX_P; ++c) {
            const uint32_t k = cntv[(hh * IX_P + c) * r2::ROW_WORDS + j];
#if R2_FAST
            const uint16_t* src = reinterpret_cast<const uint16_t*>(lists_l1 + c * IX_LMAX * 2);
#else
            volatile tt_l1_ptr uint16_t* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(lists_l1 + c * IX_LMAX * 2);
#endif
            const uint32_t base = hh * IX_N + r2::chunk_t0(c) * 32;
            for (uint32_t i = 0; i < k; ++i) {
                run[pos + i] = base + src[i];
            }
            pos += k;
        }
#if R2_SOFF
        // a70 ring: the list's entries before each shard boundary s * R (s = 0 .. SP; the list is in token order)
        {
            constexpr uint32_t RS = IX_N / R2_SP;
            volatile tt_l1_ptr uint32_t* so = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(soff_l1);
            uint32_t lo0 = 0;
#if R2_SOFF == 2  // boundaries u = 0 .. 2 SP: shard u / 2's start, + R2_RF rows for odd u (its backward half)
            constexpr uint32_t NB_ = 2 * R2_SP;
#else
            constexpr uint32_t NB_ = R2_SP;
#endif
            for (uint32_t s = 0; s <= NB_; ++s) {  // binary search: first entry >= the boundary
#if R2_SOFF == 2
                const uint32_t lim = hh * IX_N + (s >> 1) * RS + (s & 1) * R2_RF;
#else
                const uint32_t lim = hh * IX_N + s * RS;
#endif
                uint32_t lo = lo0, hi = pos;
                while (lo < hi) {
                    const uint32_t mid = (lo + hi) >> 1;
                    if (run[mid] < lim) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                so[s] = lo;
                lo0 = lo;
            }
            for (uint32_t s = NB_ + 1; s < SOW; ++s) {
                so[s] = 0;
            }
        }
#endif
        const uint32_t nbytes = pos == 0 ? 64 : (pos * 4 + 63) & ~63u;
        for (uint32_t q = pos; q < nbytes / 4; ++q) {
            run[q] = IX_HL * IX_N;
        }
        EX_STORE_FENCE();
        noc.async_write(CoreLocalMem<uint32_t>(run_l1), xri_acc, nbytes, {}, {.page_id = 0, .offset_bytes = g * IX_N * 4});
#if R2_SOFF
        noc.async_write(CoreLocalMem<uint32_t>(soff_l1), soff_acc, SOW * 4, {}, {.page_id = 0, .offset_bytes = g * SOW * 4});
#endif
        noc.async_write_barrier();
    }
}
