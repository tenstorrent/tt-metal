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
    const auto list_acc = TensorAccessor(list_args, list_addr, IX_LMAX * 4);
    const auto xri_acc = TensorAccessor(xri_args, xri_addr, G2 * IX_N * 4);
    const auto info_acc = TensorAccessor(info_args, info_addr, r2::INFO_WORDS * 4);
    const auto dev_acc = TensorAccessor(dev_args, dev_addr, 128);

    Noc noc;
    CircularBuffer cbc(cb_cnt), cbl(cb_lists), cbr(cb_run);
    cbc.reserve_back(1);
    cbl.reserve_back(1);
    cbr.reserve_back(1);
    const uint32_t cnt_l1 = cbc.get_write_ptr();
    const uint32_t scr_l1 = cnt_l1 + NROWS * ROW;  // 2 * HL ltab rows (the cut tiles) + dev row
    const uint32_t lists_l1 = cbl.get_write_ptr();
    const uint32_t run_l1 = cbr.get_write_ptr();
    volatile tt_l1_ptr uint32_t* cntv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_l1);
    volatile tt_l1_ptr uint32_t* run = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(run_l1);

    for (uint32_t r = 0; r < NROWS; ++r) {
        noc.async_read(cnt_acc, CoreLocalMem<uint32_t>(cnt_l1 + r * ROW), ROW, {.page_id = r}, {});
    }
    const uint32_t dev_l1 = scr_l1 + 2 * IX_HL * ROW;
    noc.async_read(dev_acc, CoreLocalMem<uint32_t>(dev_l1), 128, {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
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
    // pairs of group q in token tiles >= t, summed over the heads (t < T)
    volatile tt_l1_ptr uint32_t* lt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1);
    const auto suffix = [&](uint32_t q, uint32_t t) -> uint32_t {
        const uint32_t c = r2::chunk_of(t);
        for (uint32_t hh = 0; hh < IX_HL; ++hh) {
            noc.async_read(ltab_acc, CoreLocalMem<uint32_t>(scr_l1 + hh * ROW), 64,
                           {.page_id = hh * IX_T + t, .offset_bytes = r2::GRP0 * 4}, {});  // fmt: skip
        }
        noc.async_read_barrier();
        invalidate_l1_cache();
        uint32_t s = 0;
        for (uint32_t hh = 0; hh < IX_HL; ++hh) {
            for (uint32_t cc = c; cc < IX_P; ++cc) {
                s += cntv[(hh * IX_P + cc) * r2::ROW_WORDS + r2::GRP0 + q];
            }
            s -= lt[hh * r2::ROW_WORDS + q];
        }
        return s;
    };
    // cut: the smallest tile t with suffix(t) <= x[q] (suffix(T) = 0)
    const auto cut_of = [&](uint32_t q) -> uint32_t {
        if (x[q] == 0) {
            return IX_T;
        }
        uint32_t lo = 0, hi = IX_T;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) / 2;
            if (suffix(q, mid) <= x[q]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return lo;
    };
    const uint32_t cut_own = cut_of(own), cut_prev = cut_of(prev);

    // ltab rows at the cut tiles: entries of each slot before the cut, per head (rows hh of scr; prev at HL + hh)
    for (uint32_t hh = 0; hh < IX_HL; ++hh) {
        if (cut_own < IX_T) {
            noc.async_read(ltab_acc, CoreLocalMem<uint32_t>(scr_l1 + hh * ROW), 256, {.page_id = hh * IX_T + cut_own}, {});
        }
        if (cut_prev < IX_T) {
            noc.async_read(ltab_acc, CoreLocalMem<uint32_t>(scr_l1 + (IX_HL + hh) * ROW), 256,
                           {.page_id = hh * IX_T + cut_prev}, {});  // fmt: skip
        }
    }
    noc.async_read_barrier();
    invalidate_l1_cache();
    // range of slot j of head hh: entries [e0, e1) of each chunk c; returns (skip before the range, count)
    const auto take = [&](uint32_t hh, uint32_t j, uint32_t c, uint32_t* e0, uint32_t* e1) {
        const uint32_t k = cntv[(hh * IX_P + c) * r2::ROW_WORDS + j];
        const uint32_t cut = j < 32 ? cut_own : cut_prev;
        const uint32_t a = r2::chunk_t0(c), b = a + r2::chunk_nt(c);
        uint32_t m;  // entries of the chunk before the cut
        if (cut >= b) {
            m = k;
        } else if (cut <= a) {
            m = 0;
        } else {
            m = lt[((j < 32 ? 0 : IX_HL) + hh) * r2::ROW_WORDS + j];
        }
        if (j < 32) {
            *e0 = 0;
            *e1 = m;
        } else {
            *e0 = m;
            *e1 = k;
        }
    };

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

    for (uint32_t g = me; g < G2; g += R2_UNIT_CORES) {
        const uint32_t hh = g / r2::SLOTS, j = g % r2::SLOTS;
        // the chunks' list ranges, 64-byte aligned reads
        uint32_t first[IX_P];
        for (uint32_t c = 0; c < IX_P; ++c) {
            uint32_t e0, e1;
            take(hh, j, c, &e0, &e1);
            first[c] = e0 & ~15u;
            if (e1 > e0) {
                const uint32_t bytes = ((e1 - first[c]) * 4 + 63) & ~63u;
                noc.async_read(list_acc, CoreLocalMem<uint32_t>(lists_l1 + c * IX_LMAX * 4), bytes,
                               {.page_id = (hh * IX_P + c) * r2::SLOTS + j, .offset_bytes = first[c] * 4}, {});  // fmt: skip
            }
        }
        noc.async_read_barrier();
        invalidate_l1_cache();
        uint32_t pos = 0;
        for (uint32_t c = 0; c < IX_P; ++c) {
            uint32_t e0, e1;
            take(hh, j, c, &e0, &e1);
            volatile tt_l1_ptr uint32_t* src =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lists_l1 + c * IX_LMAX * 4) + (e0 - first[c]);
            for (uint32_t i = 0; i < e1 - e0; ++i) {
                run[pos + i] = src[i];
            }
            pos += e1 - e0;
        }
        const uint32_t nbytes = pos == 0 ? 64 : (pos * 4 + 63) & ~63u;
        for (uint32_t q = pos; q < nbytes / 4; ++q) {
            run[q] = IX_HL * IX_N;
        }
        EX_STORE_FENCE();
        noc.async_write(CoreLocalMem<uint32_t>(run_l1), xri_acc, nbytes, {}, {.page_id = 0, .offset_bytes = g * IX_N * 4});
        noc.async_write_barrier();
    }
}
