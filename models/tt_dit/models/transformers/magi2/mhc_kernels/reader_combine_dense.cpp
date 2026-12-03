// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 routed expert combine, dense (expert_kernel.combine_idx with CFG["cdense"]), reader. The same routed rows
// and fp32 weights as reader_combine_idx.cpp, but per 32-token tile the K routed (token, expert) rows are packed
// densely (row j of the block = j-th routed pair in token order, padded with zero rows to KT * 32) instead of one
// 32-row block per slot, and the weights go into KT fp32 tiles W [32 tokens, 32 rows] (W[i, j] = weight of pair j if
// it belongs to token i, else 0): the compute does out = W @ Y (one matmul) instead of slot-wise broadcast products.
// Per token tile one read barrier; the next tile's routing tile / ltab row are read while this one is scanned.
// Pages: meta [kt], W: EX_KTMAX fp32 tiles (constant block), Y rows: DT pages per K tile.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "store_fence.hpp"

void kernel_main() {
    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wl_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t cnt_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t ltab_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(3);
    constexpr uint32_t DT = get_compile_time_arg_val(4);
    constexpr uint32_t TABLE_ROWS = get_compile_time_arg_val(5);
    constexpr auto y_args = TensorAccessorArgs<6>();
    constexpr auto wl_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto cnt_args = TensorAccessorArgs<wl_args.next_compile_time_args_offset()>();
    constexpr auto ltab_args = TensorAccessorArgs<cnt_args.next_compile_time_args_offset()>();
    constexpr uint32_t ROW_BYTES = DT * 32 * 2;
    constexpr uint32_t TILE_BYTES = 32 * 32 * 4;
    constexpr uint32_t ROW = 32 * 4;
    constexpr uint32_t MAX_SLOTS = EX_SLOTS;  // top-k: a token routes to at most this many local experts
    constexpr uint32_t KTMAX = MAX_SLOTS;     // K tiles: at most 32 * MAX_SLOTS routed rows per token tile
    constexpr uint32_t B = IX_T / IX_P, R = IX_T % IX_P;

    const auto y_acc = TensorAccessor(y_args, y_addr, ROW_BYTES);
#ifndef WL_BF16
#define WL_BF16 0
#endif
    // a44 WL_BF16 (with CMASK): wl in bfloat16 (no typecast op); a weight's fp32 bits = its bf16 bits << 16 (exact)
    constexpr uint32_t WL_BYTES = 32 * 32 * (WL_BF16 ? 2 : 4);
    static_assert(!WL_BF16 || CMASK, "WL_BF16 needs CMASK");
    const auto wl_acc = TensorAccessor(wl_args, wl_addr, WL_BYTES);
    const auto cnt_acc = TensorAccessor(cnt_args, cnt_addr, ROW);
    const auto ltab_acc = TensorAccessor(ltab_args, ltab_addr, ROW);
#if CMASK  // mtab [HL * T, 32] uint32 (same layout as ltab): token i's routed experts as bits (the index scan's)
    const auto mtab_acc = TensorAccessor(ltab_args, get_common_arg_val<uint32_t>(4), ROW);
#endif

    Noc noc;
    CircularBuffer cbx(cb_x), cbw(cb_w), cbm(cb_meta), cbs(cb_scr);
    cbs.reserve_back(1);
    // scratch: 2 x (wl tile | ltab row) | zeros (max(32 rows, one fp32 tile)) | per pair rows, token, weight bits |
    // cnt rows
    const uint32_t buf_l1 = cbs.get_write_ptr();
    constexpr uint32_t BUF = TILE_BYTES + 2 * ROW;  // wl tile | ltab row | mtab row (CMASK)
    // zero buffer: one fp32 tile (the W tiles' zero source; also >= one zero row), re-zeroed for every token tile
    constexpr uint32_t ZERO_BYTES = TILE_BYTES > ROW_BYTES ? TILE_BYTES : ROW_BYTES;
    constexpr uint32_t ZERO_ROWS = ZERO_BYTES / ROW_BYTES;
    const uint32_t zero_l1 = buf_l1 + 2 * BUF;
    const uint32_t rows_l1 = zero_l1 + ZERO_BYTES;
    const uint32_t tok_l1 = rows_l1 + 32 * MAX_SLOTS * 4;
    const uint32_t wb_l1 = tok_l1 + 32 * MAX_SLOTS * 4;
    const uint32_t cnt_l1 = wb_l1 + 32 * MAX_SLOTS * 4;
    for (uint32_t i = 0; i < ZERO_BYTES / 4; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1)[i] = 0;
    }
    EX_STORE_FENCE();  // the zero rows' stores land in L1 before the NoC reads them
    const uint64_t zero_noc = get_noc_addr(zero_l1);
    uint32_t* rowsv = reinterpret_cast<uint32_t*>(rows_l1);
    uint32_t* tokv = reinterpret_cast<uint32_t*>(tok_l1);
    uint32_t* wbv = reinterpret_cast<uint32_t*>(wb_l1);
    const uint32_t* cntv = reinterpret_cast<const uint32_t*>(cnt_l1);

    const auto chunk_of = [&](uint32_t lt) { return lt < R * (B + 1) ? lt / (B + 1) : R + (lt - R * (B + 1)) / B; };
    uint32_t issued_chunk = 0xFFFFFFFFu;
    const auto issue = [&](uint32_t tt, uint32_t b) {
        const uint32_t h = tt / IX_T, c = chunk_of(tt % IX_T);
        if (h * IX_P + c != issued_chunk) {
            for (uint32_t cc = 0; cc < c; ++cc) {
                noc.async_read(cnt_acc, CoreLocalMem<uint32_t>(cnt_l1 + cc * ROW), ROW, {.page_id = h * IX_P + cc}, {});
            }
            issued_chunk = h * IX_P + c;
        }
        noc.async_read(wl_acc, CoreLocalMem<uint32_t>(buf_l1 + b * BUF), WL_BYTES, {.page_id = tt}, {});
        noc.async_read(ltab_acc, CoreLocalMem<uint32_t>(buf_l1 + b * BUF + TILE_BYTES), ROW, {.page_id = tt}, {});
#if CMASK
        noc.async_read(mtab_acc, CoreLocalMem<uint32_t>(buf_l1 + b * BUF + TILE_BYTES + ROW), ROW, {.page_id = tt}, {});
#endif
    };

    uint32_t pre[32];
    uint32_t rank[32];
    uint32_t cur = 0xFFFFFFFFu;
    if (count > 0) {
        issue(start, 0);
    }
    noc.async_read_barrier();
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t tt = start + k, b = k & 1;
        invalidate_l1_cache();
        const uint32_t h = tt / IX_T, c = chunk_of(tt % IX_T);
        if (h * IX_P + c != cur) {
            for (uint32_t e = 0; e < 32; ++e) {
                uint32_t s = 0;
                for (uint32_t cc = 0; cc < c; ++cc) {
                    s += cntv[cc * 32 + e];
                }
                pre[e] = s;
            }
            cur = h * IX_P + c;
        }
        const uint32_t* tile = reinterpret_cast<const uint32_t*>(buf_l1 + b * BUF);
        const uint32_t* ltrow = reinterpret_cast<const uint32_t*>(buf_l1 + b * BUF + TILE_BYTES);
        for (uint32_t e = 0; e < 32; ++e) {
            rank[e] = pre[e] + ltrow[e];
        }
        uint32_t npairs = 0;
#if CMASK
        // the index scan's bit masks: only the routed (token, expert) weights are read (same pairs and order)
        const uint32_t* mrow = reinterpret_cast<const uint32_t*>(buf_l1 + b * BUF + TILE_BYTES + ROW);
        for (uint32_t i = 0; i < 32; ++i) {
            uint32_t m = mrow[i];
            uint32_t n = 0;
#if WL_BF16
            const uint16_t* row = reinterpret_cast<const uint16_t*>(tile) + (i >> 4) * 512 + (i & 15) * 16;
#else
            const uint32_t* row = tile + (i >> 4) * 512 + (i & 15) * 16;
#endif
            while (m != 0) {
                const uint32_t e = __builtin_ctz(m);
                m &= m - 1;
#if WL_BF16
                const uint32_t bits = static_cast<uint32_t>(row[(e >> 4) * 256 + (e & 15)]) << 16;
#else
                const uint32_t bits = row[(e >> 4) * 256 + (e & 15)];
#endif
                const uint32_t r = (h * 32 + e) * IX_N + rank[e];
                rank[e] = rank[e] + 1;
                if (n < MAX_SLOTS && r < TABLE_ROWS) {
                    rowsv[npairs] = r;
                    tokv[npairs] = i;
                    wbv[npairs] = bits;
                    ++npairs;
                    ++n;
                }
            }
        }
        for (uint32_t i = 0; i < 0; ++i) {
#elif CDIAG & 1  // diagnostic: no scan (no routed rows)
        for (uint32_t i = 0; i < 0; ++i) {
#else
        for (uint32_t i = 0; i < 32; ++i) {
#endif
            const uint32_t* row = tile + (i >> 4) * 512 + (i & 15) * 16;
            uint32_t n = 0;
            // token i's 32 weights: experts 0-15 in one face row, 16-31 in the next face's; most are 0, so a face
            // row is skipped when all its 16 words are 0 (same order and results as the per-expert test)
            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t* rw = row + half * 256;
                uint32_t any = 0;
#pragma GCC unroll 16
                for (uint32_t q = 0; q < 16; ++q) {
                    any |= rw[q];
                }
                if (any == 0) {
                    continue;
                }
                for (uint32_t q = 0; q < 16; ++q) {
                    const uint32_t bits = rw[q];
                    if (bits - 1u < 0x7F800000u) {  // routed: weight > 0
                        const uint32_t e = half * 16 + q;
                        const uint32_t r = (h * 32 + e) * IX_N + rank[e];
                        rank[e] = rank[e] + 1;
                        if (n < MAX_SLOTS && r < TABLE_ROWS) {
                            rowsv[npairs] = r;
                            tokv[npairs] = i;
                            wbv[npairs] = bits;
                            ++npairs;
                            ++n;
                        }
                    }
                }
            }
        }
        if (k + 1 < count) {
            issue(tt + 1, b ^ 1);
        }
        const uint32_t kt = npairs == 0 ? 1 : (npairs + 31) >> 5;
        cbm.reserve_back(1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbm.get_write_ptr())[0] = kt;
        EX_STORE_FENCE();  // the meta store lands before the push
        cbm.push_back(1);
#if CZERO_REFRESH
        for (uint32_t i = 0; i < ZERO_BYTES / 4; ++i) {  // the zero buffer again (read all kernel long otherwise)
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1)[i] = 0;
        }
        EX_STORE_FENCE();
#endif
        // W tiles: zeroed by reads from the zero buffer, the entries written after the barrier
        cbw.reserve_back(KTMAX);
        const uint32_t w_l1 = cbw.get_write_ptr();
        for (uint32_t t = 0; t < kt; ++t) {
            noc_async_read(zero_noc, w_l1 + t * TILE_BYTES, TILE_BYTES);
        }
        // Y rows: K tile t holds pairs 32 t ... 32 t + 31 (zero rows past the last pair)
        cbx.reserve_back(kt * DT);  // pushed per K tile below (a push must not step over the ring's end)
        const uint32_t x_l1 = cbx.get_write_ptr();
        const uint32_t x_lim = get_local_cb_interface(cb_x).fifo_limit, x_size = get_local_cb_interface(cb_x).fifo_size;
        for (uint32_t t = 0; t < kt; ++t) {
            uint32_t xs = x_l1 + t * DT * 2048;
            xs = xs >= x_lim ? xs - x_size : xs;
            const uint32_t j0 = t * 32;
            const uint32_t j1 = npairs < j0 + 32 ? npairs : j0 + 32;
#if CDIAG & 8  // diagnostic: no y row reads
            for (uint32_t j = j0; j < j0; ++j) {
#else
            for (uint32_t j = j0; j < j1; ++j) {
#endif
                noc.async_read(y_acc, CoreLocalMem<uint32_t>(xs + (j - j0) * ROW_BYTES), ROW_BYTES,
                               {.page_id = rowsv[j]}, {});  // fmt: skip
            }
            const uint32_t used = j1 > j0 ? j1 - j0 : 0;
            for (uint32_t r = used; r < 32; r += ZERO_ROWS) {  // zero rows from the ZERO_BYTES zero buffer
                const uint32_t nr = 32 - r < ZERO_ROWS ? 32 - r : ZERO_ROWS;
                noc_async_read(zero_noc, xs + r * ROW_BYTES, nr * ROW_BYTES);
            }
        }
        noc.async_read_barrier();
        for (uint32_t j = 0; j < npairs; ++j) {
            // W[token, j] in K tile j / 32, column j % 32: fp32 tile, 16x16 faces row-major
            const uint32_t i = tokv[j], col = j & 31;
            volatile tt_l1_ptr uint32_t* wt =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_l1 + (j >> 5) * TILE_BYTES);
            wt[((i >> 4) * 2 + (col >> 4)) * 256 + (i & 15) * 16 + (col & 15)] = wbv[j];
        }
        for (uint32_t t = 0; t < kt; ++t) {
            cbx.push_back(DT);
        }
        EX_STORE_FENCE();  // the weight stores land before the push
        cbw.push_back(KTMAX);
    }
}
