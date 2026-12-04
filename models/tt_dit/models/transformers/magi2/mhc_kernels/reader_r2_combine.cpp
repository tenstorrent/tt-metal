// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a58 ring2 combine, reader (compute_combine_dense.cpp, writer_mhc_mix.cpp): reader_combine_dense.cpp's W @ Y per
// 32-token tile, with the routed pairs from the compact routing (r2_common.hpp): token i's slots in top-k order, the
// pairs of the experts this device ran (info counts > 0: own group not moved, previous group moved); y row = base[g] + rank - skip[g]
// (rank: the token's position in its expert's full token list, from the scan's chunk counts and tile prefixes).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "store_fence.hpp"
#include "r2_common.hpp"

void kernel_main() {
    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t r2_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t cnt_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t ltab_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t info_addr = get_common_arg_val<uint32_t>(4);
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
    constexpr auto r2_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto cnt_args = TensorAccessorArgs<r2_args.next_compile_time_args_offset()>();
    constexpr auto ltab_args = TensorAccessorArgs<cnt_args.next_compile_time_args_offset()>();
    constexpr auto info_args = TensorAccessorArgs<ltab_args.next_compile_time_args_offset()>();
    constexpr uint32_t ROW_BYTES = DT * 32 * 2;
    constexpr uint32_t TB = 32 * 32 * 2;
    constexpr uint32_t F32T = 32 * 32 * 4;
    constexpr uint32_t ROW = r2::ROW_WORDS * 4;
    constexpr uint32_t MAX_SLOTS = EX_SLOTS;
    constexpr uint32_t KTMAX = MAX_SLOTS;

    const auto y_acc = TensorAccessor(y_args, y_addr, ROW_BYTES);
    const auto r2_acc = TensorAccessor(r2_args, r2_addr, TB);
    const auto cnt_acc = TensorAccessor(cnt_args, cnt_addr, ROW);
    const auto ltab_acc = TensorAccessor(ltab_args, ltab_addr, ROW);
    const auto info_acc = TensorAccessor(info_args, info_addr, r2::INFO_WORDS * 4);

    Noc noc;
    CircularBuffer cbx(cb_x), cbw(cb_w), cbm(cb_meta), cbs(cb_scr);
    cbs.reserve_back(1);
    // scratch: 2 x (ids tile | weights tile | ltab row) | zeros | pair rows, tokens, weights | cnt rows (P) | info
    const uint32_t buf_l1 = cbs.get_write_ptr();
    constexpr uint32_t BUF = 2 * TB + ROW;
    constexpr uint32_t ZERO_BYTES = F32T > ROW_BYTES ? F32T : ROW_BYTES;
    constexpr uint32_t ZERO_ROWS = ZERO_BYTES / ROW_BYTES;
    const uint32_t zero_l1 = buf_l1 + 2 * BUF;
    const uint32_t rows_l1 = zero_l1 + ZERO_BYTES;
    const uint32_t tok_l1 = rows_l1 + 32 * MAX_SLOTS * 4;
    const uint32_t wb_l1 = tok_l1 + 32 * MAX_SLOTS * 4;
    const uint32_t cnt_l1 = wb_l1 + 32 * MAX_SLOTS * 4;
    const uint32_t info_l1 = cnt_l1 + IX_P * ROW;
    for (uint32_t i = 0; i < ZERO_BYTES / 4; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1)[i] = 0;
    }
    EX_STORE_FENCE();
    const uint64_t zero_noc = get_noc_addr(zero_l1);
    uint32_t* rowsv = reinterpret_cast<uint32_t*>(rows_l1);
    uint32_t* tokv = reinterpret_cast<uint32_t*>(tok_l1);
    uint32_t* wbv = reinterpret_cast<uint32_t*>(wb_l1);
    const uint32_t* cntv = reinterpret_cast<const uint32_t*>(cnt_l1);
    const uint32_t* info = reinterpret_cast<const uint32_t*>(info_l1);

    noc.async_read(info_acc, CoreLocalMem<uint32_t>(info_l1), r2::INFO_WORDS * 4, {.page_id = 0}, {});
    uint32_t issued_head = 0xFFFFFFFFu;
    const auto issue = [&](uint32_t tt, uint32_t b) {
        const uint32_t h = tt / IX_T, t = tt % IX_T;
        if (h != issued_head) {  // all chunk count rows of the head (prefix sums per chunk below)
            for (uint32_t cc = 0; cc < IX_P; ++cc) {
                noc.async_read(cnt_acc, CoreLocalMem<uint32_t>(cnt_l1 + cc * ROW), 256, {.page_id = h * IX_P + cc}, {});
            }
            issued_head = h;
        }
        const uint32_t bb = buf_l1 + b * BUF;
        noc.async_read(r2_acc, CoreLocalMem<uint32_t>(bb), TB, {.page_id = h * IX_T + t}, {});
#if !R2_PACK1
        noc.async_read(r2_acc, CoreLocalMem<uint32_t>(bb + TB), TB, {.page_id = (IX_HL + h) * IX_T + t}, {});
#endif
        noc.async_read(ltab_acc, CoreLocalMem<uint32_t>(bb + 2 * TB), 256, {.page_id = tt}, {});
    };

    uint32_t pre[r2::SLOTS];
    uint32_t rank[r2::SLOTS];
#if R2_FAST
    uint32_t yoff[r2::SLOTS];  // a67: base[g] - skip[g] of the current head's slots (mod 2^32, as the sum below)
#endif
    uint32_t cur = 0xFFFFFFFFu;
    if (count > 0) {
        issue(start, 0);
    }
    noc.async_read_barrier();
    invalidate_l1_cache();
    const uint32_t own = info[r2::I_CUTS + 3], prev = info[r2::I_CUTS + 4];
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t tt = start + k, b = k & 1;
        invalidate_l1_cache();
#if R2_FAST
        R2_SYNC();
#endif
        const uint32_t h = tt / IX_T, t = tt % IX_T, c = r2::chunk_of(t);
        if (h * IX_P + c != cur) {
            for (uint32_t j = 0; j < r2::SLOTS; ++j) {
                uint32_t s = 0;
                for (uint32_t cc = 0; cc < c; ++cc) {
                    s += cntv[cc * r2::ROW_WORDS + j];
                }
                pre[j] = s;
#if R2_FAST
                yoff[j] = info[r2::I_BASE + h * r2::SLOTS + j] - info[r2::I_SKIP + h * r2::SLOTS + j];
#endif
            }
            cur = h * IX_P + c;
        }
        const uint32_t bb = buf_l1 + b * BUF;
        const uint16_t* ids = reinterpret_cast<const uint16_t*>(bb);
#if R2_PACK1
        const uint16_t* ws = ids + R2_K;
#else
        const uint16_t* ws = reinterpret_cast<const uint16_t*>(bb + TB);
#endif
        const uint32_t* ltrow = reinterpret_cast<const uint32_t*>(bb + 2 * TB);
        for (uint32_t j = 0; j < r2::SLOTS; ++j) {
            rank[j] = pre[j] + ltrow[j];
        }
        uint32_t npairs = 0;
#if R2_FAST && R2_PACK1 && (R2_K % 2 == 0)
        // a67: the same pairs in the same order: 32-bit word loads (two bf16 columns each); per slot the y row
        // offset base - skip kept on the stack (one L1 info read per pair instead of three)
        {
            const uint32_t* tw = reinterpret_cast<const uint32_t*>(bb);
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t* row = tw + (i >> 4) * 256 + (i & 15) * 8;
                uint32_t idw[R2_K / 2], ww[R2_K / 2];
                for (uint32_t p = 0; p < R2_K / 2; ++p) {
                    idw[p] = row[p];
                    ww[p] = row[R2_K / 2 + p];
                }
                uint32_t n = 0;
                for (uint32_t q = 0; q < R2_K; ++q) {
                    const uint32_t w16 = (q & 1) ? (ww[q >> 1] >> 16) : (ww[q >> 1] & 0xFFFFu);
                    if (!r2::routed(w16)) {
                        continue;
                    }
                    const uint32_t id = r2::bf16_int((q & 1) ? (idw[q >> 1] >> 16) : (idw[q >> 1] & 0xFFFFu));
                    const uint32_t grp = id >> 5;
                    uint32_t j;
                    if (grp == own) {
                        j = id & 31;
                    } else if (grp == prev) {
                        j = 32 + (id & 31);
                    } else {
                        continue;
                    }
                    const uint32_t g = h * r2::SLOTS + j;
                    const uint32_t r = yoff[j] + rank[j];
                    rank[j] = rank[j] + 1;
                    if (info[r2::I_COUNTS + g] > 0 && n < MAX_SLOTS && r < TABLE_ROWS) {
                        rowsv[npairs] = r;
                        tokv[npairs] = i;
                        wbv[npairs] = w16 << 16;
                        ++npairs;
                        ++n;
                    }
                }
            }
        }
        if (false)
#endif
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t base = (i >> 4) * 512 + (i & 15) * 16;
            uint32_t n = 0;
            for (uint32_t q = 0; q < R2_K; ++q) {
                const uint32_t w16 = ws[base + q];
                if (!r2::routed(w16)) {
                    continue;
                }
                const uint32_t id = r2::bf16_int(ids[base + q]);
                const uint32_t grp = id >> 5;
                uint32_t j;
                if (grp == own) {
                    j = id & 31;
                } else if (grp == prev) {
                    j = 32 + (id & 31);
                } else {
                    continue;
                }
                const uint32_t g = h * r2::SLOTS + j;
                const bool in = info[r2::I_COUNTS + g] > 0;  // expert g runs on this device (whole experts move)
                const uint32_t r = info[r2::I_BASE + g] + rank[j] - info[r2::I_SKIP + g];
                rank[j] = rank[j] + 1;
                if (in && n < MAX_SLOTS && r < TABLE_ROWS) {
                    rowsv[npairs] = r;
                    tokv[npairs] = i;
                    wbv[npairs] = w16 << 16;
                    ++npairs;
                    ++n;
                }
            }
        }
        if (k + 1 < count) {
            issue(tt + 1, b ^ 1);
        }
        const uint32_t kt = npairs == 0 ? 1 : (npairs + 31) >> 5;
        cbm.reserve_back(1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbm.get_write_ptr())[0] = kt;
        EX_STORE_FENCE();
        cbm.push_back(1);
        for (uint32_t i = 0; i < ZERO_BYTES / 4; ++i) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1)[i] = 0;
        }
        EX_STORE_FENCE();
        cbw.reserve_back(KTMAX);
        const uint32_t w_l1 = cbw.get_write_ptr();
        for (uint32_t tq = 0; tq < kt; ++tq) {
            noc_async_read(zero_noc, w_l1 + tq * F32T, F32T);
        }
        cbx.reserve_back(kt * DT);
        const uint32_t x_l1 = cbx.get_write_ptr();
        const uint32_t x_lim = get_local_cb_interface(cb_x).fifo_limit, x_size = get_local_cb_interface(cb_x).fifo_size;
        for (uint32_t tq = 0; tq < kt; ++tq) {
            uint32_t xs = x_l1 + tq * DT * 2048;
            xs = xs >= x_lim ? xs - x_size : xs;
            const uint32_t j0 = tq * 32;
            const uint32_t j1 = npairs < j0 + 32 ? npairs : j0 + 32;
            for (uint32_t j = j0; j < j1; ++j) {
                noc.async_read(y_acc, CoreLocalMem<uint32_t>(xs + (j - j0) * ROW_BYTES), ROW_BYTES,
                               {.page_id = rowsv[j]}, {});  // fmt: skip
            }
            const uint32_t used = j1 > j0 ? j1 - j0 : 0;
            for (uint32_t r = used; r < 32; r += ZERO_ROWS) {
                const uint32_t nr = 32 - r < ZERO_ROWS ? 32 - r : ZERO_ROWS;
                noc_async_read(zero_noc, xs + r * ROW_BYTES, nr * ROW_BYTES);
            }
        }
        noc.async_read_barrier();
        for (uint32_t j = 0; j < npairs; ++j) {
            const uint32_t i = tokv[j], col = j & 31;
            volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_l1 + (j >> 5) * F32T);
            wt[((i >> 4) * 2 + (col >> 4)) * 256 + (i & 15) * 16 + (col & 15)] = wbv[j];
        }
        for (uint32_t tq = 0; tq < kt; ++tq) {
            cbx.push_back(DT);
        }
        EX_STORE_FENCE();
        cbw.push_back(KTMAX);
    }
}
