// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts (pf_xp.hpp): data movement. -DPFXP_READER: GU / D weight + X reads; otherwise the Y writer.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_xp.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

using namespace pfxp;

#if defined(PFXP_DYN)
extern uint8_t worker_logical_col_to_virtual_col[];
extern uint8_t worker_logical_row_to_virtual_row[];
#endif

namespace {
FORCE_INLINE uint64_t page(uint32_t addr, uint32_t pg_bytes, uint32_t p) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * pg_bytes);
}
#if defined(PFXP_XRM) && (defined(PFXP_READER) != defined(PFXP_SPLIT))
// row tile rt's 32 token rows (indices: words 64..95 of its table page) from the ROW_MAJOR activations, K chunk by
// chunk
FORCE_INLINE void x_row(uint32_t x_addr, uint32_t rt, uint32_t tab_addr, uint32_t tok_l1) {
    noc_async_read(page(tab_addr, TABW * 4, rt) + 256, tok_l1, 128);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tok_l1);
    for (uint32_t c = 0; c < KT / XC; c++) {
        cb_reserve_back(CB_XRM, XC);
        uint32_t d = get_write_ptr(CB_XRM);
        for (uint32_t i = 0; i < 32; i++) {
            noc_async_read(page(x_addr, KT * 64, tok[i]) + c * XC * 64, d + i * XC * 64, XC * 64);
        }
        noc_async_read_barrier();
        cb_push_back(CB_XRM, XC);
    }
}
#elif defined(PFXP_READER)
FORCE_INLINE void x_row(uint32_t x_addr, uint32_t rt) {
    for (uint32_t c = 0; c < KT / XC; c++) {
        cb_reserve_back(CB_X, XC);
        uint32_t d = get_write_ptr(CB_X);
        for (uint32_t k = 0; k < XC; k++) {
            noc_async_read(page(x_addr, X_TB, rt * KT + c * XC + k), d + k * X_TB, X_TB);
        }
        noc_async_read_barrier();
        cb_push_back(CB_X, XC);
    }
}
#endif
#if defined(PFXP_READER) && defined(PFXP_RMOUT)
// row weight tiles (fp32, the row's weight in all 32 columns) of row tiles rt0 .. rt0 + mb - 1 -> CB_WT (MB per item:
// fixed push size)
FORCE_INLINE void row_weights(uint32_t dst_addr, uint32_t rt0, uint32_t mb) {
    cb_reserve_back(CB_WT, MB);
    const uint32_t wt = get_write_ptr(CB_WT);
#if defined(PFXP_SPLIT)
    for (uint32_t r = 0; r < mb; r++) {  // all rows' weights staged at their tile ends, one barrier
        noc_async_read(page(dst_addr, TABW * 4, rt0 + r) + 128, wt + r * Y_TB + Y_TB - 128, 128);
    }
    noc_async_read_barrier();
#endif
    for (uint32_t r = 0; r < mb; r++) {
#if !defined(PFXP_SPLIT)
        noc_async_read(page(dst_addr, TABW * 4, rt0 + r) + 128, wt + r * Y_TB + Y_TB - 128, 128);
        noc_async_read_barrier();
#endif
        volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wt + r * Y_TB);
        uint32_t v[32];
        for (uint32_t i = 0; i < 32; i++) {
            v[i] = t[(Y_TB - 128) / 4 + i];
        }
        for (uint32_t i = 0; i < 32; i++) {
            volatile tt_l1_ptr uint32_t* f = t + ((i / 16) * 2) * 256 + (i % 16) * 16;
            for (uint32_t c = 0; c < 16; c++) {
                f[c] = v[i];
                f[256 + c] = v[i];
            }
        }
    }
    cb_push_back(CB_WT, MB);
}
#endif
}  // namespace

void kernel_main() {
    const uint32_t x_addr = pfca::arg(0);
    const uint32_t w_base = pfca::arg(1);
    const uint32_t y_addr = pfca::arg(2);
    const uint32_t dst_addr = pfca::arg(3);
#if defined(PFXP_DYN)
    // dynamic items: the reader takes the next item from a counter (semaphore 0 on the first core, atomic increment;
    // the old value comes back at MEM_NOC_ATOMIC_RET_VAL_ADDR) and hands (valid, slot, rt0, mb) to compute (CB_IT)
    // and the writer (CB_ITW). Item q of the call = round j, row r: the rows' entries round by round (row order).
#if defined(PFXP_READER)
    const uint32_t items_addr = pfca::arg(4);
    const uint32_t hdr = get_write_ptr(CB_DYN);   // n of row r at hdr + 64 r
    const uint32_t cntj = hdr + PFXP_NCX * 64;    // rows with n > j, j < MAX_ITEMS
    const uint32_t rowb = cntj + PFXP_MAXIT * 4;  // one row (IW words)
    for (uint32_t r = 0; r < PFXP_NCX; r++) {
        noc_async_read(page(items_addr, IW * 4, r), hdr + 64 * r, 64);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* cj = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cntj);
    uint32_t maxn = 0;
    for (uint32_t j = 0; j < PFXP_MAXIT; j++) {
        cj[j] = 0;
    }
    for (uint32_t r = 0; r < PFXP_NCX; r++) {
        const uint32_t n = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr + 64 * r);
        maxn = n > maxn ? n : maxn;
        for (uint32_t j = 0; j < n; j++) {
            cj[j] += 1;
        }
    }
    const uint64_t ctr = get_noc_addr(
        worker_logical_col_to_virtual_col[PFXP_DYN_X], worker_logical_row_to_virtual_row[PFXP_DYN_Y], get_semaphore(0));
    volatile tt_l1_ptr uint32_t* ret = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_NOC_ATOMIC_RET_VAL_ADDR);
    volatile tt_l1_ptr uint32_t* rw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rowb);
    auto hand = [&](uint32_t v, uint32_t a, uint32_t b, uint32_t c) {
        for (uint32_t cb : {CB_IT, CB_ITW}) {
            cb_reserve_back(cb, 1);
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
            p[0] = v;
            p[1] = a;
            p[2] = b;
            p[3] = c;
            cb_push_back(cb, 1);
        }
    };
    for (uint32_t it = 0;; it++) {
        noc_semaphore_inc(ctr, 1);
        noc_async_atomic_barrier();
        uint32_t q = *ret;
        uint32_t j = 0;
        while (j < maxn && q >= cj[j]) {
            q -= cj[j];
            j++;
        }
        if (j >= maxn) {
            hand(0, 0, 0, 0);
            break;
        }
        uint32_t r = 0;
        for (;; r++) {
            if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr + 64 * r) > j) {
                if (q == 0) {
                    break;
                }
                q--;
            }
        }
        noc_async_read(page(items_addr, IW * 4, r), rowb, IW * 4);
        noc_async_read_barrier();
        const uint32_t slot = rw[1 + 3 * j], rt0 = rw[2 + 3 * j], mb = rw[3 + 3 * j];
        hand(1, slot, rt0, mb);
#else
    for (uint32_t it = 0;; it++) {
        cb_wait_front(CB_ITW, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_ITW));
        const uint32_t valid = p[0], slot = p[1], rt0 = p[2], mb = p[3];
        cb_pop_front(CB_ITW, 1);
        if (!valid) {
            break;
        }
#endif
        (void)slot;
#else
#if defined(PFXP_ITEMS_DRAM)
#if defined(PFXP_READER)
    constexpr uint32_t cb_it = CB_IT;
#else
    constexpr uint32_t cb_it = CB_ITW;
#endif
    cb_reserve_back(cb_it, 1);
    const uint32_t itl = get_write_ptr(cb_it);
#if defined(PF_CARGS)
    const uint32_t core_i = pfca::core_index();  // this core's item-table row (the host's core order)
#else
    const uint32_t core_i = get_arg_val<uint32_t>(5);
#endif
#if defined(PFXP_REVROW)  // core i takes item row ncx - 1 - i: the lighter lists to the first (slower) cores
    noc_async_read(page(pfca::arg(4), IW * 4, PFXP_REVROW - 1 - core_i), itl, IW * 4);
#else
    noc_async_read(page(pfca::arg(4), IW * 4, core_i), itl, IW * 4);
#endif
    noc_async_read_barrier();
#if defined(PFXP_READER)
    cb_push_back(CB_IT, 1);  // compute reads the list too (stays valid: compute pops it at the end)
#endif
    volatile tt_l1_ptr uint32_t* itv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(itl);
    const uint32_t n_items = itv[0];
#define PFXP_ITEM(i) itv[1 + (i)]
#else
    const uint32_t n_items = get_arg_val<uint32_t>(4);
#define PFXP_ITEM(i) get_arg_val<uint32_t>(ARG_ITEMS + (i))
#endif
    for (uint32_t it = 0; it < n_items; it++) {
        const uint32_t slot = PFXP_ITEM(3 * it);
        const uint32_t rt0 = PFXP_ITEM(3 * it + 1);
        const uint32_t mb = PFXP_ITEM(3 * it + 2);
#endif
#if defined(PFXP_READER)
        const uint32_t eb = w_base + slot * 96 * W_TB;  // this expert's block in every bank
        // GU: bank b = j + 4h: gate col j (tiles 0..31) / up col j (32..63) over K tiles 32h.. -> L1 [k][n]
        cb_reserve_back(CB_W, KT * 8);
        const uint32_t w = get_write_ptr(CB_W);
#if defined(PFXP_GU_STREAM)
        // in K order, pushed per chunk of XC K tiles (XC * 8 tiles): compute starts on chunk 0 while the rest lands.
        // K tiles 16c .. 16c + 15 are tiles 16 (c % 2) .. of banks j + 4h, h = c / 2
        static_assert(KT == 64 && XC == 16, "GU stream: 2 K chunks per bank half");
        for (uint32_t c = 0; c < KT / XC; c++) {
            const uint32_t h = c / 2;
            for (uint32_t j = 0; j < 4; j++) {
                const uint64_t src = get_noc_addr_from_bank_id<true>(j + 4 * h, eb);
#if !defined(PFXP_PROBE_NOW)
                for (uint32_t t = XC * (c % 2); t < XC * (c % 2 + 1); t++) {
                    noc_async_read(src + t * W_TB, w + ((32 * h + t) * 8 + j) * W_TB, W_TB);
                    noc_async_read(src + (32 + t) * W_TB, w + ((32 * h + t) * 8 + 4 + j) * W_TB, W_TB);
                }
#endif
            }
            noc_async_read_barrier();
            cb_push_back(CB_W, XC * 8);
        }
#else
        for (uint32_t b_ = 0; b_ < 8; b_++) {
#if defined(PFXP_ROT)
            const uint32_t b = (b_ + slot) % 8;  // spread the cores' first reads over the banks
#else
            const uint32_t b = b_;
#endif
            const uint32_t j = b % 4, h = b / 4;
            const uint64_t src = get_noc_addr_from_bank_id<true>(b, eb);
#if !defined(PFXP_PROBE_NOW)  // timing probe: skip the weight reads
            for (uint32_t t = 0; t < 32; t++) {
                noc_async_read(src + t * W_TB, w + ((32 * h + t) * 8 + j) * W_TB, W_TB);
                noc_async_read(src + (32 + t) * W_TB, w + ((32 * h + t) * 8 + 4 + j) * W_TB, W_TB);
            }
#endif
        }
        noc_async_read_barrier();
        cb_push_back(CB_W, KT * 8);
#endif
#if !defined(PFXP_SPLIT)
#if defined(PFXP_XRM)
        x_row(x_addr, rt0, dst_addr, get_write_ptr(CB_TOK));
#else
        x_row(x_addr, rt0);
#endif
#endif
#if defined(PFXP_WACT)
        row_weights(dst_addr, rt0, mb);
#endif
        // D: bank b tiles 64 + (nh, k, n4) -> L1 [k][n 64], n = 8b + 4nh + n4 (4 contiguous tiles per (nh, k))
        cb_reserve_back(CB_DW, 4 * NT);
        const uint32_t dw = get_write_ptr(CB_DW);
        for (uint32_t b_ = 0; b_ < 8; b_++) {
#if defined(PFXP_ROT) && !defined(PFXP_GU_STREAM)
            const uint32_t b = (b_ + slot) % 8;
#else
            const uint32_t b = b_;
#endif
            const uint64_t src = get_noc_addr_from_bank_id<true>(b, eb + 64 * W_TB);
            for (uint32_t nh = 0; nh < 2; nh++) {
                for (uint32_t k = 0; k < 4; k++) {
#if !defined(PFXP_PROBE_NOW)
                    noc_async_read(src + (nh * 16 + k * 4) * W_TB, dw + (k * NT + 8 * b + 4 * nh) * W_TB, 4 * W_TB);
#endif
                }
            }
#if defined(PFXP_GU_STREAM)  // pushed per bank (output columns 8b .. 8b + 7, all 4 K tiles: 32 tiles)
            noc_async_read_barrier();
            cb_push_back(CB_DW, 32);
#endif
        }
#if !defined(PFXP_GU_STREAM)
        noc_async_read_barrier();
        cb_push_back(CB_DW, 4 * NT);
#endif
#if defined(PFXP_RMOUT) && !defined(PFXP_WACT)
        row_weights(dst_addr, rt0, mb);
#endif
#if !defined(PFXP_SPLIT)
        for (uint32_t r = 1; r < mb; r++) {
#if defined(PFXP_XRM)
            x_row(x_addr, rt0 + r, dst_addr, get_write_ptr(CB_TOK));
#else
            x_row(x_addr, rt0 + r);
#endif
        }
#endif
#else
#if defined(PFXP_SPLIT)  // the x rows of this item (GU phase), then its outputs (D phase)
        for (uint32_t r = 0; r < mb; r++) {
            x_row(x_addr, rt0 + r, dst_addr, get_write_ptr(CB_TOK));
        }
#endif
        for (uint32_t r = 0; r < mb; r++) {
#if defined(PFXP_SCATTER)
            // destination rows of this row tile's 32 sorted rows
            const uint32_t dl = get_write_ptr(CB_DST);
            noc_async_read(page(dst_addr, TABW * 4, rt0 + r), dl, 128);
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* dv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dl);
#endif
#if defined(PFXP_RMOUT)
#if defined(PFXP_WACT)
            constexpr uint32_t GW = 8;  // output tiles per group: columns 32 GW g ..
#else
            constexpr uint32_t GW = 4;  // columns (8 (g / 2) + 4 (g % 2)) * 32 .. == 32 GW g ..
#endif
            for (uint32_t g = 0; g < NT / GW; g++) {
                cb_wait_front(CB_OUT, GW);
                const uint32_t s = get_read_ptr(CB_OUT);
                const uint32_t cb0 = GW * g * 64;
                for (uint32_t i = 0; i < 32; i++) {
                    const uint32_t d = dv[i];
#if defined(PFXP_PROBE_NOY)  // timing probe: skip the output row writes
                    continue;
#endif
                    noc_async_write(
                        s + i * GW * 64,
                        get_noc_addr_from_bank_id<true>(d % NUM_DRAM_BANKS, y_addr + (d / NUM_DRAM_BANKS) * 4096 + cb0),
                        GW * 64);
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_OUT, GW);
            }
#else
            for (uint32_t b = 0; b < 8; b++) {
                cb_wait_front(CB_OUT, 8);
                const uint32_t s = get_read_ptr(CB_OUT);
#if defined(PFXP_SCATTER)
                // row i of each fp32 tile: faces (i / 16) * 2 + {0, 1} at (i % 16) * 64 B, 64 B each
                for (uint32_t i = 0; i < 32; i++) {
                    const uint32_t d = dv[i];
                    const uint32_t so = ((i / 16) * 2) * 1024 + (i % 16) * 64;
                    const uint32_t doff = (((d % 32) / 16) * 2) * 1024 + (d % 16) * 64;
                    const uint32_t tb = (d / 32) * NT + 8 * b;
                    for (uint32_t n = 0; n < 8; n++) {
                        const uint64_t dst = page(y_addr, Y_TB, tb + n) + doff;
                        noc_async_write(s + n * Y_TB + so, dst, 64);
                        noc_async_write(s + n * Y_TB + so + 1024, dst + 1024, 64);
                    }
                }
#else
                for (uint32_t n = 0; n < 8; n++) {
                    noc_async_write(s + n * Y_TB, page(y_addr, Y_TB, (rt0 + r) * NT + 8 * b + n), Y_TB);
                }
#endif
                noc_async_writes_flushed();
                cb_pop_front(CB_OUT, 8);
            }
#endif
        }
#endif
    }
#if !defined(PFXP_READER)
    noc_async_write_barrier();
#endif
}
