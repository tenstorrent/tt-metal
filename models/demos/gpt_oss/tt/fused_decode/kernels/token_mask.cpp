// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Token mask (dflash/token_mask.py apply_token_mask): BF16 logits [1, 1, R, W] (TILE, DRAM interleaved, this device's
// vocabulary shard), in place: every token whose bit is clear in its row's xgrammar mask is set to FILL (-inf).
// mask: [1, 1, R, W / 32] INT32 ROW_MAJOR (DRAM interleaved, one page per row): bit (c % 32) of word c / 32 allows
// device-local column c (the host shards the global [R, ceil(V / 32)] mask by device: device d's words are
// d W / 32 .. (d + 1) W / 32 - 1, so tile column ct's 32 columns are word ct exactly).
// One unit (one RISC of one core) owns row tile rt, tile columns c0 .. c1 - 1. Per half tile (rows 0-15: faces 0, 1;
// rows 16-31: faces 2, 3; 1 KB, contiguous) the 16 rows' words decide: all -1 -> untouched (not read, not written);
// all 0 -> a constant FILL half (both halves: the tile) written (not read); else read, the clear bits filled, written
// back. So unconstrained rows cost only their mask words, and fully disallowed tiles never read their logits. runtime
// args: [rt, c0, c1]; common runtime args: [mask_addr, logits_addr]; compile-time args: [cb, NT, MASK_PAGE (row bytes),
// SPANB (L1 bytes per mask row, a multiple of 64), NB (tiles per batch), FILL2 (the fill BF16 twice), accessors (mask,
// logits)]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t HALF = 1024;  // one half tile: two faces of 16 rows x 16 BF16

// face row of 16 BF16 (8 words) at p, its 16 mask bits hw (bit c: column c allowed); KEEP[n]: the keep masks of
// the two words (4 columns) under mask nibble n
inline void apply16(tt_l1_ptr uint32_t* p, uint32_t hw, uint32_t fill2, const uint32_t (&KEEP)[16][2]) {
    if (hw == 0xFFFFu) {
        return;
    }
    if (hw == 0) {
        for (uint32_t k = 0; k < 8; ++k) {
            p[k] = fill2;
        }
        return;
    }
#pragma GCC unroll 4
    for (uint32_t q = 0; q < 4; ++q) {
        const uint32_t n = (hw >> (4 * q)) & 15u;
        const uint32_t k0 = KEEP[n][0], k1 = KEEP[n][1];
        p[2 * q] = (p[2 * q] & k0) | (fill2 & ~k0);
        p[2 * q + 1] = (p[2 * q + 1] & k1) | (fill2 & ~k1);
    }
}

// row r of a half tile at P (faces 2 h, 2 h + 1: columns 0-15, 16-31) under its mask word w
inline void mask_row(tt_l1_ptr uint32_t* P, uint32_t r, uint32_t w, uint32_t fill2, const uint32_t (&KEEP)[16][2]) {
    if (w == 0xFFFFFFFFu) {
        return;
    }
    apply16(P + r * 8, w & 0xFFFFu, fill2, KEEP);
    apply16(P + 128 + r * 8, w >> 16, fill2, KEEP);
}
}  // namespace

void kernel_main() {
    const uint32_t rt = get_arg_val<uint32_t>(0);
    const uint32_t c0 = get_arg_val<uint32_t>(1);
    const uint32_t c1 = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t MASK_PAGE = get_compile_time_arg_val(2);
    constexpr uint32_t SPANB = get_compile_time_arg_val(3);
    constexpr uint32_t NB = get_compile_time_arg_val(4);
    constexpr uint32_t FILL2 = get_compile_time_arg_val(5);
    constexpr auto m_args = TensorAccessorArgs<6>();
    constexpr auto l_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    if (c0 >= c1) {
        return;
    }
    const auto s_m = TensorAccessor(m_args, get_common_arg_val<uint32_t>(0), MASK_PAGE);
    const auto s_l = TensorAccessor(l_args, get_common_arg_val<uint32_t>(1), 2048);

    uint32_t KEEP[16][2];
    for (uint32_t n = 0; n < 16; ++n) {  // (bit 0 of a pair: the even column, the low BF16 of the word)
        KEEP[n][0] = (n & 1u ? 0x0000FFFFu : 0u) | (n & 2u ? 0xFFFF0000u : 0u);
        KEEP[n][1] = (n & 4u ? 0x0000FFFFu : 0u) | (n & 8u ? 0xFFFF0000u : 0u);
    }
    // L1: [mask rows 32 x SPANB | FILL tile (2 KB) | 2 x NB tiles (two halves each)]
    cb_reserve_back(cb, 1);
    const uint32_t base = (get_write_ptr(cb) + 63) & ~63u;
    const uint32_t mb = base, fb = mb + 32 * SPANB, bb = fb + 2 * HALF;
    const uint32_t wb = c0 & ~15u;  // (64 B-aligned DRAM offset: word wb)
    const uint32_t spanb = (((c1 + 15) & ~15u) - wb) * 4;
    for (uint32_t i = 0; i < 32; ++i) {
        noc_async_read(s_m.get_noc_addr(rt * 32 + i, wb * 4), mb + i * SPANB, spanb);
    }
    volatile tt_l1_ptr uint32_t* F = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fb);
    for (uint32_t k = 0; k < 2 * HALF / 4; ++k) {
        F[k] = FILL2;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    const tt_l1_ptr uint32_t* M = reinterpret_cast<const tt_l1_ptr uint32_t*>(mb);
    constexpr uint32_t SW = SPANB / 4;
    // the constrained rows of each half (a word of this core's columns not -1): only they are looked at below
    uint8_t rows[2][16];
    uint32_t nr[2] = {0, 0};
    const uint32_t w0 = c0 - wb, w1 = c1 - wb;
    for (uint32_t i = 0; i < 32; ++i) {
        const tt_l1_ptr uint32_t* m = M + i * SW;
        uint32_t a = 0xFFFFFFFFu;
        for (uint32_t w = w0; w < w1 && a == 0xFFFFFFFFu; ++w) {
            a &= m[w];
        }
        if (a != 0xFFFFFFFFu) {
            rows[i / 16][nr[i / 16]++] = i;
        }
    }
    if (nr[0] + nr[1] == 0) {
        return;
    }

    // class per (tile, half) of a batch: 0 untouched, 1 filled, 2 read-modify-write
    uint8_t cls[2][NB * 2];
    // classify batch [t0, t1) into slot s: issue its fill writes and its reads
    auto issue = [&](uint32_t t0, uint32_t t1, uint32_t s) {
        const uint32_t sb = bb + s * NB * 2 * HALF;
        for (uint32_t ct = t0; ct < t1; ++ct) {
            const uint32_t j = ct - t0, wi = ct - wb, page = rt * NT + ct;
            uint8_t c2[2];
            for (uint32_t h = 0; h < 2; ++h) {
                uint32_t a = 0xFFFFFFFFu, o = nr[h] < 16 ? 0xFFFFFFFFu : 0u;  // (unconstrained rows: -1)
                if (nr[h] == 16) {
                    for (uint32_t i = h * 16; i < h * 16 + 16; ++i) {
                        const uint32_t w = M[i * SW + wi];
                        a &= w;
                        o |= w;
                    }
                } else {
                    for (uint32_t x = 0; x < nr[h]; ++x) {
                        const uint32_t w = M[rows[h][x] * SW + wi];
                        a &= w;
                        o |= w;
                    }
                }
                c2[h] = a == 0xFFFFFFFFu ? 0 : (o == 0 ? 1 : 2);
                cls[s][2 * j + h] = c2[h];
                if (c2[h] == 2) {
                    noc_async_read(s_l.get_noc_addr(page, h * HALF), sb + (2 * j + h) * HALF, HALF);
                }
            }
            if (c2[0] == 1 && c2[1] == 1) {  // (one 2 KB write for a fully disallowed tile)
                noc_async_write(fb, s_l.get_noc_addr(page, 0), 2 * HALF);
            } else {
                for (uint32_t h = 0; h < 2; ++h) {
                    if (c2[h] == 1) {
                        noc_async_write(fb, s_l.get_noc_addr(page, h * HALF), HALF);
                    }
                }
            }
        }
    };
    uint32_t s = 0;
    issue(c0, c0 + NB < c1 ? c0 + NB : c1, 0);
    for (uint32_t t0 = c0; t0 < c1; t0 += NB) {
        const uint32_t t1 = t0 + NB < c1 ? t0 + NB : c1;
        noc_async_read_barrier();  // (batch t0's reads: the only reads in flight)
        invalidate_l1_cache();
        if (t1 < c1) {
            noc_async_writes_flushed();  // (the other slot's previous writes have left L1)
            issue(t1, t1 + NB < c1 ? t1 + NB : c1, s ^ 1);
        }
        const uint32_t sb = bb + s * NB * 2 * HALF;
        for (uint32_t ct = t0; ct < t1; ++ct) {
            const uint32_t j = ct - t0, wi = ct - wb, page = rt * NT + ct;
            for (uint32_t h = 0; h < 2; ++h) {
                if (cls[s][2 * j + h] != 2) {
                    continue;
                }
                const uint32_t hb = sb + (2 * j + h) * HALF;
                tt_l1_ptr uint32_t* P = reinterpret_cast<tt_l1_ptr uint32_t*>(hb);
                if (nr[h] == 16) {
                    for (uint32_t r = 0; r < 16; ++r) {
                        mask_row(P, r, M[(h * 16 + r) * SW + wi], FILL2, KEEP);
                    }
                } else {
                    for (uint32_t x = 0; x < nr[h]; ++x) {
                        mask_row(P, rows[h][x] % 16, M[rows[h][x] * SW + wi], FILL2, KEEP);
                    }
                }
                asm volatile("" ::: "memory");  // (the plain stores above before the NOC reads L1)
                noc_async_write(hb, s_l.get_noc_addr(page, h * HALF), HALF);
            }
        }
        s ^= 1;
    }
    noc_async_write_barrier();
}
