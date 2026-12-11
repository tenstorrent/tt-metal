// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// qsa_pf_selt.cpp with finer work units for the split modes (QSA_PF_FINE=1): mode 1 one ROW per unit (a chip has
// only ntr / nchip tile-rows, too few for the RISCs); mode 2 (QSA_PF_FASTMASK=1) one tile-row per unit with a bf8
// fast path: a row's 32-key segment written whole when it is all attended, all past p, or all complete groups (one
// word per group from its selection bit), the per-token path only for the row's own partial groups.
// QSA prefill: per query row the exact top-512 group selection (fp32 scores, ties -> lower group index) and the
// additive attention mask written directly as bf16 or bfp8_b TILES [nrows, Tp] (0 = attend, NEG = masked).
// tt/qsa_prefill.py.
// Work unit: one tile-row (32 query rows) per RISC turn (tile-rows rid, rid + nr, ...). Row i (0 <= i < nrows) is the
// query at position p = p0 + i (rows i >= nvalid are padding: they attend key 0 only); cg = (p + 1) / 4.
//   cg > 512: radix select over scores[i, 0 .. cg) (16-bit digit histogram, then 8 + 8 bits among the threshold
//   bin's candidates, then the tie scan: the `need` lowest-index groups equal to the threshold) -> selection bits;
//   attend t: (t < 4 cg and group t / 4 selected) or 4 cg <= t <= p.   cg <= 512: attend t <= p.
// Tiles written per tile-row: all Tp / 32 key tiles (SDPA reads every block when it ignores the block map); tiles
// past every row's position are copies of one constant all-masked tile.
// Runtime args: sc_addr, sc_page (Gp * 4), mask_addr, dbg_addr (0 = off; [nrows, 16] u32: tau, gcut, cg, sparse), p0,
// nvalid, nrows, Tp, rid, nr, scratch offset in CB 0, gmax, bf8 (mask tile format), phase (timing bounds only, 0 in
// use: bit 0 skips the selection (sparse rows attend densely), bit 1 skips the mask tiles), mode, bits_addr, chip,
// nchip. mode 0: selection + mask of every tile-row. mode 1 (rows split across chips): the selection of this chip's
// tile-rows k = chip (mod nchip) only, its bit rows -> bits (this chip's [nrows / nchip, gmax / 32] u32, local tile-row
// k / nchip), no mask. mode 2: the mask of every tile-row from the all-gathered bits ([nrows, gmax / 32]: row i of
// tile-row k at (k % nchip) * nrows / nchip + (k / nchip) * 32 + i % 32), no selection.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t TOPK = 512;
constexpr uint32_t NEG = 0xF149u;  // bf16 -1.0e30
constexpr uint32_t NEG2 = 0xF149F149u;
constexpr uint32_t NTB = 8;  // tile buffers
// bfp8_b tiles: 64 shared-exponent bytes (one per face row, faces in order), then 1024 sign | 7-bit magnitude bytes
// (face f row r at 64 + 256 f + 16 r). Every exponent 0xE2 (as bf16 -1e30); masked = 0xC0 (-1.0 x 2^99), attended 0.
constexpr uint32_t EXP4 = 0xE2E2E2E2u;
constexpr uint32_t NEG8 = 0xC0u;
constexpr uint32_t NEG8x4 = 0xC0C0C0C0u;

FORCE_INLINE uint64_t pg(uint32_t addr, uint32_t page, uint32_t p, uint32_t off) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * page + off);
}

FORCE_INLINE uint32_t top_bin(volatile tt_l1_ptr uint32_t* h, uint32_t nb, uint32_t& need) {
    uint32_t b = nb - 1;
    while (h[b] < need) {
        need -= h[b];
        b--;
    }
    return b;
}
}  // namespace

void kernel_main() {
    const uint32_t sc_addr = get_arg_val<uint32_t>(0);
    const uint32_t sc_page = get_arg_val<uint32_t>(1);
    const uint32_t mask_addr = get_arg_val<uint32_t>(2);
    const uint32_t dbg_addr = get_arg_val<uint32_t>(3);
    const uint32_t p0 = get_arg_val<uint32_t>(4);
    const uint32_t nvalid = get_arg_val<uint32_t>(5);
    const uint32_t nrows = get_arg_val<uint32_t>(6);
    const uint32_t Tp = get_arg_val<uint32_t>(7);
    const uint32_t rid = get_arg_val<uint32_t>(8);
    const uint32_t nr = get_arg_val<uint32_t>(9);
    const uint32_t scr = get_write_ptr(0) + get_arg_val<uint32_t>(10);
    const uint32_t gmax = get_arg_val<uint32_t>(11);
    const uint32_t bf8 = get_arg_val<uint32_t>(12);  // 1: mask tiles bfp8_b (1088 B), 0: bf16 (2048 B)
    const uint32_t tsz = bf8 ? 1088 : 2048;
    const uint32_t phase = get_arg_val<uint32_t>(13);
    const uint32_t mode = get_arg_val<uint32_t>(14);
    const uint32_t bits_addr = get_arg_val<uint32_t>(15);
    const uint32_t chip = get_arg_val<uint32_t>(16);
    const uint32_t nchip = get_arg_val<uint32_t>(17);
    // the bit rows' DRAM layout (modes 1 / 2): row pitch in words (>= gmax / 32) and rows per chip in the gathered
    // buffer (>= nrows / nchip); padded to a few shape classes so the all-gather's cached programs (2 L1_SMALL
    // semaphores each) stay bounded (tt/qsa_prefill.py QSA_PF_BITS_PAD)
    const uint32_t bwp = get_arg_val<uint32_t>(18);
    const uint32_t rpc = get_arg_val<uint32_t>(19);
#if defined(QSA_PF_SCBM)
    const uint32_t bm_addr = get_arg_val<uint32_t>(20);  // [nrows, bm_page / 4] u32 block maxima (QSA_PF_SCBM)
    const uint32_t bm_page = get_arg_val<uint32_t>(21);
#endif

    const uint32_t bw = gmax / 32;  // selection bit words per row
#if defined(QSA_PF_LONG)
    // long contexts (tt/qsa_prefill.py QSA_PF_LONG): scratch independent of gmax. Mode 1 streams each score row in
    // chunks of LCH groups (double-buffered) through the passes the in-L1 path makes over keys[] (uint32 hi-digit
    // histogram; candidates kept while <= CC, else prefix-filtered passes over the stream) and writes the bit row per
    // chunk; mode 2 loads the 32 rows' bits per window of CW words. Same keys, digits and tie rule: the same bits.
    // Mode 0 is not supported (the host asserts).
    constexpr uint32_t LCH = 8192, CC = 8192, CW = 256;
    const uint32_t kb0_a = scr;
    const uint32_t kb1_a = kb0_a + LCH * 4;
    const uint32_t h32_a = kb1_a + LCH * 4;
    const uint32_t h8_a = h32_a + 32768 * 4;
    const uint32_t candg_a = h8_a + 2048;
    const uint32_t candk_a = candg_a + CC * 4;
    const uint32_t bwb_a = candk_a + CC * 4;  // one chunk's bit words
    const uint32_t bits_a = bwb_a + LCH / 32 * 4;
    const uint32_t tb_a = bits_a + 32 * CW * 4;
    const uint32_t dbg_a = tb_a + NTB * 2048;  // 32 rows x 64 B
    const uint32_t neg_a = dbg_a + 2048;       // constant all-masked tile
    volatile tt_l1_ptr uint32_t* h32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h32_a);
    volatile tt_l1_ptr uint32_t* h8 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h8_a);
    volatile tt_l1_ptr uint32_t* candg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(candg_a);
    volatile tt_l1_ptr uint32_t* candk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(candk_a);
    volatile tt_l1_ptr uint32_t* bwb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bwb_a);
    volatile tt_l1_ptr uint32_t* bits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bits_a);
    volatile tt_l1_ptr uint32_t* dbg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dbg_a);
    for (uint32_t b = 0; b < 32768; b++) {
        h32[b] = 0;
    }
#else
    const uint32_t keys_a = scr;
    const uint32_t cand_a = keys_a + gmax * 4;
    const uint32_t h16_a = cand_a + gmax * 4;
    const uint32_t h8_a = h16_a + 65536;
    const uint32_t bits_a = h8_a + 2048;
    const uint32_t tb_a = bits_a + 32 * bw * 4;
    const uint32_t dbg_a = tb_a + NTB * 2048;  // 32 rows x 64 B
    const uint32_t neg_a = dbg_a + 2048;       // constant all-masked tile
    volatile tt_l1_ptr uint32_t* keys = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(keys_a);
    volatile tt_l1_ptr uint32_t* cand = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cand_a);
    volatile tt_l1_ptr uint16_t* h16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(h16_a);
    volatile tt_l1_ptr uint32_t* h8 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h8_a);
    volatile tt_l1_ptr uint32_t* bits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bits_a);
    volatile tt_l1_ptr uint32_t* dbg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dbg_a);
    for (uint32_t b = 0; b < 32768; b++) {
        h16[b] = 0;
    }
#endif
    if (dbg_addr) {
        // dbg rows are 64 B but only words 0..3 are set: zero the rest so the written rows are defined
        // (stale L1 there made the long / in-L1 dbg rows compare unequal)
        for (uint32_t w = 0; w < 512; w++) {
            dbg[w] = 0;
        }
    }
    const uint32_t ntc = Tp / 32;  // key tiles per tile-row
    {
        volatile tt_l1_ptr uint32_t* nw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(neg_a);
        if (bf8) {
            for (uint32_t w = 0; w < 16; w++) {
                nw[w] = EXP4;
            }
            for (uint32_t w = 16; w < 272; w++) {
                nw[w] = NEG8x4;
            }
        } else {
            for (uint32_t w = 0; w < 512; w++) {
                nw[w] = NEG2;
            }
        }
    }
    uint32_t tb = 0;  // next tile buffer

#if !defined(QSA_PF_LONG)
    // the exact top-512 of row i (its cg complete groups' scores) -> selection bits br[0 .. (cg + 31) / 32), tau, gcut
    auto select_row = [&](uint32_t i, uint32_t cg, volatile tt_l1_ptr uint32_t* br, uint32_t& tau, uint32_t& gcut) {
        noc_async_read(pg(sc_addr, sc_page, i, 0), keys_a, cg * 4);
        noc_async_read_barrier();
        uint32_t bmin = 0xFFFF, bmax = 0;
        for (uint32_t g = 0; g < cg; g++) {
            uint32_t key = keys[g];
            if (key & 0x80000000u) {
                key = 0;
                keys[g] = 0;
            }
            const uint32_t b = key >> 16;
            h16[b]++;
            bmin = b < bmin ? b : bmin;
            bmax = b > bmax ? b : bmax;
        }
        uint32_t need = TOPK;
        uint32_t b1 = bmax;
        while (h16[b1] < need) {
            need -= h16[b1];
            b1--;
        }
        for (uint32_t b = bmin; b <= bmax; b++) {
            h16[b] = 0;
        }
        uint32_t nc = 0;
        for (uint32_t g = 0; g < cg; g++) {
            if ((keys[g] >> 16) == b1) {
                cand[nc++] = g;
            }
        }
        for (uint32_t b = 0; b < 512; b++) {
            h8[b] = 0;
        }
        for (uint32_t c = 0; c < nc; c++) {
            h8[(keys[cand[c]] >> 8) & 0xFF]++;
        }
        const uint32_t d1 = top_bin(h8, 256, need);
        for (uint32_t c = 0; c < nc; c++) {
            const uint32_t key = keys[cand[c]];
            if (((key >> 8) & 0xFF) == d1) {
                h8[256 + (key & 0xFF)]++;
            }
        }
        const uint32_t d2 = top_bin(h8 + 256, 256, need);
        tau = (b1 << 16) | (d1 << 8) | d2;
        uint32_t cnt = 0;
        for (uint32_t c = 0; c < nc; c++) {
            if (keys[cand[c]] == tau && ++cnt == need) {
                gcut = cand[c];
                break;
            }
        }
        // selection bits of groups 0 .. cg - 1
        for (uint32_t w = 0; w < (cg + 31) / 32; w++) {
            uint32_t m = 0;
            const uint32_t g0 = 32 * w;
            const uint32_t g1 = g0 + 32 < cg ? g0 + 32 : cg;
            for (uint32_t g = g0; g < g1; g++) {
                const uint32_t key = keys[g];
                if (key > tau || (key == tau && g <= gcut)) {
                    m |= 1u << (g - g0);
                }
            }
            br[w] = m;
        }
    };
#else
    // fn(g0, n, keys) for the chunks [g0, g0 + n) of score row i's groups [0, cg); the next chunk's read is in flight
    auto stream = [&](uint32_t i, uint32_t cg, auto&& fn) {
        const uint32_t nch = (cg + LCH - 1) / LCH;
        noc_async_read(pg(sc_addr, sc_page, i, 0), kb0_a, (cg < LCH ? cg : LCH) * 4);
        for (uint32_t c = 0; c < nch; c++) {
            noc_async_read_barrier();
            if (c + 1 < nch) {
                const uint32_t g1 = (c + 1) * LCH;
                noc_async_read(
                    pg(sc_addr, sc_page, i, g1 * 4),
                    ((c + 1) & 1) ? kb1_a : kb0_a,
                    (cg - g1 < LCH ? cg - g1 : LCH) * 4);
            }
            const uint32_t g0 = c * LCH;
            fn(g0,
               cg - g0 < LCH ? cg - g0 : LCH,
               reinterpret_cast<volatile tt_l1_ptr uint32_t*>((c & 1) ? kb1_a : kb0_a));
        }
    };
    auto nk = [](uint32_t key) -> uint32_t { return (key & 0x80000000u) ? 0u : key; };  // negative -> 0
    // select_row over the stream; the bit row goes to row u of `bits_addr` per chunk
    auto select_row_long = [&](uint32_t i, uint32_t cg, uint32_t u, uint32_t& tau, uint32_t& gcut) {
        uint32_t bmin = 0xFFFF, bmax = 0;
        stream(i, cg, [&](uint32_t g0, uint32_t n, volatile tt_l1_ptr uint32_t* kk) {
            for (uint32_t x = 0; x < n; x++) {
                const uint32_t b = nk(kk[x]) >> 16;
                h32[b]++;
                bmin = b < bmin ? b : bmin;
                bmax = b > bmax ? b : bmax;
            }
        });
        uint32_t need = TOPK;
        uint32_t b1 = bmax;
        while (h32[b1] < need) {
            need -= h32[b1];
            b1--;
        }
        for (uint32_t b = bmin; b <= bmax; b++) {
            h32[b] = 0;
        }
        uint32_t nc = 0;
        stream(i, cg, [&](uint32_t g0, uint32_t n, volatile tt_l1_ptr uint32_t* kk) {
            for (uint32_t x = 0; x < n; x++) {
                const uint32_t key = nk(kk[x]);
                if ((key >> 16) == b1) {
                    if (nc < CC) {
                        candg[nc] = g0 + x;
                        candk[nc] = key;
                    }
                    nc++;
                }
            }
        });
        for (uint32_t b = 0; b < 512; b++) {
            h8[b] = 0;
        }
        uint32_t d1;
        if (nc <= CC) {
            for (uint32_t c = 0; c < nc; c++) {
                h8[(candk[c] >> 8) & 0xFF]++;
            }
            d1 = top_bin(h8, 256, need);
            for (uint32_t c = 0; c < nc; c++) {
                const uint32_t key = candk[c];
                if (((key >> 8) & 0xFF) == d1) {
                    h8[256 + (key & 0xFF)]++;
                }
            }
        } else {  // more candidates than fit: the same counts from prefix-filtered passes over the stream
            stream(i, cg, [&](uint32_t g0, uint32_t n, volatile tt_l1_ptr uint32_t* kk) {
                for (uint32_t x = 0; x < n; x++) {
                    const uint32_t key = nk(kk[x]);
                    if ((key >> 16) == b1) {
                        h8[(key >> 8) & 0xFF]++;
                    }
                }
            });
            d1 = top_bin(h8, 256, need);
            const uint32_t pre = (b1 << 8) | d1;
            stream(i, cg, [&](uint32_t g0, uint32_t n, volatile tt_l1_ptr uint32_t* kk) {
                for (uint32_t x = 0; x < n; x++) {
                    const uint32_t key = nk(kk[x]);
                    if ((key >> 8) == pre) {
                        h8[256 + (key & 0xFF)]++;
                    }
                }
            });
        }
        const uint32_t d2 = top_bin(h8 + 256, 256, need);
        tau = (b1 << 16) | (d1 << 8) | d2;
        uint32_t cnt = 0;
        if (nc <= CC) {
            for (uint32_t c = 0; c < nc; c++) {
                if (candk[c] == tau && ++cnt == need) {
                    gcut = candg[c];
                    break;
                }
            }
        } else {
            bool done = false;
            stream(i, cg, [&](uint32_t g0, uint32_t n, volatile tt_l1_ptr uint32_t* kk) {
                for (uint32_t x = 0; x < n && !done; x++) {
                    if (nk(kk[x]) == tau && ++cnt == need) {
                        gcut = g0 + x;
                        done = true;
                    }
                }
            });
        }
        // selection bits of groups 0 .. cg - 1, one chunk's words at a time (LCH is a multiple of 32)
        stream(i, cg, [&](uint32_t g0, uint32_t n, volatile tt_l1_ptr uint32_t* kk) {
            noc_async_write_barrier();  // the previous chunk's words are out
            const uint32_t nw = (n + 31) / 32;
            for (uint32_t w = 0; w < nw; w++) {
                uint32_t m = 0;
                const uint32_t x1 = 32 * w + 32 < n ? 32 * w + 32 : n;
                for (uint32_t x = 32 * w; x < x1; x++) {
                    const uint32_t key = nk(kk[x]);
                    if (key > tau || (key == tau && g0 + x <= gcut)) {
                        m |= 1u << (x - 32 * w);
                    }
                }
                bwb[w] = m;
            }
            noc_async_write(bwb_a, pg(bits_addr, bwp * 4, u, (g0 / 32) * 4), nw * 4);
        });
    };
#endif
#if defined(QSA_PF_SELBM) && defined(QSA_PF_LONG)
    // QSA_PF_SELBM prefilter (mode 1): t = the lower bound of the 16-bit bin of the 512th largest 32-group block
    // maximum, so >= 512 keys are >= t and the row's 512th largest key is >= t; the keys >= t (one cheap pass) then
    // go through select_row_long's digits, tie rule and bit predicate: every key at or above the threshold is in the
    // list, so the same b1, d1, d2, tau, gcut and bits. false = not applicable (< 512 blocks, > BMX blocks, or more
    // than CCB keys >= t): the caller runs select_row_long
    constexpr uint32_t BMX = 8192;   // block maxima per row (cg < 262144)
    constexpr uint32_t CCB = 16384;  // keys >= t kept (group, key): 512 whole blocks fit
    volatile tt_l1_ptr uint32_t* bm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(neg_a + 2048);
    volatile tt_l1_ptr uint32_t* sg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(neg_a + 2048 + BMX * 4);
    volatile tt_l1_ptr uint32_t* sk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(neg_a + 2048 + BMX * 4 + CCB * 4);
    uint32_t t_hint = 0;  // QSA_PF_SELBM_HINT: this RISC's last block-maximum threshold
    // the keys >= ts of row i (ts > 0: a signed compare drops the negative keys, as nk maps them to 0 < ts) ->
    // (sg, sk) in group order, at most CCB kept; returns the count (may exceed CCB)
    auto collect = [&](uint32_t i, uint32_t cg, int32_t ts) -> uint32_t {
        uint32_t ns = 0;
        stream(i, cg, [&](uint32_t g0, uint32_t n, volatile tt_l1_ptr uint32_t* kk) {
            asm volatile("" ::: "memory");
            const int32_t* k = reinterpret_cast<const int32_t*>(const_cast<const uint32_t*>(kk));
            uint32_t x = 0;
            for (; x + 4 <= n; x += 4) {
                const int32_t a0 = k[x], a1 = k[x + 1], a2 = k[x + 2], a3 = k[x + 3];
                if ((a0 >= ts) | (a1 >= ts) | (a2 >= ts) | (a3 >= ts)) {
                    const int32_t aa[4] = {a0, a1, a2, a3};
                    for (uint32_t e = 0; e < 4; e++) {
                        if (aa[e] >= ts) {
                            if (ns < CCB) {
                                sg[ns] = g0 + x + e;
                                sk[ns] = static_cast<uint32_t>(aa[e]);
                            }
                            ns++;
                        }
                    }
                }
            }
            for (; x < n; x++) {
                if (k[x] >= ts) {
                    if (ns < CCB) {
                        sg[ns] = g0 + x;
                        sk[ns] = static_cast<uint32_t>(k[x]);
                    }
                    ns++;
                }
            }
        });
        return ns;
    };
    auto select_row_bm = [&](uint32_t i, uint32_t cg, uint32_t u, uint32_t& tau, uint32_t& gcut) -> bool {
        uint32_t ns = 0;
        bool have = false;
#if defined(QSA_PF_SELBM_HINT)
        // the previous row's threshold: when >= 512 keys reach it, the 512th largest is >= it and every key at or
        // above that is kept: one pass instead of two
        if (t_hint != 0) {
            ns = collect(i, cg, static_cast<int32_t>(t_hint));
            have = ns >= TOPK && ns <= CCB;
        }
#endif
        if (!have) {
            const uint32_t nbk = (cg + 31) / 32;
            if (nbk < TOPK || nbk > BMX) {
                return false;
            }
#if defined(QSA_PF_SCBM)
            // the score kernel's block maxima (qsa_pf_score2_dm.cpp QPF_SCBM: the same max, groups < cg)
            noc_async_read(pg(bm_addr, bm_page, i, 0), reinterpret_cast<uint32_t>(bm), (nbk * 4 + 63) / 64 * 64);
            noc_async_read_barrier();
#else
            // plain (non-volatile) unrolled loads: the chunk is complete after stream's read barrier (the compiler
            // barrier keeps the loads after it). max over nk(key) == the signed max from 0 (negative keys are < 0)
            stream(i, cg, [&](uint32_t g0, uint32_t n, volatile tt_l1_ptr uint32_t* kk) {
                asm volatile("" ::: "memory");
                const int32_t* k = reinterpret_cast<const int32_t*>(const_cast<const uint32_t*>(kk));
                uint32_t x0 = 0;
                for (; x0 + 32 <= n; x0 += 32) {
                    const int32_t* p = k + x0;
                    int32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
#pragma GCC unroll 8
                    for (uint32_t x = 0; x < 32; x += 4) {
                        const int32_t a0 = p[x], a1 = p[x + 1], a2 = p[x + 2], a3 = p[x + 3];
                        m0 = a0 > m0 ? a0 : m0;
                        m1 = a1 > m1 ? a1 : m1;
                        m2 = a2 > m2 ? a2 : m2;
                        m3 = a3 > m3 ? a3 : m3;
                    }
                    m0 = m1 > m0 ? m1 : m0;
                    m2 = m3 > m2 ? m3 : m2;
                    bm[(g0 + x0) / 32] = static_cast<uint32_t>(m2 > m0 ? m2 : m0);
                }
                if (x0 < n) {
                    int32_t m = 0;
                    for (uint32_t x = x0; x < n; x++) {
                        m = k[x] > m ? k[x] : m;
                    }
                    bm[(g0 + x0) / 32] = static_cast<uint32_t>(m);
                }
            });
#endif
            uint32_t bmin = 0xFFFF, bmax = 0;
            for (uint32_t b = 0; b < nbk; b++) {
                const uint32_t d = bm[b] >> 16;
                h32[d]++;
                bmin = d < bmin ? d : bmin;
                bmax = d > bmax ? d : bmax;
            }
            uint32_t cum = 0, bt = bmax;
            while (true) {
                cum += h32[bt];
                if (cum >= TOPK) {
                    break;
                }
                bt--;
            }
            for (uint32_t b = bmin; b <= bmax; b++) {
                h32[b] = 0;
            }
            // second digit of the threshold among bin bt's block maxima (>= 512 maxima stay >= t)
            for (uint32_t b = 0; b < 256; b++) {
                h8[b] = 0;
            }
            uint32_t above = 0;
            for (uint32_t b = 0; b < nbk; b++) {
                const uint32_t d = bm[b] >> 16;
                if (d == bt) {
                    h8[(bm[b] >> 8) & 0xFF]++;
                } else if (d > bt) {
                    above++;
                }
            }
            uint32_t needb = TOPK - above;
            const uint32_t db = top_bin(h8, 256, needb);
            const uint32_t t = (bt << 16) | (db << 8);
            if (t == 0) {  // every key qualifies (negative keys count as 0): the full path
                return false;
            }
            ns = collect(i, cg, static_cast<int32_t>(t));
            if (ns > CCB) {
                return false;
            }
            t_hint = t;
        }
        uint32_t bmin = 0xFFFF, bmax = 0;
        for (uint32_t c = 0; c < ns; c++) {
            const uint32_t d = sk[c] >> 16;
            h32[d]++;
            bmin = d < bmin ? d : bmin;
            bmax = d > bmax ? d : bmax;
        }
        uint32_t need = TOPK;
        uint32_t b1 = bmax;
        while (h32[b1] < need) {
            need -= h32[b1];
            b1--;
        }
        for (uint32_t b = bmin; b <= bmax; b++) {
            h32[b] = 0;
        }
        for (uint32_t b = 0; b < 512; b++) {
            h8[b] = 0;
        }
        for (uint32_t c = 0; c < ns; c++) {
            const uint32_t key = sk[c];
            if ((key >> 16) == b1) {
                h8[(key >> 8) & 0xFF]++;
            }
        }
        const uint32_t d1 = top_bin(h8, 256, need);
        const uint32_t pre = (b1 << 8) | d1;
        for (uint32_t c = 0; c < ns; c++) {
            const uint32_t key = sk[c];
            if ((key >> 8) == pre) {
                h8[256 + (key & 0xFF)]++;
            }
        }
        const uint32_t d2 = top_bin(h8 + 256, 256, need);
        tau = (b1 << 16) | (d1 << 8) | d2;
        uint32_t cnt = 0;
        for (uint32_t c = 0; c < ns; c++) {
            if (sk[c] == tau && ++cnt == need) {
                gcut = sg[c];
                break;
            }
        }
        // the bit row (words of groups 0 .. cg - 1), LCH groups per write as select_row_long
        uint32_t c = 0;
        for (uint32_t g0 = 0; g0 < cg; g0 += LCH) {
            const uint32_t n = cg - g0 < LCH ? cg - g0 : LCH;
            const uint32_t nw = (n + 31) / 32;
            noc_async_write_barrier();  // the previous piece's words are out
            for (uint32_t w = 0; w < nw; w++) {
                bwb[w] = 0;
            }
            for (; c < ns && sg[c] < g0 + n; c++) {
                const uint32_t key = sk[c];
                if (key > tau || (key == tau && sg[c] <= gcut)) {
                    const uint32_t x = sg[c] - g0;
                    bwb[x / 32] |= 1u << (x % 32);
                }
            }
            noc_async_write(bwb_a, pg(bits_addr, bwp * 4, u, (g0 / 32) * 4), nw * 4);
        }
        return true;
    };
#endif

    const uint32_t ntr = nrows / 32;
    if (mode == 1) {
        // this chip's rows (tile-rows k = chip mod nchip), one ROW per work unit (a chip has only ntr / nchip
        // tile-rows: per-tile-row units left most RISCs idle), interleaved over the RISCs (causal cost grows with i)
        const uint32_t nloc = (ntr / nchip) * 32;
        uint32_t slot = 0;
#if defined(QSA_PF_SELBM_HINT)  // contiguous rows per RISC: the previous row's threshold is a close hint
        const uint32_t per = (nloc + nr - 1) / nr;
        const uint32_t ue = (rid + 1) * per < nloc ? (rid + 1) * per : nloc;
        for (uint32_t u = rid * per; u < ue; u++) {
#else
        for (uint32_t u = rid; u < nloc; u += nr) {
#endif
            if (slot == 32) {
                noc_async_write_barrier();  // bit / dbg rows of the previous 32 units are out
                slot = 0;
            }
            const uint32_t i = 32 * (chip + nchip * (u / 32)) + u % 32;
            const uint32_t p = i < nvalid ? p0 + i : 0;
            const uint32_t cg = (p + 1) / 4;
            uint32_t tau = 0, gcut = 0, sparse = 0;
            if (cg > TOPK && !(phase & 1)) {
                sparse = 1;
#if defined(QSA_PF_LONG)
#if defined(QSA_PF_SELBM)
                if (!select_row_bm(i, cg, u, tau, gcut))
#endif
                    select_row_long(i, cg, u, tau, gcut);
#else
                select_row(i, cg, bits + slot * bw, tau, gcut);
#endif
            }
#if !defined(QSA_PF_LONG)
            noc_async_write(bits_a + slot * bw * 4, pg(bits_addr, bwp * 4, u, 0), bw * 4);
#endif
            if (dbg_addr) {
                volatile tt_l1_ptr uint32_t* d = dbg + 16 * slot;
                d[0] = tau;
                d[1] = gcut;
                d[2] = cg;
                d[3] = sparse;
                noc_async_write(dbg_a + 64 * slot, pg(dbg_addr, 64, i, 0), 64);
            }
            slot++;
        }
        noc_async_write_barrier();
        return;
    }
    // mode 0: one tile-row per unit; mode 2: (tile-row, quarter of its key tiles) per unit
    const uint32_t ncg = 1;
    uint32_t kb = 0xFFFFFFFFu;  // tile-row whose bits are in L1 (mode 2)
#if defined(QSA_PF_LONG)
    uint32_t w0 = 0xFFFFFFFFu, brow0 = 0;  // the bit-word window in L1 (mode 2) and the tile-row's first bit row
#endif
    for (uint32_t t = rid;; t += nr) {
        const uint32_t k = t / ncg;  // tile-row
        const uint32_t cgi = t % ncg;
        if (k >= ntr) {
            break;
        }
        uint32_t pr[32], cgr[32], spr[32];
        noc_async_write_barrier();   // dbg / bit rows of the previous tile-row are out
        if (mode == 2 && k != kb) {  // this tile-row's selection bits (all-gathered)
            kb = k;
            const uint32_t g0row = (k % nchip) * rpc + (k / nchip) * 32;
#if defined(QSA_PF_LONG)
            brow0 = g0row;
            w0 = 0xFFFFFFFFu;  // loaded per window at the first tile that needs it
#else
            for (uint32_t r = 0; r < 32; r++) {
                noc_async_read(pg(bits_addr, bwp * 4, g0row + r, 0), bits_a + r * bw * 4, bw * 4);
            }
            noc_async_read_barrier();
#endif
        }
        for (uint32_t r = 0; r < 32; r++) {
            const uint32_t i = 32 * k + r;
            const uint32_t p = i < nvalid ? p0 + i : 0;
            const uint32_t cg = (p + 1) / 4;
            pr[r] = p;
            cgr[r] = cg;
            uint32_t tau = 0, gcut = 0, sparse = 0;
            if (mode == 2) {
                sparse = (cg > TOPK && !(phase & 1)) ? 1 : 0;
            } else if (cg > TOPK && !(phase & 1)) {
                sparse = 1;
#if !defined(QSA_PF_LONG)
                select_row(i, cg, bits + r * bw, tau, gcut);
#endif
            }
            spr[r] = sparse;
            if (dbg_addr && mode != 2) {
                volatile tt_l1_ptr uint32_t* d = dbg + 16 * r;
                d[0] = tau;
                d[1] = gcut;
                d[2] = cg;
                d[3] = sparse;
                noc_async_write(dbg_a + 64 * r, pg(dbg_addr, 64, i, 0), 64);
            }
        }
        // mask tiles: all key tiles of the tile-row (SDPA ignores the block map, streaming every block, when its
        // K/V chains win: < ~40 % of the blocks masked, e.g. a later query chunk against the whole context)
        uint32_t pmax = 0;
        for (uint32_t r = 0; r < 32; r++) {
            pmax = pr[r] > pmax ? pr[r] : pmax;
        }
        const uint32_t j0 = cgi * ntc / ncg, j1 = (phase & 2) ? j0 : (cgi + 1) * ntc / ncg;
        for (uint32_t j = j0; j < j1; j++) {
            const uint64_t dst = pg(mask_addr, tsz, k * ntc + j, 0);
            if (32 * j > pmax) {  // every key of the tile is after every row's position
                noc_async_write(neg_a, dst, tsz);
                continue;
            }
            if (tb == 0) {
                noc_async_write_barrier();  // the ring of tile buffers (and the constant tile's reads) is free again
            }
#if defined(QSA_PF_LONG)
            if (mode == 2 && (j / 4) / CW * CW != w0) {  // the 32 rows' bit words of this tile's window
                w0 = (j / 4) / CW * CW;
                const uint32_t nwr = bw - w0 < CW ? bw - w0 : CW;
                for (uint32_t r = 0; r < 32; r++) {
                    noc_async_read(pg(bits_addr, bwp * 4, brow0 + r, w0 * 4), bits_a + r * CW * 4, nwr * 4);
                }
                noc_async_read_barrier();
            }
#endif
            const uint32_t t_a = tb_a + tb * 2048;
            volatile tt_l1_ptr uint32_t* tw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t_a);
            if (bf8) {
                for (uint32_t w = 0; w < 16; w++) {
                    tw[w] = EXP4;
                }
            }
            for (uint32_t r = 0; r < 32; r++) {
                const uint32_t p = pr[r];
                const uint32_t cg = cgr[r];
#if defined(QSA_PF_LONG)
                const uint32_t sb = spr[r] ? bits[r * CW + j / 4 - w0] >> (8 * (j % 4)) : 0xFFu;
#else
                const uint32_t sb = spr[r] ? bits[r * bw + j / 4] >> (8 * (j % 4)) : 0xFFu;  // 8 groups of this tile
#endif
                if (bf8) {  // fast paths: the row's whole 32-key segment (face h = 0 words 0..3, face h = 1 words 0..3)
                    volatile tt_l1_ptr uint32_t* fw0 = tw + (64 + (r / 16) * 512 + (r % 16) * 16) / 4;
                    volatile tt_l1_ptr uint32_t* fw1 = fw0 + 64;
                    if (32 * j > p) {  // every key after p
                        for (uint32_t q = 0; q < 4; q++) {
                            fw0[q] = NEG8x4;
                            fw1[q] = NEG8x4;
                        }
                        continue;
                    }
                    if (32 * j + 31 <= p && (!spr[r] || 8 * j + 7 < cg)) {  // all causal-visible, all groups complete
                        for (uint32_t q = 0; q < 4; q++) {
                            fw0[q] = ((sb >> q) & 1) ? 0u : NEG8x4;
                            fw1[q] = ((sb >> (4 + q)) & 1) ? 0u : NEG8x4;
                        }
                        continue;
                    }
                }
                for (uint32_t h = 0; h < 2; h++) {
                    const uint32_t f = (r / 16) * 2 + h;
                    // bf16: face row = 8 words (2 per group); bf8: face row = 4 words (1 per group)
                    volatile tt_l1_ptr uint32_t* fw =
                        bf8 ? tw + (64 + f * 256 + (r % 16) * 16) / 4 : tw + (f * 512 + (r % 16) * 32) / 4;
                    for (uint32_t q = 0; q < 4; q++) {  // groups 4 h + q of the tile
                        const uint32_t g = 8 * j + 4 * h + q;
                        const uint32_t t = 4 * g;
                        uint32_t m;  // bit e set: token t + e masked
                        if (t + 3 <= p && (g >= cg || ((sb >> (4 * h + q)) & 1))) {
                            m = 0;  // whole group attended (selected / dense)
                        } else if (g < cg) {
                            m = 0xF;  // complete group, not selected
                        } else {      // tail group partly past p
                            m = (t <= p ? 0u : 1u) | (t + 1 <= p ? 0u : 2u) | (t + 2 <= p ? 0u : 4u) |
                                (t + 3 <= p ? 0u : 8u);
                        }
                        if (bf8) {
                            fw[q] = (m & 1 ? NEG8 : 0u) | (m & 2 ? NEG8 << 8 : 0u) | (m & 4 ? NEG8 << 16 : 0u) |
                                    (m & 8 ? NEG8 << 24 : 0u);
                        } else {
                            fw[2 * q] = (m & 1 ? NEG : 0u) | (m & 2 ? NEG << 16 : 0u);
                            fw[2 * q + 1] = (m & 4 ? NEG : 0u) | (m & 8 ? NEG << 16 : 0u);
                        }
                    }
                }
            }
            noc_async_write(t_a, dst, tsz);
            tb = (tb + 1) % NTB;
        }
    }
    noc_async_write_barrier();
}
