// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA prefill: per query row, the exact top-512 group selection (fp32 scores, ties -> lower group index) and the
// row's additive attention mask over the Tp keys (bf16: 0 = attend, NEG = masked). tt/qsa_prefill.py.
// Rows of one query chunk: row i (0 <= i < nrows) is the query at position p = p0 + i (rows i >= nvalid are padding:
// they attend key 0 only). cg = (p + 1) / 4 complete groups. cg > 512: radix select over scores[i, 0 .. cg) (16-bit
// digit histogram, then 8 + 8 bits among the threshold bin's candidates, then the tie scan: the `need` lowest-index
// groups equal to the threshold), mask = selected groups'
// tokens + the tail 4 cg .. p. cg <= 512: causal (t <= p).
// Runtime args: sc_addr, sc_page (Gp * 4), mask_addr, mask_page (Tp * 2), dbg_addr (0 = off; [nrows, 16] u32 rows:
// tau, gcut, cg, sparse), p0, nvalid, nrows, Tp, rid, nr (rows rid, rid + nr, ...), scratch offset in CB 0, gmax.
// Scratch: keys gmax * 4 | candidates gmax * 4 | u16 histogram 64 KiB (gmax < 65536) | 2 x 256 u32 | mask row
// Tp * 2 | dbg 64 B.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t TOPK = 512;
constexpr uint32_t NEG2 = 0xF149F149u;  // bf16 -1.0e30 in both halves

FORCE_INLINE uint64_t pg(uint32_t addr, uint32_t page, uint32_t p, uint32_t off) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * page + off);
}

// the bin from the top where the cumulative count reaches need; need -= the count above it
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
    const uint32_t mask_page = get_arg_val<uint32_t>(3);
    const uint32_t dbg_addr = get_arg_val<uint32_t>(4);
    const uint32_t p0 = get_arg_val<uint32_t>(5);
    const uint32_t nvalid = get_arg_val<uint32_t>(6);
    const uint32_t nrows = get_arg_val<uint32_t>(7);
    const uint32_t Tp = get_arg_val<uint32_t>(8);
    const uint32_t rid = get_arg_val<uint32_t>(9);
    const uint32_t nr = get_arg_val<uint32_t>(10);
    const uint32_t scr = get_write_ptr(0) + get_arg_val<uint32_t>(11);
    const uint32_t gmax = get_arg_val<uint32_t>(12);

    const uint32_t keys_a = scr;
    const uint32_t cand_a = keys_a + gmax * 4;
    const uint32_t h16_a = cand_a + gmax * 4;
    const uint32_t h8_a = h16_a + 65536;
    const uint32_t mrow_a = h8_a + 2048;
    const uint32_t dbg_a = mrow_a + Tp * 2;
    volatile tt_l1_ptr uint32_t* keys = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(keys_a);
    volatile tt_l1_ptr uint32_t* cand = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cand_a);
    volatile tt_l1_ptr uint16_t* h16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(h16_a);
    volatile tt_l1_ptr uint32_t* h8 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h8_a);
    for (uint32_t b = 0; b < 32768; b++) {
        h16[b] = 0;
    }
    volatile tt_l1_ptr uint32_t* mrow = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mrow_a);
    volatile tt_l1_ptr uint32_t* dbg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dbg_a);
    const uint32_t nw = Tp / 2;  // mask words (2 tokens each)

    for (uint32_t i = rid; i < nrows; i += nr) {
        const uint32_t p = i < nvalid ? p0 + i : 0;
        const uint32_t cg = (p + 1) / 4;
        uint32_t tau = 0, gcut = 0, sparse = 0;
        noc_async_write_barrier();  // the previous row's mask / dbg writes are out of the buffers
        if (cg > TOPK) {
            sparse = 1;
            noc_async_read(pg(sc_addr, sc_page, i, 0), keys_a, cg * 4);
            noc_async_read_barrier();
            // pass 1: histogram of the top 16 bits (scores are relu sums >= 0: fp32 bits order like u32; -0 -> 0)
            uint32_t bmin = 0xFFFF, bmax = 0;
            for (uint32_t g = 0; g < cg; g++) {
                uint32_t k = keys[g];
                if (k & 0x80000000u) {
                    k = 0;
                    keys[g] = 0;
                }
                const uint32_t b = k >> 16;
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
                h16[b] = 0;  // clean for the next row
            }
            // pass 2: the candidates of bin b1 (ascending group index)
            uint32_t nc = 0;
            for (uint32_t g = 0; g < cg; g++) {
                if ((keys[g] >> 16) == b1) {
                    cand[nc++] = g;
                }
            }
            // the need-th largest of the low 16 bits among them: two 8-bit digits
            for (uint32_t b = 0; b < 512; b++) {
                h8[b] = 0;
            }
            for (uint32_t c = 0; c < nc; c++) {
                h8[(keys[cand[c]] >> 8) & 0xFF]++;
            }
            const uint32_t d1 = top_bin(h8, 256, need);
            for (uint32_t c = 0; c < nc; c++) {
                const uint32_t k = keys[cand[c]];
                if (((k >> 8) & 0xFF) == d1) {
                    h8[256 + (k & 0xFF)]++;
                }
            }
            const uint32_t d2 = top_bin(h8 + 256, 256, need);
            tau = (b1 << 16) | (d1 << 8) | d2;
            // tie scan: the need-th candidate (in index order) equal to tau
            uint32_t cnt = 0;
            for (uint32_t c = 0; c < nc; c++) {
                if (keys[cand[c]] == tau && ++cnt == need) {
                    gcut = cand[c];
                    break;
                }
            }
            // mask: selected groups (2 words each), then tail / future
            for (uint32_t g = 0; g < cg; g++) {
                const uint32_t k = keys[g];
                const uint32_t v = (k > tau || (k == tau && g <= gcut)) ? 0u : NEG2;
                mrow[2 * g] = v;
                mrow[2 * g + 1] = v;
            }
            for (uint32_t w = 2 * cg; w < nw; w++) {
                const uint32_t t = 2 * w;  // tokens t, t + 1
                const uint32_t lo = t <= p ? 0u : 0xF149u;
                const uint32_t hi = t + 1 <= p ? 0u : 0xF149u;
                mrow[w] = lo | (hi << 16);
            }
        } else {
            for (uint32_t w = 0; w < nw; w++) {
                const uint32_t t = 2 * w;
                const uint32_t lo = t <= p ? 0u : 0xF149u;
                const uint32_t hi = t + 1 <= p ? 0u : 0xF149u;
                mrow[w] = lo | (hi << 16);
            }
        }
        noc_async_write(mrow_a, pg(mask_addr, mask_page, i, 0), Tp * 2);
        if (dbg_addr) {
            dbg[0] = tau;
            dbg[1] = gcut;
            dbg[2] = cg;
            dbg[3] = sparse;
            noc_async_write(dbg_a, pg(dbg_addr, 64, i, 0), 64);
        }
    }
    noc_async_write_barrier();
}
