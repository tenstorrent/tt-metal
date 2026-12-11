// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA prefill, sparse attention path (tt/qsa_prefill.py QSA_PF_SPARSE): per query row the token index row of
// ttnn.transformer.sparse_sdpa ([1, 1, nrows, TOPK] u32 ROW_MAJOR, page TOPK * 4 B): the selected groups' tokens
// (4 g .. 4 g + 3, ascending g), then the incomplete group's tokens (4 cg .. pos), then 0xFFFFFFFF sentinels. Rows with
// cg <= 512 groups attend every causal token (0 .. pos). Rows >= nvalid (padding) get token 0 and sentinels.
// Selection: the split's all-gathered bit rows (qsa_pf_selt2.cpp mode 1: tile-row k of the chunk at rows
// (k % nchip) * rpc + (k / nchip) * 32 + r, row pitch bwp u32 words; group g = bit g % 32 of word g / 32; words past
// the row's cg groups are not written by the selection and are masked here).
// Runtime args: bits_addr, bwp, rpc, nchip, idx_addr, topk, p0 (position of row 0), nvalid, r0, r1 (this RISC's rows),
// scratch offset in CB 0, obase (row i goes to index row i - obase: the pair split's half)
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t TOPK_G = 512;
constexpr uint32_t SENT = 0xFFFFFFFFu;
constexpr uint32_t BW_CH = 1024;  // bit words read per chunk (4 KiB)

FORCE_INLINE uint64_t pg(uint32_t addr, uint32_t page, uint32_t p, uint32_t off) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * page + off);
}
}  // namespace

void kernel_main() {
    const uint32_t bits_addr = get_arg_val<uint32_t>(0);
    const uint32_t bwp = get_arg_val<uint32_t>(1);
    const uint32_t rpc = get_arg_val<uint32_t>(2);
    const uint32_t nchip = get_arg_val<uint32_t>(3);
    const uint32_t idx_addr = get_arg_val<uint32_t>(4);
    const uint32_t topk = get_arg_val<uint32_t>(5);
    const uint32_t p0 = get_arg_val<uint32_t>(6);
    const uint32_t nvalid = get_arg_val<uint32_t>(7);
    const uint32_t r0 = get_arg_val<uint32_t>(8);
    const uint32_t r1 = get_arg_val<uint32_t>(9);
    // L1: 2 index rows (topk u32 each, double buffer) + one bit-word chunk
    const uint32_t scr = get_write_ptr(0) + get_arg_val<uint32_t>(10);
    const uint32_t obase = get_arg_val<uint32_t>(11);
    if (r0 >= r1) {
        return;
    }
    const uint32_t row_b = topk * 4;
    const uint32_t bw_a = scr + 2 * row_b;
    volatile tt_l1_ptr uint32_t* bw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bw_a);
    uint32_t buf = 0;
    for (uint32_t i = r0; i < r1; i++) {
        const uint32_t out_a = scr + buf * row_b;
        volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_a);
        noc_async_writes_flushed();  // this buffer's previous row is out
        uint32_t n = 0;
        if (i >= nvalid) {
            out[n++] = 0;
        } else {
            const uint32_t pos = p0 + i;
            const uint32_t cg = (pos + 1) / 4;
            if (cg <= TOPK_G) {
                for (uint32_t t = 0; t <= pos; t++) {
                    out[n++] = t;
                }
            } else {
                const uint32_t k = i / 32;
                const uint32_t brow = (k % nchip) * rpc + (k / nchip) * 32 + i % 32;
                const uint32_t nw = (cg + 31) / 32;
                for (uint32_t w0 = 0; w0 < nw; w0 += BW_CH) {
                    const uint32_t nr = nw - w0 < BW_CH ? nw - w0 : BW_CH;
                    noc_async_read(pg(bits_addr, bwp * 4, brow, w0 * 4), bw_a, nr * 4);
                    noc_async_read_barrier();
                    for (uint32_t w = 0; w < nr; w++) {
                        uint32_t m = bw[w];
                        const uint32_t gw = (w0 + w) * 32;
                        if (gw + 32 > cg) {
                            m &= (1u << (cg - gw)) - 1u;  // cg - gw in 1 .. 31 here
                        }
                        while (m != 0 && n + 4 <= topk) {
                            const uint32_t b = __builtin_ctz(m);
                            m &= m - 1u;
                            const uint32_t t = (gw + b) * 4;
                            out[n] = t;
                            out[n + 1] = t + 1;
                            out[n + 2] = t + 2;
                            out[n + 3] = t + 3;
                            n += 4;
                        }
                    }
                }
                for (uint32_t t = cg * 4; t <= pos && n < topk; t++) {
                    out[n++] = t;
                }
            }
        }
        for (; n < topk; n++) {
            out[n] = SENT;
        }
        noc_async_write(out_a, pg(idx_addr, row_b, i - obase, 0), row_b);
        buf ^= 1;
    }
    noc_async_write_barrier();
}
