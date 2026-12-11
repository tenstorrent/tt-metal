// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA prefill, sparse attention path (tt/qsa_prefill.py QSA_PF_SPARSE): the user's paged kv cache rows (token t: page
// bt[t / 128] * 32 + (t % 128) / 4 of 4 KiB, offset (t % 4) * 1 KiB; k 256 bf16 | v 256 bf16) -> a ROW_MAJOR
// [1, 1, Tp, 512] bf16 tensor of rows [v | k] (1 KiB pages; ttnn.transformer.sparse_sdpa reads V as the leading 256
// columns of the K row). Rows t >= T are not written (the indices never name them). Runtime args: kv_addr, bt_addr
// (DRAM u32, 256 block ids per 1 KiB page), dst addr, T, g0, g1 (this RISC's 32-row groups), scratch offset in CB 0,
// dst row bytes W (1024, or 1088 with QSA_PF_SPARSE_SHIFT: + 32 columns [1, 0, .., 0], the score shift's key column)
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#if defined(KV_BFP8)
// K1 (tbperf) QWEN4_KV_FMT=bfp8: the cache holds bfp8_b group pages (tt/kvfmt.py; group id g = the bf16 page id, at
// page g / 2 of 4608 B, byte (g % 2) * 2304): read into a raw area after the double buffer and the 64 B tail, decoded
// to the same rows
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/kv_bfp8.hpp"
#endif

namespace {
FORCE_INLINE uint64_t pg(uint32_t addr, uint32_t page, uint32_t p, uint32_t off) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * page + off);
}
}  // namespace

void kernel_main() {
    const uint32_t kv_addr = get_arg_val<uint32_t>(0);
    const uint32_t bt_addr = get_arg_val<uint32_t>(1);
    const uint32_t d_addr = get_arg_val<uint32_t>(2);
    const uint32_t T = get_arg_val<uint32_t>(3);
    const uint32_t g0 = get_arg_val<uint32_t>(4);
    const uint32_t g1 = get_arg_val<uint32_t>(5);
    // L1: 1 KiB block-id page + 2 x 32 rows x 1 KiB (double buffer)
    const uint32_t scr = get_write_ptr(0) + get_arg_val<uint32_t>(6);
    const uint32_t W = get_arg_val<uint32_t>(7);
    if (g0 >= g1) {
        return;
    }
    const uint32_t tail = scr + 1024 + 2 * 32 * 1024;  // 64 B: bf16 1.0, 31 zeros
    if (W > 1024) {
        volatile tt_l1_ptr uint32_t* tp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tail);
        tp[0] = 0x00003F80u;
        for (uint32_t i = 1; i < 16; i++) {
            tp[i] = 0;
        }
    }
    volatile tt_l1_ptr uint32_t* btp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
    const uint32_t in0 = scr + 1024;
    uint32_t bpage = 0xFFFFFFFFu;
    uint32_t buf = 0;
    for (uint32_t g = g0; g < g1; g++) {
        const uint32_t t0 = g * 32;
        if (t0 >= T) {
            break;
        }
        const uint32_t nv = T - t0 < 32 ? T - t0 : 32;  // valid rows of this group
        const uint32_t blk = t0 / 128;
        if (blk / 256 != bpage) {
            bpage = blk / 256;
            noc_async_read(pg(bt_addr, 1024, bpage, 0), scr, 1024);
            noc_async_read_barrier();
        }
        const uint32_t in_a = in0 + buf * 32 * 1024;
        const uint32_t p0 = btp[blk % 256] * 32 + (t0 % 128) / 4;
        const uint32_t np = (nv + 3) / 4;
        // the buffer's previous writes (two groups ago) must be out before it is refilled
        noc_async_writes_flushed();
#if defined(KV_BFP8)
        const uint32_t raw_a = tail + 64;  // 8 x 2304 B (KVRM_SCR_BFP8)
        for (uint32_t j = 0; j < np; j++) {
            const uint32_t gid = p0 + j;
            noc_async_read(pg(kv_addr, 4608, gid >> 1, (gid & 1) * 2304), raw_a + j * 2304, 2304);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        {
            volatile tt_l1_ptr uint8_t* g8 = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(raw_a);
            volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(in_a);
            for (uint32_t r = 0; r < nv; r++) {
                volatile tt_l1_ptr uint8_t* gp = g8 + (r / 4) * 2304;
                const uint32_t rr = r % 4;
                for (uint32_t b = 0; b < 32; b++) {
                    const uint32_t E = gp[b * 4 + rr];
                    // word loads, table decode (bitwise = bfp8_dec; the reads follow invalidate_l1_cache)
                    const uint32_t* mw =
                        reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(gp) + 128 + b * 64 + rr * 16);
                    bfp8_dec16w(mw, E, in + r * 256 + b * 8);
                }
            }
        }
#else
        for (uint32_t j = 0; j < np; j++) {
            noc_async_read(pg(kv_addr, 4096, p0 + j, 0), in_a + j * 4096, 4096);
        }
        noc_async_read_barrier();
#endif
        for (uint32_t r = 0; r < nv; r++) {
            const uint32_t row = in_a + r * 1024;
            noc_async_write(row + 512, pg(d_addr, W, t0 + r, 0), 512);  // v
            noc_async_write(row, pg(d_addr, W, t0 + r, 512), 512);      // k
            if (W > 1024) {
                noc_async_write(tail, pg(d_addr, W, t0 + r, 1024), 64);
            }
        }
        buf ^= 1;
    }
    noc_async_write_barrier();
}
