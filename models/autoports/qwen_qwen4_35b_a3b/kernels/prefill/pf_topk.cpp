// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill MoE router top-8 (tt/prefill_gr.PfTopK): for each row of the fp32 router logits [Sl, W] (TILE, W / 32
// tiles per tile row) the 8 largest values in descending order, ties to the lower column (= ttnn.topk sorted, stable),
// as fp32 values [Sl, 8] and uint32 column ids [Sl, 8] (TILE; only columns 0..15 of each row are written: 0..7 the
// result, 8..15 zero). Rows are split over the cores (a core: its rows' 2 x 64 B segments per tile, read directly), so
// a short prompt runs on up to Sl cores instead of one core per row tile. Values are copied bit for bit.
// args: logits, v, ids addresses, (rows, cores) for pfca (3, 4), W / 32 (5). CB 0: row buffer W * 4 B + 2 x 64 B.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

namespace {
constexpr uint32_t K = 8, TB = 4096;
// unsigned key with the fp32 order (-0 == +0; no NaN in router logits)
FORCE_INLINE uint32_t key_of(uint32_t b) {
    if (b == 0x80000000u) {
        b = 0;
    }
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
FORCE_INLINE uint64_t page(uint32_t addr, uint32_t p) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * TB);
}
}  // namespace

void kernel_main() {
    const uint32_t la = pfca::arg(0), va = pfca::arg(1), ia = pfca::arg(2);
    const uint32_t r0 = pfca::u0(3), nr = pfca::n(3);
    const uint32_t wt = pfca::arg(5);
    if (nr == 0) {
        return;
    }
    const uint32_t buf = get_write_ptr(0);
    const uint32_t ov = buf + wt * 128, oi = ov + 64;
    volatile tt_l1_ptr uint32_t* x = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    volatile tt_l1_ptr uint32_t* pv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ov);
    volatile tt_l1_ptr uint32_t* pi = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(oi);
    for (uint32_t r = r0; r < r0 + nr; r++) {
        const uint32_t tr = r / 32, rr = r % 32;
        const uint32_t fo = ((rr / 16) * 512 + (rr % 16) * 16) * 4;  // face 0 / 2, row rr % 16
        for (uint32_t t = 0; t < wt; t++) {
            const uint64_t s = page(la, tr * wt + t);
            noc_async_read(s + fo, buf + t * 128, 64);              // columns 32 t .. 32 t + 15
            noc_async_read(s + fo + 1024, buf + t * 128 + 64, 64);  // face 1 / 3: columns 32 t + 16 ..
        }
        noc_async_read_barrier();
        uint32_t key[K], val[K], idx[K], n = 0;
        for (uint32_t j = 0; j < wt * 32; j++) {
            const uint32_t b = x[j];
            const uint32_t k = key_of(b);
            uint32_t pos;
            if (n < K) {
                pos = n++;
            } else {
                if (k <= key[K - 1]) {
                    continue;
                }
                pos = K - 1;
            }
            while (pos > 0 && key[pos - 1] < k) {  // equal keys stay ahead: the lower column first
                key[pos] = key[pos - 1];
                val[pos] = val[pos - 1];
                idx[pos] = idx[pos - 1];
                pos--;
            }
            key[pos] = k;
            val[pos] = b;
            idx[pos] = j;
        }
        noc_async_writes_flushed();  // the previous row's output segments have left L1
        for (uint32_t q = 0; q < 16; q++) {
            pv[q] = q < K ? val[q] : 0;
            pi[q] = q < K ? idx[q] : 0;
        }
        noc_async_write(ov, page(va, tr) + fo, 64);
        noc_async_write(oi, page(ia, tr) + fo, 64);
    }
    noc_async_write_barrier();
}
