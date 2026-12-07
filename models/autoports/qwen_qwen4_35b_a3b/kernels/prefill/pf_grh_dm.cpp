// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill GR head (pf_grh.hpp): data movement. -DPFGH_READER: r tiles + scale tiles; otherwise the n / n16 writer.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_grh.hpp"

#if defined(PFGH_INJ)
constexpr uint32_t INJ_G = 4;  // = compute G
#endif

using namespace pfgh;

namespace {
FORCE_INLINE uint64_t page(uint32_t addr, uint32_t p, uint32_t tb) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * tb);
}
}  // namespace

void kernel_main() {
    const uint32_t u0 = get_arg_val<uint32_t>(ARG_U0);
    const uint32_t nu = get_arg_val<uint32_t>(ARG_NU);
#if defined(PFGH_READER)
    uint32_t ra[4];
    for (uint32_t b = 0; b < 4; b++) {
        ra[b] = get_arg_val<uint32_t>(b);
    }
    if (nu == 0) {
        return;
    }
    // compact scale cache: (b, n) -> 32 floats (row 0: face 0 cols 0..15, face 1 cols 16..31)
    cb_reserve_back(CB_WC, 1);
    const uint32_t wc = get_write_ptr(CB_WC);
    for (uint32_t b = 0; b < 4; b++) {
        const uint32_t wa = get_arg_val<uint32_t>(4 + b);
        for (uint32_t n = 0; n < NT; n++) {
            const uint64_t src = page(wa, n, TB);
            noc_async_read(src, wc + (b * NT + n) * 128, 64);
            noc_async_read(src + 1024, wc + (b * NT + n) * 128 + 64, 64);
        }
    }
    noc_async_read_barrier();
    // zero all 8 scale-tile slots once (only row 0 is rewritten per use; the other rows are ignored but kept finite)
    {
        cb_reserve_back(CB_W, 8);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_W));
        for (uint32_t k = 0; k < 8 * TB / 4; k++) {
            z[k] = 0;
        }
    }
    for (uint32_t u = u0; u < u0 + nu; u++) {
        const uint32_t i = u / 4, b = u % 4;
#if defined(PFGH_INJ)
        // gate broadcast tile: row k = c[k, b] in all 32 columns (as pf_inj_dm.cpp), then r_b / y streamed in G tiles
        {
            const uint32_t ya = get_arg_val<uint32_t>(ARG_Y), ca = get_arg_val<uint32_t>(ARG_C);
            cb_reserve_back(CB_C, 1);
            const uint32_t st = get_write_ptr(CB_CT);
            noc_async_read(page(ca, i, TB), st, TB);
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* cs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st);
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_C));
            for (uint32_t k = 0; k < 32; k++) {
                const uint32_t v = cs[(k / 16) * 512 + (k % 16) * 16 + b];  // column b < 16: face 0 / 2
                volatile tt_l1_ptr uint32_t* f = t + (k / 16) * 512 + (k % 16) * 16;
                for (uint32_t x = 0; x < 16; x++) {
                    f[x] = v;
                    f[256 + x] = v;
                }
            }
            cb_push_back(CB_C, 1);
            for (uint32_t n = 0; n < NT; n += INJ_G) {
                cb_reserve_back(CB_RI, INJ_G);
                cb_reserve_back(CB_Y, INJ_G);
                const uint32_t lr = get_write_ptr(CB_RI), ly = get_write_ptr(CB_Y);
                for (uint32_t j = 0; j < INJ_G; j++) {
                    noc_async_read(page(ra[b], i * NT + n + j, TB), lr + j * TB, TB);
                    noc_async_read(page(ya, i * NT + n + j, TB), ly + j * TB, TB);
                }
                noc_async_read_barrier();
                cb_push_back(CB_RI, INJ_G);
                cb_push_back(CB_Y, INJ_G);
            }
        }
#else
        cb_reserve_back(CB_R, NT);
        const uint32_t lr = get_write_ptr(CB_R);
        for (uint32_t n = 0; n < NT; n++) {
            noc_async_read(page(ra[b], i * NT + n, TB), lr + n * TB, TB);
        }
        noc_async_read_barrier();
        cb_push_back(CB_R, NT);
#endif
        for (uint32_t n = 0; n < NT; n++) {
            cb_reserve_back(CB_W, 1);
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_W));
            volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wc + (b * NT + n) * 128);
            for (uint32_t c = 0; c < 16; c++) {
                t[c] = s[c];
                t[256 + c] = s[16 + c];
            }
            cb_push_back(CB_W, 1);
        }
    }
#else
    const uint32_t n16 = get_arg_val<uint32_t>(8);
    uint32_t na[4];
    for (uint32_t b = 0; b < 4; b++) {
        na[b] = get_arg_val<uint32_t>(9 + b);
    }
#if defined(PFGH_INJ)
    uint32_t ra[4];
    for (uint32_t b = 0; b < 4; b++) {
        ra[b] = get_arg_val<uint32_t>(b);
    }
#endif
    for (uint32_t u = u0; u < u0 + nu; u++) {
        const uint32_t i = u / 4, b = u % 4;
#if defined(PFGH_INJ)
        for (uint32_t n = 0; n < NT; n++) {  // the injected r_b, in place (only this unit touches row tile i of r_b)
            cb_wait_front(CB_RO, 1);
            noc_async_write(get_read_ptr(CB_RO), page(ra[b], i * NT + n, TB), TB);
            noc_async_writes_flushed();
            cb_pop_front(CB_RO, 1);
        }
#endif
        for (uint32_t n = 0; n < NT; n++) {
            cb_wait_front(CB_N, 1);
            noc_async_write(get_read_ptr(CB_N), page(na[b], i * NT + n, TB), TB);
            cb_wait_front(CB_N16, 1);
            noc_async_write(get_read_ptr(CB_N16), page(n16, i * 4 * NT + b * NT + n, TB16), TB16);
            noc_async_writes_flushed();
            cb_pop_front(CB_N, 1);
            cb_pop_front(CB_N16, 1);
        }
    }
    noc_async_write_barrier();
#endif
}
