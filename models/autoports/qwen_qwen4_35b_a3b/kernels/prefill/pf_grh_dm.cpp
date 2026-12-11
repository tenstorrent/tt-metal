// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill GR head (pf_grh.hpp): data movement. -DPFGH_READER: r tiles + scale tiles; otherwise the n / n16 writer.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_grh.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

#if defined(PFGH_INJ)
#if defined(PFGH_DEEP)
constexpr uint32_t INJ_G = 8;  // r / y tiles per read batch (a multiple of the compute's G = 4; CBs of 32)
#else
constexpr uint32_t INJ_G = 4;  // = compute G
#endif
#endif
// -DPFGH_DEEP: deeper pipeline (same math): r / y read in batches of 8 into 32-tile CBs, the writer drains 4 tiles
// per flush (was 1) from 16-tile CBs
#if defined(PFGH_DEEP)
constexpr uint32_t WG = 4;
#else
constexpr uint32_t WG = 1;
#endif

using namespace pfgh;

extern uint8_t worker_logical_col_to_virtual_col[];
extern uint8_t worker_logical_row_to_virtual_row[];

// -DPFGH_K: the unit's normalize pass split over PFGH_K cores by column chunks (unit = U / PFGH_K, chunk U % PFGH_K,
// one unit per core, needs PF_CARGS). Each core runs the inject and the sum of squares on the full row (same op
// order: bitwise) and writes its chunk of n / n16; chunk 0 (the owner) writes the injected r back once all the
// other chunks' readers are done reading r (semaphore 0 on the owner).
#if defined(PFGH_K)
#if !defined(PF_CARGS)
#error "PFGH_K needs PF_CARGS"
#endif
constexpr uint32_t KC = PFGH_K;
#else
constexpr uint32_t KC = 1;
#endif

#if defined(PFGH_CH)
constexpr bool CH = true;
#else
constexpr bool CH = false;
#endif

namespace {
FORCE_INLINE uint64_t page(uint32_t addr, uint32_t p, uint32_t tb) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * tb);
}
#if defined(PFGH_K)
FORCE_INLINE uint64_t core_noc(uint32_t idx, uint32_t l1) {  // logical core index (x fastest) -> NOC address
    return get_noc_addr(
        worker_logical_col_to_virtual_col[idx % PF_GX], worker_logical_row_to_virtual_row[idx / PF_GX], l1);
}
#endif
}  // namespace

void kernel_main() {
    const uint32_t u0 = pfca::u0(ARG_U0);
    const uint32_t nu = pfca::n(ARG_U0);
    const uint32_t ck = u0 % KC;
    constexpr uint32_t GG = 4;  // compute's G: chunks of whole groups (= NT / KC for KC a power of 2)
    const uint32_t d0 = (ck * (NT / GG) / KC) * GG, d1 = ((ck + 1) * (NT / GG) / KC) * GG;
#if defined(PFGH_READER)
    uint32_t ra[4];
    for (uint32_t b = 0; b < 4; b++) {
        ra[b] = pfca::arg(b);
    }
    if (nu == 0) {
        return;
    }
    // compact scale cache: (b, n) -> 32 floats (row 0: face 0 cols 0..15, face 1 cols 16..31)
    cb_reserve_back(CB_WC, 1);
    const uint32_t wc = get_write_ptr(CB_WC);
    const uint32_t bw0 = KC > 1 ? (u0 / KC) % 4 : 0, bw1 = KC > 1 ? bw0 + 1 : 4;
    for (uint32_t b = bw0; b < bw1; b++) {
        const uint32_t wa = pfca::arg(4 + b);
        for (uint32_t n = d0; n < d1; n++) {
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
        const uint32_t i = (u / KC) / 4, b = (u / KC) % 4;
#if defined(PFGH_INJ)
        // gate broadcast tile: row k = c[k, b] in all 32 columns (as pf_inj_dm.cpp), then r_b / y streamed in G tiles
        {
            const uint32_t ya = pfca::arg(ARG_Y), ca = pfca::arg(ARG_C);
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
            for (uint32_t n = CH ? d0 : 0; n < (CH ? d1 : NT); n += INJ_G) {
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
#if defined(PFGH_K) && !defined(PFGH_CH)
            if (ck != 0) {  // done reading r: the owner may write it back
                const uint32_t o = pfca::core_index() - ck;
                noc_semaphore_inc(
                    get_noc_addr(
                        worker_logical_col_to_virtual_col[o % PF_GX],
                        worker_logical_row_to_virtual_row[o / PF_GX],
                        get_semaphore(0)),
                    1);
                noc_async_atomic_barrier();
            }
#endif
        }
#else
        const uint32_t rn0 = CH ? d0 : 0, rn1 = CH ? d1 : NT;
        cb_reserve_back(CB_R, rn1 - rn0);
        const uint32_t lr = get_write_ptr(CB_R);
        for (uint32_t n = rn0; n < rn1; n++) {
            noc_async_read(page(ra[b], i * NT + n, TB), lr + (n - rn0) * TB, TB);
        }
        noc_async_read_barrier();
        cb_push_back(CB_R, rn1 - rn0);
#endif
#if defined(PFGH_CH)
        {  // the previous chunk's accumulator, then 1 / rms from the last chunk's core: written into CB_P / CB_F by
           // their writers (same L1 addresses on every core), announced by semaphores 1 / 2
            volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
            volatile tt_l1_ptr uint32_t* s2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
            if (ck != 0) {
                cb_reserve_back(CB_P, 1);
                noc_semaphore_wait(s1, 1);
                noc_semaphore_set(s1, 0);
                cb_push_back(CB_P, 1);
            }
            if (ck != KC - 1) {
                cb_reserve_back(CB_F, 1);
                noc_semaphore_wait(s2, 1);
                noc_semaphore_set(s2, 0);
                cb_push_back(CB_F, 1);
            }
        }
#endif
        for (uint32_t n = d0; n < d1; n++) {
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
    const uint32_t n16 = pfca::arg(8);
    uint32_t na[4];
    for (uint32_t b = 0; b < 4; b++) {
        na[b] = pfca::arg(9 + b);
    }
#if defined(PFGH_INJ)
    uint32_t ra[4];
    for (uint32_t b = 0; b < 4; b++) {
        ra[b] = pfca::arg(b);
    }
#endif
    for (uint32_t u = u0; u < u0 + nu; u++) {
        const uint32_t i = (u / KC) / 4, b = (u / KC) % 4;
#if defined(PFGH_INJ)
#if defined(PFGH_K) && !defined(PFGH_CH)
        if (ck == 0) {  // wait for the other chunks' r reads, then write r back
            volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
            noc_semaphore_wait(sem, KC - 1);
            noc_semaphore_set(sem, 0);
        }
#endif
        // the injected r_b, in place (only this unit touches row tile i of r_b)
        for (uint32_t n = CH ? d0 : 0; n < (CH ? d1 : (ck == 0 ? NT : 0)); n += WG) {
            cb_wait_front(CB_RO, WG);
            for (uint32_t q = 0; q < WG; q++) {
                noc_async_write(get_read_ptr(CB_RO) + q * TB, page(ra[b], i * NT + n + q, TB), TB);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_RO, WG);
        }
#endif
#if defined(PFGH_CH)
        {
            const uint32_t me = pfca::core_index();
            if (ck != KC - 1) {  // accumulator -> the next chunk's core
                cb_wait_front(CB_PO, 1);
                noc_async_write(get_read_ptr(CB_PO), core_noc(me + 1, get_write_ptr(CB_P)), TB);
                noc_async_write_barrier();
                noc_semaphore_inc(core_noc(me + 1, get_semaphore(1)), 1);
                cb_pop_front(CB_PO, 1);
            } else {  // 1 / rms -> every other chunk's core
                cb_wait_front(CB_FO, 1);
                for (uint32_t k = 0; k + 1 < KC; k++) {
                    noc_async_write(get_read_ptr(CB_FO), core_noc(me - ck + k, get_write_ptr(CB_F)), TB);
                }
                noc_async_write_barrier();
                for (uint32_t k = 0; k + 1 < KC; k++) {
                    noc_semaphore_inc(core_noc(me - ck + k, get_semaphore(2)), 1);
                }
                cb_pop_front(CB_FO, 1);
            }
        }
#endif
        for (uint32_t n = d0; n < d1; n += WG) {
            cb_wait_front(CB_N, WG);
            for (uint32_t q = 0; q < WG; q++) {
                noc_async_write(get_read_ptr(CB_N) + q * TB, page(na[b], i * NT + n + q, TB), TB);
            }
            cb_wait_front(CB_N16, WG);
            for (uint32_t q = 0; q < WG; q++) {
                noc_async_write(get_read_ptr(CB_N16) + q * TB16, page(n16, i * 4 * NT + b * NT + n + q, TB16), TB16);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_N, WG);
            cb_pop_front(CB_N16, WG);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
#endif
}
