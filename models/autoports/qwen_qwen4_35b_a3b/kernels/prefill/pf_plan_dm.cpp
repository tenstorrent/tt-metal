// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill MoE routing plan on device (Opts.moe_dev_plan): the experts kernel's sorted-row table and per-core item
// lists (PFXP_XRM + PFXP_ITEMS_DRAM layouts), built from the device top-8 ids, bit-identical to the host
// tt/prefill_xp.xp_tables + PfExperts.items / item_table.
//
// One data-movement kernel on NC plan cores (NC a power of two), every core of a chip runs the same program on the
// same inputs (each chip builds its own copy). Core c:
//   1. reads all ids (the all-gathered top-8 TILE tensor [Sp, 8], uint32 or uint16 with PFPLAN_ID16) face by face;
//      padded tokens t >= S route to experts 0..7 (weight 0), as on the host. One pass: the full per-expert histogram
//      and, for the experts e with e % NC == c, their pair indices p = 8 t + k in pair order (= token order: a token
//      routes to an expert at most once), i.e. the host's stable sort by expert;
//   2. per owned expert: its padded sorted rows (row0 = exclusive prefix of the padded counts) as 96-word table pages
//      [32 destination rows | 32 routing-weight bits | 32 token indices]; padding rows -> the spare slab rows
//      (8 + shared) Sp + (row % 32), weight 0, token 0;
//   3. with PFPLAN_SHARED: the shared expert's rows nr + t (t < Sp; tile-rows j with j % NC == c): 8 Sp + t, 1.0f, t;
//   4. core 0 only: the item schedule (each expert's row tiles split into ceil(nt / MB) near-equal items in order,
//      sorted by size descending (stable), each assigned to the least-loaded experts core (lowest index on ties),
//      cost 3 + mb) written as the item table rows [n, (slot, rt0, mb) x n, 0 ...].
// Weights: host-computed (softmax of the 8 top values) fp32 ROW_MAJOR [8, Sp] (page k = all tokens' weight k).
//
// PFPLAN_SKIPPAD: only the tokens of the first ceil(S / 32) row tiles (S32 = 32 ceil(S / 32)) are planned: the
// padded tokens S..S32-1 keep their weight-0 routes (their slab rows must be finite: the combine reads whole row
// tiles), the tokens >= S32 get no expert rows and no shared-expert rows (the combine writes their output rows as 0).
//
// runtime args: ids_addr, w_addr, tab_addr, items_addr, S, Sp, c, NC, n_xp_cores
// defines: PFPLAN_MB (= PFXP_MB), PFPLAN_IW (= PFXP_IW), PFPLAN_SHARED, PFPLAN_ID16
// L1: one scratch CB (index 0) of PFPLAN_SCRATCH bytes.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

namespace {
constexpr uint32_t NE = 256, K = 8, TABW = 96;
constexpr uint32_t MB = PFPLAN_MB, IW = PFPLAN_IW;
#if defined(PFPLAN_SHARED)
constexpr uint32_t SH = 1;
#else
constexpr uint32_t SH = 0;
#endif
#if defined(PFPLAN_ID16)
constexpr uint32_t IDB = 2;  // id bytes
#else
constexpr uint32_t IDB = 4;
#endif
constexpr uint32_t FACE = 256 * IDB, TILE = 4 * FACE;  // one 16 x 16 face, one 32 x 32 tile (bytes)
constexpr uint32_t TB = 16;                            // id tiles per read batch
constexpr uint32_t RING = 8;                           // table pages in flight

FORCE_INLINE uint64_t page(uint32_t addr, uint32_t pg_bytes, uint32_t p) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * pg_bytes);
}
FORCE_INLINE uint32_t al(uint32_t a) { return (a + 63) & ~63u; }
}  // namespace

void kernel_main() {
    const uint32_t ids_addr = pfca::arg(0);
    const uint32_t w_addr = pfca::arg(1);
    const uint32_t tab_addr = pfca::arg(2);
    const uint32_t items_addr = pfca::arg(3);
    const uint32_t S = pfca::arg(4);
    const uint32_t Sp = pfca::arg(5);
#if defined(PF_CARGS)
    const uint32_t c = pfca::core_index();
#else
    const uint32_t c = get_arg_val<uint32_t>(6);
#endif
    const uint32_t NC = pfca::arg(7);
    const uint32_t ncx = pfca::arg(8);
    const uint32_t own = (NE + NC - 1) / NC;  // owned experts per core (c, c + NC, ..)

    // ---- L1 scratch
    const uint32_t base = get_write_ptr(0);
    const uint32_t tb_a = base;                        // TB id tiles, faces 0 and 2 only (2 x FACE each)
    const uint32_t cnt_a = al(tb_a + TB * 2 * FACE);   // counts [NE]
    const uint32_t row0_a = cnt_a + NE * 4;            // first sorted row [NE]
    const uint32_t len_a = row0_a + NE * 4;            // owned list lengths [own]
    const uint32_t lst_a = al(len_a + own * 4);        // owned pair lists [own][Sp]
    const uint32_t w_a = al(lst_a + own * Sp * 4);     // weights [8][Sp] fp32 bits (PFPLAN_WTILE: Sp / 32 x 2 faces)
#if defined(PFPLAN_WTILE)
    const uint32_t pg_a = al(w_a + Sp * 64);  // RING table pages
#else
    const uint32_t pg_a = al(w_a + K * Sp * 4);  // RING table pages
#endif
    const uint32_t it_a = al(pg_a + RING * TABW * 4);  // core 0: items [(slot, rt0, mb, core)]
#if defined(PFPLAN_NV)  // core-private scratch (no NOC traffic into it): plain loads / stores
    uint32_t* cnt = reinterpret_cast<uint32_t*>(cnt_a);
    uint32_t* row0 = reinterpret_cast<uint32_t*>(row0_a);
    uint32_t* len = reinterpret_cast<uint32_t*>(len_a);
    uint32_t* lst = reinterpret_cast<uint32_t*>(lst_a);
#else
    volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_a);
    volatile tt_l1_ptr uint32_t* row0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row0_a);
    volatile tt_l1_ptr uint32_t* len = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(len_a);
    volatile tt_l1_ptr uint32_t* lst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lst_a);
#endif
    volatile tt_l1_ptr uint32_t* wv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_a);
    for (uint32_t e = 0; e < NE; e++) {
        cnt[e] = 0;
    }
    for (uint32_t j = 0; j < own; j++) {
        len[j] = 0;
    }
    // weights (8 pages of Sp * 4 bytes): in flight while the ids are scanned
#if defined(PFPLAN_WTILE)
    // the device softmax as TILE [Sp, 8] fp32: faces 0 and 2 (columns 0..15) of each token tile
    for (uint32_t tt = 0; tt < Sp / 32; tt++) {
        noc_async_read(page(w_addr, 4096, tt), w_a + tt * 2048, 1024);
        noc_async_read(page(w_addr, 4096, tt) + 2048, w_a + tt * 2048 + 1024, 1024);
    }
#else
    for (uint32_t k = 0; k < K; k++) {
        noc_async_read(page(w_addr, Sp * 4, k), w_a + k * Sp * 4, Sp * 4);
    }
#endif

    {
        DeviceZoneScopedN("pl_s1");
    }  // stage marker (profiler builds only)
    // ---- 1. ids: histogram + owned pair lists, in pair order
#if defined(PFPLAN_SKIPPAD)
    const uint32_t ntile = (S + 31) / 32;  // row tiles planned (tokens < S32)
#else
    const uint32_t ntile = Sp / 32;
#endif
#if defined(PFPLAN_LOC)  // the histogram in the RISC's local memory (stack; L1 loads / stores were ~35 cycles per id)
    uint16_t lc[NE];
    for (uint32_t e = 0; e < NE; e++) {
        lc[e] = 0;
    }
#define PFPLAN_CNT(e) lc[e]
#else
#define PFPLAN_CNT(e) cnt[e]
#endif
    for (uint32_t t0 = 0; t0 < ntile; t0 += TB) {
        const uint32_t nb = (ntile - t0 < TB) ? ntile - t0 : TB;
        for (uint32_t i = 0; i < nb; i++) {  // faces 0 (rows 0..15) and 2 (rows 16..31), columns 0..15
            noc_async_read(page(ids_addr, TILE, t0 + i), tb_a + i * 2 * FACE, FACE);
            noc_async_read(page(ids_addr, TILE, t0 + i) + 2 * FACE, tb_a + i * 2 * FACE + FACE, FACE);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < nb; i++) {
            for (uint32_t r = 0; r < 32; r++) {
                const uint32_t t = (t0 + i) * 32 + r;
                const uint32_t row = tb_a + i * 2 * FACE + r * 16 * IDB;  // face (r / 16) * 2, row r % 16
#if defined(PFPLAN_ID16)
                volatile tt_l1_ptr uint16_t* id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row);
#else
                volatile tt_l1_ptr uint32_t* id = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row);
#endif
                for (uint32_t k = 0; k < K; k++) {
                    const uint32_t e = t < S ? (uint32_t)id[k] : k;
                    PFPLAN_CNT(e) += 1;
                    if ((e & (NC - 1)) == c) {
                        const uint32_t j = e / NC;
                        lst[j * Sp + len[j]] = t * K + k;
                        len[j] += 1;
                    }
                }
            }
        }
    }
#if defined(PFPLAN_LOC)
    for (uint32_t e = 0; e < NE; e++) {
        cnt[e] = lc[e];
    }
#endif
    {
        DeviceZoneScopedN("pl_row0");
    }  // stage marker (profiler builds only)
    // ---- row0 (exclusive prefix of the padded counts), nr
    uint32_t nr = 0;
    for (uint32_t e = 0; e < NE; e++) {
        row0[e] = nr;
        nr += (cnt[e] + 31) & ~31u;
    }
    noc_async_read_barrier();  // weights

    {
        DeviceZoneScopedN("pl_s2");
    }  // stage marker (profiler builds only)
    // ---- 2. owned experts' table pages
    uint32_t slot = 0;
    auto put = [&](uint32_t pg_idx) {  // write ring page `slot` to table page pg_idx
        noc_async_write(pg_a + slot * TABW * 4, page(tab_addr, TABW * 4, pg_idx), TABW * 4);
        slot++;
        if (slot == RING) {
            noc_async_write_barrier();
            slot = 0;
        }
    };
    for (uint32_t j = 0; j < own; j++) {
        const uint32_t e = c + j * NC;
        if (e >= NE) {
            break;
        }
        const uint32_t n = cnt[e], np = (n + 31) & ~31u;
        for (uint32_t q = 0; q < np / 32; q++) {
            volatile tt_l1_ptr uint32_t* pg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pg_a + slot * TABW * 4);
            for (uint32_t i = 0; i < 32; i++) {
                const uint32_t idx = q * 32 + i;
                if (idx < n) {
                    const uint32_t p = lst[j * Sp + idx], t = p / K, k = p % K;
                    pg[i] = k * Sp + t;
#if defined(PFPLAN_WTILE)  // tokens >= S: weight 0 (the RM path's token mask)
                    pg[32 + i] = t < S ? wv[(t / 32) * 512 + ((t % 32) / 16) * 256 + (t % 16) * 16 + k] : 0;
#else
                    pg[32 + i] = wv[k * Sp + t];
#endif
                    pg[64 + i] = t;
                } else {
                    pg[i] = (K + SH) * Sp + i;
                    pg[32 + i] = 0;
                    pg[64 + i] = 0;
                }
            }
            put(row0[e] / 32 + q);
        }
    }
#if defined(PFPLAN_SHARED)
    {
        DeviceZoneScopedN("pl_s3");
    }  // stage marker (profiler builds only)
    // ---- 3. shared expert rows nr + t
    for (uint32_t jt = c; jt < ntile; jt += NC) {
        volatile tt_l1_ptr uint32_t* pg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pg_a + slot * TABW * 4);
        for (uint32_t i = 0; i < 32; i++) {
            const uint32_t t = jt * 32 + i;
            pg[i] = K * Sp + t;
            pg[32 + i] = 0x3f800000u;  // 1.0f
            pg[64 + i] = t;
        }
        put(nr / 32 + jt);
    }
#endif
    noc_async_write_barrier();

    {
        DeviceZoneScopedN("pl_s4");
    }  // stage marker (profiler builds only)
    // ---- 4. core 0: item schedule
#if defined(PFPLAN_FAST4)
    // Same bytes as the reference below, faster (it was ~0.6 ms per call at 150 tokens, a serial scan on core 0):
    // non-volatile L1 (this core's own scratch, no NOC traffic into it here), the least-loaded core from a binary
    // min-heap of keys (cost << 8 | core) (= least cost, lowest index on ties, as heapq on (cost, core)), the rows
    // filled in one pass over the sorted items, all row writes then one barrier.
    if (c == 0) {
        uint32_t* it = reinterpret_cast<uint32_t*>(it_a);
        uint32_t ni = 0;
        auto split = [&](uint32_t sl, uint32_t rt, uint32_t nt) {
            const uint32_t nb = (nt + MB - 1) / MB, b = nt / nb, x = nt % nb;
            for (uint32_t i = 0; i < nb; i++) {
                const uint32_t m = b + (i < x ? 1 : 0);
                it[4 * ni] = sl;
                it[4 * ni + 1] = rt;
                it[4 * ni + 2] = m;
                ni++;
                rt += m;
            }
        };
        for (uint32_t e = 0; e < NE; e++) {
            if (cnt[e]) {
                split(e, row0[e] / 32, ((cnt[e] + 31) & ~31u) / 32);
            }
        }
#if defined(PFPLAN_SHARED)
        split(NE, nr / 32, ntile);
#endif
        uint32_t* heap = it + 4 * ni;  // [ncx] keys
        uint32_t* ord = heap + ncx;    // sorted item order [ni]
        uint32_t* nk = ord + ni;       // items per core [ncx]
        uint32_t no = 0;
#if defined(PFPLAN_LOC)  // counting sort by mb, descending, stable (= the MB passes below)
        {
            uint16_t start[MB + 2];
            for (uint32_t m = 0; m <= MB + 1; m++) {
                start[m] = 0;
            }
            for (uint32_t i = 0; i < ni; i++) {
                start[it[4 * i + 2]] += 1;
            }
            uint32_t acc = 0;
            for (uint32_t m = MB; m >= 1; m--) {
                const uint32_t n = start[m];
                start[m] = acc;
                acc += n;
            }
            for (uint32_t i = 0; i < ni; i++) {
                ord[start[it[4 * i + 2]]++] = i;
            }
            no = acc;
        }
#else
        for (uint32_t m = MB; m >= 1; m--) {
            for (uint32_t i = 0; i < ni; i++) {
                if (it[4 * i + 2] == m) {
                    ord[no++] = i;
                }
            }
        }
#endif
        for (uint32_t k = 0; k < ncx; k++) {
            heap[k] = k;  // cost 0: sorted keys form a heap
            nk[k] = 0;
        }
        const uint32_t row_a = al(reinterpret_cast<uint32_t>(nk + ncx));
        uint32_t* rows = reinterpret_cast<uint32_t*>(row_a);  // [ncx][IW]
#if defined(PFPLAN_ZDMA)
        // zero the rows by NOC loopback reads of the 512 B hardware zero region (the store loop: ~33K words, ~25 us)
        {
            const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
            const uint32_t nbytes = ncx * IW * 4;
            for (uint32_t o = 0; o < nbytes; o += MEM_ZEROS_SIZE) {
                noc_async_read(z, row_a + o, nbytes - o < MEM_ZEROS_SIZE ? nbytes - o : MEM_ZEROS_SIZE);
            }
            noc_async_read_barrier();
        }
#else
        for (uint32_t w = 0; w < ncx * IW; w++) {
            rows[w] = 0;
        }
#endif
        for (uint32_t q = 0; q < no; q++) {
            const uint32_t i = ord[q];
            const uint32_t top = heap[0], best = top & 0xFFu;
            const uint32_t key = top + ((3 + it[4 * i + 2]) << 8);
            // replace the root and sift down
            uint32_t h = 0;
            while (true) {
                const uint32_t l = 2 * h + 1;
                if (l >= ncx) {
                    break;
                }
                const uint32_t r = l + 1;
                const uint32_t ch = (r < ncx && heap[r] < heap[l]) ? r : l;
                if (heap[ch] >= key) {
                    break;
                }
                heap[h] = heap[ch];
                h = ch;
            }
            heap[h] = key;
            uint32_t* rw = rows + best * IW;
            const uint32_t n = nk[best]++;
            rw[1 + 3 * n] = it[4 * i];
            rw[2 + 3 * n] = it[4 * i + 1];
            rw[3 + 3 * n] = it[4 * i + 2];
        }
        for (uint32_t k = 0; k < ncx; k++) {
            rows[k * IW] = nk[k];
            noc_async_write(row_a + k * IW * 4, page(items_addr, IW * 4, k), IW * 4);
        }
        noc_async_write_barrier();
    }
#else
    if (c == 0) {
        volatile tt_l1_ptr uint32_t* it = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(it_a);
        uint32_t ni = 0;
        auto split = [&](uint32_t sl, uint32_t rt, uint32_t nt) {
            const uint32_t nb = (nt + MB - 1) / MB, b = nt / nb, x = nt % nb;
            for (uint32_t i = 0; i < nb; i++) {
                const uint32_t m = b + (i < x ? 1 : 0);
                it[4 * ni] = sl;
                it[4 * ni + 1] = rt;
                it[4 * ni + 2] = m;
                ni++;
                rt += m;
            }
        };
        for (uint32_t e = 0; e < NE; e++) {
            if (cnt[e]) {
                split(e, row0[e] / 32, ((cnt[e] + 31) & ~31u) / 32);
            }
        }
#if defined(PFPLAN_SHARED)
        split(NE, nr / 32, ntile);
#endif
        // stable sort by mb descending (mb in 1..MB): sorted order = for m = MB..1, items with mb m in list order
        volatile tt_l1_ptr uint32_t* cost = it + 4 * ni;  // [ncx]
        for (uint32_t i = 0; i < ncx; i++) {
            cost[i] = 0;
        }
        volatile tt_l1_ptr uint32_t* ord = cost + ncx;  // sorted item order [ni]
        uint32_t no = 0;
        for (uint32_t m = MB; m >= 1; m--) {
            for (uint32_t i = 0; i < ni; i++) {
                if (it[4 * i + 2] == m) {
                    ord[no++] = i;
                }
            }
        }
        for (uint32_t q = 0; q < no; q++) {  // least-loaded core, lowest index on ties (heapq on (cost, core))
            const uint32_t i = ord[q];
            uint32_t best = 0;
            for (uint32_t k = 1; k < ncx; k++) {
                if (cost[k] < cost[best]) {
                    best = k;
                }
            }
            it[4 * i + 3] = best;
            cost[best] += 3 + it[4 * i + 2];
        }
        // item table rows, items in assignment (= sorted) order
        const uint32_t row_a = al(it_a + 4 * (4 * ni + ncx + ni));
        volatile tt_l1_ptr uint32_t* rw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_a);
        for (uint32_t k = 0; k < ncx; k++) {
            for (uint32_t w = 0; w < IW; w++) {
                rw[w] = 0;
            }
            uint32_t n = 0;
            for (uint32_t q = 0; q < no; q++) {
                const uint32_t i = ord[q];
                if (it[4 * i + 3] == k) {
                    rw[1 + 3 * n] = it[4 * i];
                    rw[2 + 3 * n] = it[4 * i + 1];
                    rw[3 + 3 * n] = it[4 * i + 2];
                    n++;
                }
            }
            rw[0] = n;
            noc_async_write(row_a, page(items_addr, IW * 4, k), IW * 4);
            noc_async_write_barrier();
        }
    }
#endif
    {
        DeviceZoneScopedN("pl_end");
    }
}
