// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// NWT R1 / SPM (DESIGN.md §2.43 R1): sparse_matmul's item list, built on a data-movement RISC of every core of the
// sparse program. Both readers of a core (the in0 sender and the in1 reader-writer) build the same list from the same
// bytes, so no core-to-core or RISC-to-RISC exchange is needed; the in1 reader-writer (RISCV_0) tells the compute
// threads the count through their BRISC mailboxes (mailbox_write), as tt-metal's sparse factory's in0 sender on RISCV_0.
//
// Item space (host side: sparse_matmul.cpp, cost2d::SparseShape): T items t = 0 .. T-1.
//   Mask mode: the flattened mask (ttnn's sparsity tensor, ROW_MAJOR bfloat16; its pages are rows of E entries). Row r,
//     column e: t = r E + e. b-sparse (mask [A.., 1, E]): in0 batch r (the activation row block shared by the E
//     experts), expert e; a-sparse (mask over a's batches [A, E]) and a and b sparse (mask [E]): in0 batch t, expert e.
//     Item t is active when its mask entry is non-zero (any bit pattern, as tt-metal's in0 sender).
//   Indexed mode (ttnn's indices=, UINT16, one row of k ids): every item active; t = a k + j: expert ids[j], in0 batch a
//     (b-sparse: the outer batch's row block, every slot of it) or t (a and b sparse: one batch per slot).
//   Out slot t (the expanded / indexed output, Mt x Nt tiles per slot), or rank g + j G (a compact [1, nnz, M, N]).
// The scan stores per item its slot t and one operand index (`aux`: the expert for the in1 reader-writer, the in0 batch
// for the in0 sender), so the per-block address needs no division (the data-movement RISCs have no fast divide).
//
// Distribution: core group g of G takes the active items of rank r = g (mod G), in order: ceil(nnz / G) items whatever
// the mask (cost2d::plan_sparse prices exactly that). With zero fill (an expanded output, ttnn's zero_fill_on_matmul_cores
// semantics) the inactive items are ranked the same way and group g writes zeros to its share of them.
// DOOR5 (DESIGN 2.89): the row-balanced distribution (named arg sp_P = P > 0, P <= 32): the group's runtime argument is
// a P-bit mask instead of g, and group g takes the ranks r whose position r mod P has its bit set. The host's masks
// (sparse_rank_masks, automatmul_program_config.hpp) partition [0, P) over the G groups, so every rank still has
// exactly one group; a group's share is its popcount / P, in proportion to its row's measured DRAM read rate.
//
// DRAM rules (AGENT_RULES): the mask / index pages are read by page id through their TensorAccessor built for this
// RISC's noc_index (the bank's door for this NoC, static VC). Response-VC lock (posted output writes with a read-back
// fence; every NoC1 DRAM read <= 1024 B per command under the fabric bit): a read issued on NoC1 is split to <= 1024 B
// commands whatever the scheme; on NoC0 to AMM_SP_RD_MAX (default the NoC burst). A mask row is E x 2 B, 128 B for E 64.
#pragma once

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"  // mailbox_write (the item count to the compute threads)
#include "ckernel_defs.h"

#ifndef AMM_SP_RD_MAX
#define AMM_SP_RD_MAX 16384  // one command per page up to the NoC burst (posted-write scheme: no read limit)
#endif

namespace amm_sp {

// DOOR5: a group's share of the item ranks: uniform (P == 0: rank r is group key's when r mod G == key) or row-balanced
// (P > 0: when bit r mod P of the mask key is set). Positions c = r mod period() cycle without a division.
template <uint32_t G, uint32_t P>
struct Own {
    uint32_t key;
    static constexpr uint32_t period() { return P ? P : G; }
    bool has(uint32_t c) const {
        if constexpr (P != 0) {
            return ((key >> c) & 1u) != 0;
        } else {
            return c == key;
        }
    }
    // the rank of this group's item j (a compact output's slot): key + j G uniform; balanced the j-th set position
    uint32_t rank_of(uint32_t j) const {
        if constexpr (P != 0) {
            uint32_t r = 0, c = 0;
            while (true) {
                if ((key >> c) & 1u) {
                    if (j == 0) {
                        return r;
                    }
                    --j;
                }
                ++r;
                if (++c == P) {
                    c = 0;
                }
            }
        } else {
            return key + j * G;
        }
    }
};

// the largest DRAM read command on this RISC's NoC (NoC1: 1024 B, the response-VC rule)
constexpr uint32_t RD_MAX = noc_index == 1 ? (AMM_SP_RD_MAX < 1024 ? AMM_SP_RD_MAX : 1024) : AMM_SP_RD_MAX;

// one DRAM / L1 page into L1 in commands of at most RD_MAX bytes
inline void read_page(uint64_t src, uint32_t dst, uint32_t bytes) {
    while (bytes > RD_MAX) {
        noc_async_read(src, dst, RD_MAX);
        src += RD_MAX;
        dst += RD_MAX;
        bytes -= RD_MAX;
    }
    if (bytes) {
        noc_async_read(src, dst, bytes);
    }
}

// Reads `pages` pages of `page_bytes` (the ROW_MAJOR rows of the mask or the index row) to `scratch`, page p at
// scratch + p * stride (stride: page_bytes rounded up to 64 B by the host), and waits for them.
template <typename Acc>
inline void read_rows(const Acc& acc, uint32_t pages, uint32_t page_bytes, uint32_t stride, uint32_t scratch) {
    for (uint32_t p = 0; p < pages; ++p) {
        read_page(acc.get_noc_addr(p), scratch + p * stride, page_bytes);
    }
    noc_async_read_barrier();
}

// The mask's items for group g of G (see the item space above): the active items of rank g (mod G) to slot[] / aux[]
// (aux: the expert when AUX_EXPERT, else the in0 batch: t when d0_one, else the row), returned count; with ZF the
// inactive ones of rank g (mod G) to zslot[], their count in *nz. The rows: `rows` rows of `per_row` bfloat16 entries at
// scratch + r * stride (stride a multiple of 64 B, so every row starts word aligned). Read a word (two entries) at a
// time; without zero fill a zero word (two inactive entries, the common case of a sparse routing mask) costs one load,
// one branch and the counter update.
template <bool AUX_EXPERT, bool ZF, uint32_t G, uint32_t P>
inline uint32_t mask_items(
    uint32_t scratch, uint32_t stride, uint32_t per_row, uint32_t rows, bool d0_one, const Own<G, P>& own,
    volatile tt_l1_ptr uint16_t* slot, volatile tt_l1_ptr uint16_t* aux, volatile tt_l1_ptr uint16_t* zslot,
    uint32_t* nz) {
    constexpr uint32_t PER = Own<G, P>::period();
    uint32_t n = 0, z = 0, ca = 0, cz = 0, t = 0;
    const uint32_t pairs = per_row >> 1;
    uint32_t row_addr = scratch;
    for (uint32_t r = 0; r < rows; ++r) {
        volatile tt_l1_ptr uint32_t* wd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_addr);
        auto visit = [&](uint32_t v, uint32_t col) {
            if (v != 0) {
                if (own.has(ca)) {
                    slot[n] = uint16_t(t);
                    aux[n] = uint16_t(AUX_EXPERT ? col : (d0_one ? t : r));
                    ++n;
                }
                if (++ca == PER) {
                    ca = 0;
                }
            } else if constexpr (ZF) {
                if (own.has(cz)) {
                    zslot[z++] = uint16_t(t);
                }
                if (++cz == PER) {
                    cz = 0;
                }
            }
            ++t;
        };
        uint32_t col = 0;
        for (uint32_t i = 0; i < pairs; ++i, col += 2) {
            const uint32_t w = wd[i];
            if constexpr (!ZF) {
                if (w == 0) {
                    t += 2;
                    continue;
                }
            }
            visit(w & 0xFFFFu, col);  // entry col: the lower address (little endian)
            visit(w >> 16, col + 1);
        }
        if (per_row & 1) {
            visit(wd[pairs] & 0xFFFFu, col);
        }
        row_addr += stride;
    }
    if (nz) {
        *nz = z;
    }
    return n;
}

// Indexed mode: T = rows x k items, all active; group g takes t = g, g + G, ... (rank t). ids: the index row (k
// UINT16). aux: the expert ids[j] (AUX_EXPERT) or the in0 batch (t when d0_one, else the outer batch a).
// DOOR5: balanced (P > 0): every rank t visited once, the group's positions t mod P taken.
template <bool AUX_EXPERT, uint32_t G, uint32_t P>
inline uint32_t index_items(
    volatile tt_l1_ptr uint16_t* ids, uint32_t k, uint32_t T, bool d0_one, const Own<G, P>& own,
    volatile tt_l1_ptr uint16_t* slot, volatile tt_l1_ptr uint16_t* aux) {
    if constexpr (P != 0) {
        uint32_t n = 0, a = 0, j = 0, c = 0;
        for (uint32_t t = 0; t < T; ++t) {
            if (own.has(c)) {
                slot[n] = uint16_t(t);
                aux[n] = uint16_t(AUX_EXPERT ? uint32_t(ids[j]) : (d0_one ? t : a));
                ++n;
            }
            if (++c == P) {
                c = 0;
            }
            if (++j == k) {
                j = 0;
                ++a;
            }
        }
        return n;
    }
    const uint32_t g = own.key;
    uint32_t n = 0, a = 0, j = g;
    while (j >= k) {
        j -= k;
        ++a;
    }
    for (uint32_t t = g; t < T; t += G) {
        slot[n] = uint16_t(t);
        aux[n] = uint16_t(AUX_EXPERT ? uint32_t(ids[j]) : (d0_one ? t : a));
        ++n;
        j += G;
        while (j >= k) {
            j -= k;
            ++a;
        }
    }
    return n;
}

// A compact output of `cap` slots (ttnn's nnz with a [1, nnz, M, N] output): group g's item j goes to slot g + j G, so
// only its first ceil((cap - g) / G) items have a slot. A mask with more active entries than nnz (tt-metal hangs then)
// writes nothing out of bounds here: the extra items are dropped (the in0 sender and the in1 reader-writer agree).
// DOOR5: balanced, the group's ranks below cap (Own::rank_of: item j's slot).
template <uint32_t G, uint32_t P>
inline uint32_t cap_items(uint32_t n, const Own<G, P>& own, uint32_t cap) {
    uint32_t m = 0;
    if constexpr (P != 0) {
        uint32_t c = 0;
        for (uint32_t r = 0; r < cap && m < n; ++r) {
            if (own.has(c)) {
                ++m;
            }
            if (++c == P) {
                c = 0;
            }
        }
        return m;
    }
    for (uint32_t s = own.key; s < cap && m < n; s += G) {
        ++m;
    }
    return m;
}

// This core's item list (both readers): the mask or the index row read to `scratch`, then slot[] / aux[] after the
// rows, with ZF the inactive slots zslot[] after aux[]. Template arguments: the named compile-time args of
// build_sparse_program (sp_T, sp_E: entries per row, E or k; sp_pages, sp_page_bytes, sp_stride, sp_idx: indexed,
// sp_d0one, sp_G, sp_cap, sp_P). key: the group's runtime argument (g, or with sp_P > 0 its rank mask).
template <uint32_t G, uint32_t P>
struct List {
    volatile tt_l1_ptr uint16_t* slot;
    volatile tt_l1_ptr uint16_t* aux;
    volatile tt_l1_ptr uint16_t* zslot;
    uint32_t n, nz;
    Own<G, P> own;
};
template <bool AUX_EXPERT, bool ZF, uint32_t T, uint32_t E, uint32_t PAGES, uint32_t PB, uint32_t STRIDE, uint32_t IDX,
          uint32_t D0ONE, uint32_t G, uint32_t CAP, uint32_t P, typename Acc>
inline List<G, P> build_list(const Acc& acc, uint32_t scratch, uint32_t key) {
    static_assert(P <= 32, "amm_sparse: a rank mask holds at most 32 positions");
    List<G, P> l;
    l.own.key = key;
    l.slot = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + PAGES * STRIDE);
    l.aux = l.slot + T;
    l.zslot = l.aux + T;
    l.nz = 0;
    read_rows(acc, PAGES, PB, STRIDE, scratch);
    if constexpr (IDX != 0) {
        l.n = index_items<AUX_EXPERT, G, P>(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch), E, T, D0ONE != 0,
                                            l.own, l.slot, l.aux);
    } else {
        l.n = mask_items<AUX_EXPERT, ZF, G, P>(scratch, STRIDE, E, PAGES, D0ONE != 0, l.own, l.slot, l.aux, l.zslot, &l.nz);
    }
    if constexpr (CAP > 0) {
        l.n = cap_items<G, P>(l.n, l.own, CAP);
    }
    return l;
}

}  // namespace amm_sp
