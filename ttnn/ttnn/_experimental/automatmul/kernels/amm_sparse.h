// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// NWT R1 (DESIGN.md §2.43 R1): sparse_matmul's item list, built on a data-movement RISC of every core of the sparse
// batched program. Both readers of a core (the in0 sender and the in1 reader-writer) build the same list from the same
// bytes, so no core-to-core or RISC-to-RISC exchange is needed; the in1 reader-writer (RISCV_0) tells the compute
// threads the count through their BRISC mailboxes (mailbox_write), as tt-metal's sparse factory's in0 sender on RISCV_0.
//
// Item space (host side: cost2d::SparseShape): T items t = 0 .. T-1 over the flattened mask (ttnn's sparsity tensor,
// ROW_MAJOR bfloat16, its pages are rows of E entries: b-sparse [A, B, 1, E] -> t = ab E + e; a-sparse [1, 1, A, E] ->
// t = a E + e; a and b sparse [1, 1, 1, E] -> t = e). Item t is active when its mask entry is non-zero. Its operands:
//   in0 batch = t / D0 (D0 = E for b-sparse: one activation row block shared by the E experts; 1 otherwise),
//   expert     = t % E,
//   out slot   = t (the expanded output [A, B, 1, E, M, N] / [A, E, M, N]).
// Indexed mode (ttnn's indices=, UINT16, one row of k ids): every slot j < k is active, expert = ids[j], out slot = j,
// in0 batch = j (a-sparse) or 0 (b-sparse, the activation broadcast).
//
// Distribution: core group g of G takes the active items of rank r = g (mod G), in order: ceil(nnz / G) items whatever
// the mask (cost2d::plan_sparse prices exactly that). With zero fill (an expanded output, ttnn's zero_fill_on_matmul_cores
// semantics) the inactive items are ranked the same way and group g writes zeros to its share of them.
//
// DRAM rules (AGENT_RULES): the mask / index pages are read by bank id through their TensorAccessor built for this RISC's
// noc_index (the bank's door for this NoC, static VC). Response-VC lock (AGENT_RULES 2026-12-16: posted output writes
// with a read-back fence, every DRAM read over 1 KiB on NoC0, every NoC1 DRAM read <= 1024 B per command, since
// tt-metal's fabric router writes DRAM acked on NoC1): a read issued on NoC1 is split to <= 1024 B commands; on NoC0 to
// AMM_SP_RD_MAX (KRN's scheme constant once merged; default the NoC burst). A mask row is E x 2 B, 128 B for E = 64.
#pragma once

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"  // mailbox_write (the item count to the compute threads)
#include "ckernel_defs.h"

#ifndef AMM_SP_RD_MAX
#define AMM_SP_RD_MAX 16384  // one command per page up to the NoC burst (posted-write scheme: no read limit)
#endif

namespace amm_sp {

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
// scratch + p * stride (stride: page_bytes rounded up to the L1 alignment by the host), and waits for them.
template <typename Acc>
inline void read_rows(const Acc& acc, uint32_t pages, uint32_t page_bytes, uint32_t stride, uint32_t scratch) {
    for (uint32_t p = 0; p < pages; ++p) {
        read_page(acc.get_noc_addr(p), scratch + p * stride, page_bytes);
    }
    noc_async_read_barrier();
}

// The mask's items for group g of G: active items of rank g (mod G) to items[], returned count; with zitems != nullptr
// the inactive ones of rank g (mod G) to zitems[], their count in *nz. The mask: T bfloat16 entries, `per_row` per page
// row at scratch + row * stride. No division in the loop (the data-movement RISCs have no fast divide; ISR's wstream
// divide loop): counters wrap at G and at per_row.
inline uint32_t mask_items(
    uint32_t scratch, uint32_t stride, uint32_t per_row, uint32_t T, uint32_t g, uint32_t G, volatile uint16_t* items,
    volatile uint16_t* zitems, uint32_t* nz) {
    uint32_t n = 0, z = 0, ca = 0, cz = 0, col = 0;
    uint32_t row_addr = scratch;
    for (uint32_t t = 0; t < T; ++t) {
        const uint16_t v = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row_addr)[col];
        if (v != 0) {  // any non-zero bit pattern, as tt-metal's in0 sender (a -0.0 entry counts as active there too)
            if (ca == g) {
                items[n++] = uint16_t(t);
            }
            if (++ca == G) {
                ca = 0;
            }
        } else if (zitems) {
            if (cz == g) {
                zitems[z++] = uint16_t(t);
            }
            if (++cz == G) {
                cz = 0;
            }
        }
        if (++col == per_row) {
            col = 0;
            row_addr += stride;
        }
    }
    if (nz) {
        *nz = z;
    }
    return n;
}

// Indexed mode: slots j = g, g + G, ... < k (all active); the expert of slot j is ids[j] (read by the caller from the
// index row in scratch)
inline uint32_t index_items(uint32_t k, uint32_t g, uint32_t G, volatile uint16_t* items) {
    uint32_t n = 0;
    for (uint32_t j = g; j < k; j += G) {
        items[n++] = uint16_t(j);
    }
    return n;
}

// A compact output of `cap` slots (ttnn's nnz with a [1, nnz, M, N] output): group g's item j goes to slot g + j G, so
// only its first ceil((cap - g) / G) items have a slot. A mask with more active entries than nnz (tt-metal hangs then)
// writes nothing out of bounds here: the extra items are dropped (the in0 sender and the in1 reader-writer agree).
inline uint32_t cap_items(uint32_t n, uint32_t g, uint32_t G, uint32_t cap) {
    uint32_t m = 0;
    for (uint32_t s = g; s < cap && m < n; s += G) {
        ++m;
    }
    return m;
}

// An item's operands. D0: E (b-sparse) or 1; E: experts; idx: the index row (indexed mode) or nullptr; a_sparse: the
// activation has one batch per slot (indexed a-sparse) rather than one shared row block (indexed b-sparse).
struct Item {
    uint32_t in0, expert, out;
};
inline Item item_of(uint32_t t, uint32_t D0, uint32_t E, volatile tt_l1_ptr uint16_t* idx, bool a_sparse) {
    if (idx) {
        return Item{a_sparse ? t : 0u, uint32_t(idx[t]), t};
    }
    // t / D0 and t % E without a divide: D0 is 1 or E, so one quotient serves both
    uint32_t q = 0, r = t;
    while (r >= E) {
        r -= E;
        ++q;
    }
    return Item{D0 == 1 ? t : q, r, t};
}

}  // namespace amm_sp
