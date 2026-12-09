// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// aten_gather / gather_cols — the DIRECT realization (Perf 1, graduated from perf_experiments/topk_sparse_stage): no
// stage. Each valid output element (r, c) of an
// output tile reads only the x element its index entry references:
//     v = clamp(idx[r, c]) (signed, to [0, last])
//     x tile  = first page of x's tile row (o, R) + (v >> 5)
//     offset  = face(r >= 16, (v & 31) >= 16) * face_bytes + (r & 15) * face_row_bytes + (v & 15) * elem_bytes
// One 16-B NoC read per element (the 16-B word holding it) lands in its own 64-B LANE of a scratch slot, at the lane
// offset congruent to its source mod 64 (Blackhole DRAM reads: src / dst congruent mod NOC_DRAM_READ_ALIGNMENT_BYTES);
// the element's landing address goes to the slot's table (4 B per element, written by this RISC). Once the slot's trid
// has drained, the picks copy each element with one RISC load / store (bits never pass a float path) into the output
// tile in the same (half, face column, face row, column) order, and zero the tail columns of a partial face column.
//
// Per face row: the 16 index entries loaded back to back, the 16 clamps + source addresses, then the nc reads (no load
// is followed by its use); a DRAM-interleaved x forms its addresses from a per-bank table of NoC bases built once per
// kernel while the first index tile is in flight (DramBankSrc: page -> bank, bank offset, one 64-bit add) instead of
// the accessor's per-call bank-table lookups; the picks load the 16 table entries and the 16 elements back to back.
// (A one-element-at-a-time variant measured the same on topk_sampling and 20-25 % slower at more picks per row.)
// When it is used (host, _dense_picks in the program descriptor): gather_cols blocks whose picks per output tile row
// are at most GA_DIRECT_MAX_RATIO x the staged row's reads. Denser blocks keep stage_row_block (measured: ratio 2
// 0.88x, attn_topk 0.15x, sort_values 0.13x, topp_sort 0.36x — every pick is one small DRAM read here). Raw dataflow
// (justification, measured — topk_sampling 246.8 us staged -> 2.7 us direct): no kernel_lib helper reads single
// elements of an interleaved tensor; the per-bank NoC base table bypasses TensorAccessor::get_noc_addr on the
// per-element path only (the bases come from it).

#include <stdint.h>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "gather_common.hpp"
#include "aten_gather_args.hpp"

namespace gather_direct {

using gather::FACE_HEIGHT;
using gather::FACE_WIDTH;
using gather::TILE_WIDTH;

// LANE: landing bytes per element (the DRAM read congruence), named once in the args header.
constexpr uint32_t LANE = ::aten_gather::DIRECT_LANE_BYTES;
constexpr uint32_t WORD = 16;  // bytes read per element: the NoC word holding it

// Source NoC address of (x page, byte offset): through the accessor (any memory / layout)...
template <typename Acc>
struct AccessorSrc {
    const Acc& acc;
    explicit AccessorSrc(const Acc& a) : acc(a) {}
    FORCE_INLINE void init(const Acc&) {}
    FORCE_INLINE uint64_t operator()(uint32_t page, uint32_t off) const { return acc.get_noc_addr(page, off); }
};

// ... or, for a DRAM-interleaved x, from the NoC base of each bank (page b lives in bank b at bank offset 0).
template <uint32_t page_bytes>
struct DramBankSrc {
    uint64_t base[NUM_DRAM_BANKS];
    template <typename Acc>
    explicit DramBankSrc(const Acc&) {}  // the bases are filled by init() (off the critical path)
    template <typename Acc>
    FORCE_INLINE void init(const Acc& acc) {
        for (uint32_t b = 0; b < NUM_DRAM_BANKS; ++b) {
            base[b] = acc.get_noc_addr(b, 0);
        }
    }
    FORCE_INLINE uint64_t operator()(uint32_t page, uint32_t off) const {
        const uint32_t q = interleaved_addr_gen::get_bank_offset_index<true>(page);
        return base[page - q * NUM_DRAM_BANKS] + (q * page_bytes + off);
    }
};

// Valid columns of face column fc of an output tile with vc valid columns.
template <uint32_t last_cols>
FORCE_INLINE uint32_t fc_cols(uint32_t vc, uint32_t fc) {
    if constexpr (last_cols >= TILE_WIDTH) {
        return FACE_WIDTH;
    } else {
        uint32_t n = vc > fc * FACE_WIDTH ? vc - fc * FACE_WIDTH : 0;
        return n < FACE_WIDTH ? n : FACE_WIDTH;
    }
}

// Where output tile k of this core reads from: x's first page of its tile row, its valid rows / columns. The tile row's
// first page (a mixed-radix map: divisions) is recomputed only when the block key changes.
struct TileGeo {
    uint32_t first;
    uint32_t vr;
    uint32_t vc;
};

template <uint32_t last_cols>
struct TileWalk {
    const gather::Geometry& g;
    uint32_t key = 0xFFFFFFFFu;
    uint32_t first = 0;
    FORCE_INLINE TileGeo operator()(uint32_t k) {
        const uint32_t u = g.core_first + k;
        const uint32_t kk = u / g.inner;
        const uint32_t i = u - kk * g.inner;
        if (kk != key) {
            key = kk;
            first = gather::stage_first_page<gather::REGIME_COLS>(g, kk);
        }
        return {
            first,
            gather::valid_rows(g, gather::tile_row<gather::REGIME_COLS>(g, kk, i)),
            row_gather::tile_cols<last_cols>(i, g.out_col_tiles)};
    }
};

// A scratch slot of `slot_elems` elements: lanes at [slot, slot + slot_elems * LANE), the table after them.
template <uint32_t slot_elems>
FORCE_INLINE uint32_t table_of(uint32_t slot) {
    return slot + slot_elems * LANE;
}

// Issue the reads of one output tile's face columns [fc0, fc1) (valid rows r < vr, valid columns of each face column)
// into `slot`, tagged `trid` (set by the caller). At most max_reads_per_trid reads are outstanding on the trid (a wait
// in between, as the stage loop does).
template <
    uint32_t elem_bytes,
    uint32_t face_row_bytes,
    uint32_t face_bytes,
    uint32_t ids_face_row_bytes,
    uint32_t ids_face_bytes,
    uint32_t last_cols,
    uint32_t slot_elems,
    uint32_t max_reads_per_trid,
    typename Src>
FORCE_INLINE void issue_direct_tile(
    const Src& src_of,
    const Noc& noc,
    uint32_t trid,
    uint32_t first_page,
    uint32_t idx_page,
    uint32_t slot,
    uint32_t vr,
    uint32_t vc,
    uint32_t fc0,
    uint32_t fc1,
    uint32_t last) {
    tt_l1_ptr uint32_t* table = reinterpret_cast<tt_l1_ptr uint32_t*>(table_of<slot_elems>(slot));
    uint32_t lane = slot;
    uint32_t reads = 0;
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t r0 = h * FACE_HEIGHT;
        if (vr <= r0) {
            break;
        }
        const uint32_t nr = vr - r0 < FACE_HEIGHT ? vr - r0 : FACE_HEIGHT;
        for (uint32_t fc = fc0; fc < fc1; ++fc) {
            const uint32_t nc = fc_cols<last_cols>(vc, fc);
            if (nc == 0) {
                continue;
            }
            const uint32_t face = 2 * h + fc;
            for (uint32_t j = 0; j < nr; ++j) {
                const tt_l1_ptr int32_t* ids = reinterpret_cast<const tt_l1_ptr int32_t*>(
                    idx_page + face * ids_face_bytes + j * ids_face_row_bytes);
                const uint32_t row_off = 2 * h * face_bytes + j * face_row_bytes;  // face 2h row j
                // entries past nc are the index tile's own L1 bytes: their addresses are formed, never read
                int32_t e[FACE_WIDTH];
#pragma GCC unroll 16
                for (uint32_t c = 0; c < FACE_WIDTH; ++c) {
                    e[c] = ids[c];
                }
                uint64_t src[FACE_WIDTH];
#pragma GCC unroll 16
                for (uint32_t c = 0; c < FACE_WIDTH; ++c) {
                    const uint32_t pos = static_cast<uint32_t>(e[c] > 0 ? e[c] : 0);
                    const uint32_t v = pos < last ? pos : last;
                    src[c] = src_of(
                        first_page + (v >> 5),
                        row_off + ((v >> 4) & 1) * face_bytes + (v & (FACE_WIDTH - 1)) * elem_bytes);
                }
                if (reads + nc > max_reads_per_trid) {  // the per-trid outstanding counter must not overflow
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
                    reads = 0;
                }
                for (uint32_t c = 0; c < nc; ++c) {
                    const uint32_t lo = static_cast<uint32_t>(src[c]) & (LANE - 1);
                    noc_async_read<WORD>(src[c] & ~static_cast<uint64_t>(WORD - 1), lane + (lo & ~(WORD - 1)), WORD);
                    *table++ = lane + lo;
                    lane += LANE;
                }
                reads += nc;
            }
        }
    }
}

// The picks of one output tile's face columns [fc0, fc1) from `slot` (its reads have landed and this RISC's L1 cache
// was invalidated) into the output tile at out_page; the tail columns of a partial face column are zeroed by this
// RISC after its picks (program order), an all-padding face column (nc = 0) zeroed whole.
template <uint32_t elem_bytes, uint32_t face_row_bytes, uint32_t face_bytes, uint32_t last_cols, uint32_t slot_elems>
FORCE_INLINE void pick_direct_tile(
    uint32_t slot, uint32_t out_page, uint32_t vr, uint32_t vc, uint32_t fc0, uint32_t fc1) {
    using elem_t = std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>;
    const tt_l1_ptr uint32_t* table = reinterpret_cast<const tt_l1_ptr uint32_t*>(table_of<slot_elems>(slot));
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t r0 = h * FACE_HEIGHT;
        if (vr <= r0) {
            break;
        }
        const uint32_t nr = vr - r0 < FACE_HEIGHT ? vr - r0 : FACE_HEIGHT;
        for (uint32_t fc = fc0; fc < fc1; ++fc) {
            const uint32_t nc = fc_cols<last_cols>(vc, fc);
            const uint32_t face = 2 * h + fc;
            for (uint32_t j = 0; j < nr; ++j) {
                tt_l1_ptr elem_t* out =
                    reinterpret_cast<tt_l1_ptr elem_t*>(out_page + face * face_bytes + j * face_row_bytes);
                if (nc == FACE_WIDTH) {  // a full face row: 16 table loads, 16 element loads, 16 stores
                    uint32_t a[FACE_WIDTH];
#pragma GCC unroll 16
                    for (uint32_t c = 0; c < FACE_WIDTH; ++c) {
                        a[c] = table[c];
                    }
                    elem_t val[FACE_WIDTH];
#pragma GCC unroll 16
                    for (uint32_t c = 0; c < FACE_WIDTH; ++c) {
                        val[c] = *reinterpret_cast<const tt_l1_ptr elem_t*>(a[c]);
                    }
#pragma GCC unroll 16
                    for (uint32_t c = 0; c < FACE_WIDTH; ++c) {
                        out[c] = val[c];
                    }
                    table += FACE_WIDTH;
                } else {
                    for (uint32_t c = 0; c < nc; ++c) {
                        out[c] = *reinterpret_cast<const tt_l1_ptr elem_t*>(*table++);
                    }
                }
                if constexpr (last_cols < TILE_WIDTH) {
                    if (nc < FACE_WIDTH) {
                        asm volatile("" ::: "memory");  // the picks' stores before the tail's zeros
                        row_gather::zero_face_row_tail<elem_bytes, face_row_bytes>(reinterpret_cast<uint32_t>(out), nc);
                    }
                }
            }
        }
    }
    asm volatile("" ::: "memory");  // the stores are issued before the caller's handshake / NoC write
}

}  // namespace gather_direct
