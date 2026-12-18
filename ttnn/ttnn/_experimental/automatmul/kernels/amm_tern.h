// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// GCL5 (C9, DESIGN.md 2.75): tt-metal's fused addcmul, out = a + s * (a @ W + bias) * b, on the 2D program. The in0
// RISC of every core (mm2d_in0_sender.cpp, xfu_in0_sender.cpp, amm_in0_rcv.cpp) reads its output block of the
// operands: a ([M, N], the output's shape) into cb_ta, b ([M, N], or one row [1, N]: AMM_TERN == 2) into cb_tb, in
// natural row-major order inside the block (tile (h, w) at h PCN + w; the row: w). mm2d_compute.cpp (AMM_TERN) applies
// them to each subblock of the last K block. Tiles past the tensor (the last grid row / column) are not read: their
// outputs are not written.
// When: the reads are issued in pieces after each K block's hand-off (after the block's multicast flag on a sender: no
// read inside an open linked multicast), the last piece after K block nb - 2, and completed (barrier, push) after the
// last block, so the core's in0 handshakes never wait on them and the compute finds them at its last block. Both CBs
// are reserved whole at the start (empty: never blocks).
// NoC: the in0 RISC's (the kernel's noc_index); DRAM through amm_dram_read: <= 1 KiB per command on NoC1 (the
// response-VC lock rule (c), always, as the collectives' other NoC1 DRAM reads), whole tiles on NoC0. Addresses from
// the operands' TensorAccessors (built for this NoC: the door of the bank-id tables, DESIGN.md 2.41). Transaction id 0
// (the senders' K blocks use 1..15: their trid barriers do not wait for these).
// Host defines: AMM_TERN (1 | 2), AMM_TERN_CT (a's TensorAccessorArgs; b's follow), AMM_TERN_RT (runtime args: a
// address, b address, first row tile, first column tile, valid rows, valid columns), AMM_TERN_PCM / PCN (the block),
// AMM_TERN_NF (the operands' tile columns), AMM_TERN_NB (K blocks), AMM_TERN_PERM (= Wb: an in-place interleaved
// weight's output column permutation, computed column c is output column (c % Wb) 8 + c / Wb; absent: none).
// AMM_TERN_SH (= the subblock height; the streamed operands, planned where the whole block's CBs do not fit): a (and a
// full b) pass through CBs of two subblock rows (row groups of SH rows): the first two groups are read as above (in
// pieces after the K blocks, pushed after the last); each later group g after the compute has popped group g - 2
// (cb_reserve_back), read whole, then pushed. Groups past the valid rows are pushed unread (their outputs are not
// written). b's row (AMM_TERN == 2) stays whole.
#pragma once
#include <stdint.h>
#include <type_traits>
#include "api/dataflow/dataflow_api.h"
#include "amm_rd1.h"

namespace amm_tern {

constexpr uint32_t CB_A = 14, CB_B = 15;
constexpr uint32_t PCM = AMM_TERN_PCM, PCN = AMM_TERN_PCN, NF = AMM_TERN_NF;
constexpr bool BROW = AMM_TERN == 2;
constexpr uint32_t PIECES = AMM_TERN_NB > 1 ? AMM_TERN_NB - 1 : 1;
#ifdef AMM_TERN_SH
#if AMM_TERN != 2
#error "amm_tern: the streamed operands serve b as one row only (GCL5-ST, DESIGN.md section 4)"
#endif
constexpr uint32_t SH = AMM_TERN_SH, NG = PCM / SH, PRE = NG < 2 ? NG : 2;
static_assert(PCM % SH == 0, "amm_tern: the block's rows are whole subblock rows");
constexpr uint32_t A_ROWS = PRE * SH;  // the rows the CBs hold (read with the K blocks)
#else
constexpr uint32_t A_ROWS = PCM;
#endif
constexpr uint32_t B_HELD = BROW ? PCN : A_ROWS * PCN;  // b's tiles held at once

FORCE_INLINE uint32_t ocol(uint32_t c) {
#ifdef AMM_TERN_PERM
    return (c % AMM_TERN_PERM) * 8 + c / AMM_TERN_PERM;
#else
    return c;
#endif
}

template <typename Acc>
FORCE_INLINE void rd(const Acc& s, uint32_t page, uint32_t dst, uint32_t bytes) {
    if constexpr (Acc::is_dram) {
        amm_dram_read(s.get_noc_addr(page), dst, bytes);  // <= 1 KiB pieces on NoC1 (amm_rd1.h)
    } else {
        noc_async_read(s.get_noc_addr(page), dst, bytes);
    }
}

template <typename AccA, typename AccB>
struct Reader {
    AccA sa;
    AccB sb;
    uint32_t row0, col0, vr, vc;
    uint32_t tba, tbb, base_a, base_b;
    uint32_t na, tot, i = 0, h = 0, w = 0;  // issued so far; the next tile's (row, column) in its operand

    Reader(const AccA& a, const AccB& b, uint32_t r0, uint32_t c0, uint32_t rows, uint32_t cols) :
        sa(a), sb(b), row0(r0), col0(c0), vr(rows), vc(cols) {
        tba = get_tile_size(CB_A);
        tbb = get_tile_size(CB_B);
        cb_reserve_back(CB_A, A_ROWS * PCN);  // (empty at the start: does not block)
        cb_reserve_back(CB_B, B_HELD);
        base_a = get_write_ptr(CB_A);
        base_b = get_write_ptr(CB_B);
        const uint32_t vr0 = vr < A_ROWS ? vr : A_ROWS;  // the valid rows read with the K blocks
        na = vr0 * vc;
        tot = na + (BROW ? vc : vr0 * vc);
    }
    // issue the reads of tiles [i, upto) (a's tiles first, then b's)
    FORCE_INLINE void issue_to(uint32_t upto) {
        for (; i < upto; ++i) {
            if (i == na) {
                h = 0;
                w = 0;
            }
            const uint32_t page = (BROW && i >= na ? 0 : (row0 + h) * NF) + ocol(col0 + w);
            if (i < na) {
                rd(sa, page, base_a + (h * PCN + w) * tba, tba);
            } else {
                rd(sb, page, base_b + (BROW ? w : h * PCN + w) * tbb, tbb);
            }
            if (++w == vc) {
                w = 0;
                ++h;
            }
        }
    }
    // after K block blk's hand-off (blk 0-based): the pieces up to this block
    FORCE_INLINE void after_block(uint32_t blk) {
        const uint32_t k = blk + 1 < PIECES ? blk + 1 : PIECES;
        issue_to(uint64_t(tot) * k / PIECES);
    }
    // after the last block: the rest, then both CBs to compute; streamed: then each later row group
    FORCE_INLINE void finish() {
        issue_to(tot);
        noc_async_read_barrier();
        cb_push_back(CB_A, A_ROWS * PCN);
        cb_push_back(CB_B, B_HELD);
#ifdef AMM_TERN_SH
        for (uint32_t g = PRE; g < NG; ++g) {
            cb_reserve_back(CB_A, SH * PCN);  // (the compute has popped group g - 2)
            const uint32_t da = get_write_ptr(CB_A);
            uint32_t db = 0;
            if constexpr (!BROW) {
                cb_reserve_back(CB_B, SH * PCN);
                db = get_write_ptr(CB_B);
            }
            for (uint32_t r = 0; r < SH; ++r) {
                const uint32_t hh = g * SH + r;
                if (hh >= vr) {
                    break;
                }
                for (uint32_t ww = 0; ww < vc; ++ww) {
                    const uint32_t page = (row0 + hh) * NF + ocol(col0 + ww);
                    rd(sa, page, da + (r * PCN + ww) * tba, tba);
                    if constexpr (!BROW) {
                        rd(sb, page, db + (r * PCN + ww) * tbb, tbb);
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_A, SH * PCN);
            if constexpr (!BROW) {
                cb_push_back(CB_B, SH * PCN);
            }
        }
#endif
    }
};

// the reader of this kernel's operands (accessor args at AMM_TERN_CT, runtime args at AMM_TERN_RT)
FORCE_INLINE auto make_reader() {
    constexpr auto args_a = TensorAccessorArgs<AMM_TERN_CT>();
    constexpr auto args_b = TensorAccessorArgs<decltype(args_a)::next_compile_time_args_offset()>();
    const auto sa = TensorAccessor(args_a, get_arg_val<uint32_t>(AMM_TERN_RT));
    const auto sb = TensorAccessor(args_b, get_arg_val<uint32_t>(AMM_TERN_RT + 1));
    return Reader<std::decay_t<decltype(sa)>, std::decay_t<decltype(sb)>>(sa, sb, get_arg_val<uint32_t>(AMM_TERN_RT + 2),
                                              get_arg_val<uint32_t>(AMM_TERN_RT + 3),
                                              get_arg_val<uint32_t>(AMM_TERN_RT + 4),
                                              get_arg_val<uint32_t>(AMM_TERN_RT + 5));
}

}  // namespace amm_tern
