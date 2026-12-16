// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul 2D, several output blocks per core along M (AMM_NOB = n, PF 2026-11-26): the core computes n output blocks
// of out_block_h rows one after the other in one program (compute: n phases; in0 sender: n x K blocks). Their writes
// are interleaved with the next block's K loop: after each K block's in1 handshake (receivers) or flag (senders) the
// writer RISC writes up to AMM_OB_Q subblocks of the finished blocks, so the output of block j leaves while block j + 1
// computes and only the last block's writes stay at the end (the program's tail). Each subblock is flushed (its data has
// left L1) and popped, not acked: one write barrier at the kernel end.
// The output CB holds one block: compute packs block j + 1's output after its last K block, by which time the writer
// has had (K blocks - 1) x AMM_OB_Q >= subblocks per block chances to drain block j (host: AMM_OB_Q).
// Pop order = compute's push order (subblock rows of in0_num_subblocks x subblock columns of in1_num_subblocks, one
// CB slot of out_subblock_tile_count tiles each); tt-metal's padding semantics: the last valid block of a core in the
// last grid row has out_last_num_nonzero_subblocks_h subblock rows, the last of out_last_subblock_h rows; blocks past
// last_num_blocks_h_dim are popped unwritten; the last nonzero subblock column is out_last_subblock_w wide with
// padded_subblock_tiles_addr_skip bytes of padding per row; the padded subblock columns are popped unwritten.
// AMM_OUT_POSTED (KRN, DESIGN.md 2.41): the pages go posted through the writer's AmmOwFence (amm_ow_fence.h; set
// `fence` before the first step), which the kernel finishes at its end.
#pragma once
#include <stdint.h>
#ifdef AMM_OUT_POSTED
#include "amm_ow_fence.h"
#endif
#ifndef AMM_OPAGE
#define AMM_OPAGE(p, nf) (p)
#endif

template <typename NocT, typename DfbT, typename AccT>
struct AmmObWriter {
    const NocT& noc;
    DfbT& dfb_out;
    const AccT& s;
    uint32_t tile_bytes;
    // geometry
    uint32_t nob, valid;             // blocks per core, blocks with rows inside the tensor
    uint32_t nsub_h, nsub_w;         // subblock rows / columns per block in the CB
    uint32_t nz_h_last, sbh_last;    // the last valid block: nonzero subblock rows, rows of its last one
    uint32_t nz_w, sbw_last, skip;   // nonzero subblock columns, width of the last one, its padding bytes per row
    uint32_t sub_tiles;              // CB tiles per subblock
    uint32_t sh, sw;                 // subblock rows / output columns
    uint32_t nf, sub_stride_w, sub_stride_h, ob_stride;
    uint32_t start;                  // the core's first output tile
    // N blocks per core (AMM_NOBW, PF): block ob = (ob / nobw) along M, ob % nobw along N (bw_stride output tiles
    // apart); the N blocks before the core's last valid one are full: nz_w_full columns, the last sbw_full wide, skip_full
    uint32_t nobw = 1, validw = 1, bw_stride = 0, nz_w_full = 0, sbw_full = 0, skip_full = 0;
    // position
    uint32_t ob = 0, sbr = 0, sbc = 0;
#ifdef AMM_OUT_POSTED
    AmmOwFence* fence = nullptr;
#endif

    // one subblock (the next in push order): write it if it lies inside the tensor, then pop it
    void step() {
        dfb_out.wait_front(sub_tiles);
        const uint32_t oh = ob / nobw, ow = ob - oh * nobw;
        const uint32_t nz_h = oh + 1 == valid ? nz_h_last : nsub_h;
        const bool lastw = ow + 1 == validw;
        const uint32_t nzw = lastw ? nz_w : nz_w_full;
        if (oh < valid && ow < validw && sbr < nz_h && sbc < nzw) {
            const uint32_t rows = (oh + 1 == valid && sbr + 1 == nz_h) ? sbh_last : sh;
            const bool lastc = sbc + 1 == nzw;
            const uint32_t cols = lastc ? (lastw ? sbw_last : sbw_full) : sw;
            const uint32_t pad = lastc ? (lastw ? skip : skip_full) : 0;
            uint32_t row_tile = start + oh * ob_stride + ow * bw_stride + sbr * sub_stride_h + sbc * sub_stride_w;
            uint32_t off = 0;
            for (uint32_t h = 0; h < rows; ++h) {
                uint32_t t = row_tile;
                for (uint32_t w = 0; w < cols; ++w) {
#ifdef AMM_OUT_POSTED
                    {
                        const uint32_t p = AMM_OPAGE(t, nf);
                        fence->write(dfb_out.get_read_ptr() + off, s.get_noc_addr(p), tile_bytes, p % NUM_DRAM_BANKS,
                                     AMM_OWVC(p));
                    }
#else
                    noc.async_write(dfb_out, s, tile_bytes, {.offset_bytes = off}, {.page_id = AMM_OPAGE(t, nf)});
#endif
                    off += tile_bytes;
                    ++t;
                }
                off += pad;
                row_tile += nf;
            }
#ifdef AMM_OUT_POSTED
            fence->flushed();  // the subblock's posted data has left L1: its slot may be refilled
#else
            noc.async_writes_flushed();  // the subblock's data has left L1: its slot may be refilled
#endif
        }
        dfb_out.pop_front(sub_tiles);
        if (++sbc == nsub_w) {
            sbc = 0;
            if (++sbr == nsub_h) {
                sbr = 0;
                ++ob;
            }
        }
    }

    // up to n subblocks of the blocks before `upto` (blocks already computed by the time this is called)
    void write_upto(uint32_t upto, uint32_t n) {
        while (n-- > 0 && ob < upto && ob < nob) {
            step();
        }
    }
};
