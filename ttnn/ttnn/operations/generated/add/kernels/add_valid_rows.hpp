// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// add, regime valid_rows: where every tile page of a, b and the result
// holds only h <= 16 valid rows (H <= 16, one shape, no broadcast, interleaved), only those rows move. In a page they
// are rows 0 .. h-1 of face 0 (page bytes 0 .. pb) and of face 1 (bytes face .. face + pb), pb = h * 16 * element
// bytes: two pieces a page.
//
// A pseudo-tile is one ring entry holding the pieces of up to P = tile bytes / (2 pb) source pages, back to back:
// page i of the pseudo-tile has its face-0 piece at entry byte 2i*pb and its face-1 piece at (2i+1)*pb. The add is
// elementwise, so the NEO adds pseudo-tiles as tiles (the stream path's chain, unchanged) as long as a, b and the
// result share the map; the bytes past the last piece are never written back, and nor are the result's padding rows
// (they are not part of the result; an MX result, whose padding shares a block scale with real values, is
// outside the regime).
//
// The call's pseudo-tiles are B * J bank runs: pseudo-tile g = k*J + m holds pages k + B*(m*P + i), i < P (those
// below N), i.e. P pages of one bank k of a tensor interleaved over B banks, which lie back to back there (one aligned
// page apart): one bank lookup per run (B = 1: the plain order, pages g*P + i). The cluster's pseudo-tiles are a
// contiguous range; NEO t of C takes local pseudo-tiles t, t+C, ... (STRIDED rings), and DM hart t of each DM kernel
// serves NEO t alone (R = C = W), so its j-th entry is the NEO's j-th, at ring slot base + (j % depth) * C * entry.
//
// Explicit sync on all three rings (the host lists them in each DM kernel's disable_dfb_implicit_sync_for): every
// transfer of the hart's j-th pseudo-tile is tagged with user transaction id j % 8, at most Q pseudo-tiles are in
// flight on a hart, and each is posted (reader) or retired (writer) in order once its trid's barrier has passed. The
// sticky tag is handed back (trid 0) at the end.
//
// Raw NoC calls instead of the library's helpers: the kernel library has no dataflow helper
// for a strided gather of sub-page pieces, and the Noc API's accessor read (`noc.async_read<TXN_ID>(acc, mem, size,
// {.page_id, .offset_bytes}, ...)`) resolves the bank and rewrites the whole command buffer for every 64-byte piece.
// The fast path (`fast`) sets the command buffer once per bank run (noc_async_*_one_packet_set_state) and issues
// each piece as two address registers and a go (*_one_packet_with_state). The Quasar read response VC, which the
// generic read path writes per read and the with-state path only asserts, is written once with the RoCC
// command-buffer builtin.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace add_vr {

constexpr uint32_t TRIDS = 8;  // user transaction ids 0 .. 7 (DataflowBuffer.md: [8, 31] are the rings')

inline uint32_t noc_l1(uint32_t addr) {
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    if (addr >= MEM_L1_UNCACHED_BASE) {
        addr -= MEM_L1_UNCACHED_BASE;
    }
#endif
    return addr;
}

struct Run {
    uint32_t page;   // first page
    uint32_t count;  // pages (0: a bank's empty tail)
};

struct Walk {
    uint32_t P;      // source pages per pseudo-tile
    uint32_t pb;     // bytes of a piece (h rows of a face)
    uint32_t face;   // byte offset of face 1 in a page
    uint32_t N;      // source pages of the tensor
    uint32_t B;      // banks of a run (1: plain order)
    uint32_t J;      // pseudo-tiles per bank
    uint32_t first;  // this hart's first pseudo-tile (global index)
    uint32_t step;   // C
    uint32_t n;      // this hart's pseudo-tiles

    Run run(uint32_t j) const {
        const uint32_t g = first + j * step;
        const uint32_t k = g / J;
        const uint32_t page = k + B * (g - k * J) * P;
        if (page >= N) {
            return Run{page, 0u};
        }
        const uint32_t left = (N - 1 - page) / B + 1;
        return Run{page, left < P ? left : P};
    }

    // Calls f(entry byte offset, page, page byte offset) for each piece of this hart's j-th pseudo-tile.
    template <class F>
    void pieces(uint32_t j, F&& f) const {
        const Run r = run(j);
        uint32_t page = r.page;
        for (uint32_t i = 0, at = 0; i < r.count; ++i, page += B, at += 2 * pb) {
            f(at, page, 0u);
            f(at + pb, page, face);
        }
    }
};

// Hart t of C: its pseudo-tiles of the cluster's range [start, start + count).
inline Walk walk_of(
    uint32_t P,
    uint32_t pb,
    uint32_t face,
    uint32_t N,
    uint32_t B,
    uint32_t J,
    uint32_t start,
    uint32_t count,
    uint32_t t,
    uint32_t C) {
    const uint32_t n = count > t ? (count - t + C - 1) / C : 0u;
    return Walk{P, pb, face, N, B, J, start + t, C, n};
}

// Reader of one operand: hart t gathers its j-th pseudo-tile into NEO t's j-th slot. `runs`: the tensor's pages of a
// bank run lie `page_step` bytes apart (one lookup per run), else one lookup per page.
template <uint32_t C, uint32_t depth, uint32_t Q, bool fast, bool runs, uint32_t page_step, class Ring, class Acc>
void read(const Noc& noc, Ring& ring, const Acc& acc, const Walk& walk) {
    if (walk.n == 0) {
        return;
    }
    const uint8_t noc_id = noc.get_noc_id();
    const uint32_t stride = C * ring.get_entry_size();
    ring.reserve_back(1);
    const uint32_t base = noc_l1(ring.get_write_ptr());
#if defined(ARCH_QUASAR)
    if constexpr (fast) {
        // the response VC the generic read path writes per read (the with-state path only asserts it)
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            read_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_RESP_VC_REG_OFFSET / 8, NOC_OVERLAY_RD_RESP_VC);
    }
#endif
    uint32_t posted = 0;
    auto post = [&]() {
        noc.async_read_barrier<NocOptions::TXN_ID>({.trid = posted % TRIDS});
        ring.push_back(1);
        ++posted;
    };
    for (uint32_t j = 0; j < walk.n; ++j) {
        if (j - posted >= Q) {
            post();
        }
        ring.reserve_back(j - posted + 1);  // the slots of entries posted .. j
        const uint32_t slot = base + (j % depth) * stride;
        const uint32_t trid = j % TRIDS;
        if constexpr (fast) {
            const Run run = walk.run(j);
            noc_async_read_set_trid(trid, noc_id);
            uint32_t dst = slot;
            uint32_t lo = 0;
            for (uint32_t i = 0; i < run.count; ++i, dst += 2 * walk.pb) {
                if (!runs || i == 0) {
                    const uint64_t src = acc.get_noc_addr(run.page + i * walk.B, 0, noc_id);
                    noc_async_read_one_packet_set_state<true>(src, walk.pb, NOC_UNICAST_WRITE_VC, noc_id);
                    lo = static_cast<uint32_t>(src);
                }
                noc_async_read_one_packet_with_state<true>(lo, dst, 0, noc_id);
                noc_async_read_one_packet_with_state<true>(lo + walk.face, dst + walk.pb, 0, noc_id);
                lo += page_step;
            }
        } else {
            walk.pieces(j, [&](uint32_t at, uint32_t page, uint32_t off) {
                noc.async_read<NocOptions::TXN_ID>(
                    acc,
                    CoreLocalMem<uint32_t>(slot + at),
                    walk.pb,
                    {.page_id = page, .offset_bytes = off},
                    {},
                    {.trid = trid});
            });
        }
    }
    while (posted < walk.n) {
        post();
    }
}

// Writer: hart t scatters NEO t's j-th packed pseudo-tile to its pages' valid rows; the pages' other bytes are never
// written.
template <uint32_t C, uint32_t depth, uint32_t Q, bool fast, bool runs, uint32_t page_step, class Ring, class Acc>
void write(const Noc& noc, Ring& ring, const Acc& acc, const Walk& walk) {
    if (walk.n == 0) {
        return;
    }
    const uint8_t noc_id = noc.get_noc_id();
    const uint32_t stride = C * ring.get_entry_size();
    ring.wait_front(1);
    const uint32_t base = noc_l1(ring.get_read_ptr());
    uint32_t retired = 0;
    auto retire = [&]() {
        noc.async_write_barrier<NocOptions::TXN_ID>({.trid = retired % TRIDS});
        ring.pop_front(1);
        ++retired;
    };
    for (uint32_t j = 0; j < walk.n; ++j) {
        if (j - retired >= Q) {
            retire();
        }
        ring.wait_front(j - retired + 1);  // entries retired .. j packed
        const uint32_t slot = base + (j % depth) * stride;
        const uint32_t trid = j % TRIDS;
        if constexpr (fast) {
            const Run run = walk.run(j);
            noc_async_write_set_trid(trid, noc_id);
            uint32_t src = slot;
            uint32_t lo = 0;
            for (uint32_t i = 0; i < run.count; ++i, src += 2 * walk.pb) {
                if (!runs || i == 0) {
                    const uint64_t dst = acc.get_noc_addr(run.page + i * walk.B, 0, noc_id);
                    noc_async_write_one_packet_set_state(dst, walk.pb, noc_id, NOC_UNICAST_WRITE_VC);
                    lo = static_cast<uint32_t>(dst);
                }
                noc_async_write_one_packet_with_state(src, lo, noc_id);
                noc_async_write_one_packet_with_state(src + walk.pb, lo + walk.face, noc_id);
                lo += page_step;
            }
        } else {
            walk.pieces(j, [&](uint32_t at, uint32_t page, uint32_t off) {
                noc.async_write<NocOptions::TXN_ID>(
                    CoreLocalMem<uint32_t>(slot + at),
                    acc,
                    walk.pb,
                    {},
                    {.page_id = page, .offset_bytes = off},
                    {.trid = trid});
            });
        }
    }
    while (retired < walk.n) {
        retire();
    }
}

}  // namespace add_vr

// The hart's walk from the kernel's arguments (both DM kernels of the regime take the same ones).
#define ADD_VR_WALK(name, t)              \
    const add_vr::Walk name = add_vr::walk_of( \
        get_arg(args::vr_P),              \
        get_arg(args::vr_pb),             \
        get_arg(args::vr_face),           \
        get_arg(args::vr_tiles),          \
        get_arg(args::vr_B),              \
        get_arg(args::vr_J),              \
        get_arg(args::start_pt),          \
        get_arg(args::num_pt),            \
        (t),                              \
        get_arg(args::compute_threads))
