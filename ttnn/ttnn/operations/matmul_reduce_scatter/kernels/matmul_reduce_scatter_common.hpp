// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Per-stage device zones (PERMANENT perf instrumentation, Perf 1). MaybeDeviceZoneScope is the kernel_lib name
// (ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp, a direct alias of DeviceZoneScopedN); that header is not in
// this tree, so the alias is defined here. The zones compile in only with MRS_ZONES (host: TT_MRS_ZONES=1): with
// the profiler on, ~30 zones per RISC per call overflow its buffer over the eval/ccl_perf harness's 2500 calls.
// Otherwise (and whenever the profiler is off) they compile to nothing.
#include "api/debug/kernel_profiler.hpp"
#ifndef MaybeDeviceZoneScope
#if defined(MRS_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

// Shared by every matmul_reduce_scatter kernel and mirrored by the host
// (matmul_reduce_scatter_program_descriptor.py). Each name here has exactly one host twin.
//
// Vocabulary (op_design.md, Blocking Model):
//   block   chip r's share of the output (blk_rows x blk_cols tiles)
//   piece   (owner, half h, chunk ch): one of 2C strips of a block along its long side
//   item    one piece in a half's transport order (Ring: step-major, Line: slot-major), chunk-minor
//   line    the cores of a half that share rows (A-line, m_idx) or columns (W-line, n_idx)
namespace mrs {

// ---- circular buffers (dense ids; the host uses the same numbers) ----
namespace cb {
constexpr uint32_t ACT_WINDOW = 0;     // A windows / resident A slabs
constexpr uint32_t WEIGHT_WINDOW = 1;  // W windows / resident W slabs
constexpr uint32_t PARTIAL_SPILL = 2;  // fp32 K-block spill (only when the piece has > 1 K-block)
constexpr uint32_t FINISHED = 3;       // finished bf16 piece slots (scratch backed, same address everywhere)
constexpr uint32_t LANDING_FWD = 4;    // arrivals travelling fwd (from p-1), scratch backed
constexpr uint32_t LANDING_BWD = 5;    // arrivals travelling bwd (from p+1), scratch backed
constexpr uint32_t ZERO = 6;           // one bf16 zero tile (writer fills it once)
constexpr uint32_t HOLD = 7;           // fp32 finished matmul of an item with arrival(s), before its add (finish=hold)
constexpr uint32_t PORT_STAGE = 8;     // port cores: one fabric packet per page
}  // namespace cb

// ---- program semaphores on the matmul cores (ids; the multicast families attach after them) ----
namespace sem {
constexpr uint32_t CONSUMED_FWD = 0;  // incremented by the fwd port once it pulled a finished slot
constexpr uint32_t CONSUMED_BWD = 1;  // same for the bwd port
constexpr uint32_t COUNT = 2;
}  // namespace sem

// ---- item word: owner | chunk << 8 | M-line rotation << 16 | N-line rotation << 20 | flags ----
namespace item {
constexpr uint32_t LOAD_A = 1u << 24;   // reader: A window(s) carry new data (else credit-only re-push)
constexpr uint32_t LOAD_W = 1u << 25;   // reader: W window(s) carry new data
constexpr uint32_t ARR_FWD = 1u << 26;  // an arrival travelling fwd is added in DEST
constexpr uint32_t ARR_BWD = 1u << 27;  // an arrival travelling bwd is added in DEST
constexpr uint32_t OUT_FWD = 1u << 28;  // the finished piece is sent fwd (port fwd)
constexpr uint32_t OUT_BWD = 1u << 29;  // the finished piece is sent bwd (port bwd)
constexpr uint32_t FINAL = 1u << 30;    // the finished piece is this chip's: store to the output
inline uint32_t owner(uint32_t w) { return w & 0xFF; }
inline uint32_t chunk(uint32_t w) { return (w >> 8) & 0xFF; }
// the piece's line rotations (host _piece_rot; 0 on an axis whose operand is resident)
inline uint32_t rot_m(uint32_t w) { return (w >> 16) & 0xF; }
inline uint32_t rot_n(uint32_t w) { return (w >> 20) & 0xF; }
}  // namespace item

// ---- common runtime args of the matmul kernels (reader, compute, writer share this prefix) ----
// [A_ADDR .. COUNT) fixed, then the piece table (2 halves x C chunks x 2 words: rows | cols << 16,
// row0 | col0 << 16, offsets inside the block), then the item table (2 halves x NI words).
namespace common {
enum : uint32_t { A_ADDR, W_ADDR, OUT_ADDR, MAILBOX_ADDR, ARR_FWD_SEM, ARR_BWD_SEM, COUNT };
}
// per-core runtime args of the matmul kernels; the writer's continue with the follower lists (x | y << 16 each):
// N_FOLLOW_FWD words, then N_FOLLOW_BWD words (cores whose arrival of that direction this core signals; host
// _arrival_groups)
namespace mm_rt {
enum : uint32_t { M_IDX, N_IDX, HALF, PORT_FWD_XY, PORT_BWD_XY, MBOX_FWD, MBOX_BWD, N_FOLLOW_FWD, N_FOLLOW_BWD, COUNT };
}

struct Tables {
    uint32_t pieces;  // common-arg index of the piece table
    uint32_t items;   // common-arg index of the item table
    uint32_t C;
    uint32_t NI;
};

// Uneven ceil split of `extent` tiles over `lines` lines: the tiles of line `idx` (0 when the split runs out).
// `rot` rotates which line takes which strip of the split (line idx takes strip (idx + rot) % lines), so the short
// remainder strip lands on a different line per piece (host _piece_rot; 0 = the plain split).
// The single definition of core_extent; host twin: _line_extent.
inline uint32_t line_extent(uint32_t extent, uint32_t lines, uint32_t idx, uint32_t rot) {
    const uint32_t per = (extent + lines - 1) / lines;
    const uint32_t off = ((idx + rot) % lines) * per;
    if (off >= extent) {
        return 0;
    }
    const uint32_t rem = extent - off;
    return rem < per ? rem : per;
}
inline uint32_t line_offset(uint32_t extent, uint32_t lines, uint32_t idx, uint32_t rot) {
    return ((idx + rot) % lines) * ((extent + lines - 1) / lines);
}

// Output subblock of a core_m x core_n piece: the largest h * w <= limit with h | core_m and w | core_n
// (ties keep the wider w). Host twin: _subblock.
struct Subblock {
    uint32_t h, w;
};
inline Subblock choose_subblock(uint32_t core_m, uint32_t core_n, uint32_t limit) {
    Subblock best{1, 1};
    for (uint32_t h = 1; h <= core_m && h <= limit; ++h) {
        if (core_m % h) {
            continue;
        }
        for (uint32_t w = 1; w <= core_n && h * w <= limit; ++w) {
            if (core_n % w == 0 && h * w >= best.h * best.w) {
                best = {h, w};
            }
        }
    }
    return best;
}

// Map a SubblockMajor tile index of a core_m x core_n piece to (row, col) inside the piece.
inline void subblock_major_rc(uint32_t t, const Subblock& sb, uint32_t core_n, uint32_t& r, uint32_t& c) {
    const uint32_t per = sb.h * sb.w;
    const uint32_t s = t / per, within = t % per;
    const uint32_t n_sb_c = core_n / sb.w;
    r = (s / n_sb_c) * sb.h + within / sb.w;
    c = (s % n_sb_c) * sb.w + within % sb.w;
}

// ---- stage ablation (perf breakdown only; host: TT_MRS_ABLATE, never set in production, results are wrong) ----
// NO_XFER: no ports, no arrivals (local matmul + operand movement + store of every piece's slot pop).
// NO_MATH: the compute drains its windows and arrivals but runs no matmul / add / pack.
// NO_READ: the line senders skip DRAM reads and multicasts (credit-only window pushes).
// NO_MCAST: the line senders read from DRAM but multicast nothing (receivers do not wait): the read half alone.
// NO_DRAM: the line senders multicast without reading DRAM: the multicast half alone.
namespace ablate {
#ifdef MRS_ABLATE_NO_XFER
constexpr bool NO_XFER = true;
#else
constexpr bool NO_XFER = false;
#endif
#ifdef MRS_ABLATE_NO_MATH
constexpr bool NO_MATH = true;
#else
constexpr bool NO_MATH = false;
#endif
#ifdef MRS_ABLATE_NO_READ
constexpr bool NO_READ = true;
#else
constexpr bool NO_READ = false;
#endif
#ifdef MRS_ABLATE_NO_MCAST
constexpr bool NO_MCAST = true;
#else
constexpr bool NO_MCAST = false;
#endif
#ifdef MRS_ABLATE_NO_DRAM
constexpr bool NO_DRAM = true;
#else
constexpr bool NO_DRAM = false;
#endif
}  // namespace ablate

// Packed transport (host PACK_PIECES): a fabric packet carries up to MAX_CHUNKS chunks, each one served core's
// consecutive tiles (NocUnicastScatterCommandHeader's chunk limit), so small per-core pieces share packets.
namespace pack {
constexpr uint32_t MAX_CHUNKS = 4;
}  // namespace pack

}  // namespace mrs
