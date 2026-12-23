// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_TRISC)
#include "api/debug/kernel_profiler.hpp"
#ifndef MaybeDeviceZoneScope
#if defined(MRS_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif
#endif

// Shared ABI between the matmul_reduce_scatter kernels and the C++ program factory.
//
// Vocabulary:
//   block   chip r's share of the output (blk_rows x blk_cols tiles)
//   piece   (owner, half h, chunk ch): one of 2C strips of a block along its long side
//   item    one piece in a half's transport order (Ring: step-major, Line: arrival-major), chunk-minor
//   line    the cores of a half that share rows (A-line, m_idx) or columns (W-line, n_idx)
namespace mrs {

// ---- kernel handles in ProgramDescriptor::kernels insertion order ----
// Port kernels appear as (NORM_READER, NORM_SENDER) when max_norm > 0 and/or (SWAP_READER, SWAP_SENDER) when max_swap >
// 0.
namespace kernel_index {
enum : uint32_t { READER, COMPUTE, WRITER, FIRST_PORT };
}  // namespace kernel_index

// ---- circular buffers (dense ids; unchanged from the generic op) ----
namespace cb {
constexpr uint32_t ACT_WINDOW = 0;     // A windows / resident A slabs
constexpr uint32_t WEIGHT_WINDOW = 1;  // W windows / resident W slabs
constexpr uint32_t PARTIAL_SPILL = 2;  // fp32 K-block spill (only when nkb > 1)
constexpr uint32_t FINISHED = 3;       // finished bf16 piece slots (program-owned, same L1 address on every chip)
constexpr uint32_t LANDING_FWD = 4;    // arrivals travelling fwd (from p-1), program-owned
constexpr uint32_t LANDING_BWD = 5;    // arrivals travelling bwd (from p+1), program-owned (aliased to FWD on Ring)
constexpr uint32_t ZERO = 6;           // one bf16 zero tile (writer fills it once)
constexpr uint32_t HOLD = 7;           // fp32 finished matmul of an item with arrival(s), before its add (finish=hold)
constexpr uint32_t PORT_STAGE = 8;     // port cores: one fabric packet per page
constexpr uint32_t WMC_RING = 10;      // W multicast hand-off: reader -> writer round ring (scratch, never pushed)
constexpr uint32_t MAX_ID = WMC_RING;
}  // namespace cb

// ---- program semaphores on the matmul cores (multicast families attach after COUNT) ----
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
inline uint32_t owner(uint32_t w) { return w & 0xFFu; }
inline uint32_t chunk(uint32_t w) { return (w >> 8) & 0xFFu; }
inline uint32_t rot_m(uint32_t w) { return (w >> 16) & 0xFu; }
inline uint32_t rot_n(uint32_t w) { return (w >> 20) & 0xFu; }
}  // namespace item

// ---- compile-time arg slots per kernel ----
namespace reader_ct {
enum : uint32_t {
    KT,
    KB,
    NKB,
    NOM_M,
    NOM_N,
    LINES_M,
    LINES_N,
    BLK_ROWS,
    BLK_COLS,
    NT,
    SCATTER_ROWS,
    C,
    NI,
    A_TILE_BYTES,
    W_TILE_BYTES,
    A_ROUND_TILES,
    W_ROUND_ROWS,
    ASYNC_MCAST,
    A_SINGLE_SLOT,
    W_SINGLE_SLOT,
    W_INTERLEAVED,
    W_FIRST,
    COUNT
};
}  // namespace reader_ct

namespace compute_ct {
enum : uint32_t {
    KB,
    NKB,
    NOM_M,
    NOM_N,
    LINES_M,
    LINES_N,
    C,
    NI,
    P_FIN,
    P_LAND,
    SB_LIMIT,
    SPILL_PAGES,
    FINISH_HOLD,
    HOLD_PAGES,
    L1_ACC,
    COUNT
};
}  // namespace compute_ct

namespace writer_ct {
enum : uint32_t {
    C,
    NI,
    P_FIN,
    P_LAND,
    D_FIN,
    LINES_M,
    LINES_N,
    OUT_ROW_TILES,
    TILE_BYTES,
    SB_LIMIT,
    NUM_LINKS,
    COUNT
};
}  // namespace writer_ct

namespace port_reader_ct {
enum : uint32_t {
    C,
    P_FIN,
    D_FIN,
    PKT_TILES,
    D_STAGE,
    LINES_M,
    LINES_N,
    TILE_BYTES,
    DEPTH,
    MBOX_STRIDE,
    FLUSH_GROUP,
    PACK,
    COUNT
};
}  // namespace port_reader_ct

namespace port_sender_ct {
enum : uint32_t {
    C,
    P_LAND,
    D_LAND,
    PKT_TILES,
    D_STAGE,
    LINES_M,
    LINES_N,
    TILE_BYTES,
    BATCH,
    FLUSH_GROUP,
    PACK,
    COUNT
};
}  // namespace port_sender_ct

// ---- common runtime arg slots per kernel ----
// Each kernel's common args end with piece_words (2 * C * 2 words) and, for matmul kernels, item_words (2 * NI words).
namespace reader_common {
enum : uint32_t { A_ADDR, W_ADDR, COUNT };
}  // namespace reader_common

namespace compute_common {
constexpr uint32_t COUNT = 0;
}  // namespace compute_common

namespace writer_common {
// Followed by piece_words[4*C], then contiguous per-chip tail: port_fwd_xy[NUM_LINKS], port_bwd_xy[NUM_LINKS],
// item_words[2*NI].
enum : uint32_t { OUT_ADDR, MAILBOX_ADDR, ARR_FWD_SEM, ARR_BWD_SEM, COUNT };
}  // namespace writer_common

namespace port_reader_common {
// Followed by piece_words.
enum : uint32_t { MAILBOX_ADDR, COUNT };
}  // namespace port_reader_common

namespace port_sender_common {
// Followed by piece_words.
enum : uint32_t { ARR_FWD_SEM, ARR_BWD_SEM, READY_ADDR, COUNT };
}  // namespace port_sender_common

// ---- per-core runtime arg slots per kernel ----
// PACKED_COORD: m_idx | (n_idx << 8) | (half << 16) | (link << 24)
namespace reader_rt {
enum : uint32_t { PACKED_COORD, COUNT };
}  // namespace reader_rt

namespace compute_rt {
enum : uint32_t { PACKED_COORD, COUNT };
}  // namespace compute_rt

namespace writer_rt {
// PACKED_MBOX: mbox_fwd | (mbox_bwd << 16)
// PACKED_FOLLOW: n_follow_fwd | (n_follow_bwd << 8) | (follow_offset << 16)
// Attached Mcast args sit at COUNT; leader follower words sit at follow_offset (avoiding Mcast zero-padding on
// non-leaders).
enum : uint32_t { PACKED_COORD, PACKED_MBOX, PACKED_FOLLOW, COUNT };
}  // namespace writer_rt

namespace port_reader_rt {
// Chip-identical prefix: N_CORES, N_UNITS, then core_words[N_CORES].
// Per-chip contiguous tail at COUNT + N_CORES: CONSUMED_SEM, then unit_words[2 * N_UNITS].
enum : uint32_t { N_CORES, N_UNITS, COUNT };
}  // namespace port_reader_rt

namespace port_sender_rt {
// Chip-identical prefix: N_CORES, N_UNITS, then core_words[N_CORES].
// Per-chip contiguous tail at COUNT + N_CORES: FLAGS (land_cb | (dir << 8) | (send_ready << 16)),
// READY_XY (ready_x | (ready_y << 16)), DST_NODE (dst_chip | (dst_mesh << 16)), unit_words[2 * N_UNITS], fabric args.
enum : uint32_t { N_CORES, N_UNITS, COUNT };
namespace tail {
enum : uint32_t { FLAGS, READY_XY, DST_NODE, COUNT };
}  // namespace tail
}  // namespace port_sender_rt

// Uneven ceil split of `extent` tiles over `lines` lines: the tiles of line `idx` (0 when the split runs out).
// `rot` rotates which line takes which strip of the split (line idx takes strip (idx + rot) % lines).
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
// (ties keep the wider w).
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
    const uint32_t s = t / per;
    const uint32_t within = t % per;
    const uint32_t n_sb_c = core_n / sb.w;
    r = (s / n_sb_c) * sb.h + within / sb.w;
    c = (s % n_sb_c) * sb.w + within % sb.w;
}

// Packed transport: a fabric packet carries up to MAX_CHUNKS chunks (NocUnicastScatterCommandHeader's limit).
namespace pack {
constexpr uint32_t MAX_CHUNKS = 4;
}  // namespace pack

}  // namespace mrs
