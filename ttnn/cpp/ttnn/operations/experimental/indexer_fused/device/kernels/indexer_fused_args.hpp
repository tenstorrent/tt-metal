// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Circular buffers, kernel indices and argument slots of the indexer_fused kernels, shared by the kernels and the
// program factory.
#pragma once

#include <cstdint>

namespace indexer_fused {

namespace cb {
constexpr uint32_t QR_BLOCK = 0;
constexpr uint32_t WQB_BLOCK = 1;
constexpr uint32_t Q_INTERM = 2;
constexpr uint32_t Q_OUT = 3;
constexpr uint32_t HIDDEN_BAND = 4;
constexpr uint32_t WK_BLOCK = 5;
constexpr uint32_t WP_BLOCK = 6;
constexpr uint32_t META = 7;
constexpr uint32_t GAMMA = 8;
constexpr uint32_t BETA = 9;
constexpr uint32_t IDENT = 10;       // bf16 identity tile: the k FIN row adds each arrival into DEST as I @ arrival
constexpr uint32_t LAND_K_FWD = 11;  // LAND_K_FWD .. LAND_W_BWD consecutive (kernels index them by offset)
constexpr uint32_t LAND_K_BWD = 12;
constexpr uint32_t LAND_W_FWD = 13;
constexpr uint32_t LAND_W_BWD = 14;
constexpr uint32_t K_PARTIAL = 15;
constexpr uint32_t W_PARTIAL = 16;
constexpr uint32_t KW_SEND = 17;
constexpr uint32_t SYNC = 18;           // an exchange CB: the call's counters, kSync* below
constexpr uint32_t FP32_SRCA_FMT = 20;  // never pushed: a plain fp32 format for DEST -> SrcA (see the planner)
constexpr uint32_t K_CACHE = 21;
constexpr uint32_t WEIGHTS_OUT = 22;
constexpr uint32_t META_WRITER = 23;
constexpr uint32_t PORT_STAGE = 24;
constexpr uint32_t PORT_DESC = 25;
constexpr uint32_t PORT_META = 26;
constexpr uint32_t Q_ROPE_CS = 27;
constexpr uint32_t Q_ROT = 28;
constexpr uint32_t Q_TRANS = 29;
constexpr uint32_t Q_ROT_EXT = 30;
constexpr uint32_t Q_ROPE_IN = 31;
constexpr uint32_t A_ROPE_CS = 32;
constexpr uint32_t A_ROT = 33;
constexpr uint32_t A_TRANS = 34;
constexpr uint32_t A_ROT_EXT = 35;
constexpr uint32_t A_ROPE_IN = 36;
constexpr uint32_t K_NORM = 37;
constexpr uint32_t RELAY_ACC = 38;
constexpr uint32_t PROJECTED_Q = 39;
constexpr uint32_t Q_SCALE = 40;
constexpr uint32_t MAX_ID = Q_SCALE;
}  // namespace cb

// ---- Geometry shared by the host and the kernels ----
// The op is laid out for a 128-wide head (the host refuses others): a k row and a q head are kTileRowTiles tiles.
// Kernels whose layout depends on that exact width (the fp32 row held in DEST[0..3], key_ln_sfpu's addressing)
// static_assert it.
constexpr uint32_t kTileDim = 32;  // tile height and width (the host checks it against tt::constants)
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kTileRowTiles = kHeadDim / kTileDim;         // tiles of one 128-wide row
constexpr uint32_t kRopeTiles = kTileRowTiles * kTileRowTiles;  // the 128 x 128 rotation: 4 x 4 tiles
// RoPE (interleaved) rotates a row's first kRopeDim channels (tiles x0, x1); the rest (x2, x3) pass through. cos and
// sin are kRopeDim wide: a row's cos + sin is kRopeCsTiles tiles. One row of the rope matmul's in0 is [x0*s, x1*s,
// x0*c, x1*c, x2, x3] (kRopeK tiles: the sin, cos and pass-through slots), against cb_rot_ext = [T @ Rot rows 0..1 ;
// Rot] (kRopeK x kTileRowTiles tiles).
constexpr uint32_t kRopeDim = 64;
constexpr uint32_t kRopeRotTiles = kRopeDim / kTileDim;  // x0, x1
constexpr uint32_t kRopeCsTiles = 2 * kRopeRotTiles;     // cos, then sin, of one row
constexpr uint32_t kRopeSinSlot = 0;
constexpr uint32_t kRopeCosSlot = kRopeRotTiles;
constexpr uint32_t kRopePassSlot = 2 * kRopeRotTiles;
constexpr uint32_t kRopeK = kRopePassSlot + (kTileRowTiles - kRopeRotTiles);
constexpr uint32_t kRopeExtTiles = kRopeK * kTileRowTiles;
static_assert(kRopeK == 6 && kRopeExtTiles == 24);
// Stride of the position words in cb_meta / cb_meta_writer, and the head of cb_port_meta.
constexpr uint32_t kMetaStride = 64;

// One round-up for both sides of this header (api/alignment.h is device-only, tt-metalium/utils/math.hpp host-only).
constexpr uint32_t round_up(uint32_t x, uint32_t m) {  // allow-redefined-helper: shared host + device header
    return (x + m - 1) / m * m;
}

// Entries of one row block in an A cell's send order: a k entry and a w entry per row.
constexpr uint32_t max_block_entries(uint32_t Rp) { return 2 * Rp; }

// cb::SYNC, in 16 B slots at the same L1 address on every A cell and port of every chip (an exchange CB): the A cells'
// arrival counters [(k, fwd), (k, bwd), (w, fwd), (w, bwd)], then the ports' mailbox (a slot per served cell). Each
// owner zeroes its slots at the start of the call, before it lets anything increment them.
constexpr uint32_t kSyncSlotBytes = 16;
constexpr uint32_t kSyncArriveSlots = 4;

// The A writer's per-block tables, in cb_meta_writer past its three position words (L1, not the RISC stack): each
// entry's direction and end tile in send order (max_block_entries each), then the block's fin-k rows (Rp); uint32 each,
// padded to kMetaStride.
constexpr uint32_t writer_tables_bytes(uint32_t Rp) {
    return round_up(((2 * max_block_entries(Rp)) + Rp) * static_cast<uint32_t>(sizeof(uint32_t)), kMetaStride);
}

// The port reader's per-block tables, in cb_port_meta past its kMetaStride head (L1, not the RISC stack): a Cell per
// served cell, then max_block_entries Entries per served cell.
struct PortCell {
    uint32_t x, y, count, served, base, idx, pad[2];  // count / served: this block's; base: served before it
};
struct PortEntry {
    uint32_t src_off, bytes, landing, sem;
};
static_assert(sizeof(PortCell) == 32 && sizeof(PortEntry) == 16);
constexpr uint32_t port_tables_bytes(uint32_t cells, uint32_t Rp) {
    return cells * static_cast<uint32_t>(sizeof(PortCell) + (max_block_entries(Rp) * sizeof(PortEntry)));
}

// Kernel order in each program: QR_INJ, the Q readers (one per Q NoC group), Q_COMPUTE, the Q writers (one per
// group), then KW_INJ, A_READER, A_COMPUTE, A_WRITER, PORT_READER, PORT_SENDER. n = number of Q NoC groups (1 or 2).
namespace kernel_index {
constexpr uint32_t QR_INJ = 0;
constexpr uint32_t q_reader(uint32_t g) { return 1 + g; }
constexpr uint32_t q_compute(uint32_t n) { return 1 + n; }
constexpr uint32_t q_writer(uint32_t n, uint32_t g) { return 2 + n + g; }
constexpr uint32_t kw_inj(uint32_t n) { return 2 + (2 * n); }
constexpr uint32_t a_reader(uint32_t n) { return 3 + (2 * n); }
constexpr uint32_t a_compute(uint32_t n) { return 4 + (2 * n); }
constexpr uint32_t a_writer(uint32_t n) { return 5 + (2 * n); }
constexpr uint32_t port_reader(uint32_t n) { return 6 + (2 * n); }
constexpr uint32_t port_sender(uint32_t n) { return 7 + (2 * n); }
constexpr uint32_t count(uint32_t n) { return 8 + (2 * n); }
}  // namespace kernel_index

// Positions (slot_idx, kv_actual_global, valid_global): with POS_IS_SCALAR = 0 the SLOT_ADDR / KV_ADDR / VALID_ADDR
// common args are the addresses of uint32 tensors, read on device every call (a trace replay sees what the caller wrote
// into them); with POS_IS_SCALAR = 1 they are the values themselves, written by the host on every call (baked into a
// trace at capture). The kv tensor's TensorAccessorArgs stay in the chains either way (a placeholder in scalar mode).

// ---- qr_injector.cpp ----
// ct: then TensorAccessorArgs of qr, kv_actual_global, cos, sin, rotation, trans (gamma placeholders under nope).
namespace qr_inj_ct {
enum : uint32_t {
    CB_QR_BLOCK,
    RB,
    KB_Q,
    KT_Q,
    TILE_BYTES,
    DEPTH,
    ROPE,
    CB_ROPE_CS,
    CB_ROT,
    CB_TRANS,
    ROPE_TILE_BYTES,
    S,
    SP,
    POS_PAGE_BYTES,
    POS_IS_SCALAR,  // 1: the position common args (SLOT/KV/VALID_ADDR) hold the values, not tensor addresses
    ROPE_ROWS,      // q_out_rows
    CS_DEPTH,       // q_out_depth
    ROW_BLOCKS,
    COUNT
};
}
namespace qr_inj_common {
enum : uint32_t { QR_ADDR, KV_ADDR, COS_ADDR, SIN_ADDR, ROT_ADDR, TRANS_ADDR, P, S, COUNT };
}

// ---- q_reader.cpp ---- ct then TensorAccessorArgs of wq_b; then the "qr" multicast.
namespace q_reader_ct {
enum : uint32_t {
    CB_QR_BLOCK,
    CB_WQB_BLOCK,
    RB,
    KB_Q,
    C,
    KT_Q,
    NQ_T,
    WQB_TILE_BYTES,
    ROPE,
    CB_ROPE_CS,
    CB_ROT,
    CB_TRANS,
    ROPE_ROWS,  // q_out_rows
    COL_STRIDE,
    SSMAX,
    ROW_BLOCKS,
    COUNT
};
}
namespace q_reader_common {
enum : uint32_t { WQB_ADDR, PROJECTED_Q_ADDR, COUNT };
}
// Per-core args of the Q reader and the Q writer.
namespace q_core_rt {
enum : uint32_t { N0, COUNT };
}

// ---- q_compute.cpp ----
namespace q_compute_ct {
enum : uint32_t {
    CB_QR_BLOCK,
    CB_WQB_BLOCK,
    CB_Q_INTERM,
    CB_Q_OUT,
    RB,
    C,
    KB_Q,
    NUM_K_BLOCKS,
    SB_H,
    SB_W,
    ROPE,
    CB_ROPE_CS,
    CB_ROT,
    CB_TRANS,
    CB_ROT_EXT,
    CB_ROPE_IN,
    ROPE_ROWS,
    SSMAX,
    ROW_BLOCKS,
    COUNT
};
}

// ---- q_writer.cpp ---- ct then TensorAccessorArgs of q_out.
namespace q_writer_ct {
enum : uint32_t { CB_Q_OUT, RB, C, SB_H, SB_W, Q_TILE_BYTES, OUT_ROWS, COL_STRIDE, COUNT };
}
namespace q_writer_common {
enum : uint32_t { Q_ADDR, COUNT };
}

// ---- wkwp_injector.cpp ---- ct then TensorAccessorArgs of wk, weights_proj, rotation, trans; then "kw" multicast.
namespace kw_inj_ct {
enum : uint32_t {
    CB_WK_BLOCK,
    CB_WP_BLOCK,
    KB_A,
    KT_A,
    HW,
    WK_TILE_BYTES,
    WP_TILE_BYTES,
    DEPTH_WK,
    CONST_ROUNDS,
    CB_ROT,
    CB_TRANS,
    ROPE_TILE_BYTES,
    DEPTH_WP,
    ROW_BLOCKS,
    COUNT
};
}
namespace kw_inj_common {
enum : uint32_t { WK_ADDR, WP_ADDR, ROT_ADDR, TRANS_ADDR, COUNT };
}

// ---- indexer_fused_reader.cpp ---- ct then TensorAccessorArgs of hidden, gamma, beta, kv, cos, sin; then "kw".
namespace a_reader_ct {
enum : uint32_t {
    CB_HIDDEN_BAND,
    CB_WK_BLOCK,
    CB_WP_BLOCK,
    CB_META,
    CB_GAMMA,
    CB_BETA,
    CB_IDENT,
    R,
    KT_A,
    KB_A,
    HW,
    S_T,
    RB,
    G,
    RING,
    SP,
    S,
    HIDDEN_TILE_BYTES,
    AFFINE_TILE_BYTES,
    POS_PAGE_BYTES,
    POS_IS_SCALAR,  // 1: the position common args (SLOT/KV/VALID_ADDR) hold the values, not tensor addresses
    ROPE,
    CB_ROPE_CS,
    CB_ROT,
    CB_TRANS,
    ROPE_TILE_BYTES,
    CONST_ROUNDS,
    ROW_BLOCKS,
    COUNT
};
}
namespace a_reader_common {
enum : uint32_t { HIDDEN_ADDR, GAMMA_ADDR, BETA_ADDR, KV_ADDR, P, S, COS_ADDR, SIN_ADDR, COUNT };
}
// Per-core args of the A reader and the A compute.
namespace a_core_rt {
enum : uint32_t { R0, ROWS, COUNT };
}

// ---- indexer_fused_compute.cpp ----
namespace a_compute_ct {
enum : uint32_t {
    CB_HIDDEN_BAND,
    CB_WK_BLOCK,
    CB_WP_BLOCK,
    CB_META,
    CB_GAMMA,
    CB_BETA,
    CB_IDENT,
    CB_LAND_K_FWD,
    CB_K_PARTIAL,
    CB_W_PARTIAL,
    CB_KW_SEND,
    CB_FP32_SRCA_FMT,
    CB_K_CACHE,
    CB_WEIGHTS_OUT,
    R,
    KT_A,
    KB_A,
    HW,
    S_T,
    RB,
    G,
    RING,
    EPS_BITS,
    ROPE,
    CB_ROPE_CS,
    CB_ROT,
    CB_TRANS,
    CB_ROT_EXT,
    CB_ROPE_IN,
    CB_K_NORM,
    CB_RELAY_ACC,
    KEY_ROTATION_ONLY,
    ROW_BLOCKS,
    KEY_LIMIT_BITS,  // float bits of key_limit, 0 = none
    COUNT
};
}
namespace a_compute_common {
enum : uint32_t { P, COUNT };
}

// ---- indexer_fused_writer.cpp ---- ct then TensorAccessorArgs of index_kv_cache, weights out, kv.
namespace a_writer_ct {
enum : uint32_t {
    CB_KW_SEND,
    CB_K_CACHE,
    CB_WEIGHTS_OUT,
    CB_META_WRITER,
    R,
    HW,
    S_T,
    RB,
    G,
    RING,
    SP,
    S,
    L,
    CACHE_TILE_BYTES,
    WEIGHTS_TILE_BYTES,
    POS_PAGE_BYTES,
    POS_IS_SCALAR,  // 1: the position common args (SLOT/KV/VALID_ADDR) hold the values, not tensor addresses
    T_LOCAL_TILES,
    CACHE_BATCHES,  // index_kv_cache's batch slots, U * L
    META_STRIDE,
    CB_LAND_FIRST,
    ROW_BLOCKS,
    PULLED_SEM,   // program semaphore on the A cells: entries the ports have pulled from cb_kw_send
    FREED_SEM,    // program semaphore on the ports: cells that zeroed their arrival counters, then freed their landing
                  // zones for the next row block
    MBOX_GO_SEM,  // program semaphore on the A cells: ports that zeroed this cell's mailbox slot
    COUNT
};
}
// PORTS: the tail, (x, y) virtual coords of port port_index(d, l) for l < L, d in (FWD, BWD), 4 * L words.
namespace a_writer_common {
enum : uint32_t {
    CACHE_ADDR,
    WEIGHTS_ADDR,
    SLOT_ADDR,
    KV_ADDR,
    VALID_ADDR,
    LAYER_IDX,
    NUM_LAYERS,
    P,
    S,
    NUM_CELLS,
    PORTS
};
}
namespace a_writer_rt {
enum : uint32_t { R0, ROWS, CELL, COUNT };
}

// ---- port_reader.cpp ---- ct then TensorAccessorArgs of kv.
namespace port_reader_ct {
enum : uint32_t {
    CB_PORT_STAGE,
    CB_PORT_DESC,
    CB_PORT_META,
    R,
    HW,
    S_T,
    RB,
    G,
    RING,
    SP,
    S,
    L,
    XTILE_BYTES,
    SLOT_TILES,
    POS_PAGE_BYTES,
    POS_IS_SCALAR,  // 1: the position common args (SLOT/KV/VALID_ADDR) hold the values, not tensor addresses
    META_HEAD_BYTES,
    DEPTH,
    ROW_BLOCKS,
    PULLED_SEM,
    MBOX_GO_SEM,
    COUNT
};
}
// CELLS: the tail, (x, y) virtual coords per A cell, 2 * num_cells words.
namespace port_reader_common {
enum : uint32_t { KV_ADDR, P, S, NUM_CELLS, CELLS };
}
namespace port_reader_rt {
enum : uint32_t { DIR, LINK, ACTIVE, COUNT };
}

// ---- port_sender.cpp ----
namespace port_sender_ct {
enum : uint32_t {
    CB_PORT_STAGE,
    CB_PORT_DESC,
    PAYLOAD,
    SLOT_TILES,
    XTILE_BYTES,
    DEPTH,
    ROW_BLOCKS,
    FREED_SEM,
    ACTIVE_CELLS,  // A cells with rows: each signals FREED_SEM once at the start, then once per row block but the last
    COUNT
};
}
// An inactive port has only ACTIVE (= 0). An active one: the fixed slots, then the fabric connection args from
// FABRIC (append_fabric_connection_rt_args). READY_ADDR: the caller's ready_semaphore, on the neighbour's opposite
// port.
namespace port_sender_rt {
enum : uint32_t { ACTIVE, READY_ADDR, READY_X, READY_Y, DST_CHIP, DST_MESH, FABRIC };
}

}  // namespace indexer_fused
