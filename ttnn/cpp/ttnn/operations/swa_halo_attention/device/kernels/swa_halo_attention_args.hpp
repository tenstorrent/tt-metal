// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, semaphores, kernels and argument slots of the swa_halo_attention kernels. The program factory and
// the kernels both index every slot through these names. Values are the generic op's.
//
// Runtime args are split by how often they change: buffer addresses of the call's tensors are COMMON args (one copy
// per kernel, rewritten on every cache hit); the work split, SP row, NoC partners and notify lists are fixed by the
// cache key and written only on a miss. The scratch rows and the ready semaphore are owned by the cached workload and
// never move while it lives.
namespace swa_halo_attention {

// Block knobs and geometry constants of the generic op (one source of truth each).
constexpr uint32_t HEADS_PER_CORE = 4;  // q heads per worker core (2 head halves per kv group)
constexpr uint32_t HEADS_BLOCK = 4;     // heads per compute block
constexpr uint32_t Q_DEPTH = 1;         // cb_q head blocks
constexpr uint32_t MASK_DEPTH = 2;      // cb_mask query tiles
constexpr uint32_t OUT_DEPTH = 1;       // cb_out head blocks
constexpr uint32_t HALO_ROWS = 4;       // window / 32 rows before a query tile
constexpr uint32_t WIN_TILES = HALO_ROWS + 1;
constexpr uint32_t NSLOTS = 17;  // scratch tile-row slots per kv head (swa_common.hpp SLOT_*)
constexpr uint32_t NUM_MASK_TBL = 3;
constexpr uint32_t NUM_COL0 = 4;
constexpr uint32_t RING_DEPTH_ROWS = 2;
constexpr uint32_t SCALAR_SLOT_BYTES = 64;
constexpr uint32_t SCALAR_SLOTS = 3;
constexpr uint32_t SP = 2;

// Worker CBs.
namespace cb {
constexpr uint32_t Q = 0;
constexpr uint32_t K = 1;
constexpr uint32_t V = 2;
constexpr uint32_t MASK = 3;
constexpr uint32_t COL0 = 4;
constexpr uint32_t SINK_IN = 5;
constexpr uint32_t SCALER = 6;
constexpr uint32_t META = 7;
constexpr uint32_t SINKT = 8;
constexpr uint32_t S = 9;
constexpr uint32_t SM = 10;
constexpr uint32_t MAX = 11;
constexpr uint32_t P = 12;
constexpr uint32_t RSUM = 13;
constexpr uint32_t O = 14;
constexpr uint32_t OUT = 15;
constexpr uint32_t SCALAR_RD = 16;
constexpr uint32_t MASK_TBL = 17;
constexpr uint32_t PSINK = 18;
constexpr uint32_t HIGHEST = PSINK;
}  // namespace cb

// Ring core CBs (ring core only).
namespace ring_cb {
constexpr uint32_t RIN = 0;
constexpr uint32_t ROUT = 1;
constexpr uint32_t NIN = 2;
constexpr uint32_t NOUT = 3;
constexpr uint32_t RMW = 4;
constexpr uint32_t RSCALAR = 5;
}  // namespace ring_cb

// Fabric core CBs (fabric cores only).
namespace fabric_cb {
constexpr uint32_t STAGE = 0;
constexpr uint32_t FSCALAR = 1;
}  // namespace fabric_cb

// Program semaphores, ids 0..COUNT-1 on the union of all cores, initial value 0.
namespace sem {
enum : uint32_t { HALO, RING_OLD, ARRIVED, ROWS, DEFER, QW, COUNT };
}  // namespace sem

// Kernel order in every chip's ProgramDescriptor: a kernel's handle is its value here.
namespace kernel {
enum : uint32_t { READER, COMPUTE, WRITER, RING_READER, RING_COMPUTE, RING_WRITER, FABRIC, COUNT };
}  // namespace kernel

// Geometry block shared by the ring and fabric kernels' compile-time args (geom_ct), in this order.
namespace geom_ct {
enum : uint32_t { ROWS, Q_ROWS_T, D_T, V_T, KV_T, RING_T, NUM_KV_HEADS, NSLOTS, NUM_LINKS, COUNT };
}  // namespace geom_ct

// ---- worker reader (NCRISC) ----
// Tensor accessor args follow COUNT: q, kv, scratch, sink, start, end.
namespace reader_ct {
enum : uint32_t {
    CB_Q,
    CB_K,
    CB_V,
    CB_MASK,
    CB_COL0,
    CB_SINK_IN,
    CB_SCALER,
    CB_META,
    CB_SCALAR,
    CB_MASK_TBL,
    SEM_HALO,
    SEM_RING_OLD,
    HEADS_PER_CORE,
    ROWS,
    Q_ROWS_T,
    D_T,
    V_T,
    KV_T,
    RING_T,
    NUM_KV_HEADS,
    NSLOTS,
    NUM_LINKS,
    R_MAX,
    HB,
    SEM_ROWS,
    SEM_DEFER,
    SEM_QW,
    COUNT
};
}  // namespace reader_ct
namespace reader_common {
enum : uint32_t { Q_ADDR, KV_ADDR, SCR_ADDR, SINK_ADDR, START_ADDR, END_ADDR, COUNT };
}  // namespace reader_common
// Per core; a long-band leader appends DEFER_NTGT packed NoC xy ((y << 16) | x) targets starting at COUNT.
namespace reader_rt {
enum : uint32_t { SP_ROW, KV_GROUP, HEAD0, QT0, BAND, IS_LEADER, PARTNER_X, PARTNER_Y, DEFER_WAIT, DEFER_NTGT, COUNT };
}  // namespace reader_rt

// ---- worker compute ----
namespace compute_ct {
enum : uint32_t {
    CB_Q,
    CB_K,
    CB_V,
    CB_MASK,
    CB_COL0,
    CB_SINK_IN,
    CB_SCALER,
    CB_META,
    CB_SINKT,
    CB_S,
    CB_SM,
    CB_MAX,
    CB_P,
    CB_RSUM,
    CB_O,
    CB_OUT,
    HEADS_PER_CORE,
    D_T,
    V_T,
    SCALE_BITS,
    INV_SCALE_BITS,
    R_MAX,
    HB,
    CB_PSINK,
    COUNT
};
}  // namespace compute_ct
namespace compute_rt {
enum : uint32_t { BAND, COUNT };
}  // namespace compute_rt

// ---- worker writer (BRISC) ----
// Tensor accessor args follow COUNT: out, q.
namespace writer_ct {
enum : uint32_t { CB_OUT, HEADS_PER_CORE, V_T, OUT_ROW_TILES, HB, CB_Q, D_T, Q_ROWS_T, SEM_DEFER, SEM_QW, COUNT };
}  // namespace writer_ct
namespace writer_common {
enum : uint32_t { OUT_ADDR, Q_ADDR, COUNT };
}  // namespace writer_common
namespace writer_rt {
enum : uint32_t { QT0, BAND, HEAD0, DEFER_WAIT, COUNT };
}  // namespace writer_rt

// ---- ring reader (NCRISC) ----
// geom_ct block at GEOM; tensor accessor args follow COUNT: key_ring, value_ring, kv, scratch, slot, start, end.
namespace ring_reader_ct {
enum : uint32_t { CB_RIN, CB_NIN, CB_SCALAR, SEM_HALO, SLOTS, GEOM, COUNT = GEOM + geom_ct::COUNT };
}  // namespace ring_reader_ct
namespace ring_reader_common {
enum : uint32_t { KR_ADDR, VR_ADDR, KV_ADDR, SCR_ADDR, SLOT_ADDR, START_ADDR, END_ADDR, COUNT };
}  // namespace ring_reader_common
namespace ring_reader_rt {
enum : uint32_t { SP_ROW, COUNT };
}  // namespace ring_reader_rt

// ---- ring compute ----
namespace ring_compute_ct {
enum : uint32_t { CB_RIN, CB_ROUT, CB_NIN, CB_NOUT, KV_T, OLD_ROWS, NEW_ROWS, COUNT };
}  // namespace ring_compute_ct

// ---- ring writer (BRISC) ----
// geom_ct block at GEOM; tensor accessor args follow COUNT: key_ring, value_ring, scratch, slot, start, end.
namespace ring_writer_ct {
enum : uint32_t {
    CB_ROUT,
    CB_NOUT,
    CB_RMW,
    CB_SCALAR,
    SEM_RING_OLD,
    SLOTS,
    BF8_BYTES,
    GEOM,
    COUNT = GEOM + geom_ct::COUNT
};
}  // namespace ring_writer_ct
// Common; NUM_NOTIFY packed worker NoC xy follow from COUNT (the same on every call: fixed by the key).
namespace ring_writer_common {
enum : uint32_t { KR_ADDR, VR_ADDR, SCR_ADDR, SLOT_ADDR, START_ADDR, END_ADDR, NUM_NOTIFY, COUNT };
}  // namespace ring_writer_common

// ---- fabric core (BRISC), one per link ----
// geom_ct block at GEOM; tensor accessor args follow COUNT: kv, scratch, start, end.
namespace fabric_ct {
enum : uint32_t { CB_STAGE, CB_SCALAR, SEM_ARRIVED, SEM_HALO, ALIGNMENT, GEOM, COUNT = GEOM + geom_ct::COUNT };
}  // namespace fabric_ct
namespace fabric_common {
enum : uint32_t { KV_ADDR, SCR_ADDR, START_ADDR, END_ADDR, COUNT };
}  // namespace fabric_common
// Per core: the fabric connection block comes FIRST (variable length, consumed by FabricStreamSender, which advances
// arg_idx); these slots are offsets from the end of that block. NUM_NOTIFY packed NoC xy (workers, then the ring
// core) follow from COUNT.
namespace fabric_rt {
enum : uint32_t { READY_SEM_ADDR, PARTNER_X, PARTNER_Y, ROUTE_MESH, ROUTE_WORD, SP_ROW, LINK, NUM_NOTIFY, COUNT };
}  // namespace fabric_rt

}  // namespace swa_halo_attention
