// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, kernels and argument slots of the all_to_all_matmul kernels. The kernels and the program
// factory index every slot through these names.
//
// Every call-varying value is a common runtime arg: the tensor addresses. Per-core args hold only what the plan fixes
// (slot work, entry lists, routes, slot OFFSETS from the landing base and from cb_sync's base), so a cache hit writes
// common args only. The landing base is cb_a_landed's, the program's first circular buffer, and cb_sync follows it on
// the same cores: each sits at the same L1 address on every core of every chip, read by the kernels with
// get_write_ptr before any push.
//
// State across calls: only the caller's ready_semaphore (a GlobalSemaphore on cores covering the port cores; its
// address is a common arg). A chip's ports tell every port that writes into it that its landing slots are free by an
// increment of that port's ready_semaphore word, which can land before the writing chip's program has started, so the
// word has to stay reserved between calls. The word holds one ready field per ring position (kReadyFieldBits each):
// the chip at position p adds 1 << (kReadyFieldBits * p), and a port waits for the field of the chip it writes to, then
// takes it back, so the word is zero again after every call. Keyed by the sending chip's position, a field never
// mistakes one chip's ready for another's, whatever the call shape, the port placement or the direction (the converse
// uses the same fields): one semaphore serves every call on one cluster_axis of the mesh.
//
// Everything else is the call's own: the arrival counters (compute cores) and the q-stem rope counter (ports[0]) are
// cb_sync slots, zeroed by their owner at the start of the call before any port of its chip sends a ready (ZEROED_SEM);
// the row blocks' "slots freed" counter is a program semaphore (FREED_SEM).
namespace all_to_all_matmul {

// The ready fields of the caller's ready_semaphore (see above): one per ring position, at most 1 pending per field.
constexpr uint32_t kReadyFieldBits = 8;
constexpr uint32_t kReadyFieldMask = (1u << kReadyFieldBits) - 1;
constexpr uint32_t kMaxReadyPositions = 32 / kReadyFieldBits;
// cb_sync: 16 B slots (one counter word each, L1-aligned) at the same address on every compute and port core: the
// arrival counters of a compute core's head slots [0, slots_per_core_max), then the rope arrival counter (q-stem, on
// ports[0]).
constexpr uint32_t kSyncSlotBytes = 16;

// Circular buffer ids, dense from 0.
namespace cb {
constexpr uint32_t A_LANDED = 0;      // landing ring (first CB: same address everywhere); compute + port cores
constexpr uint32_t WEIGHT = 1;        // weight blocks
constexpr uint32_t OUT = 2;           // output row groups
constexpr uint32_t PORT_CHUNKS = 3;   // port cores: one page = one fabric packet
constexpr uint32_t RETILE_STAGE = 4;  // only when Mq % TILE_HEIGHT != 0: staging of one image's source rows
constexpr uint32_t ROPE_STAGE = 5;    // q-stem mode only: compute cores' local rope copy (DRAM -> L1 -> rope_seq)
constexpr uint32_t SYNC = 6;          // the call's counters (kSyncSlotBytes slots), right after cb_a_landed, same cores
constexpr uint32_t LAST = SYNC;
}  // namespace cb

// Program semaphore ids (zero at every launch), on the port cores: ZEROED_SEM counts the compute cores that zeroed their
// arrival counters (and ports[0], its rope counter), a port sends its first ready only once all have; FREED_SEM (row
// blocks) counts the compute cores that emptied their landing slots for the next block. The fabric connections take
// the ids after these.
namespace sem {
constexpr uint32_t ZEROED = 0;
constexpr uint32_t FREED = 1;
}  // namespace sem

// Position of each kernel in ProgramDescriptor::kernels (and in the cached Program).
namespace kernel_index {
enum : uint32_t { READER, COMPUTE, WRITER, PORT_READER, PORT_SENDER, COUNT };
}  // namespace kernel_index

// Input tile addressing (both readers): tile k of tile row r of source-local head j, image b is page
//   b * IN_BATCH_STRIDE + j * IN_HEAD_STRIDE + r * IN_ROW_STRIDE + k
// (B, Hl, S, K) input: Hl*St*Kt, St*Kt, Kt. q-stem input (1, 1, S, Hl*(K+R)): -, (K+R)/32, Hl*(K+R)/32; the head's rope
// tiles follow its nope tiles (k = Kt + rt, rt < RT). RT = R/32, 0 = q-stem mode off.

// Packed per-slot word "nbw": n-blocks [nb0, nb1) and rows [m0, m1) of the head, 8 bits each.
namespace nbw_bits {
constexpr uint32_t NB0_SHIFT = 0;
constexpr uint32_t NB1_SHIFT = 8;
constexpr uint32_t M0_SHIFT = 16;
constexpr uint32_t M1_SHIFT = 24;
constexpr uint32_t FIELD_MASK = 0xFF;
}  // namespace nbw_bits

// ---- compute-core reader (RISCV_1) ----
namespace reader_ct {
enum : uint32_t {
    CB_A_LANDED,
    CB_WEIGHT,
    KT,
    NT,
    BLOCK_N,
    NUM_N_BLOCKS,
    B,
    MQ_T,
    ST,
    HL,
    IN_TILE_BYTES,
    W_TILE_BYTES,
    MQ,
    CB_RETILE_STAGE,
    WEIGHT_CHUNK_TILES,
    W_PREFETCH_BLOCKS,
    IN_BATCH_STRIDE,
    IN_HEAD_STRIDE,
    IN_ROW_STRIDE,
    RT,
    H,
    CB_ROPE_STAGE,
    ROPE_STAGE_TILES,
    ROW_BLOCKS,  // row blocks per call (1 = off)
    MQ_T_FULL,   // the call's rows per chip in tiles (MQ_T is one block's)
    CAP_TILES,   // landing slots of a core per block (the cb_a_landed capacity)
    CB_SYNC,     // the arrival counters: slot s's at cb_sync's base + s * kSyncSlotBytes
    COUNT  // then TensorAccessorArgs(input), TensorAccessorArgs(weight), TensorAccessorArgs(rope_seq; RT = 0: input)
};
}  // namespace reader_ct
namespace reader_common {
// ROPE_ADDR: rope_seq (0: off).
enum : uint32_t { IN_ADDR, W_ADDR, MY_Q, ROPE_ADDR, COUNT };
}  // namespace reader_common
// After the slot records: N_PORTS, then N_PORTS (x, y) virtual port cores of this chip that this core signals
// (ZEROED_SEM once at the start, FREED_SEM once per row block but the first): the connected ports, when this core
// receives anything from another core (else N_PORTS = 0).
namespace reader_rt {
enum : uint32_t { N_SLOTS, SLOTS_BASE };
}  // namespace reader_rt
// One record per slot at SLOTS_BASE + s * COUNT.
// WORD = h | wait << WAIT_SHIFT | prefetch_blocks << PRE_SHIFT. FWD_SLOT_OFFSET is the helper slot's byte offset
// from the landing base (the kernel adds cb_a_landed's base); FWD_ARRIVAL_OFFSET its arrival counter's from cb_sync's.
namespace reader_slot {
enum : uint32_t { WORD, NBW, FWD, FWD_X, FWD_Y, FWD_SLOT_OFFSET, FWD_ARRIVAL_OFFSET, COUNT };
constexpr uint32_t HEAD_MASK = 0xFFFF;
constexpr uint32_t WAIT_SHIFT = 16;
constexpr uint32_t WAIT_MASK = 0xFF;
constexpr uint32_t PRE_SHIFT = 24;
}  // namespace reader_slot

// ---- compute (TRISC) ----
namespace compute_ct {
enum : uint32_t {
    CB_A_LANDED,
    CB_WEIGHT,
    CB_OUT,
    BLOCK_M,
    KT,
    BLOCK_N,
    NUM_N_BLOCKS,
    OUT_SUBBLOCK_H,
    OUT_SUBBLOCK_W,
    ROW_BLOCKS,
    CAP_TILES,
    COUNT
};
}  // namespace compute_ct
namespace compute_rt {
enum : uint32_t { N_SLOTS, NBW_BASE };  // NBW_BASE + s: slot s's nbw
}  // namespace compute_rt

// ---- compute-core writer (RISCV_0) ----
namespace writer_ct {
enum : uint32_t {
    CB_OUT,
    TILE_BYTES,
    BLOCK_M,
    MQ_T,
    NT,
    BLOCK_N,
    NUM_N_BLOCKS,
    OUT_SUBBLOCK_H,
    H,
    ROW_BLOCKS,
    MQ_T_FULL,
    COUNT  // then TensorAccessorArgs(output)
};
}  // namespace writer_ct
namespace writer_common {
enum : uint32_t { OUT_ADDR, COUNT };
}  // namespace writer_common
namespace writer_rt {
enum : uint32_t { N_SLOTS, SLOTS_BASE };
}  // namespace writer_rt
namespace writer_slot {
enum : uint32_t { HEAD, NBW, COUNT };
}  // namespace writer_slot

// ---- port reader (RISCV_1) ----
namespace port_reader_ct {
enum : uint32_t {
    CB_PORT_CHUNKS,
    TILE_BYTES,
    PACKET_TILES,
    BATCH_CHUNKS,
    B,
    MQ_T,
    KT,
    ST,
    HL,
    MQ,
    CB_RETILE_STAGE,
    PACK,
    WINDOW,
    IN_BATCH_STRIDE,
    IN_HEAD_STRIDE,
    IN_ROW_STRIDE,
    RT,
    ROPE_PACKET_TILES,
    ROW_BLOCKS,
    MQ_T_FULL,
    COUNT  // then TensorAccessorArgs(input)
};
}  // namespace port_reader_ct
namespace port_reader_common {
enum : uint32_t { IN_ADDR, COUNT };
}  // namespace port_reader_common
// ENTRIES_BASE + e: entry word j | t << ENTRY_DEST_SHIFT. Then N_ROPE and N_ROPE rope entry words (same encoding,
// grouped by destination chip; q-stem mode only, else N_ROPE = 0).
namespace port_reader_rt {
enum : uint32_t { N_ENTRIES, ENTRIES_BASE };
constexpr uint32_t ENTRY_HEAD_MASK = 0xFFFF;
constexpr uint32_t ENTRY_DEST_SHIFT = 16;
}  // namespace port_reader_rt

// ---- port sender (RISCV_0) ----
namespace port_sender_ct {
enum : uint32_t {
    CB_PORT_CHUNKS,
    TILE_BYTES,
    PACKET_TILES,
    BATCH_CHUNKS,
    SLOT_TILES,
    MAX_HEADERS,
    PACK,
    RT,
    ROPE_PACKET_TILES,
    B,
    H,
    MQ_T,
    ROW_BLOCKS,
    MQ_T_FULL,
    CB_A_LANDED,  // only for its base: the landing base on every chip
    CB_SYNC,      // the arrival counters (slot offsets in the sub records) and the rope counter, on every chip
    ROPE_SLOT,    // cb_sync slot of the rope arrival counter (q-stem; on ports[0])
    COUNT         // then TensorAccessorArgs(rope_seq; RT = 0: a placeholder)
};
}  // namespace port_sender_ct
namespace port_sender_common {
// ROPE_ADDR: rope_seq (0: off); READY_ADDR: the caller's ready_semaphore; MY_Q: this chip's ring position (its ready
// field).
enum : uint32_t { ROPE_ADDR, READY_ADDR, MY_Q, COUNT };
}  // namespace port_sender_common
// Per-core layout (variable length):
//   HAS_CONN, N_DEST, HDRS_PER_DEST, ROPE_WAIT,
//   N_DEST x dest record, N_READY_OUT, N_READY_OUT x ready record, N_SUBS, N_SUBS x sub record,
//   N_ROPE, N_ROPE x rope word,
//   N_ZERO_SIGNAL, N_ZERO_SIGNAL x (x, y): the connected ports of this chip, which ROPE_WAIT > 0 tells (ZEROED_SEM) once
//   its rope counter is zeroed (else 0),
//   then, only when HAS_CONN: ZEROED_WAIT (the ZEROED_SEM count to await before the first ready), N_FREED (the compute
//   cores that signal FREED_SEM per row block), and the fabric connection args (appended last).
// ROPE_WAIT: rope groups that land on this chip (this core holds the chip's rope arrival counter; 0: none).
namespace port_sender_rt {
enum : uint32_t { HAS_CONN, N_DEST, HDRS_PER_DEST, ROPE_WAIT, DESTS_BASE };
}  // namespace port_sender_rt
// ROPE_X / ROPE_Y: the destination chip's rope arrival counter core (virtual).
namespace port_sender_dest {
// READY: 0 (no data to that chip, no ready awaited) or 1 + the destination's ring position (the field its ready lands
// in). VIA: 0, or 1 + the chip id of the neighbour a split antipode's route goes through
enum : uint32_t { CHIP_ID, MESH_ID, READY, ROPE_X, ROPE_Y, VIA, COUNT };
}  // namespace port_sender_dest
// Rope word: global head h | destination index << DEST_SHIFT, grouped by destination (one arrival increment per group).
namespace port_sender_rope {
constexpr uint32_t HEAD_MASK = 0xFFFF;
constexpr uint32_t DEST_SHIFT = 16;
}  // namespace port_sender_rope
// A ready goes to the ready_semaphore of port core (X, Y) on destination DEST_INDEX, in this chip's field.
namespace port_sender_ready {
enum : uint32_t { DEST_INDEX, X, Y, COUNT };
}  // namespace port_sender_ready
// WORD0 = destination index | tiles << SUB_TILES_SHIFT. SLOT_OFFSET is the byte offset from the landing base (the
// kernel adds its own cb_a_landed base, the destination's too); ARRIVAL_OFFSET the slot's arrival counter's from
// cb_sync's base (the same on the destination).
namespace port_sender_sub {
enum : uint32_t { WORD0, X, Y, SLOT_OFFSET, ARRIVAL_OFFSET, COUNT };
constexpr uint32_t DEST_MASK = 0xFFFF;
constexpr uint32_t TILES_SHIFT = 16;
}  // namespace port_sender_sub

}  // namespace all_to_all_matmul
