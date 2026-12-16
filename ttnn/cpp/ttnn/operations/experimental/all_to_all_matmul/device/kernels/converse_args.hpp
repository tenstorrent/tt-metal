// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, kernel indices and argument slots of the all_to_all_matmul converse kernels (in_dim=2 ->
// out_dim=1). The kernels and the program factory index every slot through these names.
//
// Worker kernels (reader, writer, compute) take no per-core runtime args: every per-core value sits in one
// common-arg table per kernel, one word per logical core index y * grid_x + x.
namespace all_to_all_matmul_converse {

// Circular buffer ids.
namespace cb {
constexpr uint32_t WEIGHT = 0;
constexpr uint32_t ATTN_RM = 1;
constexpr uint32_t ATTN_TILED = 2;
constexpr uint32_t OUT = 3;
constexpr uint32_t TX_STAGE = 4;
constexpr uint32_t TX_ADDRS = 5;  // fabric_tx writer: per-packet destination address table (scratch)
constexpr uint32_t TX_META = 6;   // fabric_tx reader -> writer: per batch [k, packet code x tx_batch]
constexpr uint32_t LAST = TX_META;
}  // namespace cb

// Index of each kernel in ProgramDescriptor::kernels (= its handle in the cached Program).
namespace kernel_index {
enum : uint32_t { READER, WRITER, COMPUTE, TX_READER, TX_WRITER, COUNT };
}  // namespace kernel_index

// Worker table word: head_start | num_heads << 8.
namespace table_word {
constexpr uint32_t HEAD_START_SHIFT = 0;
constexpr uint32_t NUM_HEADS_SHIFT = 8;
constexpr uint32_t FIELD_MASK = 0xFF;
}  // namespace table_word

// ---------------- worker reader ----------------
namespace reader_ct {
enum : uint32_t {
    CB_WEIGHT,
    CB_ATTN_RM,
    KT,
    NT,
    MT,
    MT_BLOCK,
    TOKENS,
    STICK_BYTES,
    ATTN_PAGE_BYTES,
    W_TILE_BYTES,
    TILE_H,
    ROW_BLOCKS,
    COUNT  // then TensorAccessorArgs(attn), TensorAccessorArgs(W)
};
}  // namespace reader_ct

namespace reader_common {
enum : uint32_t { ATTN_ADDR, W_ADDR, GRID_X, TABLE, COUNT = TABLE };  // table: one word per logical core
}  // namespace reader_common

// Local-head read gate, appended after the reader's table when the chip has both local and remote cores.
// Relative to the gate block start; A2A_READ_GATE_OFF (define) = absolute index of ROLES.
namespace reader_gate {
enum : uint32_t { NOC_X, NOC_Y, GATE_K, ROLES };
}  // namespace reader_gate

namespace gate_role {
constexpr uint32_t NONE = 0;
constexpr uint32_t SIGNAL = 1;  // remote-head core: bumps the gate counter after its last read
constexpr uint32_t WAIT = 2;    // local-head core: waits for gate_k bumps before its first read
}  // namespace gate_role

// ---------------- worker writer ----------------
namespace writer_ct {
enum : uint32_t {
    CB_OUT,
    MT,
    NT,
    MT_BLOCK,
    HEADS_PER_CHIP,
    OUT_TILE_BYTES,
    ROW_BLOCKS,
    SLOT_TILES,     // row blocks: cb_out tiles of one row block (heads_per_core * Mt / ROW_BLOCKS * Nt)
    CONSUMED_SEM0,  // row blocks: program semaphore ids, "row block pulled" per cb_out slot (even, odd blocks)
    CONSUMED_SEM1,
    HEAD_STRIDE,  // output tiles between a head's tile (row, col) and the next head's
    ROW_STRIDE,   // output tiles between tile rows of one head
    COUNT         // then TensorAccessorArgs(output)
};
}  // namespace writer_ct

// [out_addr, my_pos, grid_x, table_base, block-counter address per head slot..., table from table_base]
namespace writer_common {
enum : uint32_t { OUT_ADDR, MY_POS, GRID_X, TABLE_BASE, COUNTERS, COUNT = COUNTERS };
}  // namespace writer_common

// ---------------- worker compute ----------------
namespace compute_ct {
enum : uint32_t {
    CB_ATTN_RM,
    CB_ATTN_TILED,
    CB_WEIGHT,
    CB_OUT,
    KT,
    NT,
    MT,
    MT_BLOCK,
    ROW_BLOCKS,
    HEADS_PER_CORE,
    COUNT
};
}  // namespace compute_ct

namespace compute_common {
enum : uint32_t { GRID_X, TABLE, COUNT = TABLE };
}  // namespace compute_common

// ---------------- fabric_tx reader ----------------
namespace tx_reader_ct {
enum : uint32_t {
    CB_TX_STAGE,
    CB_OUT,
    MT,
    NT,
    MT_BLOCK,
    TILES_PER_PACKET,
    TILE_BYTES,
    TX_BATCH,
    MAX_STREAM_HEADS,
    CB_TX_META,
    POLL_STRIDE,
    ROW_BLOCKS,
    SLOT_TILES,
    CONSUMED_SEM0,
    CONSUMED_SEM1,
    COUNT
};
}  // namespace tx_reader_ct

// Per-core: [num_heads, then per head (worker noc x, worker noc y, head idx in worker, counter addr)].
namespace tx_reader_rt {
enum : uint32_t { NUM_HEADS, HEADS, COUNT = HEADS };
}  // namespace tx_reader_rt

namespace tx_reader_head {
enum : uint32_t { WORKER_NOC_X, WORKER_NOC_Y, HEAD_IDX, COUNTER_ADDR, COUNT };
}  // namespace tx_reader_head

// ---------------- fabric_tx writer ----------------
namespace tx_writer_ct {
enum : uint32_t {
    CB_TX_STAGE,
    MT,
    NT,
    MT_BLOCK,
    TILES_PER_PACKET,
    TILE_BYTES,
    RING_SIZE,
    L1_ALIGN_BYTES,  // not L1_ALIGNMENT: a device-header macro of that name
    TX_BATCH,
    CB_TX_ADDRS,
    CB_TX_META,
    MAX_DESTS,    // most destinations on one tx core in the plan (1 on a ring)
    HEAD_STRIDE,  // as writer_ct
    ROW_STRIDE,
    COUNT  // then TensorAccessorArgs(output)
};
}  // namespace tx_writer_ct

// Per-core: the fabric connection block first (append_fabric_connection_rt_args, consumed by the kernel's cursor; both
// flags 0 on an idle core), then these slots, relative to the end of that block: NUM_DESTS destination blocks
// (tx_writer_dest) from DESTS, then NUM_HEADS head words (head_word) after them. A ring core has one destination; on a
// line, a core can carry several (up to MAX_DESTS).
namespace tx_writer_rt {
enum : uint32_t { NUM_DESTS, NUM_HEADS, DESTS, COUNT = DESTS };
}  // namespace tx_writer_rt

namespace tx_writer_dest {
enum : uint32_t { DST_MESH_ID, DST_CHIP_ID, PEER_NOC_X, PEER_NOC_Y, COUNT };
}  // namespace tx_writer_dest

// One word per head, in the tx reader's head order: the head's local index on its destination and the destination's
// index into the core's destination blocks.
namespace head_word {
constexpr uint32_t H_LOCAL_MASK = 0xFFFF;
constexpr uint32_t DEST_SHIFT = 16;
}  // namespace head_word

// Common: what is the same on every tx core of the chip (the output address is the only per-call value).
namespace tx_writer_common {
enum : uint32_t { OUT_ADDR, MY_POS, SEM_READY_ADDR, SEM_DONE_ADDR, COUNT };
}  // namespace tx_writer_common

}  // namespace all_to_all_matmul_converse
