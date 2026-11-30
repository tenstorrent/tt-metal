// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, kernel indices and argument slots of the all_to_all_matmul converse kernels (in_dim=2 -> out_dim=1;
// migrated from a2a_wkv_b2). The kernels and the program factory index every slot through these names.
//
// Worker kernels (reader, writer, compute) take no per-core runtime args: every per-core value sits in one
// common-arg table per kernel, one word per logical core index y * grid_x + x.
namespace all_to_all_matmul_converse {

// The generic op's ids, unchanged.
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

// Worker table word: head_start | num_heads << 8 | (reader: per-bank NoC 1 mask, writer: NoC) << 16.
namespace table_word {
constexpr uint32_t HEAD_START_SHIFT = 0;
constexpr uint32_t NUM_HEADS_SHIFT = 8;
constexpr uint32_t FIELD_MASK = 0xFF;
constexpr uint32_t NOC_SHIFT = 16;  // reader: 16-bit NoC 1 bank mask; writer: NoC bit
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
    RING_SIZE,
    OUT_TILE_BYTES,
    COUNT  // then TensorAccessorArgs(output)
};
}  // namespace writer_ct

// [out_addr, my_pos, grid_x, table_base, block-counter address per head slot..., table from table_base]
namespace writer_common {
enum : uint32_t { OUT_ADDR, MY_POS, GRID_X, TABLE_BASE, COUNTERS, COUNT = COUNTERS };
}  // namespace writer_common

// ---------------- worker compute ----------------
namespace compute_ct {
enum : uint32_t { CB_ATTN_RM, CB_ATTN_TILED, CB_WEIGHT, CB_OUT, KT, NT, MT, MT_BLOCK, COUNT };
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
    READY_ORDER,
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
    COUNT  // then TensorAccessorArgs(output)
};
}  // namespace tx_writer_ct

// Per-core: the fabric connection block first (build_ccl_fabric_rt_args, consumed by the kernel's cursor),
// then these slots, relative to the end of that block, then one h_local per head from HEADS.
namespace tx_writer_rt {
enum : uint32_t { DST_MESH_ID, DST_CHIP_ID, PEER_NOC_X, PEER_NOC_Y, NUM_HEADS, HEADS, COUNT = HEADS };
}  // namespace tx_writer_rt

// Common: what is the same on every tx core of the chip (the output address is the only per-call value).
namespace tx_writer_common {
enum : uint32_t { OUT_ADDR, MY_POS, SEM_READY_ADDR, SEM_DONE_ADDR, COUNT };
}  // namespace tx_writer_common

}  // namespace all_to_all_matmul_converse
