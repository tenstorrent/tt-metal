// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#if !defined(MRS_HOST_ONLY)
#include "api/debug/kernel_profiler.hpp"
// Permanent per-stage device zones (ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp is not in this checkout).
#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif
#endif

// Circular buffers, semaphores and argument slots of the matmul_reduce_scatter kernels. The kernels and the
// program factory index every slot through these names.
//
// Per-core runtime args carry what differs by core (block origins, port coordinates, which half's schedule it
// follows); common runtime args carry what is the same on every core of a kernel (tensor and mailbox addresses,
// global semaphore addresses, chunk-credit counts, and the schedule tables, one copy per half). A per-core list has its
// fixed slots (COUNT of them) first, then a variable tail whose start each kernel takes from that COUNT.
namespace matmul_reduce_scatter {

// Dense from 0, the generic op's ids. The kernels receive them at the compile-time positions below (unchanged).
namespace cb {
constexpr uint32_t ACT_K_WINDOW = 0;     // A K-block windows (resident: the whole core_m x Kt slice)
constexpr uint32_t WEIGHT_K_WINDOW = 1;  // W K-block windows (resident: the whole Kt x core_n slice)
constexpr uint32_t PARTIAL_HOLD = 2;     // fp32 matmul partial slots
constexpr uint32_t FINISHED = 3;         // finished sub-blocks (staging: same address on every core and chip)
constexpr uint32_t ARRIVALS_FWD = 4;     // forward arrival zone slots (staging)
constexpr uint32_t ARRIVALS_BWD = 5;     // backward arrival zone slots (staging)
constexpr uint32_t PORT_CHUNKS = 6;      // port cores: gathered chunks waiting for the fabric sender
constexpr uint32_t ZERO = 7;             // one bf16 zero tile (the writer fills it once)
}  // namespace cb

// Program-local semaphores, pushed first (before any multicast attaches its own), in this order. The factory checks
// find_available_semaphore_id returns exactly these ids.
namespace sem {
constexpr uint32_t CONSUMED_FWD = 0;  // matmul cores: acks of the fwd port
constexpr uint32_t CONSUMED_BWD = 1;  // matmul cores: acks of the bwd port
constexpr uint32_t FREED = 2;         // port cores: chunk-consumption reports of the matmul cores
// matmul cores: the reader -> writer W-read handoff (matmul_reduce_scatter_reads.hpp)
constexpr uint32_t READS_ROLE = 3;  // W parts this core sends
constexpr uint32_t READS_GO = 4;    // W windows reserved
constexpr uint32_t READS_DONE = 5;  // W steps whose writer-RISC reads landed
}  // namespace sem

// Kernels in ProgramDescriptor::kernels order (= kernel handle in the cached Program).
namespace kernel_index {
enum : uint32_t { READER, COMPUTE, WRITER, PORT_READER, PORT_SENDER, COUNT };
}  // namespace kernel_index

// Compute finish roles (low byte of a compute roles word; bit LAG_SHIFT = lag).
namespace role {
constexpr uint32_t COPY = 0;
constexpr uint32_t ADD_FWD = 1;
constexpr uint32_t ADD_BWD = 2;
constexpr uint32_t ADD_BOTH = 3;
constexpr uint32_t LAG_SHIFT = 8;
}  // namespace role

// Writer handoff kinds (one word per entry).
namespace kind {
constexpr uint32_t FWD = 0;
constexpr uint32_t BWD = 1;
constexpr uint32_t FIN = 2;
}  // namespace kind

// ---------------------------------------------------------------------------------------------------------------
// Matmul reader (NCRISC, NoC0)
// ---------------------------------------------------------------------------------------------------------------
// Compile-time args; TensorAccessorArgs of A, W and the output follow from COUNT, then the multicast families' args
// (named a_/a2_/b_/b2_ ct/rt offsets).
namespace reader_ct {
enum : uint32_t {
    CB_ACT_K_WINDOW,
    CB_WEIGHT_K_WINDOW,
    CB_ARRIVALS_FWD,
    CB_ARRIVALS_BWD,
    CORE_M,  // win_m
    CORE_N,  // win_n
    KB,
    NUM_K_BLOCKS,
    KT,
    NT,
    A_ROW_PER_BLOCK,
    W_COL_PER_BLOCK,
    RESIDENT_A,
    RESIDENT_W,
    P,
    NUM_ENTRIES,
    A_TILE_BYTES,
    W_TILE_BYTES,
    A_CAP_WINDOWS,
    W_CAP_WINDOWS,
    A_SPLIT,
    W_SPLIT,
    PREFETCH_STEPS,
    LOOKAHEAD_AFTER_BARRIER,
    A_READ_NOC,
    W_READ_NOC,
    NUM_WAVES,
    NUM_CHUNKS,
    N_INNER,
    M_OUTER,
    CHUNK_M,
    CHUNK_N,
    BLOCK_M,
    BLOCK_N,
    CB_FINISHED,     // the own-block store share (own_tail_on_reader)
    DEPTH_HANDOFF,   // cb_finished slots
    OUT_TILE_BYTES,  // output page
    COUNT
};
}  // namespace reader_ct
// Common; tail from COUNT: num_waves wave words (row_off | col_off << 8 | rows << 16 | cols << 24), then for half 0
// and then half 1, per entry ENTRY_WORDS words [block | mask << 16 | lag << 20, thr_fwd | thr_bwd << 16].
namespace reader_common {
enum : uint32_t { A_ADDR, W_ADDR, ARR_FWD_ADDR, ARR_BWD_ADDR, REPORT_CHUNKS, OUT_ADDR, COUNT };
}  // namespace reader_common
// Per-core; HALF picks the core's entry table; LAST_FIN: the call's last entry is the core's own block (the reader
// stores its share of it). Tail from COUNT: the multicast args.
namespace reader_rt {
enum : uint32_t {
    ROW0,
    COL0,
    TOTAL_FWD,
    TOTAL_BWD,
    SLOTS_FWD,
    SLOTS_BWD,
    REP_FWD_XY,
    REP_BWD_XY,
    HALF,
    LAST_FIN,
    COUNT
};
constexpr uint32_t ENTRY_WORDS = 2;
}  // namespace reader_rt

// The call's last entry, when it is the core's own block, is stored by both data-movement RISCs on their own NoCs:
// the reader (NCRISC, NoC0, done with its multicasts and arrivals by then) the odd columns of each row, the writer
// (BRISC, NoC1) the even ones, so the last subblock's columns leave on both NoCs at once (Perf 2, tail_chain).
constexpr bool own_tail_on_reader(uint32_t col) { return (col & 1) != 0; }

// ---------------------------------------------------------------------------------------------------------------
// Compute (TRISCs)
// ---------------------------------------------------------------------------------------------------------------
namespace compute_ct {
enum : uint32_t {
    CB_ACT_K_WINDOW,
    CB_WEIGHT_K_WINDOW,
    CB_PARTIAL_HOLD,
    CB_FINISHED,
    CB_ARRIVALS_FWD,
    CB_ARRIVALS_BWD,
    WIN_N,
    KB,
    NUM_K_BLOCKS,
    P,
    NUM_ENTRIES,
    NUM_WAVES,
    SUPER_BLOCK,
    CB_ZERO,
    NUM_CHUNKS,
    N_INNER,
    RESIDENT,
    ROW_MOP,  // 1 on Blackhole: matmul row MOP (api/compute/matmul.h); the factory sets it from the arch
    COUNT
};
}  // namespace compute_ct
// Common: num_waves words (rows | cols << 8 | sb_h << 16 | sb_w << 24), then for half 0 and then half 1, per entry
// role | lag << role::LAG_SHIFT. Per-core: HALF picks the core's roles.
namespace compute_rt {
enum : uint32_t { HALF, COUNT };
}  // namespace compute_rt

// ---------------------------------------------------------------------------------------------------------------
// Matmul writer (BRISC, NoC1)
// ---------------------------------------------------------------------------------------------------------------
// Compile-time args; TensorAccessorArgs of the output follow from COUNT, then the reader's whole compile-time block
// (reader_ct + the A and W TensorAccessorArgs) for the W-read agent (matmul_reduce_scatter_reads.hpp).
namespace writer_ct {
enum : uint32_t {
    CB_FINISHED,
    P,
    NUM_WAVES,
    OUT_N_TILES,
    DEPTH_HANDOFF,
    TILE_BYTES,
    NUM_ENTRIES,
    CB_ZERO,
    NUM_CHUNKS,
    N_INNER,
    M_OUTER,
    CHUNK_M,
    CHUNK_N,
    BLOCK_M,
    BLOCK_N,
    HAND_ROWS,  // rows per handoff group: one port mailbox increment per group (the compute's subblock row group)
    COUNT
};
}  // namespace writer_ct
// Common; tail from COUNT: num_waves wave words, then for half 0 and then half 1, one kind word per entry; then the
// W address and the reader's entry words (half 0, then half 1) for the W-read agent.
namespace writer_common {
enum : uint32_t { OUT_ADDR, MAILBOX_ADDR, COUNT };
}  // namespace writer_common
// Per-core; MAILBOX_SLOT_OFFSET = k * MAILBOX_STRIDE (the kernel adds MAILBOX_ADDR); HALF picks the core's kinds.
namespace writer_rt {
enum : uint32_t { ROW0, COL0, FWD_PORT_XY, BWD_PORT_XY, MAILBOX_SLOT_OFFSET, HALF, COUNT };
}  // namespace writer_rt

// ---------------------------------------------------------------------------------------------------------------
// Port reader (NCRISC, NoC0) and port sender (BRISC, NoC1): one shared compile-time list
// ---------------------------------------------------------------------------------------------------------------
namespace port_ct {
enum : uint32_t {
    CB_PORT_CHUNKS,
    CB_FINISHED,
    P,
    CHUNK_TILES,
    GROUP,
    TILE_BYTES,
    DEPTH_HANDOFF,
    MAILBOX_STRIDE,
    MAX_CORES,
    NUM_WAVES,
    INC_EVERY_WAVE,
    NUM_CHUNKS,
    ENTRIES_PER_CHUNK,
    ZONE_SETS,
    COUNT
};
}  // namespace port_ct
namespace port_reader_common {
enum : uint32_t { MAILBOX_BASE, COUNT };
}  // namespace port_reader_common
// Per-core; tail from COUNT: num_waves wave-tile counts, NUM_CORES core words (x | y << 8 | half << 16 | k << 20),
// NUM_UNITS unit words (entry | half_mask << 8 | h1_first << 10 | slot0 << 16 | slot1 << 24).
namespace port_reader_rt {
enum : uint32_t { CONSUMED_ID, NUM_CORES, NUM_UNITS, COUNT };
}  // namespace port_reader_rt
namespace port_sender_common {
enum : uint32_t { READY_ADDR, CREDIT_ADDR, COUNT };
}  // namespace port_sender_common
// Per-core; ZONE_CB is this direction's arrival-zone CB (its address is the downstream zone), ARRIVAL_ADDR is the
// global arrival semaphore of this direction. Tail from COUNT: wave tiles, core words, unit words, then the fabric
// connection args.
namespace port_sender_rt {
enum : uint32_t {
    ZONE_CB,
    ARRIVAL_ADDR,
    SEND_READY,
    READY_X,
    READY_Y,
    DST_MESH_ID,
    DST_CHIP_ID,
    NUM_CORES,
    NUM_UNITS,
    WAIT_CREDITS,
    EXPECT,
    FWD_TOTAL,
    RING_SLOTS,
    DOWN_PER_CHUNK0,
    DOWN_PER_CHUNK1,
    COUNT
};
}  // namespace port_sender_rt

}  // namespace matmul_reduce_scatter
