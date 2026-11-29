// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The one schema the all_gather_rms_norm kernels and its program factory share: circular-buffer ids,
// program-semaphore ids, kernel indices, compile-time-arg positions and runtime-arg slots. Values are the ones
// the kernels used when the op was a Python generic_op (agrn_common.hpp / agrn_worker_args.hpp /
// agrn_port_common.hpp); nothing is renumbered. Pure constants: includable from host and device code.
namespace agrn_args {

// ---- circular buffers (dense ids of the generic op; 11 is unused there and stays unused) ----
namespace cb {
constexpr uint32_t X = 0;
constexpr uint32_t GAMMA = 1;
constexpr uint32_t BETA = 2;
constexpr uint32_t SCALER = 3;
constexpr uint32_t MASK = 4;
constexpr uint32_t SUMSQ = 5;
constexpr uint32_t LN_M = 6;
constexpr uint32_t LN_SHIFT = 7;
constexpr uint32_t LN_SQ = 8;
constexpr uint32_t PARTIAL = 9;
constexpr uint32_t RECORD_STAGING = 10;
constexpr uint32_t GATHERED = 12;
constexpr uint32_t STAT_CONSTS = 13;
constexpr uint32_t INV = 14;
constexpr uint32_t MEAN_COL = 15;
constexpr uint32_t MEAN_B = 16;
constexpr uint32_t RSTD_B = 17;
constexpr uint32_t LN_TMP = 18;
constexpr uint32_t OUT_BLOCK = 19;  // tensor-backed when the output is written in place (HEIGHT -> HEIGHT, 1 row)
constexpr uint32_t ASSEMBLE = 20;
constexpr uint32_t PORT_CHUNKS = 21;
constexpr uint32_t X32 = 22;
constexpr uint32_t GAMMA_ROWS = 23;
constexpr uint32_t GATHER_ROWS = 24;
constexpr uint32_t STATS_TABLE = 25;
constexpr uint32_t X_STATS = 26;  // tensor-backed (second view of the input shard, pre_combine)
constexpr uint32_t PRE_TABLE = 27;
constexpr uint32_t FINAL_TABLE = 28;
constexpr uint32_t FINAL_INV = 29;
constexpr uint32_t FINAL_MEAN = 30;
constexpr uint32_t STAT_CONSTS_X = 31;
constexpr uint32_t PORT_DESC = 32;
constexpr uint32_t XG = 33;
constexpr uint32_t STAGE = 34;
constexpr uint32_t MAX_ID = STAGE;  // the factory TT_FATALs MAX_ID < hal::get_num_dataflow_buffers()
}  // namespace cb

// Bytes of one 128 B stats record and one port packet descriptor (agrn_port_common.hpp DESC_BYTES).
constexpr uint32_t RECORD_BYTES = 128;
constexpr uint32_t PORT_DESC_BYTES = 64;

// ---- program-local semaphores, declared in this order on the full program grid before the fabric connections
// take theirs; the factory takes each from find_available_semaphore_id and TT_FATALs it equals the constant ----
namespace sem {
constexpr uint32_t RECORDS_LOCAL = 0;
constexpr uint32_t STATS_READY = 1;
constexpr uint32_t OWN_READY = 2;
constexpr uint32_t LANDED = 3;
constexpr uint32_t STATS_READY_BWD = 4;
constexpr uint32_t STATS_DONE = 5;
constexpr uint32_t PRE = 6;
constexpr uint32_t FINAL = 7;
constexpr uint32_t DIRECT = 8;
constexpr uint32_t OUT_LOCAL = 9;
constexpr uint32_t RAW = 10;
constexpr uint32_t CNT0 = 11;  // gather_first notifier counters of remote slices 1..3: CNT0 .. CNT0 + 2
constexpr uint32_t NUM_CNT = 3;
constexpr uint32_t COUNT = CNT0 + NUM_CNT;
}  // namespace sem

// Global semaphores per mesh (port cores), in this order: ready, bulk, stats, OWN_BANDS_MAX band counters,
// the staging readiness counter, the far ready, the far stats arrival counter.
namespace gsem {
constexpr uint32_t OWN_BANDS_MAX = 16;
constexpr uint32_t READY = 0;
constexpr uint32_t BULK = 1;
constexpr uint32_t STATS = 2;
constexpr uint32_t BAND0 = 3;
constexpr uint32_t STAGE_CTR = BAND0 + OWN_BANDS_MAX;
constexpr uint32_t FAR_READY = STAGE_CTR + 1;
constexpr uint32_t STATS_FAR = STAGE_CTR + 2;
constexpr uint32_t COUNT = STATS_FAR + 1;
}  // namespace gsem

// ---- kernels, in ProgramDescriptor::kernels order (the cached Program's kernel handles) ----
namespace kernel {
enum : uint32_t { READER, WRITER, COMPUTE, PORT_READER, PORT_SENDER, COUNT };
}  // namespace kernel

// ---- worker compile-time args (reader / writer / compute share the prefix; agrn_worker_args.hpp) ----
constexpr uint32_t STAGE_MAX_LANES = 4;
constexpr uint32_t STAGE_MAX_NB = 16;
namespace worker_ct {
enum : uint32_t {
    R,
    WLT,
    K,
    N_GROUPS,
    ROWS_HI,
    BIG,
    CW_NOM,
    GRID_X,
    G,
    NSTATS,
    GATHER_TILES,
    IS_LN,
    HAS_GAMMA,
    HAS_BETA,
    GAMMA_IS_TILE,
    X_PAGE_BYTES,
    OUT_PAGE_BYTES,
    GAMMA_ELEM_BYTES,
    W_VALID_LAST,
    W_LOCAL,
    WT,
    IS_RU,
    X_IS_F32,
    OUT_ELEM_BYTES,
    N_PORTS,
    ASSEMBLE_SRC_MAX,
    GAMMA_PAGE_BYTES,
    GAMMA_SRC_PAGE_BYTES,
    X_SHARDED,
    LAST_CRT,
    OUT_IN_PLACE,
    PRE_COMBINE,
    ROW_CHUNK,
    ROWS_PER_OWNER,
    OWN_BANDS,
    XG_PRE,
    // own-entry staging block
    STAGE_ON,
    ST_L,
    ST_NB,
    ST_COLS,
    ST_ROW_STRIDE,
    ST_SLOT_STRIDE,
    ST_BY_ROW,
    ST_LANES,                                  // STAGE_MAX_LANES words: staged units per lane
    ST_UNIT_OFF = ST_LANES + STAGE_MAX_LANES,  // STAGE_MAX_NB words: per bank its first page in the lane walk
    ST_RP = ST_UNIT_OFF + STAGE_MAX_NB,        // pages per chunk (= run_pages)
    ST_NCH,
    ST_NACT,
    ST_TBL,  // common-arg index of the staging core table
    ST_CTR,  // L1 address of the port readiness counter (persistent global semaphore)
    OWN_PULL,
    ST_DIRECT,
    ST_DTBL,  // common-arg index of the direct table
    ST_DLIM,
    ST_ALL_DIRECT,
    ST_DSPLIT,
    COUNT  // reader / writer: TensorAccessorArgs of x (empty placeholder when sharded), dst, out, gamma, beta follow
};
}  // namespace worker_ct

// ---- worker common runtime args (identical vector on reader / writer / compute; agrn_worker_args.hpp CRT_*).
// The fixed slots, then: n_ports port linear indices, n_ports port NoC words, K inv_n bits, inv_wl bits,
// own_bands band addresses, [pre_combine: K member NoC words], [x_sharded: worker map words],
// [stage_on: n_active staging NoC words at ST_TBL], [st_direct: R * Wlt direct table at ST_DTBL],
// the stats-slot block (AGRN_STATS_SLOTS_IDX define), [gather_first: 4 * (G - 1) rectangle words, AGRN_GF_RECT_IDX].
namespace worker_common {
enum : uint32_t {
    X_ADDR,      // Buffer*: input
    DST_ADDR,    // Buffer*: output (aligned) / staging scratch (R_U)
    OUT_ADDR,    // Buffer*: output
    GAMMA_ADDR,  // Buffer*: gamma (null when absent)
    BETA_ADDR,   // Buffer*: beta (null when absent)
    EPS_BITS,
    INV_W_BITS,
    P,
    HUB_MASK,
    FWD_HUB,
    BWD_HUB,
    FAR_PORT,
    PORTS,                        // start of the variable part
    NUM_ADDRESS_SLOTS = EPS_BITS  // slots [0, NUM_ADDRESS_SLOTS) are tensor addresses
};
}  // namespace worker_common

// ---- port compile-time args (port reader / sender share them; agrn_port_common.hpp) ----
namespace port_ct {
enum : uint32_t {
    CB_CHUNKS,
    PAGE_BYTES,
    RUN_PAGES,
    GROUP,
    INC_EVERY,
    NB,
    ROWS_EFF,
    COLS_EFF,
    ROW_STRIDE,
    SLOT_STRIDE,
    FLAT_SLOT,
    WLT,
    K,
    N_GROUPS,
    ROWS_HI,
    BIG,
    CW_NOM,
    PAYLOAD_BYTES,
    SCATTER_RUNS,
    SHARD_W,
    LAST_CRT,
    READ_DEPTH,
    OWN_FROM_DST,
    CB_DESC,
    SPLIT_RUNS,
    OWN_BANDS,
    EAGER_PUSH,
    CB_STAGE,
    STAGE_ON,
    MERGE_RUNS,
    COUNT  // TensorAccessorArgs(dst) follow, then (gather_first) TensorAccessorArgs(input)
};
}  // namespace port_ct

// ---- port reader per-core runtime args ----
// gather_first (AGRN_GF) prefix, before the fixed slots: X_ADDR (Buffer*: input), N_RAW, N_RAW page ids,
// NOTIFY, and when NOTIFY: EXP, N_SL, 3 * N_SL multicast words. Its length is per core; the factory keeps it
// (gf_prefix_len) with the program, and every slot below is relative to it.
namespace port_reader_gf {
enum : uint32_t { X_ADDR, N_RAW, RAW_IDS };
}  // namespace port_reader_gf
namespace port_reader_rt {
enum : uint32_t {
    DST_ADDR,  // Buffer*: output / staging scratch
    FIRST_BANK,
    BANK_STRIDE,
    ARRIVAL_ADDR,
    EXPECT_IN,
    N_ACTIVE,
    NOTIFY_LANDED,
    N_ENTRIES,
    ENTRIES  // 3 * N_ENTRIES words, then the hub / stats / band / staging tail
};
}  // namespace port_reader_rt
// ---- port reader common runtime args: the n_active active-worker NoC words (x | y << 16), worker-index order ----
namespace port_reader_common {
enum : uint32_t { WORKER_NOC };
}  // namespace port_reader_common

// ---- port sender per-core runtime args ----
// gather_first prefix: N_RAW, 3 * N_RAW destination words, 4 notifier words; the slots below are relative to it.
// The fabric connection's runtime args are appended last.
namespace port_sender_rt {
enum : uint32_t {
    DST_ADDR,  // Buffer*: output / staging scratch
    FIRST_BANK,
    BANK_STRIDE,
    ARRIVAL_ADDR,
    READY_ADDR,
    SEND_READY,
    READY_XY,
    PEER_XY,
    DST_MESH_ID,
    DST_CHIP_ID,
    HAS_CONN,
    IS_HUB,
    SLOT_BYTES,
    STATS_ARRIVED_ADDR,
    STATS_EXPECT_IN,
    N_ACTIVE,
    STATS_FAR_ADDR,
    STATS_EXPECT_FAR,
    FAR_READY_ADDR,
    STATS_PKT,
    N_FAR_READIES,
    FAR_READIES  // 2 * N_FAR_READIES words, then N_STATS + 4 * N_STATS, N_ENTRIES + 2 * N_ENTRIES, 3 far words
};
}  // namespace port_sender_rt
constexpr uint32_t PORT_SENDER_GF_NOTIFIER_WORDS = 4;

}  // namespace agrn_args
