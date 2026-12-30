// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, semaphores and argument slots of the matmul_reduce_scatter kernels, shared by the kernels and the
// program factory. Two programs: the piece path (kernels/matmul_reduce_scatter_{reader,writer,compute,port_sender})
// and the strip path (kernels/strip/*). Values are the generic op's.
namespace matmul_reduce_scatter {

// ===================================================================================== piece path
namespace cb {
constexpr uint32_t PORT_STAGE = 0;  // reserved id (push staging needs no CB); kept so the ids stay as they were
constexpr uint32_t SHARED_RES = 1;  // shared operand K-prefix, resident (A on sd -1, W on sd -2)
constexpr uint32_t SHARED_STR = 2;  // shared operand K-suffix windows (only when res_kt < Kt)
constexpr uint32_t STREAM = 3;      // streamed operand windows
constexpr uint32_t PARTIAL = 4;     // fp32 partials (partial_slots x P)
constexpr uint32_t LAND = 5;        // landed bf16 partials (matmul + port cores with L1 landing)
constexpr uint32_t FINISHED = 6;    // finished bf16 pieces (matmul + port cores)
constexpr uint32_t SPILL = 7;       // DEST save / restore (UnpackToDestFp32), only with dr_spill
constexpr uint32_t MAX_ID = SPILL;
}  // namespace cb

// Program-local semaphores on the matmul cores: SEM_FIN_ACK0 + direction. They are the first two semaphores the
// descriptor pushes (ids from find_available_semaphore_id, which then returns 0 and 1: the kernels read the id through
// the named compile-time arg "sem_ack0"); the multicasts' semaphores follow.
namespace sem {
constexpr uint32_t FIN_ACK_COUNT = 2;
}  // namespace sem

// Matmul-core reader (NCRISC). Positional compile-time args: TensorAccessorArgs(stream operand), then
// TensorAccessorArgs(scratch, or the null placeholder). Named compile-time args as in the kernel.
namespace reader_common {
enum : uint32_t { STREAM_ADDR, SCRATCH_ADDR, TABLE, COUNT_FIXED = TABLE };  // TABLE: piece table + chunk table follow
}  // namespace reader_common
namespace reader_rt {
// LANDED0 / LANDED1: this core's arrival counter of stream 0 / 1 (global semaphore addresses, per-mesh state)
enum : uint32_t { I_R, I_C, LINK, K_GLOBAL, LANDED0, LANDED1, COUNT };
}  // namespace reader_rt

// Matmul-core writer (BRISC). Positional compile-time args: TensorAccessorArgs(shared operand), (out), (out hi; the
// output itself without a split).
namespace writer_common {
enum : uint32_t { SHARED_ADDR, OUT_ADDR, MAILBOX_ADDR, OUT_HI_ADDR, TABLE, COUNT_FIXED = TABLE };
}  // namespace writer_common
namespace writer_rt {
// per direction d: [MAILBOX_OFF, PORT_XY (x | y << 16), PUSH_WORD (i | n_c << 8 | R << 16)] at DIR0 + 3 d
enum : uint32_t { I_R, I_C, DIR0, WORDS_PER_DIR = 3, OTHER_OK = DIR0 + (2 * WORDS_PER_DIR), COUNT };
}  // namespace writer_rt

// Matmul-core compute. Common args: the piece table + chunk table from slot TABLE (0).
namespace compute_common {
enum : uint32_t { TABLE, COUNT_FIXED = TABLE };
}  // namespace compute_common
namespace compute_rt {
enum : uint32_t { I_R, I_C, COUNT };
}  // namespace compute_rt

// Port sender (BRISC). Positional compile-time args: TensorAccessorArgs(scratch, or the null placeholder).
namespace port_common {
enum : uint32_t { SCRATCH_ADDR, READY_ADDR, MAILBOX_ADDR, COUNT };
}  // namespace port_common
namespace port_rt {
// Fixed slots, then from CORES: per core 2 words, per unit 3 words, per unit 1 slot word, the ring word
// (d | R << 8), then the fabric connection args.
enum : uint32_t {
    SEND_READY,
    READY_X,
    READY_Y,
    DST_MESH_ID,
    DST_CHIP_ID,
    N_CORES,
    N_UNITS,
    HALF_WORD0,
    HALF_WORD1,
    CORE_CTR,
    CORES,
    WORDS_PER_CORE = 2,
    WORDS_PER_UNIT = 3,
};
}  // namespace port_rt

// Piece-table words (matmul_reduce_scatter_common.hpp decodes them): two words per piece.
namespace piece_word {
constexpr uint32_t WORDS_PER_PIECE = 2;
constexpr uint32_t ACT_STORE = 2;
}  // namespace piece_word

// Port mailbox (per-mesh L1 tensor on the port cells) and fabric packing constants.
constexpr uint32_t MAILBOX_STRIDE = 16;   // bytes per source core in a port's mailbox
constexpr uint32_t MAX_PORT_CORES = 64;   // mailbox slots per port
constexpr uint32_t PAIR_WORD_BYTES = 16;  // packed port packets: one counter word per core

// ===================================================================================== strip path
namespace strip_cb {
constexpr uint32_t ACT_BAND = 0;
constexpr uint32_t WEIGHT_BLOCK = 1;
constexpr uint32_t OWN_STRIP = 2;
constexpr uint32_t LANDED_STRIP =
    3;  // the ports' first buffer (its start = PARTIAL_OUT's); L1 landing: a call's landed strips
constexpr uint32_t PASS_STRIP = 4;
constexpr uint32_t PARTIAL_OUT = 16;  // the matmul cores' first buffer, read by the ports at LANDED_STRIP's start
constexpr uint32_t SUM_STRIP = 17;
constexpr uint32_t MM_INTERM = 24;  // only when KB < Kt
constexpr uint32_t MAX_ID = MM_INTERM;
}  // namespace strip_cb

// Kernel order of the strip program (fixed).
namespace strip_kernel {
enum : uint32_t {
    MM_READER,
    MM_WRITER,
    MM_COMPUTE,
    PORT_READER,
    PORT_COMPUTE,
    FINAL_COMPUTE,
    PORT_WRITER,
    FINAL_WRITER,
    COUNT
};
}  // namespace strip_kernel

// Matmul reader (strip/reader, !MRS_PORT): positional compile-time args, TensorAccessorArgs(A) at COUNT.
namespace strip_mm_reader_ct {
enum : uint32_t {
    CB_ACT_BAND,
    CB_PARTIAL_OUT,
    M_BAND,
    KT,
    KB,
    FINAL_FIRST_IDX,
    UNIT_TILES,
    MM_COLS,
    HT,
    NUM_LINKS,
    NUM_BANKS,
    COUNT
};
}  // namespace strip_mm_reader_ct
namespace strip_mm_reader_common {
enum : uint32_t { A_ADDR, FLAG_ADDR, COUNT };
}  // namespace strip_mm_reader_common
namespace strip_mm_reader_rt {
// TARGETS: 4 x num_links (x, y) pairs: ports (d * L + l), then final cores
enum : uint32_t { BAND_ROW0, ROUNDS, COL_J, FLAG_SLOT, TARGETS };
}  // namespace strip_mm_reader_rt

// Matmul writer (strip/writer, !MRS_PORT): TensorAccessorArgs(W) at COUNT.
namespace strip_mm_writer_ct {
enum : uint32_t {
    CB_WEIGHT_BLOCK,
    KT,
    KB,
    NT,
    HT,
    BT,
    G,
    MM_COLS,
    NUM_BANKS,
    W_HALF,
    W_DEPTH,
    CB_ACT_BAND,
    BAND_TILES,
    COUNT
};
}  // namespace strip_mm_writer_ct
namespace strip_mm_writer_common {
enum : uint32_t { W_ADDR, COUNT };
}  // namespace strip_mm_writer_common
namespace strip_mm_writer_rt {
enum : uint32_t { S, COL_J, ROUNDS, COUNT };
}  // namespace strip_mm_writer_rt

// Matmul compute (strip/compute, !MRS_PORT).
namespace strip_mm_compute_ct {
enum : uint32_t { CB_ACT_BAND, CB_WEIGHT_BLOCK, CB_PARTIAL_OUT, CB_MM_INTERM, M_BAND, COL_UNIT, KB, KT, COUNT };
}  // namespace strip_mm_compute_ct
namespace strip_compute_rt {
enum : uint32_t { COUNT_ARG, COUNT };  // rounds (matmul) / strips (port, final)
}  // namespace strip_compute_rt

// Port / final compute (strip/compute, MRS_PORT).
namespace strip_port_compute_ct {
enum : uint32_t { CB_OWN_STRIP, CB_LANDED_STRIP, CB_SUM_STRIP, STRIP_TILES, COUNT };
}  // namespace strip_port_compute_ct

// Port reader (strip/reader, MRS_PORT) on ports and final cores: TensorAccessorArgs(landing) at COUNT.
namespace strip_port_reader_ct {
enum : uint32_t {
    CB_OWN_STRIP,
    CB_LANDED_STRIP,
    CB_PASS_STRIP,
    STRIP_TILES,
    UNIT_TILES,
    MM_ROWS,
    MM_COLS,
    HT,
    G,
    PACKETS_PER_STRIP,
    PACKET_TILES,
    INC_EVERY,
    LAND_PAGE_BYTES,
    NUM_LINKS,
    NUM_FLAGS,
    COUNT
};
}  // namespace strip_port_reader_ct
namespace strip_port_reader_common {
enum : uint32_t { FLAG_ADDR, ARRIVAL_ADDR, LANDING_ADDR, COUNT };  // LANDING_ADDR: DRAM landing only, else 0
}  // namespace strip_port_reader_common
namespace strip_port_reader_rt {
// MM_XY: mm_cols virtual x, then mm_rows virtual y
enum : uint32_t { LAND_BASE, D, L, T_FIRST, T_END, STREAM_BASE, MM_XY };
}  // namespace strip_port_reader_rt

// Port writer (strip/writer, MRS_PORT, !MRS_FINAL): TensorAccessorArgs(landing) at COUNT. Per-core args, then the
// fabric connection args.
namespace strip_port_writer_ct {
enum : uint32_t {
    CB_PASS_STRIP,
    CB_SUM_STRIP,
    STRIP_TILES,
    HT,
    G,
    PACKETS_PER_STRIP,
    PACKET_TILES,
    INC_EVERY,
    LAND_PAGE_BYTES,
    NUM_FLAGS,
    NUM_LINKS,
    COUNT
};
}  // namespace strip_port_writer_ct
namespace strip_port_writer_common {
enum : uint32_t { LANDING_ADDR, COUNT };  // DRAM landing only, else 0
}  // namespace strip_port_writer_common
namespace strip_port_writer_rt {
enum : uint32_t {
    ARRIVAL_ADDR,
    READY_ADDR,
    FLAG_ADDR,
    LAND_BASE,
    DOWN_X,
    DOWN_Y,
    READY_X,
    READY_Y,
    FIN_X,
    FIN_Y,
    DST_MESH_ID,
    DST_CHIP_ID,
    FABRIC
};
}  // namespace strip_port_writer_rt

// Final writer (strip/writer, MRS_FINAL): TensorAccessorArgs(output) at COUNT.
namespace strip_final_writer_ct {
enum : uint32_t { CB_SUM_STRIP, STRIP_TILES, HT, INC_EVERY, OUT_ROW_TILES, NUM_FLAGS, NUM_LINKS, COUNT };
}  // namespace strip_final_writer_ct
namespace strip_final_writer_common {
enum : uint32_t { OUT_ADDR, ARRIVAL_ADDR, FLAG_ADDR, COUNT };
}  // namespace strip_final_writer_common
namespace strip_final_writer_rt {
enum : uint32_t { OUT_ROW0, OUT_COL0, COL_REVERSED, L, COUNT };
}  // namespace strip_final_writer_rt

}  // namespace matmul_reduce_scatter
