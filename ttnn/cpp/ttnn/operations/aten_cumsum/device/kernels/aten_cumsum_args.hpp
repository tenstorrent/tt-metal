// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, kernel indices and argument slots of the aten_cumsum kernels. The host (program factory) and
// the kernels index every slot through these names.
//
// Two programs share these names:
//   * the stream program (aten_cumsum_reader / _writer / _compute): regimes stream_rows, stream_columns,
//     stream_outer and row_split_exchange (with its row0_compact and both-NoC variants);
//   * the outer-slab program (aten_cumsum_outer_slab_reader / _writer / _compute): regime stream_outer_slab.
// Both push their kernels in the order of `kernel`.
namespace aten_cumsum {

namespace kernel {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel

// Dense from 0, the generic op's values. CB_OUTER_CARRY (outer-slab program) shares id 2 with CARRY_HI (stream
// program): the two never sit in one program.
namespace cb {
constexpr uint32_t INPUT_TILES = 0;
constexpr uint32_t OUTPUT_TILES = 1;
constexpr uint32_t CARRY_HI = 2;
constexpr uint32_t CARRY_LO = 3;
constexpr uint32_t LOCAL_PREFIX = 4;
constexpr uint32_t STATE_BAND = 5;
constexpr uint32_t TOTALS_GATHER = 6;
constexpr uint32_t LANE_OFFSETS = 7;
constexpr uint32_t ZERO_PAGE = 8;
constexpr uint32_t IDENTITY_ROW = 9;
constexpr uint32_t INPUT_ALT = 10;
constexpr uint32_t OUTPUT_ALT = 11;
constexpr uint32_t OUTER_CARRY = 2;
constexpr uint32_t HIGHEST = OUTPUT_ALT;
}  // namespace cb

// Compute CT arg `regime` (the compute kernel's kRegime* constants).
namespace regime {
constexpr uint32_t ROWS = 0;
constexpr uint32_t COLUMNS = 1;
constexpr uint32_t OUTER = 2;
constexpr uint32_t ROW_SPLIT = 3;
}  // namespace regime

// Compute CT arg `narrow` (the compute kernels' kNarrow* constants).
namespace narrow {
constexpr uint32_t NONE = 0;
constexpr uint32_t INT16 = 1;
constexpr uint32_t INT8 = 2;
constexpr uint32_t UINT8 = 3;
}  // namespace narrow

// The Mcast prefix of the row split's band exchange (reader only).
constexpr const char* BANDS_MCAST_PREFIX = "bands_mcast";

// =====================================================================================================
// Stream program
// =====================================================================================================

// Reader / writer leading compile-time args (same layout on both), then TensorAccessorArgs (x on the reader,
// out on the writer) at COUNT.
namespace dm_ct {
enum : uint32_t { CB, PAGE_SIZE, UNIT_STRIDE, SCAN_TILES, BLOCK_UNITS, BLOCK_SCAN, STEP_MAJOR, COUNT };
}  // namespace dm_ct

// Reader, row split: right after x's accessor args.
namespace reader_exchange_ct {
enum : uint32_t { CB_STATE_BAND, CB_TOTALS_GATHER, SEM_BANDS_ARRIVED, NUM_BANDS, BAND_BYTES, COUNT };
}  // namespace reader_exchange_ct

// Reader, row0_compact: after the exchange block; then TensorAccessorArgs(out) at COUNT.
namespace reader_compact_ct {
enum : uint32_t {
    SLOT_FILL_BITS,
    CB_IDENTITY_ROW,
    SEM_RESERVED,
    SEM_LANDED,
    SEM_EXCH_DONE,
    CB_OUTPUT_TILES,
    OUT_PAGE_SIZE,
    W_TAIL,
    CB_ZERO_PAGE,
    COUNT
};
}  // namespace reader_compact_ct

// Reader, both-NoC dataflow: after the exchange block; then TensorAccessorArgs(out) at COUNT.
namespace reader_alt_ct {
enum : uint32_t { ALT_READ_PERIOD, ALT_WRITE_PERIOD, CB_OUTPUT_ALT, OUT_PAGE_SIZE, COUNT };
}  // namespace reader_alt_ct

// Writer, row0_compact: right after out's accessor args; then TensorAccessorArgs(x) at COUNT.
namespace writer_compact_ct {
enum : uint32_t {
    CB_ZERO_PAGE,
    SEM_RESERVED,
    SEM_LANDED,
    SEM_EXCH_DONE,
    CB_INPUT_TILES,
    CB_DEPTH_BLOCKS,
    PAD_AFTER_EXCHANGE,
    COUNT
};
}  // namespace writer_compact_ct

// Writer, both-NoC dataflow: right after out's accessor args; then TensorAccessorArgs(x) at COUNT.
namespace writer_alt_ct {
enum : uint32_t { ALT_READ_PERIOD, ALT_WRITE_PERIOD, CB_INPUT_ALT, IN_PAGE_SIZE, COUNT };
}  // namespace writer_alt_ct

// Compute compile-time args.
namespace compute_ct {
enum : uint32_t {
    CB_IN,
    CB_OUT,
    BLOCK_UNITS,
    BLOCK_SCAN,
    W_TAIL,
    H_TAIL,
    REGIME,
    CB_CARRY_HI,
    CB_CARRY_LO,
    CB_LOCAL_PREFIX,
    CB_STATE_BAND,
    CB_TOTALS_GATHER,
    BANDS_PER_TILE,
    X_VIA_SRCA,
    ROUND_INPUT,
    ROUND_OUTPUT,
    INT_SCAN,
    X_INT_TO_FLOAT,
    X_FLOAT_TO_INT,
    NARROW,
    ROW0_COMPACT_ON,  // not ROW0_COMPACT: the DM kernels' -DROW0_COMPACT=1 would replace it in their includes
    CB_LANE_OFFSETS,
    OP_PROD,
    CB_INPUT_ALT,
    ALT_READ_PERIOD,
    CB_OUTPUT_ALT,
    ALT_WRITE_PERIOD,
    COUNT
};
}  // namespace compute_ct

// Reader common runtime args (the same on every core): x's address; the row split (both-NoC and row0_compact
// dataflows, where the reader also writes result rows / blocks) appends the output's.
namespace reader_common {
enum : uint32_t { X_ADDR, BASE_COUNT, OUT_ADDR = BASE_COUNT, ROW_SPLIT_COUNT };
}  // namespace reader_common

// Writer common runtime args: the output's address; the row split (where the writer also reads x) appends x's.
namespace writer_common {
enum : uint32_t { OUT_ADDR, BASE_COUNT, X_ADDR = BASE_COUNT, ROW_SPLIT_COUNT };
}  // namespace writer_common

// Reader per-core runtime args. BASE_COUNT on every regime; the row split appends the EXCHANGE block; row0_compact
// then the reader's padding run.
namespace reader_rt {
enum : uint32_t {
    START_UNIT,
    CORE_UNITS,
    START_S,
    CORE_S,
    BASE_COUNT,
    CHUNK_INDEX = BASE_COUNT,
    GATHER_TILES,
    EXPORTS_BAND,  // the root's NoC coordinates are the band multicast's sender (bands_mcast.sender_x / sender_y)
    EXCHANGE_COUNT,
    PAD_FIRST = EXCHANGE_COUNT,  // compact only: the reader's padding run
    PAD_STRIDE,
    PAD_COUNT,
    COMPACT_COUNT
};
}  // namespace reader_rt

// Writer per-core runtime args. BASE_COUNT on every regime; row0_compact appends the writer's padding run.
namespace writer_rt {
enum : uint32_t {
    START_UNIT,
    CORE_UNITS,
    START_S,
    CORE_S,
    BASE_COUNT,
    PAD_FIRST = BASE_COUNT,  // compact only
    PAD_STRIDE,
    PAD_COUNT,
    COMPACT_COUNT
};
}  // namespace writer_rt

// Compute per-core runtime args, line regimes (rows, columns, row split); the row split appends the exchange.
namespace compute_rt {
enum : uint32_t {
    CORE_UNITS,
    CORE_S,
    S_EDGE_POS,
    UNIT_PHASE0,
    BASE_COUNT,
    CHUNK_INDEX = BASE_COUNT,
    GATHER_TILES,
    EXPORTS_BAND,
    ROW_SPLIT_COUNT
};
}  // namespace compute_rt

// Compute common runtime args, line regimes: the period of the unit edge (rows of tiles per matrix for rows, tiles
// per row of tiles for columns).
namespace compute_common {
enum : uint32_t { UNIT_PERIOD, COUNT };
}  // namespace compute_common

// Compute per-core runtime args, stream_outer.
namespace compute_outer_rt {
enum : uint32_t { CORE_UNITS, FIRST_MATRIX_TILE, COUNT };
}  // namespace compute_outer_rt

// Compute common runtime args, stream_outer.
namespace compute_outer_common {
enum : uint32_t { SCAN_TILES, W_TILES, H_TILES, COUNT };
}  // namespace compute_outer_common

// compute RT S_EDGE_POS sentinel: x's last scan tile is not in this core's range.
constexpr uint32_t NO_EDGE = 0xFFFFFFFFu;

// =====================================================================================================
// Outer-slab program
// =====================================================================================================

// Reader / writer compile-time args; TensorAccessorArgs (x / out) at COUNT.
namespace slab_dm_ct {
enum : uint32_t { CB, PAGE_SIZE, INNER, D, T, UPW, CARRY, WSTEPS, BLOCK_TILES, R, COUNT };
}  // namespace slab_dm_ct

namespace slab_compute_ct {
enum : uint32_t {
    CB_IN,
    CB_OUT,
    CB_CARRY,
    D,
    T,
    UPW,
    CARRY,
    WSTEPS,
    BLOCK_TILES,
    HAS_EDGES,
    X_VIA_SRCA,
    ROUND_INPUT,
    ROUND_OUTPUT,
    INT_SCAN,
    X_INT_TO_FLOAT,
    X_FLOAT_TO_INT,
    NARROW,
    OP_PROD,
    PACK_DIFFERS,
    R,
    COUNT
};
}  // namespace slab_compute_ct

// Reader common args: x's address, the unit order. Writer: out's address, the unit order.
namespace slab_dm_common {
enum : uint32_t { ADDR, ORDER, COUNT };
}  // namespace slab_dm_common

// Reader / writer per-core args.
namespace slab_dm_rt {
enum : uint32_t { START_UNIT, N_UNITS, COUNT };
}  // namespace slab_dm_rt

namespace slab_compute_common {
enum : uint32_t { W_TILES, H_TILES, W_TAIL, H_TAIL, ORDER, COUNT };
}  // namespace slab_compute_common

namespace slab_compute_rt {
enum : uint32_t { N_UNITS, START_UNIT, COUNT };
}  // namespace slab_compute_rt

}  // namespace aten_cumsum
