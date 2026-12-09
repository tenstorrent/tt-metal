// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_where — the walk over the output's tile index space and the per-core block schedule, shared by the reader,
// the compute kernel and the writer (one definition of every kernel-side constant and block derivation).
//
// The output is tensor_mat x tensor_ht x tensor_wt tiles. The host linearizes those three axes into one walk in
// `walk_order` (CT) and hands each core the walk coordinates (m, h, w) of its first position (RT). Reader and writer
// advance the SAME odometer from the SAME start, so their page ids agree with no per-tile division on the RISC-V.
// Values must match aten_where_program_descriptor.py.

#pragma once

#include <cstdint>

#include "aten_where_args.hpp"

namespace aten_where {

// Walk orders, operand modes (MODE_*), compute paths (PATH_*), DEST_SLOTS_PER_TILE and ELEM_READ_BYTES are defined
// once in aten_where_args.hpp, shared with the host program factory.

// A one-element tensor: one 64-B page per core, pushed once by the writer, read once by compute.
constexpr bool is_element(uint32_t mode) { return mode == MODE_ELEMENT; }
// A number has no CB at all (Perf 1: aten_where_select_sfpu.h number_select).
constexpr bool is_number(uint32_t mode) { return mode == MODE_NUMBER; }
// A value compute holds as one SFPU-register word: a number or a one-element tensor.
constexpr bool is_word(uint32_t mode) { return is_number(mode) || is_element(mode); }
// Operands that hand compute one page per output tile (stream / broadcast / split stream).
constexpr bool has_tile_stream(uint32_t mode) { return !is_word(mode); }
// Broadcast modes: fetch-once-per-block (one DRAM read per distinct operand tile of a block, local copies after).
constexpr bool is_bcast(uint32_t mode) { return mode >= MODE_BCAST_BATCH && mode <= MODE_BCAST_SCALAR; }
// Does an operand of this mode index the output's tile rows / tile columns (else it uses its tile 0 along that axis)?
constexpr bool spans_h(uint32_t mode) { return mode == MODE_BCAST_BATCH || mode == MODE_BCAST_COL; }
constexpr bool spans_w(uint32_t mode) { return mode == MODE_BCAST_BATCH || mode == MODE_BCAST_ROW; }

// A 32-bit DEST iff any operand is a 32-bit word (the host sets fp32_dest_acc_en from the same rule).
constexpr bool path_dest32(uint32_t path) { return path != PATH_V16_C16; }

// Reads tagged with a push group's transaction id per output tile: one per tile-streaming operand (a stream page read,
// or the local copy of a broadcast tile into a later slot; a broadcast tile's own DRAM read carries the broadcast id).
// push_tiles * group_reads_per_tile must fit the per-id counter (the host derives the same bound from the same modes).
template <uint32_t ModeCond, uint32_t ModeA, uint32_t ModeB>
constexpr uint32_t group_reads_per_tile() {
    return (has_tile_stream(ModeCond) ? 1u : 0u) + (has_tile_stream(ModeA) ? 1u : 0u) +
           (has_tile_stream(ModeB) ? 1u : 0u);
}

// Push-group transaction ids (catalog `trid_double_issue`): push group g of a block tags its reads with
// 1 + g % GROUP_TRIDS (0 = untagged), on whichever NoC issues them. The reader keeps the last id
// (NOC_MAX_TRANSACTION_ID) for its batch reads, and, in a program with a row / col / scalar operand, 4 more for those
// heads (aten_where_reader.cpp head_trid: its push groups then wrap at GROUP_TRIDS - 4). Each NoC has its own per-id
// counters, so the reader's NoC0 ids and the writer's NoC1 ids (split reader) never meet. The writer's last id
// (NOC_MAX_TRANSACTION_ID) tags its one-element reads.
constexpr uint32_t GROUP_TRIDS = NOC_MAX_TRANSACTION_ID - 1;
inline uint32_t group_trid(uint32_t g) { return 1 + g % GROUP_TRIDS; }

template <uint32_t WalkOrder, uint32_t TensorMat, uint32_t TensorHt, uint32_t TensorWt>
struct WalkOdometer {
    static_assert(
        WalkOrder == WALK_W_INNER || WalkOrder == WALK_H_INNER || WalkOrder == WALK_MAT_INNER, "unknown walk_order");

    uint32_t m;
    uint32_t h;
    uint32_t w;

    // Output page id (TILE layout, interleaved, pages in (m, h, w) row-major order).
    uint32_t page_id() const { return (m * TensorHt + h) * TensorWt + w; }

    // Step to the next walk position. Returns true when m stepped (by one, or wrapped back to 0), so a caller that maps
    // m onto operand leading dims can step its own odometer in lockstep.
    bool advance() {
        if constexpr (WalkOrder == WALK_W_INNER) {
            if (++w == TensorWt) {
                w = 0;
                if (++h == TensorHt) {
                    h = 0;
                    ++m;
                    return true;
                }
            }
            return false;
        } else if constexpr (WalkOrder == WALK_H_INNER) {
            if (++h == TensorHt) {
                h = 0;
                if (++w == TensorWt) {
                    w = 0;
                    ++m;
                    return true;
                }
            }
            return false;
        } else {
            if (++m == TensorMat) {
                m = 0;
                if (++w == TensorWt) {
                    w = 0;
                    ++h;
                }
            }
            return true;
        }
    }
};

// Blocks in a core's range of `core_tiles` walk positions (the last one may be ragged).
inline uint32_t num_blocks(uint32_t core_tiles, uint32_t block_tiles) {
    return (core_tiles + block_tiles - 1) / block_tiles;
}

// Extent of block `block_idx` of a core's range: block_tiles, or the ragged remainder for the final block.
inline uint32_t block_extent(uint32_t block_idx, uint32_t num_blocks, uint32_t core_tiles, uint32_t block_tiles) {
    return (block_idx + 1 == num_blocks) ? core_tiles - block_idx * block_tiles : block_tiles;
}

}  // namespace aten_where
