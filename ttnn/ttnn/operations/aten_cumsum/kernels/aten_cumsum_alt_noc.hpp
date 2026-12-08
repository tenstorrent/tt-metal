// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_cumsum — the whole-tile row split's both-NoC block assignment (Refinement 8), shared by the reader, the writer
// and compute so the three walks agree on it.
//
// The row split reads its chunks before the exchange and writes them after it, so in each phase one DM RISC's NoC is
// idle. Block b of a chunk (b = 0, 1, ... in walk order) moves on the OTHER DM RISC's NoC iff alt_noc_block(period, b):
//   reads  (period = alt_read_period):  the writer (BRISC, NoC1) reads it into cb_input_alt instead of the reader
//                                       (NCRISC, NoC0) into cb_input_tiles;
//   writes (period = alt_write_period): the reader (NCRISC, NoC0) writes it from cb_output_alt instead of the writer
//                                       (BRISC, NoC1) from cb_output_tiles.
// Each CB keeps one producer and one consumer, and each RISC stays on its own NoC (dedicated NoC mode). period 0 = no
// block (every block on its default RISC: the Refinement 3 dataflow); 2 = every other block; 3 = every third.

#pragma once

#include <cstdint>

constexpr bool alt_noc_block(uint32_t period, uint32_t block_index) {
    return period != 0 && block_index % period == period - 1;
}
