// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The hand-off between an expert backend's y writers and the combine (routed_experts_combine): the args the combine
// gives each writer, the writer's words, and the hand-off table's rows. Shared by the host (combine_program.cpp,
// expert_backend.hpp) and the writers' kernels (flat_routed_expert y_row_major.hpp, combine_done.hpp), so every backend
// reads one definition. Plain constexpr only (no includes beyond <cstdint>).
//
// The contract a backend's y writers keep:
//  * Rows. A destination (a combine port's injection ring or an accumulator's local ring) numbers the rows it gets in
//    the order the writers produce them: every writer walks the same schedule, so they agree on that order.
//  * Slots. A destination grants slots (cumulative grants in the writer's words, less the grants of earlier calls); a
//    writer writes a row into its destination's next slot only once that slot is granted.
//  * Landed. A writer adds the rows it has landed at a destination (+1 a row, once the row's writes are acknowledged)
//    to its own landed counter there (the destination's landed array, indexed by writer). A destination takes a row
//    once every writer's counter covers it.
//  * Trailer. Each row is written with a 32 B trailer (combine_formats.hpp) after its W bf16 values; the writers take
//    turns on the trailers (row r: writer r % trailer writers).
//  * Counts. Once local expert e's rows have all landed, every writer adds 1 to counts[e] on the collector (the
//    report block below), cumulative across calls; the collector waits for calls x writers.
//  * Zero gate. Each call, before any grant can arrive, every writer zeroes its words and counts in on the combine's
//    zero gate (the gate's word 2).
// Limits: at most kMaxDestinations destinations, and at most combine_formats::kMaxWriters writers (a landed array).
//
// Per-writer rings (the backend's writer_ring_slots Q > 0): each writer writes whole rows, in any order, into its own
// ring at each destination: slot (writer index x Q + rows issued there mod Q) from the destination's first slot. A
// destination grants Q slots a writer at the start, then one a row it takes; the writer writes a row, waits for its
// writes' acks, then writes its trailer (flags set): a row is taken once its trailer's flags read set. No landed
// counters, no counts[e]; any number of writers.
#pragma once

#include <cstdint>

namespace combine_handoff {

// ---- a y writer's report block (its per-core args, after its writer index): the collector's counts
constexpr uint32_t kReportCollectorX = 0;  // the collector's noc x
constexpr uint32_t kReportCollectorY = 1;  // ... noc y
constexpr uint32_t kReportCounts = 2;      // its counts array's L1 address (counts[e] at + 4 e)
constexpr uint32_t kReportArgs = 4;        // (arg 3 unused)

// ---- then the L1 hand-off args (kL1Args at most)
constexpr uint32_t kArgDestinations = 0;      // destinations (0: nothing to hand off, the backend without y)
constexpr uint32_t kArgSlotStride = 1;        // bytes between a destination's slots
constexpr uint32_t kArgTable = 2;             // the row table's address (DRAM)
constexpr uint32_t kArgWords = 3;             // this core's words (layout below)
constexpr uint32_t kArgTrailerWriters = 4;    // the writers taking turns on the trailers (host: the y writer count)
constexpr uint32_t kArgZeroGateXY = 5;        // the combine's zero gate core: noc x | noc y << 16
constexpr uint32_t kArgZeroGateWords = 6;     // its words' address (combine_zero_gate.hpp)
constexpr uint32_t kArgZeroBytes = 7;         // bytes of this core's words to zero each call (0: none)
constexpr uint32_t kArgFirstDestination = 8;  // then per destination:
constexpr uint32_t kDestinationArgs = 5;      // noc x, noc y, first slot address, slots, landed counter array address
constexpr uint32_t kMaxDestinations = 32;
constexpr uint32_t kL1Args = kArgFirstDestination + kDestinationArgs * kMaxDestinations;

// ---- this core's words: grants received (cumulative), grants of earlier calls, the row table page, the trailers in
// flight
constexpr uint32_t kWordsGrantsBefore = kMaxDestinations;  // (uint32 index)
constexpr uint32_t kWordsTablePageBytes = 256;             // (byte offset of the cached table page)
constexpr uint32_t kTablePageBytes = 256;                  // a 32-row tile's table page: 2 words a row
constexpr uint32_t kWordsTrailerStageBytes = 512;  // (byte offset of the staged trailers: a unit's 32 rows each)

// ---- the hand-off table: per 32-row tile one kTablePageBytes page, per row word 0 the destination (bits 0-7) and the
// row's gate weight (bf16 bits, bits 16-31), word 1 the row's header word (combine_formats.hpp)
constexpr uint32_t table_destination(uint32_t word) { return word & 0xFFu; }
constexpr uint32_t table_weight_bits(uint32_t word) { return word >> 16; }

}  // namespace combine_handoff
