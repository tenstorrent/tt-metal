// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared layout of the Hy4 decode MoE program (fused/moe/program.py).
//
// The "meta page" is one CB page at the same L1 address on every worker core of the chip. The hub core fills it and
// multicasts it before it releases the cores (program semaphore SEM_GO):
//   0     uint16 U, uint16 ids[U]          the union of the rows' picked experts (local expert ids of this chip)
//   252   uint16 n_plain                   the last n_plain slots are plain SwiGLU (no clamp): the shared expert, the
//                                          dense FFN's slices
//   256   bf16 w[ROWS][64]                 row r's routing weight of union slot i (0 when the row did not pick it)
//   1280  uint32 ctr_act[64]               per union slot: activation tiles delivered (multicast increments)
//   1536  uint32 ctr_part[512]             per unit (slot * P + pair): gate|up partial sums delivered to its finisher
// The counters travel as zeros in the same multicast, so they are zero on every core before any increment can land.

#pragma once

#include <stdint.h>

#ifndef ROWS
#define ROWS 8
#endif
// Spins of a bounded wait on another core (about 20 ns each); a core that times out reports and carries on with
// what it has, so the program always ends.
#ifndef HY4_SPIN_LIMIT
#define HY4_SPIN_LIMIT 40000000u
#endif

namespace hy4moe {

constexpr uint32_t SEM_GO = 0;     // hub -> every core: x and the meta page are in place
constexpr uint32_t SEM_LOCAL = 1;  // BRISC -> NCRISC of the same core: the control words are valid
constexpr uint32_t SEM_X = 2;       // hub -> every core: x is in place (the router cores start on it)
constexpr uint32_t SEM_SCORES = 3;  // router cores -> hub: score tiles delivered

constexpr uint32_t META_IDS = 2;
constexpr uint32_t META_N_PLAIN = 252;
constexpr uint32_t META_W = 256;
constexpr uint32_t META_CTR_ACT = 1280;
constexpr uint32_t META_CTR_PART = 1536;
constexpr uint32_t META_IN_BYTES = 1280;
constexpr uint32_t META_BYTES = 3584;    // multicast by the hub
constexpr uint32_t META_SCRATCH = 3584;  // 64 bytes of core-local scratch behind it (page = META_PAGE_BYTES)
constexpr uint32_t META_PAGE_BYTES = 3648;
constexpr uint32_t MAX_SLOTS = 64;
constexpr uint32_t MAX_UNITS = 512;

constexpr uint32_t ROW_TILE_BYTES = 64 * ROWS;    // one [ROWS, 32] BF16 tile
constexpr uint32_t ROW_TILE_BYTES_F32 = 128 * ROWS;

// status words (uint32 each) in the hub's status tensor: [0] = runs, [role] = last timeout (noc x << 24 | y << 16 | code)
constexpr uint32_t ST_RUNS = 0;
constexpr uint32_t ST_GATE_UP = 1;
constexpr uint32_t ST_FINISH = 2;
constexpr uint32_t ST_DOWN = 3;
constexpr uint32_t ST_ROUTER = 4;

}  // namespace hy4moe
