// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The out-projection + reduce-scatter P3 phases' CB indices per role (P3 family "outrs": 29-31; p3_outrs/__init__.py
// WORKER_CBS / SUM_CBS hold their sizes).  Workers and sum cores are disjoint, so the indices repeat.
// A CB has exactly one producer RISC and one consumer RISC.

#pragma once

#include <cstdint>

namespace outrs_phase {

// workers: in P3 the in-projection workers' CBs, reused (P3 section 12; ids and ring sizes are P3's, as defines):
// W_W (NCRISC -> compute: this layer's weight slice), W_IN0 (BRISC -> compute: row-0 gated tiles), W_OUT (compute ->
// BRISC).  Each call pushes exactly the ring's page count into W_W and W_IN0 (real tiles, then padding the consumer
// pops unread) and OUTRS_OUT_PUSH pages into W_OUT, so every write pointer returns to where the in-projection expects
// it (it reserves its rings whole).
#ifndef OUTRS_CB_W
#define OUTRS_CB_W 26
#endif
#ifndef OUTRS_CB_IN0
#define OUTRS_CB_IN0 27
#endif
#ifndef OUTRS_CB_OUT
#define OUTRS_CB_OUT 28
#endif
#ifndef OUTRS_W_PAGES
#define OUTRS_W_PAGES 240
#endif
#ifndef OUTRS_IN0_PAGES
#define OUTRS_IN0_PAGES 80
#endif
#ifndef OUTRS_OUT_PUSH
#define OUTRS_OUT_PUSH 3
#endif
constexpr uint32_t W_W = OUTRS_CB_W, W_IN0 = OUTRS_CB_IN0, W_OUT = OUTRS_CB_OUT;
constexpr uint32_t W_PAGES = OUTRS_W_PAGES, IN0_PAGES = OUTRS_IN0_PAGES, OUT_PUSH = OUTRS_OUT_PUSH;
// sum cores: S_PIECES (NCRISC -> compute: SUM_TILES x 4 piece tiles), S_ZERO (NCRISC -> compute, pushed once per
// launch, never popped), S_OUT (compute -> BRISC: SUM_TILES summed tiles)
constexpr uint32_t S_PIECES = 29, S_ZERO = 30, S_OUT = 31;

}  // namespace outrs_phase
