// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// index_verify: index_tail's CBs and semaphores (its rope core kernels run unchanged) and the verify's own buffers on
// the norm core in place of the ring's (must match qsa_block/__init__.py).

#pragma once

#include <cstdint>

#include "index_tail_cbs.h"

namespace index_verify {
using namespace index_tail;
// cb_win: the raw window [history | rows] (2 x head_tiles tiles); cb_sel: the pool select (2 tiles); cb_rawout: the
// raw rows for the writer; cb_stage: staging tiles (+64 B for alignment); cb_idx: the block indices (64 B apart)
constexpr uint32_t cb_win = 10, cb_sel = 11, cb_rawout = 12, cb_stage = 13, cb_idx = 14;
constexpr uint32_t window_tiles = 2 * head_tiles, select_tiles = 2, index_stride = 64;
}  // namespace index_verify
