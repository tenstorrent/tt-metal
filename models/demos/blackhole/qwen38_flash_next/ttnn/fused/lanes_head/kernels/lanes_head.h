// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lanes_head: the LM head beside gr_span (the final mixer's read), on every core that program leaves idle.  The weight
// is fused/lm_head's bank-blocked one: groups of NC columns, each K_TILES x NC tiles in one run of its bank.  A core
// streams its groups (stream.cpp) from the moment gr_span's own weights are in, multiplies the gathered rows out of the
// stage by them (head_compute.cpp) and keeps each row's largest logit and its lowest id (pick.cpp); core r picks row
// r's among the cores.
#pragma once

#include <cstdint>

namespace lanes_head {

constexpr uint32_t K_TILES = 80, NC = 4, KB = 8;
constexpr uint32_t BLOCK = KB * NC, BLOCKS = K_TILES / KB;  // tiles of a read; reads of a group
constexpr uint32_t TILE_BF8 = 1088, BLOCK_BYTES = BLOCK * TILE_BF8, GROUP_BYTES = BLOCKS * BLOCK_BYTES;
constexpr uint32_t DEPTH = LANES_HEAD_DEPTH;  // of CB_W, in blocks
// Some cores have their first blocks in up to two L1 tensors (CB_HELD, the second's blocks behind the first's) that
// outlive the program: one call fills a tensor, the calls after it multiply its blocks without a read.
constexpr uint32_t PAIR_BYTES = 16, ENTRY_WORDS = 16;
constexpr uint32_t CB_LAND = 0, CB_X = 1, CB_W = 2, CB_LOGITS = 3, CB_PAGE = 4;
constexpr uint32_t CB_HELD[] = {5, 6};
// gr_span's semaphores on its consumer's cores: the rows are in the stage; the DRAM banks are free; not used by it
// there
constexpr uint32_t SEM_STAGE = 0, SEM_START = 1, SEM_PAIRS = 2;

}  // namespace lanes_head
