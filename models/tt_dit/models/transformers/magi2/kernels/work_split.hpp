// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// This core's share of a work deal without per-core runtime args: the units over MHC_NCORES cores (a define, fixed by
// the grid) in column-major order (core i = (i / MHC_GRID_Y, i % MHC_GRID_Y)), the first total % MHC_NCORES cores one
// unit more; the deal starts at core MHC_CORE_OFF (two programs side by side in one op). As mhc_mix._plan.
//
// Length words: every length-dependent count reaches the kernels as common runtime args, words MHC_WORDS, MHC_WORDS +
// 1, ... after the kernel's buffer addresses (MHC_WORDS is the kernel's address count). Word 0 is the units dealt,
// word 1 the row tiles per device; an op's other words follow. A program is built once per configuration and serves
// every length: the host writes the words with the addresses on each launch.
#pragma once

#include <cstdint>

#ifndef MHC_CORE_OFF
#define MHC_CORE_OFF 0
#endif

FORCE_INLINE uint32_t core_index() {
    return get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y() - MHC_CORE_OFF;
}

#ifdef MHC_WORDS
// Length word k of this launch.
FORCE_INLINE uint32_t length_word(uint32_t k) { return get_common_arg_val<uint32_t>(MHC_WORDS + k); }

// The units dealt (word 0) and the row tiles per device (word 1).
FORCE_INLINE uint32_t work_total() { return length_word(0); }
FORCE_INLINE uint32_t row_tiles() { return length_word(1); }

struct WorkRange {
    uint32_t start;
    uint32_t count;
};

// Core i's share of `total` units over MHC_NCORES cores.
FORCE_INLINE WorkRange core_work_of(uint32_t total, uint32_t i) {
    const uint32_t base = total / MHC_NCORES, rem = total % MHC_NCORES;
    return {i * base + (i < rem ? i : rem), base + (i < rem ? 1 : 0)};
}

FORCE_INLINE WorkRange core_work() { return core_work_of(work_total(), core_index()); }
#endif
