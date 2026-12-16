// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "tt-train/sources/ttml/metal/common/compute_utils.hpp"

// Sums the 1024 fp32 elements of DEST[reg] into its element 0 with SFPU adds (columns, then the row), so no partial
// sum passes the TF32 source registers.
inline void sfpu_reduce_sum_fp32(const uint32_t reg) {
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(reg);
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(reg);
}

// The default post-reduce step: none.
struct NoPostReduce {
    ALWI void operator()() const {
    }
};

// Pops cb_in's front fp32 tile and sums its 1024 elements into element 0 of DEST[0] with SFPU adds, then runs
// post_reduce() on DEST, e.g. to take a root of the sum. cb_in must unpack to DEST in fp32 (UnpackToDestFp32), so no
// element or partial sum passes the TF32 source registers. DEST is left committed for the caller to pack, e.g. with
// pack_and_push.
template <typename PostReduce = NoPostReduce>
inline void sum_tile_to_dest_fp32(const uint32_t cb_in, PostReduce post_reduce = {}) {
    cb_wait_front(cb_in, onetile);
    reconfig_data_format_srca(cb_in);
    copy_init(cb_in);
    tile_regs_acquire();
    copy_tile(cb_in, /* tile_idx */ 0, /* register idx */ 0);
    sfpu_reduce_sum_fp32(/* register idx */ 0);
    post_reduce();
    tile_regs_commit();
    cb_pop_front(cb_in, onetile);
}

// sum_tile_to_dest_fp32, then pushes DEST[0] to cb_out: a tile whose element 0 is the sum, or post_reduce of it.
template <typename PostReduce = NoPostReduce>
inline void sum_tile_to_scalar_fp32(const uint32_t cb_in, const uint32_t cb_out, PostReduce post_reduce = {}) {
    sum_tile_to_dest_fp32(cb_in, post_reduce);
    pack_and_push(/* register idx */ 0, cb_out);
}
