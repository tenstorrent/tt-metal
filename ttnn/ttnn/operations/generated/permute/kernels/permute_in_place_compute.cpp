// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// permute compute, TileTransposeInPlace: one NEO of C. The input ring is this cluster's own L1 bank of the
// input (borrowed from the input tensor: bank b's pages b, b + NB, ... back to back, slot i = entry i), NEO t taking
// slots t, t + C, ... (per_neo of them; the ring, C per_neo entries, never wraps). The NEO credits its share itself:
// the kernel is the ring's producer and its consumer, and the packer posts all per_neo entries once, with no reserve
// (the ring is fresh and its tile counter holds exactly per_neo; a reserve with nothing packed before its push is
// the hazard the simulator flags, TEN-4746). So the NEOs transpose while the data-movement harts are still starting:
// with a data-movement kernel crediting the ring instead, the call measured slower.
//
// A bank of M = C per_neo + e slots (e = extra_neos < C): NEO t < e also transposes slot C per_neo + t, one stride
// past its last ring entry, outside the ring but inside the bank's allocation: in its last block, as tile index
// `regular` past the block's first entry. The unpacker adds index x stride to the read cursor and does not wrap
// (llk_unpack_A_api.h), and the slot is never a block of its own (the cursor wraps to the ring's base once the last
// entry is popped). A bank with fewer pages than M leaves its last slot unused: it is transposed, never written.
//
// Blocks (permute_common.hpp, InPlaceSchedule): transpose_tile into DEST, pack_tile into the output ring, which
// holds every block of the cluster, so the NEO never waits for the writers.
//
// Raw LLK for the transpose, as permute_compute.cpp (the kernel library has no tile transpose). bfloat16 through
// SrcA and a 16-bit DEST is bit-exact: every element arrives unchanged.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/transpose.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "permute_common.hpp"

void kernel_main() {
    constexpr uint32_t block = get_arg(args::transpose_block_tiles);
    constexpr uint32_t per_neo = get_arg(args::per_neo);
    constexpr uint32_t extra_neos = get_arg(args::extra_neos);

    const permute::InPlaceSchedule<per_neo, extra_neos, block> sched(get_my_thread_id());
    DataflowBuffer in(dfb::compute_in);
    DataflowBuffer out(dfb::compute_out);

    compute_kernel_hw_startup(dfb::compute_in, dfb::compute_out);
    in.push_back(per_neo);  // this NEO's share of the bank, credited where it lies
    transpose_init(dfb::compute_in);
    pack_init(dfb::compute_out);
    for (uint32_t j = 0; j < sched.blocks; ++j) {
        const uint32_t n = sched.size(j);
        const uint32_t regular = sched.regular(j);
        in.wait_front(regular);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            transpose_tile(dfb::compute_in, i, i);
        }
        tile_regs_commit();
        in.pop_front(regular);

        out.reserve_back(n);
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile<true>(i, dfb::compute_out, i);
        }
        tile_regs_release();
        out.push_back(n);
    }
}
