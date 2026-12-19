// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The grid-wide rendezvous between the merged kernel's two passes.
//
// Both passes run on all the op's cores, one after the other, and share L1: their DFBs are laid over one arena and
// the fused pass binds the unified pass's semaphores. So the pass boundary is not per-core ordering -- core X's
// second pass multicasts weights into core Y's L1, over buffers Y may still be reading for the first pass. Nothing
// may cross until the first pass is finished EVERYWHERE.
//
// Both data-movement kernels arrive, and the master waits for two arrivals per core: the writer is the last stage of
// a core's pipeline, so its arrival implies that core's compute has pushed everything and finished reading. The
// compute kernels do not take part -- a TRISC has no NoC -- and are gated by their inputs, which only arrive from a
// reader already past the barrier.
//
// The master also ZEROES the shared semaphores before releasing: the first pass leaves them at arbitrary values and
// the second pass's waits assume they start at zero. Doing it from the master, before the release, means no core
// can observe a half-reset block.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "experimental/kernel_args.h"

// Above any arrival count, so a core cannot mistake the tail of the arrival phase for the release.
inline constexpr uint32_t kHybridPassReleased = 0xB417u;

inline void hybrid_pass_barrier() {
    Noc noc;
    Semaphore<> barrier_sem(sem::hyb_barrier);
    // Everything this kernel issued for the first pass must have landed before it claims to be done. Reads matter as
    // much as writes: the two passes' DFBs alias the same arena bytes, so a first-pass read landing after the release
    // is overwritten by the second pass.
    noc.async_write_barrier();
    noc.async_read_barrier();
    noc_async_atomic_barrier();
    barrier_sem.up(noc, get_arg(args::hyb_master_noc_x), get_arg(args::hyb_master_noc_y), 1);
    if (get_arg(args::hyb_is_master) != 0) {
        barrier_sem.wait_min(get_arg(args::hyb_total_arrivals));
        // The host declares the barrier after every shared semaphore, so the shared ones are ids [0, barrier).
        // Clear this core's copy, then send it to every receiver as ONE multicast: a multicast per id costs
        // ~0.28 us each, back to back.
        constexpr uint32_t shared = sem::hyb_barrier.id;
        for (uint32_t id = 0; id < shared; ++id) {
            Semaphore<>(id).set(0);
        }
        constexpr uint32_t receivers = get_arg(args::hyb_num_receivers);
        constexpr uint32_t x0 = get_arg(args::hyb_rect_x0);
        constexpr uint32_t y0 = get_arg(args::hyb_rect_y0);
        constexpr uint32_t x1 = get_arg(args::hyb_rect_x1);
        constexpr uint32_t y1 = get_arg(args::hyb_rect_y1);
        if constexpr (receivers > 0 && shared > 0) {
            const uint32_t block = static_cast<uint32_t>(get_semaphore(0));
            noc_async_write_multicast(
                block,
                get_noc_multicast_addr(x0, y0, x1, y1, block, noc.get_noc_id()),
                shared * L1_ALIGNMENT,
                receivers,
                false,
                noc.get_noc_id());
        }
        // The zeroing must have LANDED before anyone is let go -- a barrier, not a flush: this core's writer issues
        // the second pass on the other NoC, which has no ordering against this one, so its increment could reach a
        // remote semaphore ahead of the zeroing and be erased.
        noc.async_write_barrier();
        barrier_sem.set(kHybridPassReleased);
        if constexpr (receivers > 0) {
            barrier_sem.set_multicast<NocOptions::DEFAULT>(noc, x0, y0, x1, y1, receivers);
        }
    }
    barrier_sem.wait_min(kHybridPassReleased);
}
