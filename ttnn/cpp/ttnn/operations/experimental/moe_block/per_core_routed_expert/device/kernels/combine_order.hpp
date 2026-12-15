// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routed_combine fused with a ring reduce-scatter (step_order): the order the combine's token tiles are written in,
// shared by its reader, compute and writer kernels (and by a producer that signals the same groups).
//
// The ring reduce-scatter on ring position d reads, at step i (0 .. R / 2), slice d + R / 2 - i (forward workers) and
// slice d + R / 2 + i (backward workers) of every batch (step 0: slice d + R / 2 only, step R / 2: slice d only).
// The groups, in order: first W whole batches (batch k = group k, its R slices), then for the other batches, ring step
// major, group W + i * (B - W) + (b - W) = step i's slices of batch b. W = 0: every group is a (step, batch) pair, the
// reduce-scatter's own order; W = B - 1: the batches one after another, the last one step by step (the order a
// producer running beside the combine can finish rows in without splitting its work per slice). Each group's token
// tiles are dealt over the cores in contiguous shares, the shares with one tile more rotated across groups.

#include <cstdint>

namespace moe_combine_order {

template <uint32_t R, uint32_t B, uint32_t UB, uint32_t NC, uint32_t W = 0>
struct StepOrder {
    // (instantiated in discarded branches too: the host checks UB % R == 0 where it is used, and passes R >= 2)
    static_assert(R >= 2 && NC >= 1 && W < B);
    static constexpr uint32_t STEPS = R / 2 + 1;
    static constexpr uint32_t G = W + STEPS * (B - W);  // groups
    static constexpr uint32_t US = UB / R;              // token tiles per slice

    static constexpr uint32_t batch(uint32_t k) { return k < W ? k : W + (k - W) % (B - W); }
    static constexpr uint32_t step(uint32_t k) { return (k - W) / (B - W); }  // k >= W

    static constexpr uint32_t slices(uint32_t k) {
        if (k < W) {
            return R;
        }
        const uint32_t i = step(k);
        return (i == 0 || i == R / 2) ? 1 : 2;
    }

    // the group's j-th slice (step groups: j = 0 the forward workers', 1 the backward workers')
    static uint32_t slice(uint32_t ring_index, uint32_t k, uint32_t j) {
        if (k < W) {
            return j;
        }
        const uint32_t i = step(k);
        return (ring_index + R / 2 + (j == 0 ? R - i : i)) % R;
    }

    // the group that holds step i of batch b (what a reduce-scatter reading step i of batch b waits for)
    static constexpr uint32_t group_of(uint32_t i, uint32_t b) { return b < W ? b : W + i * (B - W) + (b - W); }

    // this core's share [start, start + count) of group k's token tiles (indices into the group)
    static void share(uint32_t me, uint32_t k, uint32_t& start, uint32_t& count) {
        const uint32_t n = slices(k) * US;
        const uint32_t base = n / NC, rem = n % NC;
        const uint32_t p = (me + NC - (k * rem) % NC) % NC;
        count = base + (p < rem ? 1 : 0);
        start = p * base + (p < rem ? p : rem);
    }

    // token tile (global: b * UB + row tile within the batch) of index j of group k
    static uint32_t unit(uint32_t ring_index, uint32_t k, uint32_t j) {
        return batch(k) * UB + slice(ring_index, k, j / US) * US + j % US;
    }

    static uint32_t total(uint32_t me) {
        uint32_t sum = 0;
        for (uint32_t k = 0; k < G; ++k) {
            uint32_t start, count;
            share(me, k, start, count);
            sum += count;
        }
        return sum;
    }
};

}  // namespace moe_combine_order
