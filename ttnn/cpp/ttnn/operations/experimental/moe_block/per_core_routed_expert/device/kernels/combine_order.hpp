// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routed_combine fused with a ring reduce-scatter (step_order): the order the combine's token tiles are written in,
// shared by its reader, compute and writer kernels.
//
// The ring reduce-scatter on ring position d reads, at step i (0 .. R / 2), slice d + R / 2 - i (forward workers) and
// slice d + R / 2 + i (backward workers) of every batch (step 0: slice d + R / 2 only, step R / 2: slice d only). The
// combine writes group k = i * B + b (ring step i, batch b) = those slices of batch b, groups in order, so the
// reduce-scatter can start a step's batch once its group has landed. Each group's token tiles are dealt over the cores
// in contiguous shares, the shares with one tile more rotated across groups.

#include <cstdint>

namespace moe_combine_order {

template <uint32_t R, uint32_t B, uint32_t UB, uint32_t NC>
struct StepOrder {
    // (instantiated in discarded branches too: the host checks UB % R == 0 where it is used, and passes R >= 2)
    static_assert(R >= 2 && NC >= 1);
    static constexpr uint32_t G = (R / 2 + 1) * B;  // groups
    static constexpr uint32_t US = UB / R;          // token tiles per slice

    static constexpr uint32_t slices(uint32_t k) {
        const uint32_t i = k / B;
        return (i == 0 || i == R / 2) ? 1 : 2;
    }

    // the group's j-th slice (j = 0: the forward workers', 1: the backward workers')
    static uint32_t slice(uint32_t ring_index, uint32_t k, uint32_t j) {
        const uint32_t i = k / B;
        return (ring_index + R / 2 + (j == 0 ? R - i : i)) % R;
    }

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
        return (k % B) * UB + slice(ring_index, k, j / US) * US + j % US;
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

// A core's token tiles in the order its combine kernels take them: batch after batch its contiguous share of each
// batch's UB tiles, or (step order) the groups of StepOrder.
template <uint32_t R, uint32_t B, uint32_t UB, uint32_t NC, bool STEP>
class UnitWalk {
public:
    using Order = StepOrder<R, B, UB, NC>;
    UnitWalk(uint32_t me, uint32_t ring_index) : me_(me), ring_index_(ring_index) {
        count_ = UB / NC + (me < UB % NC ? 1 : 0);
        start_ = me * (UB / NC) + (me < UB % NC ? me : UB % NC);
        if constexpr (STEP) {
            Order::share(me, 0, g_start_, g_count_);
            g_j_ = g_start_;
        }
    }

    uint32_t total() const { return STEP ? Order::total(me_) : B * count_; }

    // the next token tile (global index b * UB + tile within the batch)
    uint32_t next() {
        const uint32_t n = issued_++;
        if constexpr (STEP) {
            while (g_j_ == g_start_ + g_count_) {
                ++group_;
                Order::share(me_, group_, g_start_, g_count_);
                g_j_ = g_start_;
            }
            return Order::unit(ring_index_, group_, g_j_++);
        } else {
            return (n / count_) * UB + start_ + n % count_;
        }
    }

private:
    uint32_t me_, ring_index_;
    uint32_t count_ = 0, start_ = 0;
    uint32_t issued_ = 0, group_ = 0, g_start_ = 0, g_count_ = 0, g_j_ = 0;
};

}  // namespace moe_combine_order
