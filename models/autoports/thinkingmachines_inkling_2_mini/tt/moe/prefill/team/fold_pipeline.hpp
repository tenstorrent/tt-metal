// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "layout.hpp"

namespace ink::moe::prefill::resident {
#if !defined(INK_MOE_FOLD_TEAMS) || !defined(INK_MOE_FOLD_LOCAL) || defined(INK_MOE_FOLD_STREAM) || \
    defined(INK_MOE_FOLD_W2)
#error "Delayed W2 reduction requires private product rings and ordinary down triples"
#endif

// The last W13 activation frees both full product rings. Reserve
// each for one complete W2 result. PACK can queue the current pair
// while it adds the preceding pair to the final FP32 accumulators.
struct PendingDown {
#ifdef INK_MOE_FOLD_COLUMNS
    static constexpr unsigned pages = 4;
#else
    static constexpr unsigned pages = 2;
#endif
    unsigned next = 61;
    unsigned last_block = 0;
    unsigned last_first = 0;
    unsigned last_count = 0;

    void begin() const {
        pack_reconfig_data_format(61);
        DataflowBuffer(61).reserve_back(pages);
        DataflowBuffer(62).reserve_back(pages);
    }

    void retire(
        [[maybe_unused]] const volatile Compact* plan,
        [[maybe_unused]] unsigned part,
        [[maybe_unused]] unsigned blocks) const {
        DataflowBuffer previous(123 - next);
        previous.wait_front(pages);
        previous.pop_front(pages);
        // A full reservation cannot succeed before the UNPACK
        // acknowledgement of this exact pair. Its address stays fixed
        // because each packet occupies a complete ring rotation.
        previous.reserve_back(pages);
#ifdef TRISC_PACK
        const auto* values = reinterpret_cast<const float*>(previous.get_write_ptr() << 4);
        auto* dest = reinterpret_cast<float*>(DataflowBuffer(16).get_write_ptr() << 4);
        for (unsigned t = 0; t < last_count; ++t) {
            const unsigned token = plan->token[last_block][last_first + t];
            const unsigned offset = local_block(token, part, blocks) * 2048 + token % 32 / 16 * 512 + token % 16 * 16;
            fold::accumulate(values, dest, offset, t);
            fold::accumulate(values + 1024, dest + 1024, offset, t);
        }
#endif
    }

    void issue(
        const volatile Compact* plan, unsigned part, unsigned blocks, unsigned b, unsigned first, unsigned count) {
        tile_regs_commit();
        tile_regs_wait();
        if (next == 61) {
            pack_tile(0, 61);
            pack_tile(1, 61);
        } else {
            pack_tile(0, 62);
            pack_tile(1, 62);
        }
        tile_regs_release();
        DataflowBuffer(next).push_back(pages);
        lap<8>();
        if (last_count) {
            retire(plan, part, blocks);
        }
        last_block = b;
        last_first = first;
        last_count = count;
        next = 123 - next;
    }

    void finish(const volatile Compact* plan, unsigned part, unsigned blocks) const {
        if (last_count) {
            retire(plan, part, blocks);
        }
        for (unsigned cb = 61; cb <= 62; ++cb) {
            DataflowBuffer free_ring(cb);
            free_ring.push_back(pages);
            free_ring.wait_front(pages);
            free_ring.pop_front(pages);
        }
    }
};
}  // namespace ink::moe::prefill::resident
