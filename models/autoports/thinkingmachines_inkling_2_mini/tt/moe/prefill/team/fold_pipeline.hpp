// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "layout.hpp"

namespace ink::moe::prefill::resident {
#if !defined(INK_MOE_FOLD_TEAMS) || !defined(INK_MOE_FOLD_LOCAL) || defined(INK_MOE_FOLD_STREAM) || \
    defined(INK_MOE_FOLD_W2)
#error "Delayed W2 reduction requires private product rings and ordinary down triples"
#endif

struct PendingDown {
    fold::ProductQueue queue;
    unsigned last_block = 0;
    unsigned last_first = 0;
    unsigned last_count = 0;

    void begin() const { queue.begin(); }

    void retire(
        [[maybe_unused]] const volatile Compact* plan,
        [[maybe_unused]] unsigned part,
        [[maybe_unused]] unsigned blocks) const {
        [[maybe_unused]] const auto addr = queue.prior();
#ifdef TRISC_PACK
        const auto* values = reinterpret_cast<const float*>(addr);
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
        queue.submit();
        lap<8>();
        if (last_count) {
            retire(plan, part, blocks);
        }
        last_block = b;
        last_first = first;
        last_count = count;
        queue.advance();
    }

    void finish(const volatile Compact* plan, unsigned part, unsigned blocks) const {
        if (last_count) {
            retire(plan, part, blocks);
        }
        queue.finish();
    }
};
}  // namespace ink::moe::prefill::resident
