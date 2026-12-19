// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "layout.hpp"

namespace ink::moe::prefill::resident {
// A compact W13 or W2 block already carries rows in token order.
// Reuse the resident weights across its consecutive triples.
inline unsigned triple(unsigned first, unsigned n) {
    unsigned code = first + 1;
    if (first + 1 < n) {
        code |= (first + 2) << 5;
    }
    if (first + 2 < n) {
        code |= (first + 3) << 10;
    }
    return code;
}

inline bool folded_gate(DataflowBuffer& factors, unsigned i, bool load) {
    const auto flags = factors.read_tile_value<uint32_t>(0, factors_flags + i);
    DataflowBuffer weights(1);
    DataflowBuffer(62).reserve_back(2);
    const auto input = DataflowBuffer(0).get_tile_address(0);
    reconfig_data_format<SrcOrder::Reverse>(60, 1);
    matmul_block_init<true>(60, 1, 0, 2, 1, 8);
    const unsigned n = flags & 31;
    // Padding slots still consume the published weight burst.
    unsigned first = 0;
    do {
        const unsigned code = triple(first, n);
        tile_regs_acquire();
        for (unsigned k = 0; k < 72; k += 8) {
            if (load && !first) {
                weights.wait_front(2 * k + 16);
            }
            fold::product<false, 8, 2, 1>(input + k * 2048, code, k * 2, 0);
        }
        fold::gate_ready(code, first);
        first += 3;
    } while (first < n);
    if (flags & 256) {
        weights.pop_front(144);
    }
    fold::restore();
    return flags & 256;
}

inline void folded_down(
    DataflowBuffer& meta, DataflowBuffer& factors, unsigned addr, [[maybe_unused]] unsigned blocks) {
    DataflowBuffer activation(56), weights(48), out(16);
    const unsigned part = get_arg_val<uint32_t>(0) % 3;
    const unsigned count = meta.read_tile_value<uint32_t>(0, 1 + part);
    const auto* plan = reinterpret_cast<const volatile Compact*>(addr);
    out.reserve_back(output_pages);
    reconfig_data_format<SrcOrder::Reverse>(60, 48);
    matmul_block_init<true>(60, 48, 0, 2, 1, 3);
    bool load = true;
    for (unsigned g = 0; g < count; g += 4) {
        activation.wait_front(36);
        const auto retire = factors.read_tile_value<uint32_t>(0, flags_base + g / 4);
        const auto input = activation.get_tile_address(0);
        for (unsigned j = 0; j < 4 && g + j < count; ++j) {
            const unsigned b = plan->list[part][g + j];
            const unsigned n = plan->length[b];
            if (load) {
                weights.wait_front(18);
            }
            for (unsigned first = 0; first < n; first += 3) {
                const unsigned code = triple(first, n);
                tile_regs_acquire();
                for (unsigned k = 0; k < 9; k += 3) {
                    fold::product<false, 3, 2, 48>(input + (j * 9 + k) * 2048, code, 2 * k, 0);
                }
                [[maybe_unused]] const unsigned src = fold::capture<2>();
#ifdef TRISC_PACK
                auto* dest = reinterpret_cast<float*>(out.get_write_ptr() << 4);
                const auto* values = reinterpret_cast<const float*>(src);
                for (unsigned t = 0; t < fold::length(code); ++t) {
                    const unsigned token = plan->token[b][first + t];
                    const unsigned offset =
                        local_block(token, part, blocks) * 2048 + token % 32 / 16 * 512 + token % 16 * 16;
                    fold::accumulate(values, dest, offset, t);
                    fold::accumulate(values + 1024, dest + 1024, offset, t);
                }
#endif
                DataflowBuffer(fold::products).pop_front(2);
            }
            load = (retire & (1u << j)) != 0;
            if (load) {
                weights.pop_front(18);
            }
        }
        activation.pop_front(36);
    }
    factors.pop_front(1);
    meta.pop_front(compact_pages);
    out.push_back(output_pages);
}
}  // namespace ink::moe::prefill::resident
