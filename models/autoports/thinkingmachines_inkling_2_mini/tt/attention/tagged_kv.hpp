// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#if !defined(INKLING_FIXED_SPLITS) || !defined(INKLING_DUAL_KV) || \
    (defined(INK_PAIRED_ATTN) && !defined(INK_BURST_PAIR))
#error "Tagged DMA requires fixed K and V streams and paired burst mode for dual terms"
#endif

namespace ink::attn {
// At B1 each stripe's pages after the first are complete, unbiased and
// immutable. Overlap two 32 KiB reads on each NoC. Publish in order using
// alternating transaction IDs. Waiting for 32 free tiles protects the
// next slot while the current slot is reserved but not yet published.
template <unsigned Index, typename KV>
inline void older_pages(const KV& kv, const Schedule& plan, unsigned worker, volatile tt_l1_ptr uint32_t* pages) {
    static_assert(Index == 21 || Index == 22);
    constexpr bool value = Index == 22;
    constexpr bool paired_tiles = burst::keys(true);
    constexpr unsigned packets = paired_tiles ? 8 : 16;
    constexpr unsigned packet_bytes = 32768 / packets;
    DataflowBuffer stream(Index);
    const auto& layout = get_local_cb_interface(Index);
    // The first page, including both terms, has already been submitted.
    const unsigned groups = (plan.count - 1) * kv_terms;
    for (unsigned i = 1; i <= groups; ++i) {
        unsigned page = plan.page(1 + (i - 1) / kv_terms);
        unsigned first = kv_tile(pages[page], worker / 32 + 2 * value, 0, (i - 1) % kv_terms);
        const bool second = i > 1;
        stream.reserve_back(second ? 32 : 16);
        unsigned dst = stream.get_write_ptr();
        if (second) {
            dst += 32768;
            if (dst == layout.fifo_limit) {
                dst -= layout.fifo_size;
            }
        }
        noc_async_read_set_trid(1 + (i % 2));
        for (unsigned packet = 0; packet < packets; ++packet) {
#ifdef INK_ROTATE_KV
            unsigned j = (worker + page / 32 + (value ? packets + 4 - packet : packet)) % packets;
#else
            unsigned j = (worker + 4 * value + packet) % packets;
#endif
            unsigned tile;
            if constexpr (value) {
                tile = j * (paired_tiles ? 2 : 1);
            } else if constexpr (paired_tiles) {
                tile = burst::key_pair(j);
            } else {
                tile = j % 4 * 4 + j / 4;
            }
            noc_async_read(kv.get_noc_addr(first + j), dst + tile * 2048, packet_bytes);
        }
        if (second) {
            noc_async_read_barrier_with_trid(2 - i % 2);
            stream.push_back(16);
        }
    }
    noc_async_read_barrier();
    noc_async_read_set_trid(0);
    stream.push_back(16);
}
}  // namespace ink::attn
