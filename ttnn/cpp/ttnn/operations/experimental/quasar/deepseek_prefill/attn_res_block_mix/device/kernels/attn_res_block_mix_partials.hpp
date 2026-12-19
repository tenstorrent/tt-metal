// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writing a run's partials for one site group, as compute emits them: the group's sites
// together, one position at a time. The partials are most of what the op writes, and on one
// NoC their traffic congests the paths it shares, so the groups alternate between the two
// data-movement cores, each on its own NoC: the writer takes the even groups, the reader the
// odd ones once it has built every group's weights.
//
// Include after the kernel's API headers.

#pragma once

#include <cstdint>

#include "ttnn/operations/experimental/quasar/deepseek_prefill/attn_res_block_mix/device/kernels/attn_res_block_mix_items.hpp"

// The group's sites as compute packs them, out of `cb_obj`. A site's tile at (row, w) is
// page (r * Ht + row) * Wt + w of its tensor, r counted within it: the leading
// `num_closed` sites go to the closed reads and the rest to the partials. A short last group
// still takes a full group's slots (see sites_in_group).
template <
    uint32_t Ht,
    uint32_t Wt,
    uint32_t num_closed,
    uint32_t sites_per_group,
    typename DFB,
    typename PartialsAccessor,
    typename ClosedAccessor>
inline void write_partials_group(
    Noc& noc,
    DFB& cb_obj,
    const PartialsAccessor& partials,
    const ClosedAccessor& closed,
    uint32_t tile_bytes,
    const AttnResBlockMixItem& item,
    uint32_t first_site,
    uint32_t sites) {
    for (uint32_t i = 0; i < item.num_tiles(); ++i) {
        const uint32_t w = item.begin + i;
        cb_obj.wait_front(sites_per_group);
        for (uint32_t s = 0; s < sites; ++s) {
            const uint32_t site = first_site + s;
            // Each tensor's accessor has its own type, so the write is picked by a branch.
            if (site < num_closed) {
                noc.async_write(
                    cb_obj,
                    closed,
                    tile_bytes,
                    {.offset_bytes = s * tile_bytes},
                    {.page_id = (site * Ht + item.row) * Wt + w});
            } else {
                noc.async_write(
                    cb_obj,
                    partials,
                    tile_bytes,
                    {.offset_bytes = s * tile_bytes},
                    {.page_id = ((site - num_closed) * Ht + item.row) * Wt + w});
            }
        }
        // Flushed rather than acknowledged: the buffer only has to be free to reuse.
        noc.async_writes_flushed();
        cb_obj.pop_front(sites_per_group);
    }
}
