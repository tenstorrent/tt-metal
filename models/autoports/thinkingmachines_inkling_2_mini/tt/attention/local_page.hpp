// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ink::attn {
// Solo local decode has at most one page per worker. The reader owns K
// and V in this case. Start both transfers while the prologue is running.
// The live row comes from the publishing worker at the existing KV fence.
template <typename Cache, typename Profile>
inline void prefetch_local_page(
    const Grid& grid,
    unsigned group,
    unsigned pos,
    unsigned page,
    unsigned physical,
    const Cache& kv,
    const Profile& profiles) {
    DataflowBuffer keys(21), values(22), rel(23);
    // CB21 can alias an earlier controller buffer in a resident layer.
    grid.await(1);
    keys.reserve_back(16);
    values.reserve_back(16);
    rel.reserve_back(4);
    unsigned k = keys.get_write_ptr(), v = values.get_write_ptr();
    unsigned prior = page == pos / 128 ? pos % 128 : 128;
    unsigned key = kv_tile(physical, group, 0), value = kv_tile(physical, group + 2, 0);
    for (unsigned j = 0; j < 4; ++j) {
        int delta = static_cast<int>(pos - 128 * page) - static_cast<int>(j * 32);
        unsigned profile = delta < 0 || delta > 1054 ? 1055 : delta;
        noc_async_read(profiles.get_noc_addr(profile), rel.get_write_ptr() + 2048 * j, 2048);
    }
    const Noc noc;
    for (unsigned idx = 0; idx < 16; ++idx) {
        unsigned j = (idx + grid.worker) % 16;
        unsigned first = j / 4 * 32;
        unsigned dst_k = k + (j % 4 * 4 + j / 4) * 2048, dst_v = v + j * 2048;
        if (first + 32 <= prior) {
            noc_async_read(kv.get_noc_addr(key + j), dst_k, 2048);
            noc_async_read(kv.get_noc_addr(value + j), dst_v, 2048);
        } else if (first >= prior) {
            noc.async_write_zeros(CoreLocalMem<uint32_t>(dst_k), 2048);
            noc.async_write_zeros(CoreLocalMem<uint32_t>(dst_v), 2048);
        } else {
            for (unsigned face = 0; face < 4; ++face) {
                unsigned base = first + face / 2 * 16;
                unsigned rows = prior <= base ? 0 : (prior - base > 16 ? 16 : prior - base);
                unsigned offset = face * 512;
                if (rows) {
                    noc_async_read(kv.get_noc_addr(key + j, offset), dst_k + offset, rows * 32);
                    noc_async_read(kv.get_noc_addr(value + j, offset), dst_v + offset, rows * 32);
                }
                if (rows < 16) {
                    noc.async_write_zeros(CoreLocalMem<uint32_t>(dst_k + offset + rows * 32), (16 - rows) * 32);
                    noc.async_write_zeros(CoreLocalMem<uint32_t>(dst_v + offset + rows * 32), (16 - rows) * 32);
                }
            }
        }
    }
    noc_async_read_barrier();
    if (prior < 128) {
        noc.write_zeros_l1_barrier();
    }
    grid.await(2);
    if (prior < 128) {
        unsigned row = DataflowBuffer(result_cb).get_read_ptr();
        for (unsigned f = 0; f < 8; ++f) {
            unsigned offset = tile_offset(prior, f % 2) * 2;
            unsigned kt = f / 2 * 4 + prior / 32, vt = prior / 32 * 4 + f / 2;
            noc_async_read(grid.remote(12 + group, row + f * 32), k + kt * 2048 + offset, 32);
            noc_async_read(grid.remote(14 + group, row + f * 32), v + vt * 2048 + offset, 32);
        }
        noc_async_read_barrier();
    }
    keys.push_back(16);
    values.push_back(16);
    rel.push_back(4);
}
}  // namespace ink::attn
