// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// A-cell writer (BRISC / NoC1).
//   posts     every chain entry compute packs into cb_kw_send: one atomic inc on this cell's mailbox slot of the
//             port serving its (direction, link); the port pulls the entry itself
//   cache     fin-k rows inside [kv_actual_global, ceil32(valid_global)): 4 bf8 tiles each, at the stripe's local
//             row of slot * num_layers + layer_idx (rows outside the window are consumed, not written)
//   weights   fin-w rows: Hw bf16 tiles each at TP-rank-local row m - p * Rb
// Positions are read on device every call.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "indexer_fused_roles.hpp"

using namespace indexer_fused;

constexpr uint32_t MAX_ENTRIES = 64;

void kernel_main() {
    constexpr uint32_t cb_kw_send = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k_cache = get_compile_time_arg_val(1);
    constexpr uint32_t cb_weights_out = get_compile_time_arg_val(2);
    constexpr uint32_t cb_meta_writer = get_compile_time_arg_val(3);
    constexpr uint32_t R = get_compile_time_arg_val(4);
    constexpr uint32_t Hw = get_compile_time_arg_val(5);
    constexpr uint32_t S_t = get_compile_time_arg_val(6);
    constexpr uint32_t Rb = get_compile_time_arg_val(7);
    constexpr uint32_t G = get_compile_time_arg_val(8);
    constexpr uint32_t ring = get_compile_time_arg_val(9);
    constexpr uint32_t sp = get_compile_time_arg_val(10);
    constexpr uint32_t S = get_compile_time_arg_val(11);
    constexpr uint32_t L = get_compile_time_arg_val(12);
    constexpr uint32_t cache_tile_bytes = get_compile_time_arg_val(13);
    constexpr uint32_t weights_tile_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t pos_page_bytes = get_compile_time_arg_val(15);
    constexpr uint32_t T_local_tiles = get_compile_time_arg_val(16);
    constexpr uint32_t mailbox_slot_bytes = get_compile_time_arg_val(17);
    constexpr uint32_t meta_stride = get_compile_time_arg_val(18);
    constexpr auto cache_args = TensorAccessorArgs<19>();
    constexpr auto weights_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<weights_args.next_compile_time_args_offset()>();
    constexpr uint32_t CG = sp * S;
    constexpr uint32_t w = S / G;
    static_assert(2 * R <= MAX_ENTRIES, "entries per A cell");

    uint32_t a = 0;
    const uint32_t cache_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t weights_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t slot_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t kv_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t valid_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t layer_idx = get_common_arg_val<uint32_t>(a++);
    const uint32_t num_layers = get_common_arg_val<uint32_t>(a++);
    const uint32_t p = get_common_arg_val<uint32_t>(a++);
    const uint32_t s = get_common_arg_val<uint32_t>(a++);
    const uint32_t mailbox_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t ports_idx = a;  // (x, y) of port 2 * link + dir
    // cb_k_cache / cb_weights_out hold every fin row of the call, so a popped page is never rewritten before the
    // single write barrier at the end.
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    const uint32_t cell = get_arg_val<uint32_t>(2);
    if (rows == 0) {
        return;
    }

    cb_reserve_back(cb_meta_writer, 1);
    const uint32_t meta = get_write_ptr(cb_meta_writer);
    const uint32_t pos_addr[3] = {slot_addr, kv_addr, valid_addr};
    for (uint32_t k = 0; k < 3; ++k) {
        const auto t = TensorAccessor(pos_args, pos_addr[k], pos_page_bytes);
        noc_async_read(t.get_noc_addr(0), meta + k * meta_stride, sizeof(uint32_t));
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    auto word = [&](uint32_t k) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta + k * meta_stride)[0]; };
    const uint32_t slot = word(0);
    const uint32_t kv = word(1);
    const uint32_t valid = word(2);
    const Geometry geo{G, p, S_t, Rb, ring != 0, rotation_tiles(kv, S, sp, s)};

    // Entries in send order; w relays are posted after the cache rows (compute produces them in that order).
    uint32_t e_part[MAX_ENTRIES], e_kind[MAX_ENTRIES], e_dir[MAX_ENTRIES], e_end[MAX_ENTRIES];
    uint32_t n_entries = 0;
    for_each_send(
        geo, r0, rows, Hw, [&](uint32_t part, uint32_t, uint32_t kind, uint32_t dir, uint32_t n, uint32_t off) {
            e_part[n_entries] = part;
            e_kind[n_entries] = kind;
            e_dir[n_entries] = dir;
            e_end[n_entries] = off + n;
            ++n_entries;
        });
    const uint32_t link = cell % L;
    const uint32_t mailbox_slot = mailbox_addr + (cell / L) * mailbox_slot_bytes;
    uint32_t posted = 0;
    auto post_until = [&](bool include_w_relays) {
        for (; posted < n_entries; ++posted) {
            if (!include_w_relays && e_part[posted] == PART_W && e_kind[posted] == RELAY) {
                return;
            }
            cb_wait_front(cb_kw_send, e_end[posted]);
            const uint32_t port = 2 * link + e_dir[posted];
            const uint32_t px = get_common_arg_val<uint32_t>(ports_idx + 2 * port);
            const uint32_t py = get_common_arg_val<uint32_t>(ports_idx + 2 * port + 1);
            noc_semaphore_inc(get_noc_addr(px, py, mailbox_slot), 1);
        }
    };
    post_until(false);

    // Cache rows of this cell's fin-k rows.
    const auto cache = TensorAccessor(cache_args, cache_addr, cache_tile_bytes);
    const uint32_t write_end = (valid + 31) / 32 * 32;
    const uint32_t batch = slot * num_layers + layer_idx;
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t m = r0 + i;
        if (role_of(geo, PART_K, m).kind != FIN) {
            continue;
        }
        cb_wait_front(cb_k_cache, 4);
        const uint32_t pos = row_position(kv, S, sp, s, m);
        if (pos >= kv && pos < write_end) {
            const uint32_t local_row = (pos / CG) * w + pos % w;
            const uint32_t page = (batch * T_local_tiles + local_row / 32) * 4;
            const uint32_t src = get_read_ptr(cb_k_cache);
            for (uint32_t j = 0; j < 4; ++j) {
                noc_async_write_tile(page + j, cache, src + j * cache_tile_bytes);
            }
        }
        cb_pop_front(cb_k_cache, 4);
    }

    post_until(true);

    const auto weights = TensorAccessor(weights_args, weights_addr, weights_tile_bytes);
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t m = r0 + i;
        if (role_of(geo, PART_W, m).kind != FIN) {
            continue;
        }
        cb_wait_front(cb_weights_out, Hw);
        const uint32_t src = get_read_ptr(cb_weights_out);
        for (uint32_t j = 0; j < Hw; ++j) {
            noc_async_write_tile((m - p * Rb) * Hw + j, weights, src + j * weights_tile_bytes);
        }
        cb_pop_front(cb_weights_out, Hw);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    if (n_entries > 0) {
        cb_pop_front(cb_kw_send, e_end[n_entries - 1]);
    }
}
