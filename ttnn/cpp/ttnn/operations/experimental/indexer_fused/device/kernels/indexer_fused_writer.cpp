// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// A-cell writer (BRISC / NoC1).
//   start     zeroes this cell's arrival counters (cb_sync) and tells every port (FREED_SEM): a port lets its neighbour
//             send only once every active cell has
//   posts     every chain entry compute packs into cb_kw_send: one atomic inc on this cell's mailbox slot of the
//             port serving its (direction, link), once that port has zeroed the slot (MBOX_GO_SEM); the port pulls the
//             entry itself
//   landing   per (part, direction): once every expected fabric arrival has landed, re-arm the counter and push the
//             landing credit (the reader is busy with the multicast rounds while the first arrivals land)
//   cache     fin-k rows inside [kv_actual_global, ceil32(valid_global)): 4 tiles each, at the stripe's local
//             row of slot * num_layers + layer_idx (rows outside the window are consumed, not written)
//   weights   fin-w rows: Hw bf16 tiles each at TP-rank-local row m - p * Rb
// Per row block (the cell's rows in passes of Rp), its tables in cb_meta_writer (L1, not the RISC stack). Between
// blocks: once the ports have pulled the block's entries (PULLED_SEM), cb_kw_send is released (the compute padded it
// to its end); once the compute has consumed the block's landings, every port's FREED_SEM is bumped: the port lets
// its neighbour send the next block when every cell has.
// Positions are read on device every call.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "indexer_fused_args.hpp"
#include "indexer_fused_roles.hpp"
#include <api/debug/kernel_profiler.hpp>

using namespace indexer_fused;

// In-place BF16 -> BFP4_B, one exponent per row of each 16x16 face. Produce
// the 512-byte payload at the front first: every 32-byte read frees 8 bytes
// of output space. Then shift it backwards to prepend the exponent section.
// No separate output page or extra lifetime across the NoC write is needed.
static void round_bfp4_tile(uint32_t addr) {
    auto* in = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr);
    auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    uint32_t exponents[16] = {};
    for (uint32_t group = 0; group < 64; ++group) {
        uint32_t shared = 0;
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t e = (in[group * 16 + i] >> 7) & 255;
            shared = e > shared ? e : shared;
        }
        exponents[group / 4] |= shared << (8 * (group % 4));
        for (uint32_t half = 0; half < 2; ++half) {
            uint32_t word = 0;
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t x = in[group * 16 + half * 8 + i];
                const uint32_t e = (x >> 7) & 255;
                // BF16 has 7 fraction bits, BFP4 magnitude has 2 plus the leading bit.
                // A gap >= 4 yields < 0.5 quanta. Flush exponent-zero as in the host codec.
                const uint32_t shift = 5 + shared - e;
                if (e != 0 && shift <= 8) {
                    const uint32_t m = 128 + (x & 127);
                    const uint32_t odd = (m >> shift) & 1;
                    const uint32_t rounded = (m + (1u << (shift - 1)) - 1 + odd) >> shift;
                    const uint32_t sign = rounded == 0 ? 0 : (x >> 12) & 8;
                    word |= (sign | (rounded > 7 ? 7 : rounded)) << (4 * i);
                }
            }
            out[2 * group + half] = word;
        }
    }
    for (uint32_t i = 128; i > 0; --i) {
        out[16 + i - 1] = out[i - 1];
    }
    for (uint32_t i = 0; i < 16; ++i) {
        out[i] = exponents[i];
    }
}

void kernel_main() {
    namespace ct = a_writer_ct;
    namespace ca = a_writer_common;
    constexpr uint32_t cb_kw_send = get_compile_time_arg_val(ct::CB_KW_SEND);
    constexpr uint32_t cb_k_cache = get_compile_time_arg_val(ct::CB_K_CACHE);
    constexpr uint32_t cb_weights_out = get_compile_time_arg_val(ct::CB_WEIGHTS_OUT);
    constexpr uint32_t cb_meta_writer = get_compile_time_arg_val(ct::CB_META_WRITER);
    constexpr uint32_t R = get_compile_time_arg_val(ct::R);
    constexpr uint32_t Hw = get_compile_time_arg_val(ct::HW);
    constexpr uint32_t S_t = get_compile_time_arg_val(ct::S_T);
    constexpr uint32_t Rb = get_compile_time_arg_val(ct::RB);
    constexpr uint32_t G = get_compile_time_arg_val(ct::G);
    constexpr uint32_t ring = get_compile_time_arg_val(ct::RING);
    constexpr uint32_t sp = get_compile_time_arg_val(ct::SP);
    constexpr uint32_t S = get_compile_time_arg_val(ct::S);
    constexpr uint32_t L = get_compile_time_arg_val(ct::L);
    constexpr bool rounded = get_compile_time_arg_val(ct::ROUND_BFP4) != 0;
    constexpr uint32_t cache_tile_bytes = get_compile_time_arg_val(ct::CACHE_TILE_BYTES);
    constexpr uint32_t weights_tile_bytes = get_compile_time_arg_val(ct::WEIGHTS_TILE_BYTES);
    constexpr uint32_t pos_page_bytes = get_compile_time_arg_val(ct::POS_PAGE_BYTES);
    constexpr bool pos_scalar = get_compile_time_arg_val(ct::POS_IS_SCALAR) != 0;
    constexpr uint32_t T_local_tiles = get_compile_time_arg_val(ct::T_LOCAL_TILES);
    constexpr uint32_t cache_batches = get_compile_time_arg_val(ct::CACHE_BATCHES);
    constexpr uint32_t meta_stride = get_compile_time_arg_val(ct::META_STRIDE);
    // k_fwd, k_bwd, w_fwd, w_bwd consecutive
    constexpr uint32_t cb_land_first = get_compile_time_arg_val(ct::CB_LAND_FIRST);
    constexpr uint32_t row_blocks = get_compile_time_arg_val(ct::ROW_BLOCKS);
    constexpr uint32_t pulled_sem = get_compile_time_arg_val(ct::PULLED_SEM);
    constexpr uint32_t freed_sem = get_compile_time_arg_val(ct::FREED_SEM);
    constexpr uint32_t mbox_go_sem = get_compile_time_arg_val(ct::MBOX_GO_SEM);
    constexpr auto cache_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto weights_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<weights_args.next_compile_time_args_offset()>();
    constexpr uint32_t CG = sp * S;
    constexpr uint32_t w = S / G;
    constexpr uint32_t Rp = rows_per_block(R, row_blocks);
    constexpr uint32_t MAX_ENTRIES = max_block_entries(Rp);
    constexpr uint32_t row_entry_tiles = kTileRowTiles + Hw;  // a row's k + w entry tiles (the planner's E)

    const uint32_t cache_addr = get_common_arg_val<uint32_t>(ca::CACHE_ADDR);
    const uint32_t weights_addr = get_common_arg_val<uint32_t>(ca::WEIGHTS_ADDR);
    const uint32_t slot_addr = get_common_arg_val<uint32_t>(ca::SLOT_ADDR);
    const uint32_t kv_addr = get_common_arg_val<uint32_t>(ca::KV_ADDR);
    const uint32_t valid_addr = get_common_arg_val<uint32_t>(ca::VALID_ADDR);
    const uint32_t layer_idx = get_common_arg_val<uint32_t>(ca::LAYER_IDX);
    const uint32_t num_layers = get_common_arg_val<uint32_t>(ca::NUM_LAYERS);
    const uint32_t p = get_common_arg_val<uint32_t>(ca::P);
    const uint32_t s = get_common_arg_val<uint32_t>(ca::S);
    const uint32_t num_cells = get_common_arg_val<uint32_t>(ca::NUM_CELLS);
    const uint32_t ports_idx = ca::PORTS;  // (x, y) of port 2 * link + dir
    // With one row block cb_k_cache / cb_weights_out hold every fin row of the call, so a popped page is never
    // rewritten before the single write barrier at the end; with more, each page's writes are flushed before its pop.
    const uint32_t r0 = get_arg_val<uint32_t>(a_writer_rt::R0);
    const uint32_t rows = get_arg_val<uint32_t>(a_writer_rt::ROWS);
    const uint32_t cell = get_arg_val<uint32_t>(a_writer_rt::CELL);
    if (rows == 0) {
        return;
    }

    // The call's arrival counters, cb_sync's first slots (the same address on every chip; nothing pushes or pops it,
    // so its pointer is its base): zeroed before any neighbour may send, then every port is told. A port sends its
    // first ready once every active cell has (FREED_SEM round 0).
    const uint32_t sync = get_write_ptr(cb::SYNC);
    uint32_t arrive_addr[2][2];
    for (uint32_t c = 0; c < kSyncArriveSlots; ++c) {
        arrive_addr[c >> 1][c & 1] = sync + c * kSyncSlotBytes;
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + c * kSyncSlotBytes)[0] = 0;
    }
    for (uint32_t port = 0; port < 2 * L; ++port) {
        const uint32_t px = get_common_arg_val<uint32_t>(ports_idx + 2 * port);
        const uint32_t py = get_common_arg_val<uint32_t>(ports_idx + 2 * port + 1);
        noc_semaphore_inc(get_noc_addr(px, py, get_semaphore(freed_sem)), 1);
    }

    cb_reserve_back(cb_meta_writer, 1);
    const uint32_t meta = get_write_ptr(cb_meta_writer);
    // Positions: the values themselves in scalar mode, else element 0 of each position tensor (read every call).
    const uint32_t pos_arg[3] = {slot_addr, kv_addr, valid_addr};
    if constexpr (pos_scalar) {
        for (uint32_t k = 0; k < 3; ++k) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta + k * meta_stride)[0] = pos_arg[k];
        }
    } else {
        for (uint32_t k = 0; k < 3; ++k) {
            const auto t = TensorAccessor(pos_args, pos_arg[k], pos_page_bytes);
            noc_async_read(t.get_noc_addr(0), meta + k * meta_stride, sizeof(uint32_t));
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
    }
    auto word = [&](uint32_t k) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta + k * meta_stride)[0]; };
    // The per-block tables, past the position words (writer_tables_bytes): rewritten every block.
    volatile tt_l1_ptr uint32_t* const e_dir = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta + 3 * meta_stride);
    volatile tt_l1_ptr uint32_t* const e_end = e_dir + MAX_ENTRIES;
    volatile tt_l1_ptr uint32_t* const fin_rows = e_end + MAX_ENTRIES;
    const uint32_t slot = word(0);
    const uint32_t kv = word(1);
    const uint32_t valid = word(2);
    const Geometry geo{G, p, S_t, Rb, ring != 0, rotation_tiles(kv, S, sp, s)};

    // This cell's port per direction: link and mailbox slot (cb_sync past the arrival counters, on the port) from its
    // rank among the cells sending that way. Each port serving it zeroes the slot, then bumps MBOX_GO_SEM; the cell
    // posts once all have.
    uint32_t link_of[2], mailbox_of[2];
    uint32_t serving = 0;
    for (uint32_t dir = 0; dir < 2; ++dir) {
        const uint32_t i = port_rank(geo, cell, num_cells, R, dir);
        link_of[dir] = i % L;
        mailbox_of[dir] = sync + (kSyncArriveSlots + i / L) * kSyncSlotBytes;
        serving += cell_dir_class(geo, cell, R, dir) != 0 ? 1 : 0;
    }
    volatile tt_l1_ptr uint32_t* mbox_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(mbox_go_sem));
    bool mailbox_open = serving == 0;
    const auto cache = TensorAccessor(cache_args, cache_addr, cache_tile_bytes);
    const auto weights = TensorAccessor(weights_args, weights_addr, weights_tile_bytes);
    const uint32_t write_end = round_up(valid, kTileDim);
    const uint32_t batch = slot * num_layers + layer_idx;
    // Position tensors are the caller's contract (the host checks only ints): a slot or a row outside the cache skips
    // its write. The rows are still consumed, so the exchange and the CBs run as usual.
    const bool slot_in_cache = slot < cache_batches / num_layers;
    uint32_t posted_total = 0;

    for (uint32_t b = 0; b < row_blocks; ++b) {
        const uint32_t rb0 = r0 + b * Rp;
        const uint32_t rows_b = block_rows(rows, Rp, b);
        // Entries in send order.
        uint32_t n_entries = 0;
        for_each_send(geo, rb0, rows_b, Hw, [&](uint32_t, uint32_t, uint32_t, uint32_t dir, uint32_t n, uint32_t off) {
            e_dir[n_entries] = dir;
            e_end[n_entries] = off + n;
            ++n_entries;
        });
        const Expected exp = expected_arrivals(geo, rb0, rows_b);
        uint32_t n_fin = 0;
        for (uint32_t i = 0; i < rows_b; ++i) {
            if (role_of(geo, PART_K, rb0 + i).kind == FIN) {
                fin_rows[n_fin++] = rb0 + i;
            }
        }

        DeviceZoneScopedN("a_wr");
        // Whichever is ready first: the next entry's post (send order), a landing class whose arrivals are all in,
        // the next cache row. Never blocks on one while another could proceed.
        uint32_t posted = 0, cached = 0;
        uint32_t land_pending = 0;
        for (uint32_t c = 0; c < kSyncArriveSlots; ++c) {  // landing class c = (part, dir), as the arrival counters
            land_pending |= exp.n[c >> 1][c & 1] > 0 ? 1u << c : 0;
        }
        while (posted < n_entries || land_pending != 0 || cached < n_fin) {
            if (!mailbox_open && posted < n_entries) {
                invalidate_l1_cache();
                mailbox_open = *mbox_go >= serving;
            }
            if (mailbox_open && posted < n_entries && cb_pages_available_at_front(cb_kw_send, e_end[posted])) {
                const uint32_t port = 2 * link_of[e_dir[posted]] + e_dir[posted];
                const uint32_t px = get_common_arg_val<uint32_t>(ports_idx + 2 * port);
                const uint32_t py = get_common_arg_val<uint32_t>(ports_idx + 2 * port + 1);
                noc_semaphore_inc(get_noc_addr(px, py, mailbox_of[e_dir[posted]]), 1);
                ++posted;
            }
            if (land_pending != 0) {
                invalidate_l1_cache();
                for (uint32_t c = 0; c < kSyncArriveSlots; ++c) {
                    const uint32_t part = c >> 1, dir = c & 1, n = exp.n[part][dir];
                    if (!(land_pending & (1u << c)) ||
                        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrive_addr[part][dir]) < n) {
                        continue;
                    }
                    noc_semaphore_inc(get_noc_addr(arrive_addr[part][dir]), 0u - n);
                    const uint32_t cb = cb_land_first + c;
                    const uint32_t tiles = Rp * (part == PART_K ? kTileRowTiles : Hw);
                    cb_reserve_back(cb, tiles);
                    cb_push_back(cb, tiles);
                    land_pending &= ~(1u << c);
                }
            }
            if (cached < n_fin && cb_pages_available_at_front(cb_k_cache, kTileRowTiles)) {
                const uint32_t pos = row_position(kv, S, sp, s, fin_rows[cached]);
                const uint32_t local_row = (pos / CG) * w + pos % w;
                const uint32_t tile_row = local_row / kTileDim;
                if (slot_in_cache && pos >= kv && pos < write_end && tile_row < T_local_tiles) {
                    // A cache row is one tile-row of kTileRowTiles tiles.
                    const uint32_t page = ((batch * T_local_tiles) + tile_row) * kTileRowTiles;
                    const uint32_t src = get_read_ptr(cb_k_cache);
                    for (uint32_t j = 0; j < kTileRowTiles; ++j) {
                        const uint32_t tile = src + j * (rounded ? 2048 : cache_tile_bytes);
                        if constexpr (rounded) {
                            round_bfp4_tile(tile);
                        }
                        noc_async_write_tile(page + j, cache, tile);
                    }
                    if constexpr (row_blocks > 1) {
                        noc_async_writes_flushed();
                    }
                }
                cb_pop_front(cb_k_cache, kTileRowTiles);
                ++cached;
            }
        }

        for (uint32_t i = 0; i < rows_b; ++i) {
            const uint32_t m = rb0 + i;
            if (role_of(geo, PART_W, m).kind != FIN) {
                continue;
            }
            cb_wait_front(cb_weights_out, Hw);
            const uint32_t src = get_read_ptr(cb_weights_out);
            for (uint32_t j = 0; j < Hw; ++j) {
                noc_async_write_tile((m - p * Rb) * Hw + j, weights, src + j * weights_tile_bytes);
            }
            if constexpr (row_blocks > 1) {
                noc_async_writes_flushed();
            }
            cb_pop_front(cb_weights_out, Hw);
        }
        posted_total += n_entries;
        if (b + 1 < row_blocks) {
            // The ports have pulled this block's entries: release cb_kw_send (padded to its end by the compute).
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(pulled_sem)), posted_total);
            cb_wait_front(cb_kw_send, Rp * row_entry_tiles);
            cb_pop_front(cb_kw_send, Rp * row_entry_tiles);
            // The compute has consumed this block's landings once their pages are free again.
            for (uint32_t c = 0; c < kSyncArriveSlots; ++c) {
                if (exp.n[c >> 1][c & 1] > 0) {
                    cb_reserve_back(cb_land_first + c, Rp * ((c >> 1) == PART_K ? kTileRowTiles : Hw));
                }
            }
            // This block's arrival-counter decrements (async self-atomics above) must have landed before the next
            // block's arrivals can start (FREED -> the ports' ready -> sends), or the next poll could still read this
            // block's count and push a landing before its data.
            noc_async_atomic_barrier();
            for (uint32_t port = 0; port < 2 * L; ++port) {
                const uint32_t px = get_common_arg_val<uint32_t>(ports_idx + 2 * port);
                const uint32_t py = get_common_arg_val<uint32_t>(ports_idx + 2 * port + 1);
                noc_semaphore_inc(get_noc_addr(px, py, get_semaphore(freed_sem)), 1);
            }
        } else {
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            if (n_entries > 0) {
                cb_pop_front(cb_kw_send, e_end[n_entries - 1]);
            }
        }
    }
}
