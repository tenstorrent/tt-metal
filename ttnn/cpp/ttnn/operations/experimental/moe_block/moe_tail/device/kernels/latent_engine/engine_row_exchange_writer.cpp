// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The NoC 1 writer reads selected input shares, multicasts landed tiles,
// gathers squares at the reducer and distributes each row sum. It keeps
// the next row moving while waiting for weights, tiles and NoC writes.

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/engine_common.hpp"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;       // (landing, ring: bfloat16)
constexpr uint32_t fp32_tile_bytes = moe_block_tiles::kFp32TileBytes;  // (squares, exchange: fp32)
constexpr uint32_t reduction_column = get_named_compile_time_arg_val(moe_tail_named_args::kReductionColumn);
static_assert(!finish_workers || linked_weights);
// Pace row multicasts so they leave bandwidth for the gather ports.
constexpr uint32_t panel_columns = get_named_compile_time_arg_val(moe_tail_named_args::kPanelColumns);
constexpr bool short_call = row_blocks == 1 && panel_columns < engine_columns && ring_slots > 2;
// A producer may start the next multicast only after the previous panel is visible.
constexpr bool pace_on_publish = finish_workers || (short_call && linked_weights && max_steps == 4);
constexpr uint32_t lookahead = (finish_workers || short_call) ? 2 : ring_slots;

// All waits advance the same row's multicast chain and weight publications.
struct RowWriter {
    const uint32_t landing_base = get_write_ptr(CB_LANDING), ring = get_write_ptr(CB_RING);
    const uint32_t row_squares = get_write_ptr(CB_ROW_SQUARES);
    const uint32_t column_tiles = moe_block_args::arg(0);
    const uint32_t share_k_first = moe_block_args::arg(1);
    const uint32_t share_k_end = moe_block_args::arg(2);
    // (my row's left and right end NoC x, my column)
    const uint32_t row_left_x = moe_block_args::arg(3), row_right_x = moe_block_args::arg(4);
    const uint32_t my_column = moe_block_args::arg(5);
    const uint32_t my_y = moe_block_args::arg(6);
    const uint32_t words_base = get_write_ptr(CB_STEP_WORDS), steps = moe_block_args::arg(7);
    const uint32_t own_steps = moe_block_args::arg(8);
    // (my row's packed NoC x/y by column; W' K range bounds)
    const uint32_t row_xs = 9, w_k_bounds = row_xs + engine_columns;
    // (the steps I watch: a landed row tile's last share is mine - its port's one fused increment, behind the row's
    // other shares on that link - so I count it landed for the other cores of its group: step | first column << 8 | end
    // column << 16)
    const uint32_t num_watched = moe_block_args::arg(w_k_bounds + num_pairs + 1);
    const uint32_t watched = w_k_bounds + num_pairs + 2;
    const uint32_t lead_xy = moe_block_args::arg(watched + max_steps);  // (the gate's lead core: x | y << 16)
    const uint32_t share_tiles = share_k_end - share_k_first;
    uint32_t previous = my_column;
    const bool fold = finish_workers && moe_block_args::arg(watched + max_steps + 1) != 0;
    const uint32_t weight_start = get_write_ptr(CB_UP_WEIGHTS);
    const uint32_t displaced = finish_workers ? moe_block_args::arg(watched + max_steps + 2) : 0;
    const uint32_t wpart = finish_workers ? moe_block_args::arg(watched + max_steps + 3) : 0;
    bool relay = wpart > 0 && wpart < 5;
    uint32_t w_ranges_pushed = 0;  // (W' K ranges pushed to the compute: once a call - resident for every block)
    // Prefixes of the next window that have been tilized and multicast, respectively.
    uint32_t prefetched = 0, ahead = 0;
    const uint32_t input_offset = watched + max_steps + 1 + (finish_workers ? 3 : 0);
    const uint32_t pair = moe_block_args::arg(input_offset + 1);
    const uint32_t first_row = reader_rows(share_k_first, pair);
    const bool writer_input = first_row < tile_height;

    // The gate retires landing slots. Ring progress carries across blocks
    // because the last projection can still be reading its input.
    uint32_t row_progress = 0;
    uint32_t landing, words, block_first_step, expected;
    uint32_t next_share, owned, watched_done;
    bool has_next_window;

    FORCE_INLINE uint64_t row(uint32_t address) const {
        return get_noc_multicast_addr(row_right_x, my_y, row_left_x, my_y, address);
    }

    FORCE_INLINE uint64_t folded_row(uint32_t address) const {
        const uint32_t right = moe_block_args::arg(row_xs + 8), left = moe_block_args::arg(row_xs);
        return get_noc_multicast_addr(right & 65535, right >> 16, left & 65535, left >> 16, address);
    }

    FORCE_INLINE uint64_t peer(uint32_t column, uint32_t address) const {
        return peer_addr(moe_block_args::arg(row_xs + column), address);
    }

    FORCE_INLINE uint32_t word(uint32_t kind, uint32_t step) const { return words + step_word_offset(kind, step); }

    FORCE_INLINE uint32_t share_word(uint32_t step, uint32_t column) const {
        return words + share_word_offset(step, column);
    }

    FORCE_INLINE volatile tt_l1_ptr uint32_t* counter(uint32_t address) const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
    }

    void load_input() {
        // Before the gate, CB_OWN_ROWS is empty and holds max_own_steps full shares.
        // Use its fixed slots for block zero only. The reader alone advances the CB.
        if (!writer_input) {
            return;
        }
        constexpr auto input_args = TensorAccessorArgs<0>();
        constexpr uint32_t tile_row_bytes = tile_bytes / tt::constants::TILE_HEIGHT;
        const auto rows = TensorAccessor(input_args, moe_block_args::arg(input_offset), latent_tiles * tile_row_bytes);
        const uint32_t k_half_first = moe_block_args::arg(input_offset + 2);
        const uint32_t base = get_write_ptr(CB_OWN_ROWS);
        for (uint32_t step = 0; share_tiles && step < own_steps; ++step) {
            const uint32_t row_tile = step_row_tile(step, pair);
            const uint32_t destination = base + step * max_share_tiles * tile_bytes;
            const uint32_t rotation = split_input ? pair + share_k_first / 7 : my_column;
            read_input_share(
                rows,
                destination,
                row_tile,
                k_half_first + share_k_first,
                share_tiles,
                rotation,
                first_row,
                tile_height);
        }
    }

    void publish_ready() {
        invalidate_l1_cache();
        for (uint32_t i = 0; i < num_watched; ++i) {  // (any order: the directions land their row tiles independently)
            const uint32_t entry = moe_block_args::arg(watched + i), step = entry & 0xFF;
            if ((watched_done >> i & 1) || *counter(word(STEP_LANDED, step)) < expected) {
                continue;
            }
            for (uint32_t column = entry >> 8 & 0xFF; column < (entry >> 16); ++column) {
                if (column != my_column && transports(column)) {
                    noc_semaphore_inc(peer(column, word(STEP_LANDED, step)), 1);
                }
            }
            watched_done |= 1u << i;
        }
        // (my own share tilized)
        while (owned < own_steps && cb_pages_available_at_front(CB_LANDING, max_share_tiles * (owned + 1))) {
            noc_semaphore_inc(get_noc_addr(word(STEP_LANDED, owned)), 1);
            ++owned;
        }
        if (has_next_window) {
            // Publish the next block's local rows while projecting the current block.
            while (prefetched < own_steps &&
                   cb_pages_available_at_front(CB_LANDING, max_share_tiles * (max_steps + prefetched + 1))) {
                noc_semaphore_inc(get_noc_addr(word(STEP_LANDED, prefetched) + STEP_WORDS_BYTES), 1);
                ++prefetched;
            }
        }
        if (relay && weight_ready(words_base, wpart)) {
            // This worker has already published its W range down the
            // regular column. Supply the displaced worker on NoC 1.
            const uint32_t dest_x = displaced & 65535, dest_y = displaced >> 16;
            const uint32_t k0 = moe_block_args::arg(w_k_bounds + wpart);
            const uint32_t k1 = moe_block_args::arg(w_k_bounds + wpart + 1);
            const uint32_t source = weight_start + k0 * column_tiles * w_tile_bytes;
            noc_async_write(source, get_noc_addr(dest_x, dest_y, source), (k1 - k0) * column_tiles * w_tile_bytes);
            noc_async_write_barrier();
            // A displaced worker is outside the multicast. Publish its ready word after the unicast.
            const uint32_t flag = reinterpret_cast<uint32_t>(weight_flag(words_base, wpart));
            noc_async_write(flag, get_noc_addr(dest_x, dest_y, flag), sizeof(uint32_t));
            relay = false;
        }
        // (W' K range w_ranges_pushed landed: to the compute, in K order)
        while (w_ranges_pushed < num_pairs && weight_ready(words_base, w_ranges_pushed)) {
            const uint32_t tiles = (moe_block_args::arg(w_k_bounds + w_ranges_pushed + 1) -
                                    moe_block_args::arg(w_k_bounds + w_ranges_pushed)) *
                                   column_tiles;
            cb_reserve_back(CB_UP_WEIGHTS, tiles);
            cb_push_back(CB_UP_WEIGHTS, tiles);
            ++w_ranges_pushed;
        }
    }

    void pump() {
        publish_ready();
        if (!transports(my_column)) {
            return;
        }
        // my share of step next_share: landed, its ring slot free on the whole row, my turn in the row (column
        // order)
        const uint32_t global_step = block_first_step + next_share;
        // Start the next window's local multicasts
        // while exchanging the previous block's final partial sums.
        const bool extra = next_share >= steps;
        const uint32_t step = extra ? next_share - steps : next_share;
        const uint32_t offset = extra ? STEP_WORDS_BYTES : 0;
        const uint32_t slot = landing_step(step, transport_mask != 0, pair);
        if ((extra && (!has_next_window || step >= prefetched)) ||
            *counter(word(STEP_LANDED, slot) + offset) < expected || global_step >= row_progress + lookahead) {
            return;
        }
        if (previous > 0 && *counter(share_word(step, previous - 1) + offset) < expected) {
            return;
        }
        DeviceZoneScopedN("TL-SHARE");
        const uint32_t source = landing + (slot + (extra ? max_steps : 0)) * max_share_tiles * tile_bytes;
        const uint32_t destination = ring + ((global_step % ring_slots) * k_half_tiles + share_k_first) * tile_bytes;
        // The folded row has nine contiguous cores and two displaced peers.
        if (fold) {
            constexpr uint32_t n = 9;
            if (my_column < n) {
                noc_async_write_multicast_loopback_src(
                    source, folded_row(destination), share_tiles * tile_bytes, n, /*linked=*/true);
                noc_semaphore_set_multicast_loopback_src(
                    word(STEP_SHARES, 0), folded_row(share_word(step, my_column) + offset), n);
            } else {
                noc_async_write_multicast(
                    source, folded_row(destination), share_tiles * tile_bytes, n, /*linked=*/true);
                noc_semaphore_set_multicast(word(STEP_SHARES, 0), folded_row(share_word(step, my_column) + offset), n);
            }
            for (uint32_t c = 9; c < 11; ++c) {
                noc_async_write(source, peer(c, destination), share_tiles * tile_bytes);
            }
            // Both unicast ranges must arrive before either ready increment.
            noc_async_write_barrier();
            for (uint32_t c = 9; c < 11; ++c) {
                noc_semaphore_inc(peer(c, share_word(step, my_column) + offset), 1);
            }
        } else {
            // On full rows the arrival word follows the same route as the share.
            noc_async_write_multicast_loopback_src(
                source, row(destination), share_tiles * tile_bytes, engine_columns, /*linked=*/linked_weights);
            noc_semaphore_set_multicast_loopback_src(
                word(STEP_SHARES, 0), row(share_word(step, my_column) + offset), engine_columns);
        }
        ++next_share;
        if (extra) {
            ++ahead;
        }
    }

    FORCE_INLINE void wait(volatile tt_l1_ptr uint32_t* value, uint32_t target) {
        while (*value < target) {
            pump();
        }
    }

    FORCE_INLINE void barrier() {
        while (!ncrisc_noc_nonposted_writes_flushed(noc_index)) {
            pump();
        }
    }

    FORCE_INLINE void wait_front(uint32_t cb, uint32_t pages) {
        while (!cb_pages_available_at_front(cb, pages)) {
            pump();
        }
        cb_wait_front(cb, pages);
    }

    void publish_step(uint32_t step) {
        const uint32_t global_step = block_first_step + step;
        {
            DeviceZoneScopedN("TL-AWAIT");
            constexpr uint32_t panels = panel_columns < engine_columns ? 2 : 1;
            // Columns 5..7 need at most 41 K tiles to square their inputs.
            // Six of the eight owners cover 42 tiles through column seven.
            const bool third_quarter = moe_tail_transport::is_short_projection(transport_mask, row_blocks, max_steps) &&
                                       my_column >= 5 && my_column <= 7;
            uint32_t column = 0;
            for (uint32_t panel = 1; panel <= panels; ++panel) {
                const uint32_t until = panel == panels ? engine_columns : (third_quarter ? 8 : panel_columns);
                const uint32_t panel_tiles = third_quarter ? (panel == 1 ? 42 : 14) : k_half_tiles / panels;
                for (; column < until; ++column) {
                    if (transports(column)) {
                        wait(counter(share_word(step, column)), expected);
                    }
                }
                cb_reserve_back(CB_RING, panel_tiles);
                cb_push_back(CB_RING, panel_tiles);
            }
        }
        // All columns use the same double-buffered sum address. By the time
        // a column publishes squares for g, its compute has consumed sum g-2.
        // Thus receiving the whole row also grants permission to reuse that slot.
        cb_reserve_back(CB_SUM_OF_SQUARES, 1);
        const uint32_t sum = get_write_ptr(CB_SUM_OF_SQUARES);
        {
            // Step g can now feed g+1 while waiting for squares. With at least
            // three slots, g+1 overwrites at most g-2, already retired by the
            // whole row when the reducer returned the sum for g-1.
            if constexpr (pace_on_publish) {
                row_progress = global_step;
            }
            DeviceZoneScopedN("TL-PWAIT");
            wait_front(CB_MY_SQUARES, 1);
            const uint32_t ready = word(STEP_SQUARES, step);
            // Compute packs the reducer's own square directly into its row slot.
            if (my_column != reduction_column) {
                const uint32_t destination =
                    row_squares + ((global_step % ring_slots) * engine_columns + my_column) * fp32_tile_bytes;
                noc_async_write(get_read_ptr(CB_MY_SQUARES), peer(reduction_column, destination), fp32_tile_bytes);
                barrier();
                noc_semaphore_inc(peer(reduction_column, ready), 1);
            }
            cb_pop_front(CB_MY_SQUARES, 1);
            if (my_column == reduction_column) {
                wait(counter(word(STEP_SQUARES, step)), expected * (engine_columns - 1));
                cb_reserve_back(CB_ROW_SQUARES, engine_columns);
                cb_push_back(CB_ROW_SQUARES, engine_columns);
                wait_front(CB_MY_SQUARES, 1);
                // The second token confirms the reducer packed the sum into its final slot.
                if constexpr (row_blocks == 1 && panel_columns < engine_columns) {
                    noc_async_write_multicast(sum, row(sum), fp32_tile_bytes, engine_columns - 1);
                    // Send readiness after the data on the same multicast VC.
                    // Exclude the reducer to preserve its arrival count.
                    noc_semaphore_set_multicast(word(STEP_SHARES, 0), row(ready), engine_columns - 1);
                    barrier();
                } else {
                    for (uint32_t i = 0; i < engine_columns; ++i) {
                        if (i != my_column) {
                            noc_async_write(sum, peer(i, sum), fp32_tile_bytes);
                        }
                    }
                    barrier();
                    for (uint32_t i = 0; i < engine_columns; ++i) {
                        if (i != my_column) {
                            noc_semaphore_inc(peer(i, ready), 1);
                        }
                    }
                }
                cb_pop_front(CB_MY_SQUARES, 1);
            } else {
                wait(counter(word(STEP_SQUARES, step)), expected);
            }
            // The sum also confirms all columns have retired the preceding ring slot.
            if constexpr (!pace_on_publish) {
                row_progress = global_step;
            }
        }
        cb_push_back(CB_SUM_OF_SQUARES, 1);
        // The reader exchanges partials on NoC 0. Publish the sum only
        // after the data is ready, even when reusing a landing window.
        if (!delegates_output(my_column, reduction_column)) {
            *counter(word(STEP_SHARES, SUM_READY_SLOT)) = global_step + 1;
        }
    }

    void run() {
        // Only senders participate in the row multicast chain.
        while (previous > 0 && !transports(previous - 1)) {
            --previous;
        }
        load_input();
        for (uint32_t block = 0; block < row_blocks; ++block) {
            const uint32_t window = block % resident_blocks;
            landing = landing_base + window * max_steps * max_share_tiles * tile_bytes;
            words = words_base + window * STEP_WORDS_BYTES;
            block_first_step = block * steps;  // (global: the slots and the cumulative semaphores)
            // Writers and ports share a gate when they reuse the landing window.
            if (!pipeline_blocks || block == 0) {
                volatile tt_l1_ptr uint32_t* go = semaphore(BLOCK_GATE_GO_SEM);
                while (*go == 0) {
                    invalidate_l1_cache();
                }
                *go = 0;
            }
            if (block == 0 && writer_input) {
                // The gate guarantees that the reader has cleared the ready word.
                noc_async_read_barrier();
                *counter(word(STEP_SHARES, INPUT_READY_SLOT)) = 1;
            }
            // Retire the previous window. Pipelined calls never reuse landing addresses.
            if (block > 0) {
                cb_wait_front(CB_LANDING, max_steps * max_share_tiles);
                cb_pop_front(CB_LANDING, max_steps * max_share_tiles);
            }
            expected = block / resident_blocks + 1;
            *counter(word(STEP_SHARES, 0)) = expected;  // (the share words' source)
            next_share = ahead;
            owned = prefetched;
            watched_done = 0;
            // The carried counts belong to this block. Start the next window at zero.
            ahead = 0;
            prefetched = 0;
            has_next_window = pipeline_blocks && block + 1 < row_blocks;
            for (uint32_t step = 0; step < steps; ++step) {
                publish_step(step);
            }
            while (relay || w_ranges_pushed < num_pairs || (transports(my_column) && next_share < steps) ||
                   owned < own_steps || watched_done != (num_watched ? (2u << (num_watched - 1)) - 1 : 0u)) {
                pump();
            }
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            if (!pipeline_blocks && block + 1 < row_blocks) {
                if constexpr (ring_slots == 1) {
                    // With no spare slot, every column must release its input before the next multicast.
                    cb_reserve_back(CB_RING, k_half_tiles);
                    row_progress = block_first_step + steps;
                }
                noc_semaphore_inc(
                    get_noc_addr(lead_xy & 0xFFFF, lead_xy >> 16, get_semaphore(BLOCK_GATE_COUNT_SEM)), 1);
                noc_async_atomic_barrier();
            }
        }
    }
};

void kernel_main() {
    moe_block_args::load();
    RowWriter writer;
    writer.run();
}
