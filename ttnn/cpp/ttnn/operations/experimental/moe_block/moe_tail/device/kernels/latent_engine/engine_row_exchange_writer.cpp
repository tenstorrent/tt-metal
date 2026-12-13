// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// engine_row_exchange_writer: a latent engine core's writer - shares along the row and partner exchange
// Runs on: latent engine cores (plan.engine_cores, engine_columns x 2 num_pairs), RISCV_1 (NCRISC), NoC 1
// Responsibilities:
//  - reads selected local input shares into the first block's empty own-row buffer
//  - multicasts my landed / tilized share of each step along my row (NoC 1) into the row's ring slots + its share word;
//    sends squares to one reducer and distributes the sum. Outside the NoC0 path it also sends partner partials
//    (CB_EXCHANGE_RECEIVE / PARTNER_EXCHANGE_SEM)
//  - watcher: counts a landed step for the other cores of its column group.
//    Feeds the compute its CBs, waits for BLOCK_GATE_GO_SEM and counts in
//    on the lead (BLOCK_GATE_COUNT_SEM) after each block but the last
// Note: the landing, ring, squares and exchange slots are CBs at one address on every engine core of every chip; their
//       bases are read before this kernel pushes any of them

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/engine_input.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/short_ports.hpp"
#include "api/debug/kernel_profiler.hpp"

namespace short_ports = moe_tail_short_ports;

constexpr uint32_t row_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);

// The reader reserves column nine's unused arrival word for one
// weight suffix per worker on the four-step rectangular layout.
FORCE_INLINE void progress_weight_read() {
    const uint32_t slot_base = get_write_ptr(CB_STEP_WORDS);
    if constexpr (split_input) {
        auto* const request = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_base + share_word_offset(0, 9));
        // Size in bytes while pending, one while in flight, zero when done.
        const uint32_t bytes = *request;
        if (bytes > 1) {
            const uint32_t owner = get_absolute_logical_y() % num_pairs;
            if (!owner || weight_ready(true, slot_base, owner - 1)) {
                noc_async_read(get_noc_addr_from_bank_id<true>(request[1], request[2]), request[3], bytes);
                *request = 1;
            }
        } else if (bytes && ncrisc_noc_reads_flushed(noc_index)) {
            noc_async_read_barrier();
            *request = 0;
        }
    }
}

void kernel_main() {
    load_engine_args<true>();
    constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;       // (landing, ring: bfloat16)
    constexpr uint32_t fp32_tile_bytes = moe_block_tiles::kFp32TileBytes;  // (squares, exchange: fp32)
    const uint32_t landing_base = get_write_ptr(CB_LANDING), ring = get_write_ptr(CB_RING);
    const uint32_t row_squares = get_write_ptr(CB_ROW_SQUARES), exchange_receive = get_write_ptr(CB_EXCHANGE_RECEIVE);
    size_t arg_index = 0;
    const uint32_t column_tiles = moe_block_args::arg(arg_index++);
    const uint32_t finished_count = moe_block_args::arg(arg_index++), share_k_first = moe_block_args::arg(arg_index++);
    const uint32_t share_k_end = moe_block_args::arg(arg_index++);
    // (my row's left and right end NoC x, my column)
    const uint32_t row_left_x = moe_block_args::arg(arg_index++), row_right_x = moe_block_args::arg(arg_index++);
    const uint32_t my_column = moe_block_args::arg(arg_index++);
    constexpr uint32_t max_share_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kMaxShareTiles);
    const uint32_t my_y = moe_block_args::arg(arg_index++);
    const uint32_t partner_xy = moe_block_args::arg(arg_index++);
    const uint32_t words_base = get_write_ptr(CB_STEP_WORDS), steps = moe_block_args::arg(arg_index++);
    const uint32_t own_steps = moe_block_args::arg(arg_index++);
    // (my row's packed NoC x/y by column; W' K range bounds)
    const uint32_t row_xs = arg_index, w_k_bounds = row_xs + engine_columns;
    // (the steps I watch: a landed row tile's last share is mine - its port's one fused increment, behind the row's
    // other shares on that link - so I count it landed for the other cores of its group: step | first column << 8 | end
    // column << 16)
    const uint32_t num_watched = moe_block_args::arg(w_k_bounds + num_pairs + 1);
    const uint32_t watched = w_k_bounds + num_pairs + 2;
    const uint32_t lead_xy = moe_block_args::arg(watched + max_steps);  // (the gate's lead core: x | y << 16)
    // (NOC1: the multicast rectangle's right end first)
    auto row = [&](uint32_t address) { return get_noc_multicast_addr(row_right_x, my_y, row_left_x, my_y, address); };
    const uint32_t share_tiles = share_k_end - share_k_first;
    // Only senders participate in the row multicast chain. The other workers
    // wait for the same complete panels and perform the usual reduction and matmul.
    constexpr uint32_t transport_mask = get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask);
    constexpr bool linked_weights = use_weight_flags(transport_mask);
    auto transports = [](uint32_t column) { return !transport_mask || ((transport_mask >> column) & 1); };
    uint32_t previous = my_column;
    while (previous > 0 && !transports(previous - 1)) {
        --previous;
    }
    constexpr uint32_t reduction_column = get_named_compile_time_arg_val(moe_tail_named_args::kReductionColumn);
    auto xx = [&](uint32_t c) { return moe_block_args::arg(row_xs + c) & 65535; };
    auto yy = [&](uint32_t c) { return moe_block_args::arg(row_xs + c) >> 16; };
    const bool fold = finish_workers && moe_block_args::arg(watched + max_steps + 1) != 0;
    const uint32_t reducer_x = xx(reduction_column), reducer_y = yy(reduction_column);
    const uint32_t weight_start = get_write_ptr(CB_UP_WEIGHTS);
    const uint32_t displaced = finish_workers ? moe_block_args::arg(watched + max_steps + 2) : 0;
    const uint32_t wpart = finish_workers ? moe_block_args::arg(watched + max_steps + 3) : 0;
    bool relay = wpart > 0 && wpart < 5;
    uint32_t w_ranges_pushed = 0;  // (W' K ranges pushed to the compute: once a call - resident for every block)
    // Prefixes of the next window that have been tilized and multicast, respectively.
    uint32_t prefetched = 0, ahead = 0;
    // Before the gate, CB_OWN_ROWS is empty and holds max_own_steps full shares.
    // Use its fixed slots for block zero only. The reader alone advances the CB.
    const uint32_t input_offset = watched + max_steps + 1 + (finish_workers ? 3 : 0);
    const uint32_t pair = moe_block_args::arg(input_offset + 1);
    const bool writer_input = split_input || writer_reads_input(share_k_first, pair);
    const bool separate_rows = publish_rows_separately(pair, share_tiles);
    if (writer_input) {
        constexpr auto input_args = TensorAccessorArgs<0>();
        constexpr uint32_t tile_row_bytes = tile_bytes / tt::constants::TILE_HEIGHT;
        const auto rows = TensorAccessor(input_args, moe_block_args::arg(input_offset), latent_tiles * tile_row_bytes);
        const uint32_t k_half_first = moe_block_args::arg(input_offset + 2);
        const uint32_t base = get_write_ptr(CB_OWN_ROWS);
        const uint32_t begin = launch_input && pair < input_pairs ? 1 : 0;
        for (uint32_t step = begin; share_tiles && step < own_steps; ++step) {
            if (separate_rows) {
                noc_async_read_set_trid(step + 1);
            }
            const uint32_t row_tile = step_row_tile(step, pair);
            const uint32_t destination = base + step * max_share_tiles * tile_bytes;
            const uint32_t first_row = split_input ? input_reader_rows(share_k_first) : 0;
            for (uint32_t j = first_row; j < tt::constants::TILE_HEIGHT; ++j) {
                const uint32_t i =
                    split_input ? input_row(j, pair, share_k_first) : (j + my_column) % tt::constants::TILE_HEIGHT;
                noc_async_read(
                    rows.get_noc_addr(
                        row_tile * tt::constants::TILE_HEIGHT + i, (k_half_first + share_k_first) * tile_row_bytes),
                    destination + i * share_tiles * tile_row_bytes,
                    share_tiles * tile_row_bytes);
            }
        }
    }
    uint32_t row_progress = 0;
    for (uint32_t block = 0; block < row_blocks; ++block) {
        const uint32_t window = block % resident_blocks;
        const uint32_t landing = landing_base + window * max_steps * max_share_tiles * tile_bytes;
        const uint32_t words = words_base + window * STEP_WORDS_BYTES;
        auto word = [&](uint32_t kind, uint32_t step) { return words + step_word_offset(kind, step); };
        auto word_value = [&](uint32_t kind, uint32_t step) {
            return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(word(kind, step));
        };
        // (the row's shares of `step` in: a word a column, set to the block's count by its share's multicast right
        // behind the data - same NoC, same VC, so in order: no write barrier between, the chain's next core goes on
        // seeing it)
        auto share_word = [&](uint32_t step, uint32_t column) { return words + share_word_offset(step, column); };
        auto share_word_value = [&](uint32_t step, uint32_t column) {
            return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(share_word(step, column));
        };
        const uint32_t block_first_step = block * steps;  // (global: the slots and the cumulative semaphores)
        // (block 0: this call's words zeroed on every engine core; block b > 0: every engine writer and port reader
        // done with block b - 1 - the gate's go, TL-ZGATE / TL-LGATE)
        if (!pipeline_blocks || block == 0) {
            volatile tt_l1_ptr uint32_t* go = semaphore(BLOCK_GATE_GO_SEM);
            while (*go == 0) {
                invalidate_l1_cache();
            }
            *go = 0;                          // (re-arm: one set a gate)
            row_progress = block_first_step;  // all readers of the old window have retired
        }
        if (block == 0 && writer_input) {
            // The gate guarantees that the reader has cleared the ready word.
            if (separate_rows) {
                noc_async_read_barrier_with_trid(1);
                *word_value(STEP_SHARES, INPUT_READY_SLOT) = 1;
                noc_async_read_barrier_with_trid(2);
                *word_value(STEP_SHARES, INPUT_READY_SLOT + 1) = 1;
            } else {
                noc_async_read_barrier();
                *word_value(STEP_SHARES, INPUT_READY_SLOT) = 1;
            }
        }
        // Retire the previous window. Pipelined calls never reuse landing addresses.
        if (block > 0) {
            cb_wait_front(CB_LANDING, max_steps * max_share_tiles);
            cb_pop_front(CB_LANDING, max_steps * max_share_tiles);
        }
        const uint32_t expected = block / resident_blocks + 1;
        *word_value(STEP_SHARES, 0) = expected;  // (the share words' source)
        if constexpr (reader_exchange || finish_workers) {
            *word_value(STEP_SHARES, PARTNER_XY_SLOT) = partner_xy;
        }
        uint32_t next_share = ahead, owned = prefetched, watched_done = 0;
        // The carried counts belong to this block. Start the next window at zero.
        ahead = 0;
        prefetched = 0;
        const bool has_next_window = pipeline_blocks && block + 1 < row_blocks;
        // NoC 0 publishes this request before the zero gate. Poll for
        // completion while driving row transfers. It is safe to acknowledge
        // only after the NoC 1 read barrier retires the suffix.
        auto publish_ready = [&]() {
            invalidate_l1_cache();
            if constexpr (split_input) {
                progress_weight_read();
            }
            for (uint32_t i = 0; i < num_watched;
                 ++i) {  // (any order: the directions land their row tiles independently)
                const uint32_t entry = moe_block_args::arg(watched + i), step = entry & 0xFF;
                if ((watched_done >> i & 1) || *word_value(STEP_LANDED, step) < expected) {
                    continue;
                }
                for (uint32_t column = entry >> 8 & 0xFF; column < (entry >> 16); ++column) {
                    if (column != my_column && transports(column)) {
                        noc_semaphore_inc(get_noc_addr(xx(column), yy(column), word(STEP_LANDED, step)), 1);
                    }
                }
                watched_done |= 1u << i;
            }
            // (my own share tilized)
            while (owned < own_steps && cb_pages_available_at_front(CB_LANDING, max_share_tiles * (owned + 1))) {
                if constexpr (get_named_compile_time_arg_val(moe_tail_named_args::kDirectStart) != 0) {
                    // The first two owners send a full share to the port-local landing
                    // buffers. Neither port reads these bytes through its staging CB.
                    if (short_ports::pushes(pair, my_column)) {
                        const bool lower = moe_block_args::arg(input_offset + 2) != 0;
                        auto port = [](uint32_t row) {
                            return get_virtual_coord_from_worker_logical_coord(short_ports::port_column(row), row);
                        };
                        const auto forward = port(short_ports::forward_row(lower));
                        const auto backward = port(short_ports::backward_row(lower));
                        const uint32_t address = landing_base + share_k_first * tile_bytes;
                        auto copy = [&](coord_t xy) {
                            noc_async_write(landing_base, get_noc_addr(xy.x, xy.y, address), share_tiles * tile_bytes);
                        };
                        auto signal = [&](coord_t xy) {
                            noc_semaphore_inc(
                                get_noc_addr(xy.x, xy.y, get_semaphore(PORT_WRITER_GO_SEM)),
                                short_ports::ready_bit(my_column));
                        };
                        copy(backward);
                        copy(forward);
                        noc_async_write_barrier();
                        signal(backward);
                        signal(forward);
                    }
                }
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
            if (relay && weight_ready(linked_weights, words_base, wpart)) {
                // This worker has already published its W range down the
                // regular column. Supply the displaced worker on NoC 1.
                const uint32_t dest_x = displaced & 65535, dest_y = displaced >> 16;
                const uint32_t k0 = moe_block_args::arg(w_k_bounds + wpart);
                const uint32_t k1 = moe_block_args::arg(w_k_bounds + wpart + 1);
                const uint32_t source = weight_start + k0 * column_tiles * w_tile_bytes;
                noc_async_write(source, get_noc_addr(dest_x, dest_y, source), (k1 - k0) * column_tiles * w_tile_bytes);
                noc_async_write_barrier();
                if constexpr (linked_weights) {
                    // The displaced worker is outside the column multicast. Its
                    // unicast has completed before we copy the same ready word.
                    const uint32_t flag = reinterpret_cast<uint32_t>(weight_flag(words_base, wpart));
                    noc_async_write(flag, get_noc_addr(dest_x, dest_y, flag), sizeof(uint32_t));
                } else {
                    noc_semaphore_inc(get_noc_addr(dest_x, dest_y, get_semaphore(W_LOADED_SEM)), 1u << wpart);
                }
                relay = false;
            }
            // (W' K range w_ranges_pushed landed: to the compute, in K order)
            while (w_ranges_pushed < num_pairs && weight_ready(linked_weights, words_base, w_ranges_pushed)) {
                const uint32_t tiles = (moe_block_args::arg(w_k_bounds + w_ranges_pushed + 1) -
                                        moe_block_args::arg(w_k_bounds + w_ranges_pushed)) *
                                       column_tiles;
                cb_reserve_back(CB_UP_WEIGHTS, tiles);
                cb_push_back(CB_UP_WEIGHTS, tiles);
                ++w_ranges_pushed;
            }
        };
#ifdef MOE_TAIL_ISOLATE_GATHER
        // Keep the engine and the output checks intact, but postpone row multicast until
        // the lead sees all local receivers. The ports still relay over the normal route.
        // A weight arrival can race the relay check inside publish_ready(). A
        // non-sender may never poll again before the displaced peer counts in.
        while (relay || owned < own_steps || w_ranges_pushed < num_pairs) {
            publish_ready();
        }
        noc_async_atomic_barrier();
        auto count_in = [&](uint32_t id) {
            noc_semaphore_inc(get_noc_addr(lead_xy & 0xFFFF, lead_xy >> 16, get_semaphore(id)), 1);
        };
        count_in(BLOCK_GATE_COUNT_SEM);
        // Projection-only columns count in at both gates but receive no remote shares.
        for (uint32_t step = 0; transports(my_column) && step < steps; ++step) {
            while (*word_value(STEP_LANDED, step) < expected) {
                publish_ready();
            }
        }
        while (watched_done != (num_watched ? (2u << (num_watched - 1)) - 1 : 0u)) {
            publish_ready();
        }
        count_in(W_GATE_COUNT_SEM);
        noc_semaphore_wait(semaphore(W_GATE_GO_SEM), 1);
        *semaphore(W_GATE_GO_SEM) = 0;
#endif
        // Pace row multicasts so they leave bandwidth for the gather ports.
        constexpr uint32_t panel_columns = get_named_compile_time_arg_val(moe_tail_named_args::kPanelColumns);
        constexpr bool short_call = row_blocks == 1 && panel_columns < engine_columns && ring_slots > 2;
        // With four steps the reducer projects before returning the row sum.
        // Start the next multicast once both input panels are published so it
        // can overlap that projection. The eight-step window keeps its pacing.
        constexpr bool pace_on_publish =
            (finish_workers && pipeline_blocks && ring_slots >= 3) || (short_call && linked_weights && max_steps == 4);
        constexpr uint32_t lookahead = (pace_on_publish || short_call) ? 2 : ring_slots;
        auto pump = [&]() {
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
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(word(STEP_LANDED, slot) + offset) < expected ||
                global_step >= row_progress + lookahead) {
                return;
            }
            if (previous > 0 &&
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(share_word(step, previous - 1) + offset) < expected) {
                return;
            }
            DeviceZoneScopedN("TL-SHARE");
            const uint32_t source = landing + (slot + (extra ? max_steps : 0)) * max_share_tiles * tile_bytes;
            const uint32_t destination =
                ring + ((global_step % ring_slots) * k_half_tiles + share_k_first) * tile_bytes;
            // The nine contiguous workers share one multicast. The other two
            // receive unicasts, acknowledged before their ready increments.
            constexpr bool split_fold =
                finish_workers && transport_mask == moe_tail_transport::kFolded && engine_columns == 11;
            auto publish = [&](uint32_t first, uint32_t last) {
                auto range = [&](uint32_t a) {
                    return get_noc_multicast_addr(xx(last), yy(last), xx(first), yy(first), a);
                };
                const uint32_t n = last - first + 1;
                if (my_column >= first && my_column <= last) {
                    noc_async_write_multicast_loopback_src(
                        source, range(destination), share_tiles * tile_bytes, n, /*linked=*/split_fold);
                    noc_semaphore_set_multicast_loopback_src(
                        word(STEP_SHARES, 0), range(share_word(step, my_column) + offset), n);
                } else {
                    noc_async_write_multicast(
                        source, range(destination), share_tiles * tile_bytes, n, /*linked=*/split_fold);
                    noc_semaphore_set_multicast(word(STEP_SHARES, 0), range(share_word(step, my_column) + offset), n);
                }
            };
            if (fold) {
                if constexpr (split_fold) {
                    // Each active owner has seven tiles. Start both displaced copies
                    // before the linked multicast, then send the remaining tile.
                    constexpr uint32_t prefix = 6 * tile_bytes;
                    noc_async_write(source, get_noc_addr(xx(10), yy(10), destination), prefix);
                    noc_async_write(source, get_noc_addr(xx(9), yy(9), destination), prefix);
                    publish(0, 8);
                    noc_async_write(source + prefix, get_noc_addr(xx(10), yy(10), destination + prefix), tile_bytes);
                    noc_async_write(source + prefix, get_noc_addr(xx(9), yy(9), destination + prefix), tile_bytes);
                } else {
                    publish(0, 8);
                    for (uint32_t c = 9; c < 11; ++c) {
                        noc_async_write(source, get_noc_addr(xx(c), yy(c), destination), share_tiles * tile_bytes);
                    }
                }
                // Both unicast ranges must arrive before either ready increment.
                noc_async_write_barrier();
                for (uint32_t c = 9; c < 11; ++c) {
                    noc_semaphore_inc(get_noc_addr(xx(c), yy(c), share_word(step, my_column) + offset), 1);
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
        };
        auto wait = [&](volatile tt_l1_ptr uint32_t* counter, uint32_t target) {
            while (*counter < target) {
                pump();
            }
        };
        auto barrier = [&]() {  // (my writes acked - the chain's next share of mine meanwhile: a hop waits on my pump)
            while (!ncrisc_noc_nonposted_writes_flushed(noc_index)) {
                pump();
            }
        };
        auto wait_front = [&](uint32_t cb, uint32_t pages) {
            while (!cb_pages_available_at_front(cb, pages)) {
                pump();
            }
            cb_wait_front(cb, pages);
        };
        for (uint32_t step = 0; step < steps; ++step) {
            const uint32_t global_step = block_first_step + step;
            {
                DeviceZoneScopedN("TL-AWAIT");
                constexpr bool early_panel = edge_finish && row_blocks == 1 && max_steps == 8 && k_half_tiles == 56 &&
                                             engine_columns == 11 && panel_columns == 5 &&
                                             transport_mask == moe_tail_transport::kRectangular;
                const uint32_t front = !early_panel     ? 0u
                                       : my_column == 0 ? 7u
                                       : my_column == 1 ? 14u
                                       : my_column == 2 ? 21u
                                       : my_column == 3 ? 21u
                                                        : 0u;
                // On the final two-block step the writer publishes K in runs of 28, 21 and 7.
                // Only complete seven-tile owners count. The last two owners
                // share a fabric notification but multicast separately on the row.
                const bool stream49 = finish_workers && pipeline_blocks && row_blocks == 2 && engine_columns == 11 &&
                                      k_half_tiles == 56 && panel_columns == 5 &&
                                      transport_mask == moe_tail_transport::kFolded && block == 1 && step + 1 == steps;
                if (stream49) {
                    uint32_t pushed = 0;
                    for (uint32_t col = 0; col < engine_columns; ++col) {
                        if (!transports(col)) {
                            continue;
                        }
                        wait(share_word_value(step, col), expected);
                        if (col == 4 || col == 9 || col == 10) {
                            const uint32_t end = col == 4 ? 28 : col == 9 ? 49 : 56;
                            cb_reserve_back(CB_RING, end - pushed);
                            cb_push_back(CB_RING, end - pushed);
                            pushed = end;
                        }
                    }
                } else if (front) {
                    // Columns 1..4 each supply seven tiles of the first panel.
                    // Publish the local square range, the rest of that panel,
                    // then the entire second panel.
                    uint32_t pushed = 0;
                    for (uint32_t col = 0; col < engine_columns; ++col) {
                        if (transports(col)) {
                            wait(share_word_value(step, col), expected);
                            const uint32_t end = (col < 5 ? col : 8) * 7;
                            if (col < 5 && (end == front || end == 28)) {
                                cb_reserve_back(CB_RING, end - pushed);
                                cb_push_back(CB_RING, end - pushed);
                                pushed = end;
                            }
                        }
                    }
                    cb_reserve_back(CB_RING, 56 - pushed);
                    cb_push_back(CB_RING, 56 - pushed);
                } else if constexpr (early_panel) {
                    // On the last step columns 5..8 can square after seven owners.
                    // Keep the 28-tile front for starting projection, then publish
                    // another 21 tiles before waiting for the last seven.
                    const bool partial = (step + 1 == steps) && my_column >= 5 && my_column <= 8;
                    uint32_t col = 0, pushed = 0;
                    for (uint32_t panel = 0; panel < (partial ? 3u : 2u); ++panel) {
                        const uint32_t until = panel == 0 ? 5 : panel == 1 && partial ? 10 : engine_columns;
                        const uint32_t end = panel == 0 ? 28 : panel == 1 && partial ? 49 : 56;
                        for (; col < until; ++col) {
                            if (transports(col)) {
                                wait(share_word_value(step, col), expected);
                            }
                        }
                        cb_reserve_back(CB_RING, end - pushed);
                        cb_push_back(CB_RING, end - pushed);
                        pushed = end;
                    }
                } else {
                    constexpr uint32_t panels = panel_columns < engine_columns ? 2 : 1;
                    // Columns 5..7 need at most 41 K tiles to square their inputs.
                    // Six of the eight owners cover 42 tiles through column seven.
                    const bool third_quarter = row_blocks == 1 && max_steps == 4 && k_half_tiles == 56 &&
                                               engine_columns == 11 && panel_columns == 5 &&
                                               transport_mask == moe_tail_transport::kRectangular && my_column >= 5 &&
                                               my_column <= 7;
                    uint32_t column = 0;
                    for (uint32_t panel = 1; panel <= panels; ++panel) {
                        const uint32_t until = panel == panels ? engine_columns : (third_quarter ? 8 : panel_columns);
                        const uint32_t panel_tiles = third_quarter ? (panel == 1 ? 42 : 14) : k_half_tiles / panels;
                        for (; column < until; ++column) {
                            if (transports(column)) {
                                wait(share_word_value(step, column), expected);
                            }
                        }
                        cb_reserve_back(CB_RING, panel_tiles);
                        cb_push_back(CB_RING, panel_tiles);
                    }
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
                // On the seven-tile schedule the reducer packed its own
                // partial directly into the row. Its CB token is the local
                // completion fence. Count only remote arrivals on the NoC.
                constexpr uint32_t arrivals = engine_columns - (transport_mask != 0);
                if (!transport_mask || my_column != reduction_column) {
                    const uint32_t destination =
                        row_squares + ((global_step % ring_slots) * engine_columns + my_column) * fp32_tile_bytes;
                    noc_async_write(
                        get_read_ptr(CB_MY_SQUARES), get_noc_addr(reducer_x, reducer_y, destination), fp32_tile_bytes);
                    barrier();
                    noc_semaphore_inc(get_noc_addr(reducer_x, reducer_y, ready), 1);
                }
                cb_pop_front(CB_MY_SQUARES, 1);
                if (my_column == reduction_column) {
                    wait(word_value(STEP_SQUARES, step), expected * arrivals);
                    cb_reserve_back(CB_ROW_SQUARES, engine_columns);
                    cb_push_back(CB_ROW_SQUARES, engine_columns);
                    wait_front(CB_MY_SQUARES, 1);
                    // The second token confirms that the sum is packed.
                    // With a direct pack only the other workers need a copy.
                    const uint32_t source = transport_mask ? sum : get_read_ptr(CB_MY_SQUARES);
                    if constexpr (row_blocks == 1 && panel_columns < engine_columns && !finish_workers) {
                        if constexpr (transport_mask != 0) {
                            noc_async_write_multicast(source, row(sum), fp32_tile_bytes, engine_columns - 1);
                        } else {
                            noc_async_write_multicast_loopback_src(source, row(sum), fp32_tile_bytes, engine_columns);
                        }
                        // Send readiness after the data on the same multicast VC.
                        // Exclude the reducer to preserve its arrival count.
                        noc_semaphore_set_multicast(word(STEP_SHARES, 0), row(ready), engine_columns - 1);
                        barrier();
                    } else {
                        for (uint32_t i = 0; i < engine_columns; ++i) {
                            if (!transport_mask || i != my_column) {
                                noc_async_write(source, get_noc_addr(xx(i), yy(i), sum), fp32_tile_bytes);
                            }
                        }
                        barrier();
                        for (uint32_t i = 0; i < engine_columns; ++i) {
                            if (i != my_column) {
                                noc_semaphore_inc(get_noc_addr(xx(i), yy(i), ready), 1);
                            }
                        }
                    }
                    cb_pop_front(CB_MY_SQUARES, 1);
                } else {
                    wait(word_value(STEP_SQUARES, step), expected);
                }
                // The sum also confirms all columns have retired the preceding ring slot.
                if constexpr (!pace_on_publish) {
                    row_progress = global_step;
                }
            }
            cb_push_back(CB_SUM_OF_SQUARES, 1);
            // The reader handles both delegated columns, including the
            // reducer's single local exchange at the end of the call.
            if ((finish_workers && (my_column == 0 || my_column == reduction_column)) ||
                (edge_finish && my_column == 0)) {
                continue;
            }
            if constexpr (reader_exchange) {
                // The reader owns both exchange CBs for the entire call. Use
                // a cumulative count so it can observe two ready sums at once.
                *word_value(STEP_SHARES, SUM_READY_SLOT) = step + 1;
                continue;
            }
            {  // The preceding PARTNER_EXCHANGE_SEM wait guarantees the partner has produced
               // g-1, so it has already consumed g-3. The pipelined case has eight slots,
               // hence the previous occupant of g % max_steps is no longer live.
                wait_front(CB_EXCHANGE_SEND, exchange_tiles);
                const uint32_t partner_slot =
                    exchange_receive + (global_step % max_steps) * exchange_tiles * fp32_tile_bytes;
                // Leave padding untouched when the partner finishes fewer tiles.
                noc_async_write(
                    get_read_ptr(CB_EXCHANGE_SEND),
                    get_noc_addr(partner_xy & 65535, partner_xy >> 16, partner_slot),
                    (column_tiles - finished_count) * fp32_tile_bytes);
                noc_async_write(
                    sum,
                    get_noc_addr(
                        partner_xy & 65535, partner_xy >> 16, partner_slot + (exchange_tiles - 1) * fp32_tile_bytes),
                    fp32_tile_bytes);
                barrier();
                noc_semaphore_inc(
                    get_noc_addr(partner_xy & 65535, partner_xy >> 16, get_semaphore(PARTNER_EXCHANGE_SEM)), 1);
                cb_pop_front(CB_EXCHANGE_SEND, exchange_tiles);
            }
            {
                DeviceZoneScopedN("TL-XWAIT");
                wait(semaphore(PARTNER_EXCHANGE_SEM), global_step + 1);
            }
            cb_reserve_back(CB_EXCHANGE_RECEIVE, exchange_tiles);
            cb_push_back(CB_EXCHANGE_RECEIVE, exchange_tiles);
        }
        while (relay || w_ranges_pushed < num_pairs || (transports(my_column) && next_share < steps) ||
               owned < own_steps || watched_done != (num_watched ? (2u << (num_watched - 1)) - 1 : 0u)) {
            pump();
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        if (!pipeline_blocks &&
            block + 1 < row_blocks) {  // (done with block b - its landing slots, words, ring / squares slots: count in)
            noc_semaphore_inc(get_noc_addr(lead_xy & 0xFFFF, lead_xy >> 16, get_semaphore(BLOCK_GATE_COUNT_SEM)), 1);
            noc_async_atomic_barrier();
        }
    }
    // Keep the residual's packed shape. The compute has finished and all live output
    // pages have been popped, so the writer can reuse the first free tile for zeros.
    if constexpr (row_blocks < capacity) {
        const uint32_t zero_tile = get_read_ptr(CB_OUTPUT);
        static_assert(tile_bytes % MEM_ZEROS_SIZE == 0);
        for (uint32_t i = 0; i < tile_bytes; i += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), zero_tile + i, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        for (uint32_t block = row_blocks; block < capacity; ++block) {
            const auto output =
                TensorAccessor(output_args, output_address + block * output_block_stride_bytes, tile_bytes);
            for (uint32_t step = 0; step < steps; ++step) {
                const uint32_t first = step_row_tile(step, pair) * output_tiles + finished_first;
                for (uint32_t j = 0; j < finished_count; ++j) {
                    noc_async_write(zero_tile, output.get_noc_addr(first + j), tile_bytes);
                }
            }
        }
        noc_async_write_barrier();
    }
}
