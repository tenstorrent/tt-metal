// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab routed experts, rows.  Phase 0: this core's share of the input rows into L1.  Phase 1: per job the routed
// tokens' input rows for compute to tilize, and the finished h to its place for phase 2.  Phase 2: the pieces' W2, and
// every computed row segment to the owner of its token.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "routed_common.h"
#include "routed_noc.h"
#include "../../kernels/settle.h"

void kernel_main() {
    const uint32_t hidden_addr = get_arg_val<uint32_t>(0), gate_addr = get_arg_val<uint32_t>(1),
                   w2_addr = get_arg_val<uint32_t>(2), core = get_arg_val<uint32_t>(3);
    // common arguments: the grid's NoC x, then y, then the 8 banks
    constexpr uint32_t sem_list = get_named_compile_time_arg_val("sem_list"),
                       grid_x = get_named_compile_time_arg_val("grid_x"), grid_y = CORES / grid_x;
    constexpr auto hidden_args = TensorAccessorArgs<0>();
    constexpr auto gate_args = TensorAccessorArgs<hidden_args.next_compile_time_args_offset()>();
    const auto hidden = TensorAccessor(hidden_args, hidden_addr);
    const auto gate = TensorAccessor(gate_args, gate_addr);
    const uint32_t scratch = get_write_ptr(cb_scratch), gate_tile = scratch + SCRATCH_GATE;
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);

    const uint32_t store = get_write_ptr(cb_x) + STORE_FIRST, more = get_write_ptr(cb_rows),
                   last = get_write_ptr(cb_last);
    const auto row_at = [&](uint32_t i) {
        return i < STORE_ROWS               ? store + i * ROW_BYTES
               : i < STORE_ROWS + MORE_ROWS ? more + (i - STORE_ROWS) * ROW_BYTES
                                            : last + (i - STORE_ROWS - MORE_ROWS) * ROW_BYTES;
    };
    // Half h of the tile rows (their upper or lower faces) is on core h % CORES: two in flight, each untilized by
    // compute
    const uint32_t halves = halves_of(core), faces = get_write_ptr(cb_faces), faces_rm = get_write_ptr(cb_faces_rm);
    constexpr uint32_t FACES_BYTES = 1024;
    const auto read_half = [&](uint32_t i) {
        const uint32_t h = i * CORES + core;
        noc_async_read_set_trid(1 + (i & 1));
        for (uint32_t c = 0; c < HIDDEN; ++c) {
            noc_async_read(
                hidden.get_noc_addr((FIRST_BLOCK + h / 2) * HIDDEN + c, h % 2 * FACES_BYTES),
                faces + ((i & 1) * HIDDEN + c) * FACES_BYTES,
                FACES_BYTES);
        }
    };
    for (uint32_t i = 0; i < 2 && i < halves; ++i) {
        read_half(i);
    }
    for (uint32_t i = 0; i < halves; ++i) {
        noc_async_read_barrier_with_trid(1 + (i & 1));
        cb_push_back(cb_read, 1);
        cb_wait_front(cb_untilized, 1);
        if (i + 2 < halves) {
            read_half(i + 2);
        }
        noc_async_read_set_trid(3);
        for (uint32_t r = 0; r < FACE_ROWS; ++r) {
            noc_async_read(get_noc_addr(faces_rm + r * ROW_BYTES), row_at(i * FACE_ROWS + r), ROW_BYTES);
        }
        noc_async_read_barrier_with_trid(3);
        cb_pop_front(cb_untilized, 1);
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    uint32_t xy[CORES];
    for (uint32_t c = 0; c < CORES; ++c) {
        xy[c] = NOC_XY_ENCODING(
            DYNAMIC_NOC_X(noc_index, get_common_arg_val<uint32_t>(c % grid_x)),
            DYNAMIC_NOC_Y(noc_index, get_common_arg_val<uint32_t>(grid_x + c / grid_x)));
    }
    // every core's rows lie in L1 before one is read
    const uint32_t rows_there = get_semaphore(get_named_compile_time_arg_val("sem_rows"));
    if (core == 0) {
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_named_compile_time_arg_val("sem_loaded"))),
            CORES - 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_there) = 1;
        settle(rows_there);
        constexpr uint32_t CORNERS = grid_x + CORES / grid_x + BANKS;  // NoC 1: from the last core to the first
        noc_semaphore_set_multicast(
            rows_there,
            get_noc_multicast_addr(
                get_common_arg_val<uint32_t>(CORNERS),
                get_common_arg_val<uint32_t>(CORNERS + 1),
                get_common_arg_val<uint32_t>(CORNERS + 2),
                get_common_arg_val<uint32_t>(CORNERS + 3),
                rows_there),
            CORES - 1);
        noc_async_write_barrier();
    } else {
        noc_semaphore_inc(get_noc_addr_helper(xy[0], get_semaphore(get_named_compile_time_arg_val("sem_loaded"))), 1);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_there), 1);
    }

    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_list)), 1);
    invalidate_l1_cache();
    const auto* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_table)) +
                       get_named_compile_time_arg_val("experts");
    const uint32_t count = list[LIST_JOBS];
    uint32_t jobs[JOBS_MAX];
    for (uint32_t j = 0; j < count; ++j) {
        jobs[j] = list[LIST_JOBS + 1 + j];
    }
    cb_reserve_back(cb_ctl, 1);
    auto* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl));
    ctl[0] = count;
    cb_push_back(cb_ctl, 1);

    uint32_t parts = 0, parts_there = 0;  // asked for (transactions 1 and 2 by turns), pushed
    const uint32_t rm_base = get_write_ptr(cb_rm);
    // The finished h leave whenever there is one: compute may wait for their room
    const auto* listed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_list));
    uint32_t h_sent = 0, places[JOBS_MAX];
    bool placed = false;
    const auto know_places = [&]() {
        if (placed || *listed < 2) {
            return placed;
        }
        for (uint32_t j = 0; j < count; ++j) {
            places[j] = list[LIST_PLACES + j];
        }
        return placed = true;
    };
    const auto send_h = [&]() {
        if (know_places() && cb_pages_available_at_front(cb_act, INTERMEDIATE)) {
            noc_async_write(
                get_read_ptr(cb_act),
                get_noc_addr_helper(
                    xy[places[h_sent] & 0xFF], get_write_ptr(cb_h) + (places[h_sent] >> 8) * INTERMEDIATE * 2048),
                INTERMEDIATE * 2048);
            noc_async_writes_flushed();
            cb_pop_front(cb_act, INTERMEDIATE);
            ++h_sent;
        }
    };
    // While waiting: the parts that have come, for compute, and the h it has made
    const auto turn = [&]() {
        invalidate_l1_cache();
        if (parts_there < parts && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (parts_there & 1))) {
            cb_push_back(cb_rm, PART);
            ++parts_there;
        }
        send_h();
    };
    const auto* tokens_there =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_named_compile_time_arg_val("sem_tokens")));
    auto* tokens_taken =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_named_compile_time_arg_val("sem_taken")));
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t n = job_rows(jobs[j]);
        while (*tokens_there <= j) {
            turn();
        }
        const auto* token = reinterpret_cast<tt_l1_ptr uint16_t*>(scratch + SCRATCH_OUT + j % TOKEN_LISTS * PITCH);
        uint32_t from[JOB_ROWS], at[JOB_ROWS];
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t half = token[r] / FACE_ROWS;
            from[r] = xy[half % CORES];
            at[r] = row_at(half / CORES * FACE_ROWS + token[r] % FACE_ROWS);
        }
        noc_semaphore_set(tokens_taken, j + 1);
        for (uint32_t q = 0; q < PARTS; ++q) {
            while (parts - parts_there == 2 || !cb_pages_reservable_at_back(cb_rm, (parts - parts_there + 1) * PART)) {
                turn();
            }
            uint32_t dst = rm_base + (parts & 1) * PART * 2048;
            noc_async_read_set_trid(1 + (parts++ & 1));
            for (uint32_t r = 0; r < JOB_ROWS; ++r, dst += PART_BYTES) {
                if (r < n) {
                    noc_async_read(get_noc_addr_helper(from[r], at[r] + q * PART_BYTES), dst, PART_BYTES);
                } else {
                    for (uint32_t z = 0; z < PART_BYTES; z += MEM_ZEROS_SIZE) {
                        noc_async_read(
                            zeros, dst + z, PART_BYTES - z < MEM_ZEROS_SIZE ? PART_BYTES - z : MEM_ZEROS_SIZE);
                    }
                }
            }
        }
    }
    while (parts_there < parts || h_sent < count) {
        turn();
    }
    noc_async_read_set_trid(0);
    noc_async_write_barrier();
    // this core's h lie at their places, and it needs no input row any more: once all cores say so phase 1's memory is
    // phase 2's
    while (!know_places()) {
    }
    uint32_t pieces[H_ROWS], h_rows = 0;
    const uint32_t found = list[LIST_PIECES];
    for (uint32_t i = 0; i < found; ++i) {
        pieces[i] = list[LIST_PIECES + 1 + i];
        h_rows += pieces[i] >> 16;
    }
    noc_semaphore_inc(get_noc_addr_helper(xy[0], get_semaphore(get_named_compile_time_arg_val("sem_read"))), 1);

    // the diagonals of this core's blocks' shared gates (column 0 of their tiles)
    const uint32_t blocks = blocks_of(core);
    for (uint32_t b = 0; b < blocks; ++b) {
        cb_reserve_back(cb_gate, 1);
        const uint32_t dst = get_write_ptr(cb_gate);
        for (uint32_t i = 0; i < 2 && 2 * b + i < halves; ++i) {
            const uint32_t h = half_at(core, 2 * b + i);
            noc_async_read(gate.get_noc_addr(FIRST_BLOCK + h / 2, h % 2 * 1024), gate_tile + i * 1024, 1024);
        }
        for (uint32_t z = 0; z < 2048; z += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, dst + z, 2048 - z < MEM_ZEROS_SIZE ? 2048 - z : MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        const auto* g = reinterpret_cast<tt_l1_ptr uint16_t*>(gate_tile);
        auto* d = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
        for (uint32_t t = 0; t < 32; ++t) {
            const uint32_t row = (t >> 4) * 512 + ((t & 15) << 4);
            d[row + (t >> 4) * 256 + (t & 15)] = g[row];
        }
        cb_push_back(cb_gate, 1);
    }

    const uint32_t sync = get_write_ptr(cb_sync), slot = get_write_ptr(cb_land) + (LAND_FIRST + core) * MESSAGE,
                   arrived = sync + SYNC_ARRIVED + 4 * (core >> 5), bit = 1u << (core & 31);
    const auto* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + SYNC_CREDIT);
    uint16_t sent[CORES] = {};
    uint32_t flips[CORE_WORDS] = {};  // this side's record of `credit`
    // Up to WINDOW computed row tiles are open at a time; their rows wait in a list per owner, and `waiting` has the
    // owners with a list.  A list goes out in the order of its rows, so an owner gets a sender's segments of a pass
    // before those of the next, and a segment of the least pass still on its way never waits behind another's.
    constexpr uint32_t WINDOW = 3;
    constexpr uint8_t NONE = 0xFF;
    // W2: one batch per piece and pass, W2_SLOTS in flight, behind phase one's in cb_w
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_list)), 3);
    constexpr uint32_t w_tile = get_tile_size(cb_w), D_RUN = 2 * INTERMEDIATE;
    const uint32_t w_base = get_write_ptr(cb_w), batches = found * PASSES,
                   w_first = count * K_PARTS * INTERMEDIATE * STREAM / BATCH;
    uint32_t asked = 0, there = 0, piece = 0, piece_pass = 0;
    const auto fetch = [&]() {
        if (asked < batches && cb_pages_reservable_at_back(cb_w, (asked - there + 1) * BATCH)) {
            const uint32_t s = (w_first + asked) % W2_SLOTS;
            noc_async_read_set_trid(1 + s);
            for (uint32_t b = 0; b < BANKS; ++b) {
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(
                        get_common_arg_val<uint32_t>(grid_x + grid_y + b),
                        w2_addr + ((pieces[piece] & 0xFFFF) * D_BANK_TILES + piece_pass * D_RUN) * w_tile),
                    w_base + (s * BATCH + b * D_RUN) * w_tile,
                    D_RUN * w_tile);
            }
            ++asked;
            if (++piece == found) {
                piece = 0;
                ++piece_pass;
            }
        }
        if (there < asked && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (w_first + there) % W2_SLOTS)) {
            cb_push_back(cb_w, BATCH);
            ++there;
        }
    };
    noc_semaphore_wait_min(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_named_compile_time_arg_val("sem_phase"))), 1);
    const auto* token_of = reinterpret_cast<tt_l1_ptr uint16_t*>(scratch + SCRATCH_TOKENS);  // every core's are in
    const uint32_t rows_base = get_read_ptr(cb_rows);
    const Sender send(slot, MESSAGE);
    const Adder announce(arrived);
    uint8_t first[CORES], final[CORES], next[WINDOW * 32], place[WINDOW * 32];  // rows: slot * 32 + row
    uint8_t left[WINDOW], pass_of[WINDOW];
    uint32_t waiting[CORE_WORDS] = {};
    for (uint32_t c = 0; c < CORES; ++c) {
        first[c] = NONE;
    }
    uint32_t slot_in = 0, slot_out = 0;
    const uint32_t row_tiles = PASSES * h_rows;
    for (uint32_t opened = 0, closed = 0, pass = 0, tile = 0; closed < row_tiles;) {
        invalidate_l1_cache();
        fetch();
        if (opened < row_tiles && opened - closed < WINDOW &&
            cb_pages_available_at_front(cb_rows, (opened - closed + 1) * ROWS_PAGES)) {
            const auto* token = token_of + tile * 32;
            uint32_t r = 0;
            for (; r < 32; ++r) {
                const uint32_t t = token[r], half = t / FACE_ROWS, owner = half % CORES, row = slot_in * 32 + r;
                if (t == NO_TOKEN) {
                    break;
                }
                place[row] = half / CORES * FACE_ROWS + t % FACE_ROWS;
                next[row] = NONE;
                if (first[owner] == NONE) {
                    first[owner] = row;
                    waiting[owner >> 5] |= 1u << (owner & 31);
                } else {
                    next[final[owner]] = row;
                }
                final[owner] = row;
            }
            left[slot_in] = r;
            pass_of[slot_in] = pass;
            slot_in = slot_in + 1 == WINDOW ? 0 : slot_in + 1;
            ++opened;
            if (++tile == h_rows) {
                tile = 0;
                ++pass;
            }
        }
        for (uint32_t w = 0; w < CORE_WORDS; ++w) {
            for (uint32_t bits = waiting[w] & (credit[w] ^ flips[w]); bits; bits &= bits - 1) {
                const uint32_t b = __builtin_ctz(bits), owner = w * 32 + b, row = first[owner],
                               src = rows_base + (row >> 5) * ROWS_PAGES * 2048 + (row & 31) * ROW_PITCH;
                first[owner] = next[row];
                if (next[row] == NONE) {
                    waiting[w] &= ~(1u << b);
                }
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + SEGMENT) =
                    head_of(place[row], pass_of[row >> 5], sent[owner] + 1);
                settle(src + SEGMENT);
                send(src, xy[owner]);
                announce(xy[owner], sent[owner] & 1 ? -bit : bit);
                ++sent[owner];
                flips[w] ^= 1u << b;
                --left[row >> 5];
            }
        }
        if (closed < opened && left[slot_out] == 0) {
            noc_async_writes_flushed();
            cb_pop_front(cb_rows, ROWS_PAGES);
            slot_out = slot_out + 1 == WINDOW ? 0 : slot_out + 1;
            ++closed;
        }
    }
    noc_async_read_set_trid(0);
    // the owners' last credits land before the program ends
    for (uint32_t c = 0; c < CORES && halves_of(c); ++c) {
        while (!(((credit[c >> 5] ^ flips[c >> 5]) >> (c & 31)) & 1)) {
            invalidate_l1_cache();
        }
    }
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
