// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab routed experts, weights.  Counts the rows of this core's share of the experts; from all counts, which the root
// sends round, every core knows its jobs.  Phase 1 streams the jobs' W0 and W1.  Phase 2 is a loop that never blocks:
// it takes the segments that arrive, tells the compute kernel what to do next, returns the landing slots and writes the
// finished output tiles.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "routed_common.h"
#include "routed_noc.h"
#include "routed_prepare.h"
#include "routed_stream.h"
#include "../../kernels/settle.h"

namespace {
constexpr uint32_t experts = get_named_compile_time_arg_val("experts"),
                   sem_counts = get_named_compile_time_arg_val("sem_counts"),
                   sem_jobs = get_named_compile_time_arg_val("sem_jobs"),
                   sem_list = get_named_compile_time_arg_val("sem_list"),
                   sem_read = get_named_compile_time_arg_val("sem_read"),
                   sem_phase = get_named_compile_time_arg_val("sem_phase"),
                   grid_x = get_named_compile_time_arg_val("grid_x"), top_k = get_named_compile_time_arg_val("top_k");

FORCE_INLINE uint64_t
noc_of(uint32_t c, uint32_t addr) {  // common arguments: root x, y, end x, y, the 8 banks, the grid's x, then y
    return get_noc_addr(
        get_common_arg_val<uint32_t>(12 + c % grid_x), get_common_arg_val<uint32_t>(12 + grid_x + c / grid_x), addr);
}

// This core's jobs from the experts' row counts.  The chains are as short as they can be with at most HEADS_MAX of
// them: each reads its expert's weights from DRAM, and a long chain's last jobs wait for all before them.
constexpr uint32_t HEADS_MAX = 576;
uint32_t own_jobs(const volatile tt_l1_ptr uint32_t* counts, uint32_t core, uint32_t* jobs) {
    static_assert(experts <= 0x400 && TOKENS / JOB_ROWS <= 256);
    static_assert((TOKENS * top_k / 32 + experts + CORES - 1) / CORES <= JOBS_MAX);
    uint32_t shift = 0;
    for (;; ++shift) {
        uint32_t heads = 0;
        for (uint32_t e = 0; e < experts; ++e) {
            heads += (((counts[e] + JOB_ROWS - 1) / JOB_ROWS) + (1u << shift) - 1) >> shift;
        }
        if (heads <= HEADS_MAX) {
            break;
        }
    }
    const uint32_t links = (1u << shift) - 1;
    uint32_t count = 0, at = core;  // from the expert's first job to this core's next one
    for (uint32_t e = 0; e < experts; ++e) {
        const uint32_t rows = counts[e], n = (rows + JOB_ROWS - 1) / JOB_ROWS;
        for (; at < n; at += CORES) {
            jobs[count++] = e | (at << 10) | ((at + 1 < n ? JOB_ROWS : rows - at * JOB_ROWS) << 18) |
                            (at & links ? FROM_PREVIOUS : 0) | (at + 1 < n && (at + 1) & links ? TO_NEXT : 0);
        }
        at -= n;
    }
    return count;
}

// Deals the experts' row tiles for phase 2, in pieces of up to PIECE of one expert, the largest first to the core with
// the least; a piece that does not fit there is cut.  Writes the places of this core's jobs' h, and its own pieces:
// returns their number.
uint32_t place(
    const volatile tt_l1_ptr uint32_t* counts,
    uint32_t core,
    const uint32_t* jobs,
    uint32_t count,
    volatile tt_l1_ptr uint32_t* places,
    uint32_t* pieces,
    volatile tt_l1_ptr uint16_t* next) {
    constexpr uint8_t NONE = 0xFF;
    constexpr uint16_t END = 0xFFFF;
    static_assert(CORES < NONE && CORES * H_ROWS >= TOKENS * top_k / 32 + experts);
    uint8_t load[CORES], level_head[H_ROWS + 1], level_tail[H_ROWS + 1], level_next[CORES];
    uint32_t level = 0, found = 0, mine = 0;  // no core has less than `level`
    for (uint32_t l = 0; l <= H_ROWS; ++l) {
        level_head[l] = NONE;
    }
    const auto queue = [&](uint32_t c) {
        const uint32_t l = load[c];
        level_next[c] = NONE;
        if (level_head[l] == NONE) {
            level_head[l] = c;
        } else {
            level_next[level_tail[l]] = c;
        }
        level_tail[l] = c;
    };
    for (uint32_t c = 0; c < CORES; ++c) {
        load[c] = 0;
        queue(c);
    }
    const auto give = [&](uint32_t e, uint32_t first, uint32_t size) {
        while (size) {
            while (level_head[level] == NONE) {
                ++level;
            }
            const uint32_t c = level_head[level], n = size < H_ROWS - level ? size : H_ROWS - level;
            level_head[level] = level_next[c];
            if (c == core) {
                pieces[found++] = e | (n << 16);
            }
            for (uint32_t j = mine; j < count && job_expert(jobs[j]) == e; ++j) {
                const uint32_t t = job_first(jobs[j]) / JOB_ROWS;
                if (t - first < n) {
                    places[j] = c | ((level + t - first) << 8);
                }
            }
            load[c] += n;
            queue(c);
            first += n;
            size -= n;
        }
    };
    // this core's jobs are in the experts' order: `mine` = its first job of expert e or of a later one
    uint16_t by_size[PIECE];
    for (uint32_t r = 0; r < PIECE; ++r) {
        by_size[r] = END;
    }
    for (uint32_t e = 0; e < experts; ++e) {
        const uint32_t n = (counts[e] + JOB_ROWS - 1) / JOB_ROWS;
        while (mine < count && job_expert(jobs[mine]) < e) {
            ++mine;
        }
        for (uint32_t i = 0; i < n / PIECE; ++i) {
            give(e, i * PIECE, PIECE);
        }
        next[e] = by_size[n % PIECE];
        by_size[n % PIECE] = e;
    }
    for (uint32_t r = PIECE - 1; r > 0; --r) {
        for (uint16_t e = by_size[r]; e != END; e = next[e]) {
            for (mine = 0; mine < count && job_expert(jobs[mine]) < e;) {
                ++mine;
            }
            give(e, (counts[e] + JOB_ROWS - 1) / JOB_ROWS - r, r);
        }
    }
    return found;
}
}  // namespace

void kernel_main() {
    const uint32_t masks_addr = get_arg_val<uint32_t>(0), w01_addr = get_arg_val<uint32_t>(1),
                   shared_addr = get_arg_val<uint32_t>(2), out_addr = get_arg_val<uint32_t>(3),
                   ids_addr = get_arg_val<uint32_t>(4), scores_addr = get_arg_val<uint32_t>(5),
                   core = get_arg_val<uint32_t>(6);
    const uint32_t root_x = get_common_arg_val<uint32_t>(0), root_y = get_common_arg_val<uint32_t>(1),
                   end_x = get_common_arg_val<uint32_t>(2), end_y = get_common_arg_val<uint32_t>(3);
    constexpr auto masks_args = TensorAccessorArgs<0>();
    constexpr auto shared_args = TensorAccessorArgs<masks_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<shared_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto scores_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto scores = TensorAccessor(scores_args, scores_addr);
    const auto masks = TensorAccessor(masks_args, masks_addr);
    const auto partial = TensorAccessor(shared_args, shared_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t table = get_write_ptr(cb_table), scratch = get_write_ptr(cb_scratch), sync = get_write_ptr(cb_sync);

    for (uint32_t i = 0; i < SYNC_BYTES / 4; ++i) {  // before any other core can know of this one
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync)[i] = 0;
    }
    for (uint32_t e = core; e < experts; e += CORES) {
        noc_async_read(masks.get_noc_addr(e, FIRST_TOKEN / 8), scratch, MASK_WORDS * 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        uint32_t rows = 0;
        for (uint32_t w = 0; w < MASK_WORDS; ++w) {
            rows += __builtin_popcount(words[w]);
        }
        words[e & 3] = rows;  // L1 writes keep the address mod 16
        settle(scratch + 4 * (e & 3));
        noc_async_write(scratch + 4 * (e & 3), get_noc_addr(root_x, root_y, table + 4 * e), 4);
        noc_async_write_barrier();
    }
    auto* jobs_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_jobs));
    const auto to_all = [&](uint32_t addr) { return get_noc_multicast_addr(root_x, root_y, end_x, end_y, addr); };
    noc_semaphore_inc(get_noc_addr(root_x, root_y, get_semaphore(sem_counts)), 1);
    if (core == 0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_counts)), CORES);
        noc_async_write_barrier();
        noc_async_write_multicast(table, to_all(table), experts * 4, CORES - 1);
        noc_async_writes_flushed();
        *jobs_ready = 1;
        settle(get_semaphore(sem_jobs));
        noc_async_write_barrier();
        noc_semaphore_set_multicast(get_semaphore(sem_jobs), to_all(get_semaphore(sem_jobs)), CORES - 1);
    } else {
        noc_semaphore_wait_min(jobs_ready, 1);
    }
    invalidate_l1_cache();
    uint32_t jobs[JOBS_MAX];
    const uint32_t count = own_jobs(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table), core, jobs);
    auto* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table) + experts;
    list[LIST_JOBS] = count;
    for (uint32_t j = 0; j < count; ++j) {
        list[LIST_JOBS + 1 + j] = jobs[j];
    }
    auto* listed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_list));
    noc_semaphore_set(listed, 1);  // the rows kernel's jobs

    // ---------------------------------------------------------------- phase 1
    const uint16_t w_start = static_cast<uint16_t>(*get_cb_tiles_received_ptr(cb_w));
    uint32_t pieces[H_ROWS], found = 0;
    {
        const auto bank = [](uint32_t b) {
            return get_noc_addr_from_bank_id<true>(get_common_arg_val<uint32_t>(4 + b), 0);
        };
        Stream stream(jobs, count, core, sync, get_write_ptr(cb_w), w01_addr, bank, noc_of);
        for (uint32_t s = 0; s < WEIGHT_SLOTS; ++s) {
            stream.step();
        }
        found = place(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table),
            core,
            jobs,
            count,
            list + LIST_PLACES,
            pieces,
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(list + LIST_NEXT));
        list[LIST_PIECES] = found;
        for (uint32_t i = 0; i < found; ++i) {
            list[LIST_PIECES + 1 + i] = pieces[i];
        }
        noc_semaphore_set(listed, 2);  // and the rest
        Prepare prepare(jobs, count, scratch, list + LIST_PLACES, masks, ids, scores, noc_of);
        while (!stream.done() || !prepare.done()) {
            invalidate_l1_cache();
            stream.step();
            prepare.step();
        }
        noc_async_write_barrier();  // the tokens lie at their places
        noc_async_read_set_trid(0);
    }
    noc_semaphore_set(listed, 3);  // cb_w is the rows kernel's

    // ---------------------------------------------------------------- phase 2
    // once every core's h lie at their places, phase 1's memory is free
    auto* phase = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_phase));
    if (core == 0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_read)), CORES);
        *phase = 1;
        settle(get_semaphore(sem_phase));
        noc_async_write_barrier();
        noc_semaphore_set_multicast(get_semaphore(sem_phase), to_all(get_semaphore(sem_phase)), CORES - 1);
    } else {
        noc_semaphore_wait_min(phase, 1);
    }
    const uint32_t halves = halves_of(core), blocks = blocks_of(core),
                   land = get_write_ptr(cb_land) + LAND_FIRST * MESSAGE;
    const auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + SYNC_ARRIVED);
    const auto command = [&](uint32_t word) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_cmd)) = word;
        cb_push_back(cb_cmd, 1);
    };
    volatile tt_reg_ptr uint32_t* cmd_acked = get_cb_tiles_acked_ptr(cb_cmd);
    const uint16_t cmd_start = static_cast<uint16_t>(*cmd_acked);
    uint32_t issued = 0;  // commands
    const uint32_t credit = sync + SYNC_CREDIT + 4 * (core >> 5), credit_bit = 1u << (core & 31);
    uint16_t number[CORES] = {};  // segments taken from every core
    uint32_t xy[CORES];
    for (uint32_t c = 0; c < CORES; ++c) {
        xy[c] = NOC_XY_ENCODING(
            DYNAMIC_NOC_X(noc_index, get_common_arg_val<uint32_t>(12 + c % grid_x)),
            DYNAMIC_NOC_Y(noc_index, get_common_arg_val<uint32_t>(12 + grid_x + c / grid_x)));
    }
    // The slot's first credit, then one after every segment: up and down by turns.  A core has one segment here at a
    // time, the last taken
    const Adder add_credit(credit);
    const auto free_slot = [&](uint32_t c) { add_credit(xy[c], number[c] & 1 ? -credit_bit : credit_bit); };
    if (blocks) {
        for (uint32_t c = 0; c < CORES; ++c) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(land + c * MESSAGE + SEGMENT) = 0;
        }
        cb_reserve_back(cb_cmd, 1);
        command(OP_CLEAR);
        ++issued;
        for (uint32_t c = 0; c < CORES; ++c) {
            free_slot(c);
        }
    }

    // pieces of fetched W2 batches, and the commands for their row tiles
    volatile tt_reg_ptr uint32_t* w_received = get_cb_tiles_received_ptr(cb_w);
    const uint16_t w_down = w_start + count * K_PARTS * INTERMEDIATE * STREAM;
    uint32_t h_rows = 0;
    for (uint32_t i = 0; i < found; ++i) {
        h_rows += pieces[i] >> 16;
    }
    uint32_t piece = 0, tile = 0, row = 0, batches = 1, commanded = 0;  // `batches`: with the next command's
    const uint32_t to_command = h_rows * PASSES;
    uint16_t down_seq =
        cmd_start;  // one such command at a time: segments to add wait for it, and their senders for the slots
    volatile tt_reg_ptr uint32_t* rows_acked = get_cb_tiles_acked_ptr(cb_rows);
    const uint16_t rows_start = static_cast<uint16_t>(*rows_acked);
    // sums
    uint32_t seen[CORE_WORDS] = {}, later[CORE_WORDS] = {}, pass = blocks ? 0 : PASSES, taken = 0;
    uint32_t entries = 0, entry[ADD_MAX / 2] = {}, from[ADD_MAX];
    struct Batch {
        uint16_t seq;  // the acknowledged count of cb_cmd once compute has taken it
        uint8_t n;
        uint8_t from[ADD_MAX];
    } waiting[CMD_PAGES];  // compute may have freed a page since `acked` was read: the list has its own bound
    uint32_t wait_head = 0, wait_tail = 0;
    constexpr uint32_t HALF = PASS_COLUMNS / 2;
    uint32_t final_half = 0;
    bool sharing = false;  // a shared partial read is out
    uint32_t written = 0;
    const uint32_t to_write = blocks * PASSES * 2;  // halves of a block's pass

    while (commanded < to_command || pass < PASSES || written < to_write || wait_head != wait_tail) {
        invalidate_l1_cache();
        // the slots of segments compute has added
        const uint16_t acked = static_cast<uint16_t>(*cmd_acked);
        while (wait_head != wait_tail && static_cast<int16_t>(acked - waiting[wait_head % CMD_PAGES].seq) >= 0) {
            const Batch& b = waiting[wait_head % CMD_PAGES];
            for (uint32_t i = 0; i < b.n; ++i) {
                free_slot(b.from[i]);
            }
            ++wait_head;
        }
        const auto push = [&](uint32_t word) {  // one page of cb_cmd is free
            command(word);
            ++issued;
        };
        // arrivals of the current pass; a later pass's stay in their slots
        if (pass < PASSES) {
            for (uint32_t w = 0; w < CORE_WORDS && entries < ADD_MAX; ++w) {
                for (uint32_t bits = (arrived[w] ^ seen[w]) & ~later[w]; bits && entries < ADD_MAX; bits &= bits - 1) {
                    const uint32_t b = __builtin_ctz(bits), c = w * 32 + b;
                    const uint32_t head = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(land + c * MESSAGE + SEGMENT);
                    if ((head >> 16) != static_cast<uint16_t>(number[c] + 1)) {
                        continue;
                    }
                    if (((head >> 8) & 0xFF) != pass) {
                        later[w] |= 1u << b;  // not looked at again before that pass
                        continue;
                    }
                    ++number[c];
                    seen[w] ^= 1u << b;
                    const uint32_t e = c | ((head & 0xFF) << 8);
                    entry[entries / 2] = entries & 1 ? entry[entries / 2] | (e << 16) : e;
                    from[entries++] = c;
                    ++taken;
                }
            }
            const bool last = taken == halves * FACE_ROWS * top_k;
            if (entries && (entries == ADD_MAX || last || wait_head == wait_tail) &&
                wait_tail - wait_head < CMD_PAGES && cb_pages_reservable_at_back(cb_cmd, 1)) {
                auto* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_cmd));
                page[1] = entry[0];
                page[2] = entry[1];
                Batch& b = waiting[wait_tail++ % CMD_PAGES];
                b.n = entries;
                for (uint32_t i = 0; i < entries; ++i) {
                    b.from[i] = from[i];
                }
                push(OP_ADD | (entries << 8));
                b.seq = static_cast<uint16_t>(cmd_start + issued);
                entries = 0;
            }
            if (last && entries == 0) {  // the pass's sums: per block a command, and its shared partial in two halves
                if (!sharing && final_half < 2 * blocks && cb_pages_reservable_at_back(cb_shared, HALF) &&
                    (final_half & 1 || cb_pages_reservable_at_back(cb_cmd, 1))) {
                    if (!(final_half & 1)) {
                        push(OP_FINAL | (final_half / 2 << 8));
                    }
                    const uint32_t dst = get_write_ptr(cb_shared), block = final_half / 2,
                                   column = pass * PASS_COLUMNS + (final_half & 1) * HALF;
                    for (uint32_t j = 0; j < 2 && 2 * block + j < halves; ++j) {
                        const uint32_t h = half_at(core, 2 * block + j), page = (FIRST_BLOCK + h / 2) * HIDDEN + column;
                        for (uint32_t i = 0; i < HALF; ++i) {
                            noc_async_read(
                                partial.get_noc_addr(page + i, h % 2 * 1024), dst + i * 2048 + j * 1024, 1024);
                        }
                    }
                    ++final_half;
                    sharing = true;
                } else if (sharing && ncrisc_noc_reads_flushed(noc_index)) {
                    sharing = false;
                    cb_push_back(cb_shared, HALF);
                } else if (!sharing && final_half == 2 * blocks && cb_pages_reservable_at_back(cb_cmd, 1)) {
                    push(OP_CLEAR);
                    final_half = 0;
                    taken = 0;
                    ++pass;
                    for (uint32_t w = 0; w < CORE_WORDS; ++w) {
                        later[w] = 0;
                    }
                }
            }
        }
        // finished blocks
        if (written < to_write && cb_pages_available_at_front(cb_out, HALF)) {
            const uint32_t src = get_read_ptr(cb_out), block = written / 2 % blocks,
                           column = written / 2 / blocks * PASS_COLUMNS + (written & 1) * HALF;
            for (uint32_t j = 0; j < 2 && 2 * block + j < halves; ++j) {
                const uint32_t h = half_at(core, 2 * block + j), page = (FIRST_BLOCK + h / 2) * HIDDEN + column,
                               exponents = h % 2 * HALF_EXPONENTS, mantissas = MANTISSAS + h % 2 * HALF_MANTISSAS;
                for (uint32_t i = 0; i < HALF; ++i) {
                    const uint32_t tile = src + i * OUT_PAGE;
                    noc_async_write(tile + j * HALF_EXPONENTS, out.get_noc_addr(page + i, exponents), HALF_EXPONENTS);
                    noc_async_write(
                        tile + MANTISSAS + j * HALF_MANTISSAS, out.get_noc_addr(page + i, mantissas), HALF_MANTISSAS);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, HALF);
            ++written;
        }
        // the next row tile's segments
        if (commanded < to_command && static_cast<int16_t>(acked - down_seq) >= 0 &&
            static_cast<uint16_t>(static_cast<uint16_t>(*w_received) - w_down) >= batches * BATCH &&
            cb_pages_reservable_at_back(cb_cmd, 1)) {
            const uint16_t sent = static_cast<uint16_t>(static_cast<uint16_t>(*rows_acked) - rows_start);
            if (static_cast<uint16_t>(static_cast<uint16_t>(commanded * ROWS_PAGES) - sent) <= 2 * ROWS_PAGES) {
                const bool last = ++tile == pieces[piece] >> 16;
                push(OP_DOWN | (row << 8) | (last ? 1u << 16 : 0));
                down_seq = static_cast<uint16_t>(cmd_start + issued);
                ++commanded;
                row = row + 1 == h_rows ? 0 : row + 1;
                if (last) {
                    tile = 0;
                    piece = piece + 1 == found ? 0 : piece + 1;
                    ++batches;
                }
            }
        }
    }
    cb_reserve_back(cb_cmd, 1);
    command(OP_END);
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
