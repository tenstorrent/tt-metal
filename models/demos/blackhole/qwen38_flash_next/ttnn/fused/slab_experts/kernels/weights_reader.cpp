// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab experts, reader: counts the rows of this core's share of the experts, the root deals the jobs of all experts
// and multicasts them, then every core streams its jobs' weights: from DRAM, or from the previous core of its expert's
// chain.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "experts_common.h"

namespace {
constexpr uint32_t cores = get_named_compile_time_arg_val("cores"),
                   experts = get_named_compile_time_arg_val("local_experts"),
                   mask_words = get_named_compile_time_arg_val("mask_words"),
                   assign_off = get_named_compile_time_arg_val("assign_off"),
                   sem_counts = get_named_compile_time_arg_val("sem_counts"),
                   sem_jobs = get_named_compile_time_arg_val("sem_jobs"),
                   sem_credit = get_named_compile_time_arg_val("sem_credit"),
                   sem_arrived = get_named_compile_time_arg_val("sem_arrived"),
                   next_off = get_named_compile_time_arg_val("next_off"),
                   grid_x = get_named_compile_time_arg_val("grid_x"), grid_y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t COUNT_PITCH = 16;  // L1 writes keep the address mod 16

// The experts of several jobs first, the most jobs first, each on consecutive cores (a chain) in rows over the cores: a
// chain that does not fit behind the previous one starts the next row. Every core runs its jobs in the order they are
// dealt, so a chain only waits for chains dealt before it. Then the longest single job first to the core with the least
// work (its row tiles, and one per job for its weights).
void deal(uint32_t shared) {
    constexpr uint32_t LEVELS = JOBS_MAX * (JOB_TILES + 1) + 1;
    constexpr uint8_t NONE = 0xFF;
    constexpr uint16_t NO_EXPERT = 0xFFFF;
    static_assert(cores < NONE && experts <= 0x400 && LEVELS < NONE);
    static_assert(mask_words * 32 <= 128 * JOB_ROWS, "a job's index takes 7 bits");
    auto* counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(shared);
    auto* assign = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(shared + assign_off);
    for (uint32_t i = 0; i < cores * JOBS_MAX; ++i) {
        assign[i] = 0;
    }
    uint8_t used[cores], work[cores];
    for (uint32_t c = 0; c < cores; ++c) {
        used[c] = work[c] = 0;
    }
    const auto give = [&](uint32_t c, uint32_t expert, uint32_t index, uint32_t rows, uint32_t flags) {
        assign[c * JOBS_MAX + used[c]++] = expert | (index << 10) | (rows << 17) | flags;
        work[c] += ((rows + 31) >> 5) + 1;
    };
    uint16_t by_jobs[cores + 1], by_tiles[JOB_TILES + 1];  // lists of experts
    auto* next = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(shared + next_off);
    for (uint32_t n = 0; n <= cores; ++n) {
        by_jobs[n] = NO_EXPERT;
    }
    for (uint32_t n = 0; n <= JOB_TILES; ++n) {
        by_tiles[n] = NO_EXPERT;
    }
    uint32_t most = 0;
    for (uint32_t e = experts; e-- > 0;) {
        const uint32_t rows = counts[e * COUNT_PITCH / 4], jobs = (rows + JOB_ROWS - 1) / JOB_ROWS;
        if (rows == 0) {
            continue;
        }
        uint16_t& head = jobs > 1 ? by_jobs[jobs] : by_tiles[(rows + 31) >> 5];
        next[e] = head;
        head = e;
        most = jobs > most ? jobs : most;
    }
    uint32_t at = 0;
    for (uint32_t jobs = most; jobs > 1; --jobs) {
        for (uint16_t e = by_jobs[jobs]; e != NO_EXPERT; e = next[e]) {
            const uint32_t rows = counts[e * COUNT_PITCH / 4];
            at = at + jobs > cores ? 0 : at;
            for (uint32_t i = 0; i < jobs; ++i, ++at) {
                give(
                    at,
                    e,
                    i,
                    i + 1 < jobs ? JOB_ROWS : rows - i * JOB_ROWS,
                    (i > 0 ? FROM_PREVIOUS : 0) | (i + 1 < jobs ? TO_NEXT : 0));
            }
        }
    }
    uint8_t level_head[LEVELS], level_next[cores];
    for (uint32_t l = 0; l < LEVELS; ++l) {
        level_head[l] = NONE;
    }
    const auto put = [&](uint32_t c) {
        if (used[c] < JOBS_MAX) {
            level_next[c] = level_head[work[c]];
            level_head[work[c]] = c;
        }
    };
    for (uint32_t c = cores; c-- > 0;) {
        put(c);
    }
    uint32_t level = 0;
    for (uint32_t tiles = JOB_TILES; tiles >= 1; --tiles) {
        for (uint16_t e = by_tiles[tiles]; e != NO_EXPERT; e = next[e]) {
            while (level_head[level] == NONE) {
                ++level;
            }
            const uint32_t c = level_head[level];
            level_head[level] = level_next[c];
            give(c, e, 0, counts[e * COUNT_PITCH / 4], 0);
            put(c);
        }
    }
}
}  // namespace

void kernel_main() {
    const uint32_t masks_addr = get_arg_val<uint32_t>(0), w01_addr = get_arg_val<uint32_t>(1),
                   w2_addr = get_arg_val<uint32_t>(2), core = get_arg_val<uint32_t>(3);
    const uint32_t root_x = get_common_arg_val<uint32_t>(0), root_y = get_common_arg_val<uint32_t>(1),
                   end_x = get_common_arg_val<uint32_t>(2),
                   end_y = get_common_arg_val<uint32_t>(3);  // then the 8 banks, the grid's x and y
    constexpr auto masks_args = TensorAccessorArgs<0>();
    const auto masks = TensorAccessor(masks_args, masks_addr);
    const uint32_t shared = get_write_ptr(cb_shared), scratch = get_write_ptr(cb_scratch);

    uint32_t counted = 0;
    for (uint32_t e = core; e < experts; e += cores) {
        noc_async_read(masks.get_noc_addr(e), scratch, mask_words * 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        uint32_t rows = 0;
        for (uint32_t w = 0; w < mask_words; ++w) {
            rows += __builtin_popcount(words[w]);
        }
        words[0] = rows;
        noc_async_write(scratch, get_noc_addr(root_x, root_y, shared + e * COUNT_PITCH), 4);
        noc_async_write_barrier();
        ++counted;
    }
    auto* jobs_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_jobs));
    if (counted) {
        noc_semaphore_inc(get_noc_addr(root_x, root_y, get_semaphore(sem_counts)), counted);
        noc_async_atomic_barrier();
    }
    if (core == 0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_counts)), experts);
        invalidate_l1_cache();
        deal(shared);
        *jobs_ready = 1;
        const auto rect = [&](uint32_t addr) {
            return noc_index == 0 ? get_noc_multicast_addr(root_x, root_y, end_x, end_y, addr)
                                  : get_noc_multicast_addr(end_x, end_y, root_x, root_y, addr);
        };
        noc_async_write_barrier();
        noc_async_write_multicast(shared + assign_off, rect(shared + assign_off), cores * JOBS_MAX * 4, cores - 1);
        noc_async_write_barrier();
        noc_semaphore_set_multicast(get_semaphore(sem_jobs), rect(get_semaphore(sem_jobs)), cores - 1);
        noc_async_write_barrier();
    } else {
        noc_semaphore_wait_min(jobs_ready, 1);
    }
    invalidate_l1_cache();

    constexpr uint32_t tile_bytes = get_tile_size(cb_w), batch_bytes = BATCH * UNIT * tile_bytes;
    auto* jobs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(shared + assign_off) + core * JOBS_MAX;
    const auto noc_of = [](uint32_t c, uint32_t addr) {
        return get_noc_addr(
            get_common_arg_val<uint32_t>(12 + c % grid_x),
            get_common_arg_val<uint32_t>(12 + grid_x + c / grid_x),
            addr);
    };
    auto* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_credit));
    auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_arrived));
    uint32_t pending = 0, dst = 0, received = 0, sent = 0;  // batches: of every chain job so far
    bool from_previous = false, to_next = false;
    const auto open_batch = [&]() {
        cb_reserve_back(cb_w, BATCH * UNIT);
        dst = get_write_ptr(cb_w);
        if (from_previous) {
            noc_semaphore_inc(noc_of(core - 1, get_semaphore(sem_credit)), 1);  // the slot is free
        }
    };
    const auto read = [&](uint32_t bank, uint32_t addr, uint32_t at, uint32_t tiles) {  // to tile `at` of the batch
        if (!from_previous) {
            noc_async_read(
                get_noc_addr_from_bank_id<true>(get_common_arg_val<uint32_t>(4 + bank), addr),
                dst + at * tile_bytes,
                tiles * tile_bytes);
        }
    };
    const auto close_batch = [&]() {
        if (from_previous) {
            noc_semaphore_wait_min(arrived, ++received);
        } else {
            noc_async_read_barrier();
        }
        cb_push_back(cb_w, BATCH * UNIT);
        if (to_next) {  // every core's cb_w has the same address and a job's batches start at its base
            noc_semaphore_wait_min(credit, ++sent);
            noc_async_write(dst, noc_of(core + 1, dst), batch_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(noc_of(core + 1, get_semaphore(sem_arrived)), 1);
        }
    };
    const auto unit = [&](uint32_t bank, uint32_t addr, uint32_t tiles) {
        if (pending == 0) {
            open_batch();
        }
        read(bank, addr, pending * UNIT, tiles);
        if (++pending == BATCH) {
            pending = 0;
            close_batch();
        }
    };
    for (uint32_t j = 0; j < JOBS_MAX; ++j) {
        const uint32_t job = jobs[j];
        if (job == 0) {
            break;
        }
        const uint32_t e = job_expert(job), start = job_start(job);
        from_previous = (job & FROM_PREVIOUS) != 0;
        to_next = (job & TO_NEXT) != 0;
        if constexpr (SPLIT) {
            for (uint32_t c = 0; c < INTERMEDIATE; ++c) {
                open_batch();
                for (uint32_t i = 0; i < BANKS; ++i) {  // W0 column c, W1 column c: a K quarter per bank
                    const uint32_t q = i < 4 ? 4 * c + i : 4 * (INTERMEDIATE + c) + i - 4;
                    read(
                        q % BANKS,
                        w01_addr + (e * GU_BANK_TILES + q / BANKS * GU_RUN) * tile_bytes,
                        i * GU_RUN,
                        GU_RUN);
                }
                close_batch();
            }
            for (uint32_t u = 0; u < D_BATCHES; ++u) {
                const uint32_t first = u * GU_RUN,
                               tiles = D_BANK_TILES - first < GU_RUN ? D_BANK_TILES - first : GU_RUN;
                open_batch();
                for (uint32_t b = 0; b < BANKS; ++b) {
                    read(b, w2_addr + (e * D_BANK_TILES + first) * tile_bytes, b * GU_RUN, tiles);
                }
                close_batch();
            }
            continue;
        }
        for (uint32_t i = 0; i < POSITIONS; ++i) {
            const uint32_t p = (start + i) % POSITIONS, first = first_weight_tile(p), end = first + columns_of(p) * 160;
            for (uint32_t s = first; s < end; s += UNIT) {
                const uint32_t piece = s / PIECE;
                unit(piece, w01_addr + (e * PIECE + s - piece * PIECE) * tile_bytes, UNIT);
            }
        }
        for (uint32_t i = 0; i < POSITIONS; ++i) {
            const uint32_t p = (start + i) % POSITIONS, base = w2_addr + e * W2_SLICE * tile_bytes;
            unit(p, base, UNIT);
            unit(p, base + UNIT * tile_bytes, UNIT);
            unit(p, base + 2 * UNIT * tile_bytes, W2_SLICE - 2 * UNIT);
        }
    }
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
