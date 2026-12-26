// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The tail core of lm_tail (core (0, 0), where the sampler's history shard lives), protocol: halfprog.h.
// BRISC: raise every scan core's started count, wait for the scan cores' lists, merge them into the shard's top
// candidates (greedy_tail merge.cpp's order: equal keys keep the earlier core, i.e. the lower id), pack this device's
// chunk [pair: value, float(local id), zeros (64 B) | candidate row: values, float(global ids) (256 B)] into the round
// slot, all-gather it forward over the TP group and wait for the peers; then write the shard's candidates (values tile,
// indices, packed pair), the gathered candidate row (row + readback), the greedy token tile (greedy_tail resolve.cpp:
// first maximum of value - tie_break in owner order, id + vocab start), and the sampled token tile (sampler_tail
// sample.cpp, rows = 1: presence penalty, top_k, weight table, top_p, inverse CDF; the greedy tile under the greedy
// flag) into token and token_io, the guard row, and the drawn id's history bit.
// NCRISC: waits for the packed chunk and all-gathers it backward.
// Compile-time args: 0 devices, 1 topology, 2 scan cores, 3 candidates, 4 go sem, 5 lists sem, 6 packed sem, 7 stage
// cb,
//   8 table size, 9 chunk bytes, 10.. accessor args of: shard_start, tie, starts, policy, uniforms, table, values,
//   indices, packed, row, readback, greedy, token, token_io, guard, stamps.
// Runtime args: 0 rank, 1-3 the round (land, slot bytes, counter), 4 outbox addr, 5-9 scan rectangle, 10 history addr,
//   11-26 the sixteen tensor addresses (accessor order), 27 the scan cores' started count (global semaphore address),
//   28 scan columns, 29-40 their NoC x, 41 scan rows, 42-51 their NoC y, 52.. the route block (halfprog Sender) and the
//   fabric connection.
// Stamps (BRISC, one 64 B row): start, lists in, merged, gathered, resolved, sampled, written.

#include "../../halfprog/kernels/halfprog.h"

using namespace halfprog;

constexpr uint32_t devices = get_compile_time_arg_val(0);
constexpr uint32_t topology = get_compile_time_arg_val(1);
constexpr uint32_t scan_cores = get_compile_time_arg_val(2);
constexpr uint32_t candidates = get_compile_time_arg_val(3);
[[maybe_unused]] constexpr uint32_t go_sem = get_compile_time_arg_val(4);  // unused (the started handshake replaced it)
constexpr uint32_t lists_sem = get_compile_time_arg_val(5);
constexpr uint32_t packed_sem = get_compile_time_arg_val(6);
constexpr uint32_t cb_stage = get_compile_time_arg_val(7);
constexpr uint32_t table_size = get_compile_time_arg_val(8);
constexpr uint32_t chunk_bytes = get_compile_time_arg_val(9);
constexpr auto start_args = TensorAccessorArgs<10>();
constexpr auto tie_args = TensorAccessorArgs<start_args.next_compile_time_args_offset()>();
constexpr auto starts_args = TensorAccessorArgs<tie_args.next_compile_time_args_offset()>();
constexpr auto policy_args = TensorAccessorArgs<starts_args.next_compile_time_args_offset()>();
constexpr auto uniforms_args = TensorAccessorArgs<policy_args.next_compile_time_args_offset()>();
constexpr auto table_args = TensorAccessorArgs<uniforms_args.next_compile_time_args_offset()>();
constexpr auto values_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr auto indices_args = TensorAccessorArgs<values_args.next_compile_time_args_offset()>();
constexpr auto packed_args = TensorAccessorArgs<indices_args.next_compile_time_args_offset()>();
constexpr auto row_args = TensorAccessorArgs<packed_args.next_compile_time_args_offset()>();
constexpr auto readback_args = TensorAccessorArgs<row_args.next_compile_time_args_offset()>();
constexpr auto greedy_args = TensorAccessorArgs<readback_args.next_compile_time_args_offset()>();
constexpr auto token_args = TensorAccessorArgs<greedy_args.next_compile_time_args_offset()>();
constexpr auto token_io_args = TensorAccessorArgs<token_args.next_compile_time_args_offset()>();
constexpr auto guard_args = TensorAccessorArgs<token_io_args.next_compile_time_args_offset()>();
constexpr auto stamps_args = TensorAccessorArgs<guard_args.next_compile_time_args_offset()>();

constexpr uint32_t route_arg = 52;
constexpr uint32_t chunk_words = chunk_bytes / 4;
constexpr uint32_t pair_words = 16;               // the 64-byte packed pair ahead of the candidate row in a chunk
constexpr uint32_t lanes = devices * candidates;  // the gathered row's candidates (128)
constexpr uint32_t grain = 64;
// stage layout (bytes)
constexpr uint32_t s_greedy = 0, s_token = 4096, s_values = 8192, s_row = 10240;
constexpr uint32_t s_start = s_row + 8 * lanes, s_tie = s_start + grain, s_starts = s_tie + grain;
constexpr uint32_t s_policy = s_starts + grain, s_uniforms = s_policy + grain, s_guard = s_uniforms + grain;
constexpr uint32_t s_stamps = s_guard + grain;
constexpr uint32_t s_table = s_stamps + grain;
constexpr uint32_t s_work = s_table + candidates * grain;
constexpr uint32_t w_values = s_work / 4, w_ids = w_values + lanes, w_keys = w_ids + lanes;
constexpr uint32_t w_sorted_ids = w_keys + lanes, w_sorted_values = w_sorted_ids + candidates;
constexpr uint32_t w_weights = w_sorted_values + candidates, w_inclusive = w_weights + candidates;
constexpr uint32_t w_chunk = w_inclusive + candidates, w_end = w_chunk + candidates;
static_assert(w_end * 4 <= 4 * 4096, "the stage cb holds four 4 KB pages");
static_assert(chunk_bytes == 4 * (pair_words + 2 * candidates), "a chunk is the pair plus the candidate row");

union Bits {
    float value;
    uint32_t word;
};
FORCE_INLINE float as_float(uint32_t bits) {
    Bits pun;
    pun.word = bits;
    return pun.value;
}
FORCE_INLINE uint32_t as_bits(float value) {
    Bits pun;
    pun.value = value;
    return pun.word;
}
// -0.0 orders as +0.0
FORCE_INLINE uint32_t key_of(uint32_t bits) {
    bits = (bits & 0x7FFFFFFFu) ? bits : 0u;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0);
    Round round;
    round.begin(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3));
    const uint32_t mine = round.slot() + rank * chunk_bytes;
    size_t connection_arg = route_arg + 2 + 2 * get_arg_val<uint32_t>(route_arg + 1);
    Sender<devices, topology> tx;
    tx.range = 0;
#if defined(COMPILE_FOR_BRISC)
    Stamps stamps;
    stamps.mark();
    {
        // the scan cores may write their lists once this core runs this program: raise each one's started count
        // (kernels/started.h; a program semaphore could be wiped by a scan core's later launch)
        // per logical column and row the NoC coordinates (virtual tensix columns are not contiguous: a rectangle
        // loop would hit non-tensix columns and its atomics would never be acknowledged)
        const uint32_t started = get_arg_val<uint32_t>(27);
        const uint32_t ncols = get_arg_val<uint32_t>(28), nrows = get_arg_val<uint32_t>(41);
        for (uint32_t j = 0; j < nrows; ++j) {
            for (uint32_t i = 0; i < ncols; ++i) {
                noc_semaphore_inc(
                    get_noc_addr(get_arg_val<uint32_t>(29 + i), get_arg_val<uint32_t>(42 + j), started), 1);
            }
        }
    }
    tx.open(rank, route_arg, connection_arg);
    cb_reserve_back(cb_stage, 4);
    const uint32_t stage = get_write_ptr(cb_stage);
    volatile tt_l1_ptr uint32_t* st = word(stage);
    const auto start_t = TensorAccessor(start_args, get_arg_val<uint32_t>(11));
    const auto tie_t = TensorAccessor(tie_args, get_arg_val<uint32_t>(12));
    const auto starts_t = TensorAccessor(starts_args, get_arg_val<uint32_t>(13));
    const auto policy_t = TensorAccessor(policy_args, get_arg_val<uint32_t>(14));
    const auto uniforms_t = TensorAccessor(uniforms_args, get_arg_val<uint32_t>(15));
    noc_async_read(start_t.get_noc_addr(0, 0), stage + s_start, grain);
    noc_async_read(tie_t.get_noc_addr(0, 0), stage + s_tie, grain);
    noc_async_read(starts_t.get_noc_addr(0, 0), stage + s_starts, grain);
    noc_async_read(policy_t.get_noc_addr(0, 0), stage + s_policy, grain);
    noc_async_read(uniforms_t.get_noc_addr(0, 0), stage + s_uniforms, grain);
    zero_l1(stage, s_row);  // greedy and token tiles (fp32), values tile (bf16)
    noc_async_read_barrier();

    // merge the scan cores' lists into this shard's top candidates
    Flag(lists_sem).wait(scan_cores);
    volatile tt_l1_ptr uint32_t* lists = word(get_arg_val<uint32_t>(4));
    volatile tt_l1_ptr uint32_t* chunk = word(mine);
    const uint32_t start_id = static_cast<uint32_t>(as_float(st[s_start / 4]));
    // each core's next entry and its key (cached: one compare per core and pick); an exhausted core holds key 0 and
    // `empty`, so any real entry (key > 0 or an earlier core) wins
    uint32_t next_entry[scan_cores], head_key[scan_cores];
    bool empty[scan_cores];
    auto load_head = [&](uint32_t c) {
        const uint32_t entry = next_entry[c];
        empty[c] = entry == candidates || lists[c * 2 * candidates + candidates + entry] == 0xFFFFFFFFu;
        head_key[c] = empty[c] ? 0 : key_of(lists[c * 2 * candidates + entry]);
    };
    for (uint32_t c = 0; c < scan_cores; ++c) {
        next_entry[c] = 0;
        load_head(c);
    }
    stamps.mark();
    uint32_t local0 = 0;
    for (uint32_t i = 0; i < candidates; ++i) {
        uint32_t best_core = scan_cores, best_key = 0;
        for (uint32_t c = 0; c < scan_cores; ++c) {
            if (empty[c]) {
                continue;
            }
            if (best_core == scan_cores || head_key[c] > best_key) {
                best_core = c;
                best_key = head_key[c];
            }
        }
        if (best_core == scan_cores) {  // fewer candidates than lanes: not at the vocabulary's width
            chunk[pair_words + i] = 0;
            chunk[pair_words + candidates + i] = as_bits(0.0f);
            continue;
        }
        const uint32_t entry = next_entry[best_core]++;
        const uint32_t local = lists[best_core * 2 * candidates + candidates + entry];
        if (i == 0) {
            local0 = local;
        }
        chunk[pair_words + i] = lists[best_core * 2 * candidates + entry];
        chunk[pair_words + candidates + i] = as_bits(static_cast<float>(local + start_id));
        load_head(best_core);
    }
    chunk[0] = chunk[pair_words];  // the shard's maximum (first in the merged order: the lowest id among equals)
    chunk[1] = as_bits(static_cast<float>(local0));
    for (uint32_t k = 2; k < pair_words; ++k) {
        chunk[k] = 0;
    }
    Flag(packed_sem).post(my_x[0], my_y[0]);
    tx.gather(mine, chunk_bytes, mine, round.counter);
    stamps.mark();

    // this shard's candidates (the chain's local outputs) while the peers' chunks travel
    {
        volatile tt_l1_ptr uint16_t* values_tile = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stage + s_values);
        values_tile[0] = chunk[0] >> 16;
        st[s_guard / 4] = local0;  // scratch: the indices row (4 B), rewritten as the guard below
        const auto values_t = TensorAccessor(values_args, get_arg_val<uint32_t>(17));
        const auto indices_t = TensorAccessor(indices_args, get_arg_val<uint32_t>(18));
        const auto packed_t = TensorAccessor(packed_args, get_arg_val<uint32_t>(19));
        noc_async_write(stage + s_values, values_t.get_noc_addr(0, 0), 2048);
        noc_async_write(stage + s_guard, indices_t.get_noc_addr(0, 0), 4);
        noc_async_write(mine, packed_t.get_noc_addr(0, 0), grain);
        noc_async_write_barrier();
    }
    round.wait(devices - 1);
    stamps.mark();

    // the gathered candidate row [shard d: values | global ids] (the chain's all_gather of the shard rows)
    volatile tt_l1_ptr uint32_t* gathered = word(round.slot());
    volatile tt_l1_ptr uint32_t* row = word(stage + s_row);
    for (uint32_t d = 0; d < devices; ++d) {
        for (uint32_t k = 0; k < 2 * candidates; ++k) {
            row[d * 2 * candidates + k] = gathered[d * chunk_words + pair_words + k];
        }
    }
    {
        const auto row_t = TensorAccessor(row_args, get_arg_val<uint32_t>(20));
        const auto readback_t = TensorAccessor(readback_args, get_arg_val<uint32_t>(21));
        noc_async_write(stage + s_row, row_t.get_noc_addr(0, 0), 8 * lanes);
        noc_async_write(stage + s_row, readback_t.get_noc_addr(0, 0), 8 * lanes);
    }

    // greedy resolve: first maximum of value_d - tie_break[d] in owner order; id + vocab start of the owner
    volatile tt_l1_ptr float* tie_break = reinterpret_cast<volatile tt_l1_ptr float*>(stage + s_tie);
    volatile tt_l1_ptr float* vocab_starts = reinterpret_cast<volatile tt_l1_ptr float*>(stage + s_starts);
    {
        uint32_t owner = 0;
        float best = as_float(gathered[0]) - tie_break[0];
        for (uint32_t d = 1; d < devices; ++d) {
            const float ranked = as_float(gathered[d * chunk_words]) - tie_break[d];
            if (ranked > best) {
                best = ranked;
                owner = d;
            }
        }
        st[s_greedy / 4] = as_bits(as_float(gathered[owner * chunk_words + 1]) + vocab_starts[owner]);
        const auto greedy_t = TensorAccessor(greedy_args, get_arg_val<uint32_t>(22));
        noc_async_write(stage + s_greedy, greedy_t.get_noc_addr(0, 0), 4096);
    }

    stamps.mark();
    // the sampler (sample.cpp, one row)
    volatile tt_l1_ptr uint32_t* policy_words = word(stage + s_policy);
    const uint32_t top_k = static_cast<uint32_t>(as_float(policy_words[0]));
    const float top_p = as_float(policy_words[1]);
    const float min_weight = as_float(policy_words[2]);
    const bool greedy_flag = as_float(policy_words[3]) != 0.0f;
    const float presence = as_float(policy_words[4]);
    volatile tt_l1_ptr uint32_t* guard_words = word(stage + s_guard);
    for (uint32_t i = 0; i < grain / 4; ++i) {
        guard_words[i] = 0;
    }
    uint32_t token_tile = s_greedy;
    if (!greedy_flag) {
        token_tile = s_token;
        volatile tt_l1_ptr uint32_t* values = st + w_values;
        volatile tt_l1_ptr uint32_t* ids = st + w_ids;
        volatile tt_l1_ptr uint32_t* keys = st + w_keys;
        volatile tt_l1_ptr uint32_t* sorted_ids = st + w_sorted_ids;
        volatile tt_l1_ptr uint32_t* sorted_values = st + w_sorted_values;
        volatile tt_l1_ptr uint32_t* weights = st + w_weights;
        volatile tt_l1_ptr uint32_t* inclusive = st + w_inclusive;
        volatile tt_l1_ptr uint32_t* chunk_offset = st + w_chunk;
        volatile tt_l1_ptr uint32_t* history = word(get_arg_val<uint32_t>(10));
        uint32_t floor_key = 0;
        for (uint32_t d = 0; d < devices; ++d) {
            uint32_t shard_min_key = 0xFFFFFFFFu;
            for (uint32_t c = 0; c < candidates; ++c) {
                const uint32_t lane = d * candidates + c;
                values[lane] = row[d * 2 * candidates + c];
                ids[lane] = static_cast<uint32_t>(as_float(row[d * 2 * candidates + candidates + c]));
                keys[lane] = key_of(values[lane]);
                if (keys[lane] < shard_min_key) {
                    shard_min_key = keys[lane];
                }
            }
            if (shard_min_key > floor_key) {
                floor_key = shard_min_key;
            }
        }
        if (presence != 0.0f) {
            for (uint32_t j = 0; j < lanes; ++j) {
                if ((history[ids[j] >> 5] >> (ids[j] & 31)) & 1u) {
                    values[j] = as_bits(as_float(values[j]) - presence);
                    keys[j] = key_of(values[j]);
                }
            }
        }
        // the first top_k lanes by value descending, global id ascending.  Without a penalized lane each shard's 32
        // lanes are already in that order (the scan and merge order; shard d's ids are below shard d + 1's), so a
        // 4-way merge of the shard heads gives the same lanes as the full selection.
        bool penalized = false;
        if (presence != 0.0f) {
            for (uint32_t j = 0; j < lanes; ++j) {
                penalized |= ((history[ids[j] >> 5] >> (ids[j] & 31)) & 1u) != 0;
            }
        }
        if (!penalized) {
            uint32_t head[devices];
            for (uint32_t d = 0; d < devices; ++d) {
                head[d] = 0;
            }
            for (uint32_t k = 0; k < top_k; ++k) {
                uint32_t best = devices, best_key = 0;
                for (uint32_t d = 0; d < devices; ++d) {
                    if (head[d] == candidates) {
                        continue;
                    }
                    const uint32_t key = keys[d * candidates + head[d]];
                    if (best == devices || key > best_key) {
                        best = d;
                        best_key = key;
                    }
                }
                const uint32_t j = best * candidates + head[best]++;
                sorted_values[k] = values[j];
                sorted_ids[k] = ids[j];
            }
        } else {
            uint32_t taken[lanes / 32];
            for (uint32_t i = 0; i < lanes / 32; ++i) {
                taken[i] = 0;
            }
            for (uint32_t k = 0; k < top_k; ++k) {
                uint32_t best = lanes, best_key = 0, best_id = 0;
                for (uint32_t j = 0; j < lanes; ++j) {
                    if ((taken[j >> 5] >> (j & 31)) & 1u) {
                        continue;
                    }
                    if (best == lanes || keys[j] > best_key || (keys[j] == best_key && ids[j] < best_id)) {
                        best = j;
                        best_key = keys[j];
                        best_id = ids[j];
                    }
                }
                taken[best >> 5] |= 1u << (best & 31);
                sorted_values[k] = values[best];
                sorted_ids[k] = ids[best];
            }
        }
        const auto table_t = TensorAccessor(table_args, get_arg_val<uint32_t>(16));
        const float s_max = as_float(sorted_values[0]);
        for (uint32_t k = 0; k < top_k; ++k) {
            const float below = as_float(sorted_values[k]) - s_max;
            const float scaled = below * -1024.0f;
            uint32_t index;
            if (scaled >= static_cast<float>(table_size - 1)) {
                index = table_size - 1;
            } else if (scaled > 0.0f) {
                index = static_cast<uint32_t>(scaled);
            } else {
                index = 0;
            }
            const uint32_t byte = index * 4;
            chunk_offset[k] = byte & (grain - 1);
            noc_async_read(table_t.get_noc_addr(0, byte - chunk_offset[k]), stage + s_table + k * grain, grain);
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < top_k; ++k) {
            weights[k] = static_cast<uint32_t>(as_float(st[(s_table + k * grain + chunk_offset[k]) / 4]));
        }
        uint32_t running = 0;
        for (uint32_t k = 0; k < top_k; ++k) {
            running += weights[k];
            inclusive[k] = running;
        }
        const uint32_t total_top_k = running;
        const float tau = top_p * static_cast<float>(total_top_k);
        uint32_t kept_top_p = 0, kept_min_weight = 0;
        for (uint32_t j = 0; j < lanes; ++j) {
            const uint32_t exclusive = j < top_k ? inclusive[j] - weights[j] : total_top_k;
            if (static_cast<float>(exclusive) <= tau) {
                ++kept_top_p;
            }
            if (j < top_k && static_cast<float>(weights[j]) >= min_weight) {
                ++kept_min_weight;
            }
        }
        uint32_t kept = kept_top_p < kept_min_weight ? kept_top_p : kept_min_weight;
        if (kept < 1) {
            kept = 1;
        }
        uint32_t guard_mask = 0;
        if (key_of(sorted_values[kept - 1]) <= floor_key || key_of(sorted_values[top_k - 1]) < floor_key) {
            guard_mask = 1;
        }
        const uint32_t total_kept = inclusive[kept - 1];
        const float theta = as_float(word(stage + s_uniforms)[0]) * static_cast<float>(total_kept);
        uint32_t below_count = 0;
        for (uint32_t j = 0; j < lanes; ++j) {
            const uint32_t prefix = j < top_k ? inclusive[j] : total_top_k;
            if (static_cast<float>(prefix) <= theta) {
                ++below_count;
            }
        }
        const uint32_t lane = below_count < kept - 1 ? below_count : kept - 1;
        const uint32_t chosen = sorted_ids[lane];
        st[s_token / 4] = as_bits(static_cast<float>(chosen));
        history[chosen >> 5] |= 1u << (chosen & 31);
        guard_words[0] = as_bits(static_cast<float>(guard_mask));
    }
    stamps.mark();
    {
        const auto token_t = TensorAccessor(token_args, get_arg_val<uint32_t>(23));
        const auto token_io_t = TensorAccessor(token_io_args, get_arg_val<uint32_t>(24));
        const auto guard_t = TensorAccessor(guard_args, get_arg_val<uint32_t>(25));
        noc_async_write(stage + token_tile, token_t.get_noc_addr(0, 0), 4096);
        noc_async_write(stage + token_tile, token_io_t.get_noc_addr(0, 0), 4096);
        noc_async_write(stage + s_guard, guard_t.get_noc_addr(0, 0), grain);
        noc_async_write_barrier();
    }
    stamps.mark();
    stamps.flush(stage + s_stamps, TensorAccessor(stamps_args, get_arg_val<uint32_t>(26)).get_noc_addr(0, 0));
#else
    tx.open(rank, route_arg, connection_arg);
    Flag(packed_sem).wait(1);
    tx.gather(mine, chunk_bytes, mine, round.counter);
#endif
    tx.close();
    noc_async_full_barrier();
    round.end();
}
