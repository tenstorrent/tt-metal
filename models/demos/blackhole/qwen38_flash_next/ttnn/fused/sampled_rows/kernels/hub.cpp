// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// sampled_rows hub (NCRISC backward, BRISC forward on the device line, row_ccl's landing slots and call counters):
// this device's largest logits of every row -> one exchange -> each row's distribution in integer weights -> how many
// drafts are accepted and the token behind them -> the outputs of greedy_rows' hub, for these ids.
//
// The law (ttnn/fused/sampled_rows/__init__.py `decide` is its mirror).  A row's candidates are its top_k largest
// logits (among equals the lower id first) with weights w = table[(largest - logit) x 1024], 0 past the table; its
// nucleus is the longest prefix whose every entry has (sum before it) <= top_p x (sum of all) and w >= min_weight; S is
// the prefix's sum.  Row j accepts draft j iff n_j x S < w(draft) x 2^24 for the next 24-bit draw n_j.  The first row
// that does not emits a token drawn from its nucleus without the draft; with every draft accepted the last row emits
// one drawn from its nucleus: the first entry whose prefix sum x 2^24 exceeds draw x sum.  All of it in exact integers.
// Compile-time args: 0 rows, 1 cb, 2 vocabulary per device, 3 sentinel (float bits), 4 table page entries, accessors
//   (lanes, drafts, accept tile, accept lane, accept index, next token, policy, table of weights, embedding table,
//   embedding, candidates, statistics, state).
// Runtime args: 0 rank, 1 slots, 2 slot stride, 3-4 arrival counters (per parity), 5 call counter, 6-18 the accessors'
//   buffers, then the fabric connection.

#include "../../row_ccl/kernels/row_ccl.h"
#include "../../kernels/settle.h"
#include "../../greedy_rows/kernels/greedy_rows.h"

using namespace greedy_rows;

constexpr uint32_t rows = get_compile_time_arg_val(0), cb = get_compile_time_arg_val(1);
constexpr uint32_t local_vocab = get_compile_time_arg_val(2), sentinel = get_compile_time_arg_val(3);
constexpr uint32_t table_page = get_compile_time_arg_val(4);
constexpr auto lanes_args = TensorAccessorArgs<5>();
constexpr auto drafts_args = TensorAccessorArgs<lanes_args.next_compile_time_args_offset()>();
constexpr auto tile_args = TensorAccessorArgs<drafts_args.next_compile_time_args_offset()>();
constexpr auto lane_args = TensorAccessorArgs<tile_args.next_compile_time_args_offset()>();
constexpr auto index_args = TensorAccessorArgs<lane_args.next_compile_time_args_offset()>();
constexpr auto next_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();
constexpr auto policy_args = TensorAccessorArgs<next_args.next_compile_time_args_offset()>();
constexpr auto weights_args = TensorAccessorArgs<policy_args.next_compile_time_args_offset()>();
constexpr auto table_args = TensorAccessorArgs<weights_args.next_compile_time_args_offset()>();
constexpr auto embedding_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr auto candidates_args = TensorAccessorArgs<embedding_args.next_compile_time_args_offset()>();
constexpr auto statistics_args = TensorAccessorArgs<candidates_args.next_compile_time_args_offset()>();
constexpr auto state_args = TensorAccessorArgs<statistics_args.next_compile_time_args_offset()>();
constexpr uint32_t tensors_at = 6, connection_at = 19;
constexpr uint32_t top = 32, grain = 64, list_bytes = top * 4, round_bytes = rows * list_bytes;
constexpr uint32_t embed_tiles = 20, embed_bytes = embed_tiles * 2 * ROW_HALF;
// the hub's L1 (HUB_BYTES of the Python side)
constexpr uint32_t at_tile = 0, at_lanes = FP32_TILE, at_drafts = at_lanes + 128, at_policy = at_drafts + 128;
constexpr uint32_t at_state = at_policy + grain, at_scalars = at_state + grain, at_statistics = at_scalars + 192;
constexpr uint32_t at_weights = at_statistics + grain, at_embedding = at_weights + rows * top * grain;
// words of the policy row, and of the statistics row (fused/mtp_accept's lanes)
constexpr uint32_t POLICY_TOP_K = 0, POLICY_TOP_P = 1, POLICY_CUTS = 2, POLICY_MIN_WEIGHT = 3;
constexpr uint32_t STAT_WEIGHT = 0, STAT_TOTAL = 5, STAT_GUARD = 10, STAT_RESAMPLED = 11, STAT_ACCEPTED = 12;
constexpr uint32_t STAT_TOKEN = 13, STAT_DRAW = 14, STAT_KEPT = 15;
constexpr uint32_t DRAW_BITS = 24, TABLE_LAST = 65535;

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

FORCE_INLINE float as_float(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } v{.u = bits};
    return v.f;
}

FORCE_INLINE uint32_t as_bits(float value) {
    union {
        float f;
        uint32_t u;
    } v{.f = value};
    return v.u;
}

// Tiles t0 .. t1 - 1 of the staged embedding rows into their tile rows.
FORCE_INLINE void write_embedding(uint32_t base, uint32_t t0, uint32_t t1) {
    const auto out = TensorAccessor(embedding_args, get_arg_val<uint32_t>(tensors_at + 9));
    for (uint32_t t = t0; t < t1; ++t) {
        const uint64_t page = out.get_noc_addr(t);
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t from = base + at_embedding + r * embed_bytes + t * 2 * ROW_HALF;
            noc_async_write(from, page + r * ROW_HALF, ROW_HALF);
            noc_async_write(from + ROW_HALF, page + FACE16 + r * ROW_HALF, ROW_HALF);
        }
    }
}

#if !defined(COMPILE_FOR_BRISC)

FORCE_INLINE float logit_of(uint32_t entry) {
    const uint32_t rank = entry >> 16;
    return as_float((rank & 0x8000 ? rank ^ 0x8000 : 0xFFFF - rank) << 16);
}

struct Row {
    uint32_t ids[top], weights[top], kept, total;
};

// The row's first entry whose prefix sum passes the draw, `skip` left out.
uint32_t draw_from(const Row& row, uint32_t draw, uint32_t skip) {
    const uint32_t total = row.total - (skip < row.kept ? row.weights[skip] : 0);
    const uint64_t mark = static_cast<uint64_t>(draw) * total;
    uint32_t running = 0, last = 0;
    for (uint32_t i = 0; i < row.kept; ++i) {
        if (i == skip) {
            continue;
        }
        running += row.weights[i];
        last = i;
        if ((static_cast<uint64_t>(running) << DRAW_BITS) > mark) {
            break;
        }
    }
    return row.ids[last];
}

// splitmix64's next 24-bit draw (sampling.UniformStream).
uint32_t next_draw(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return static_cast<uint32_t>(z >> (64 - DRAW_BITS));
}

#endif

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0);
    const uint32_t stride = get_arg_val<uint32_t>(2);
    const uint32_t call = read_call_counter(get_arg_val<uint32_t>(5));
    const uint32_t slots = get_arg_val<uint32_t>(1) + (call & 1) * DEVICES * stride;
    const uint32_t counter = get_arg_val<uint32_t>(3 + (call & 1));
    const uint32_t own = slots + rank * stride, base = get_write_ptr(cb);
    volatile tt_l1_ptr uint32_t* step = words(get_semaphore(SEM_STEP));
    volatile tt_l1_ptr uint32_t* sent = words(get_semaphore(SEM_SENT));
    size_t connection_arg = connection_at;
    LineSender line;
    line.open<DEVICES>(rank, connection_arg);
#if defined(COMPILE_FOR_BRISC)
    noc_semaphore_wait_min(step, 1);
    if (line.has_peers) {
        multicast_packets<round_bytes>(line, own, own, counter);
    }
    line.close();
    noc_semaphore_wait_min(step, 2);
    write_embedding(base, embed_tiles / 2, embed_tiles);
    noc_async_full_barrier();
    sent[0] = 1;
#else
    const auto tensor = [&](const auto& args, uint32_t i) {
        return TensorAccessor(args, get_arg_val<uint32_t>(tensors_at + i));
    };
    noc_async_read(tensor(drafts_args, 1).get_noc_addr(0), base + at_drafts, 128);
    noc_async_read(tensor(policy_args, 6).get_noc_addr(0), base + at_policy, grain);
    noc_async_read(tensor(state_args, 12).get_noc_addr(0), base + at_state, grain);
    const auto candidates = tensor(candidates_args, 10);
    for (uint32_t r = 0; r < rows; ++r) {
        noc_async_read(candidates.get_noc_addr(r), own + r * list_bytes, list_bytes);
    }
    for (uint32_t w = 0; w < FP32_TILE / 4; ++w) {
        words(base + at_tile)[w] = 0;
    }
    noc_async_read_barrier();
    step[0] = 1;
    if (line.has_peers) {
        multicast_packets<round_bytes>(line, own, own, counter);
    }
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* state_words = words(base + at_state);
    uint64_t state = static_cast<uint64_t>(state_words[1]) << 32 | state_words[0];
    uint32_t draws[rows];
    for (uint32_t r = 0; r < rows; ++r) {
        draws[r] = next_draw(state);
    }
    state_words[0] = static_cast<uint32_t>(state);
    state_words[1] = static_cast<uint32_t>(state >> 32);
    volatile tt_l1_ptr uint32_t* policy = words(base + at_policy);
    const uint32_t top_k = policy[POLICY_TOP_K], top_p = policy[POLICY_TOP_P], min_weight = policy[POLICY_MIN_WEIGHT];
    const bool cuts = policy[POLICY_CUTS] != 0;
    uint32_t drafts[rows];
    for (uint32_t r = 0; r + 1 < rows; ++r) {
        drafts[r] = static_cast<uint32_t>(as_float(words(base + at_drafts)[r]));
    }
    wait_peers<DEVICES>(counter, call);
    invalidate_l1_cache();

    // every row's top_k of the devices' sorted lists, and the reads of their weights
    static Row table_rows[rows];
    const auto weights = tensor(weights_args, 7);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t* list[DEVICES];
        uint32_t head[DEVICES];
        for (uint32_t d = 0; d < DEVICES; ++d) {
            list[d] = reinterpret_cast<const uint32_t*>(slots + d * stride + r * list_bytes);
            head[d] = *list[d];
        }
        float largest = 0;
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t from = 0;
            for (uint32_t d = 1; d < DEVICES; ++d) {
                if ((head[d] >> 16) > (head[from] >> 16)) {
                    from = d;
                }
            }
            const uint32_t entry = head[from];
            // a list gives at most top_k <= top entries; behind its last one its head is not looked at again
            head[from] = k + 1 < top_k ? *++list[from] : 0;
            const float logit = logit_of(entry);
            if (k == 0) {
                largest = logit;
            }
            const float below = (largest - logit) * 1024.0f;
            const uint32_t index = below < static_cast<float>(TABLE_LAST) ? static_cast<uint32_t>(below) : TABLE_LAST;
            table_rows[r].ids[k] = 0xFFFF - (entry & 0xFFFF) + from * local_vocab;
            table_rows[r].weights[k] = index % (grain / 4);
            noc_async_read(
                weights.get_noc_addr(index / table_page) + (index % table_page) / (grain / 4) * grain,
                base + at_weights + (r * top + k) * grain,
                grain);
        }
    }
    volatile tt_l1_ptr uint32_t* statistics = words(base + at_statistics);
    for (uint32_t i = 0; i < 16; ++i) {
        statistics[i] = i < STAT_GUARD ? as_bits(-1.0f) : 0;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto build = [&](Row& row, uint32_t r) {
        uint32_t sum = 0;
        for (uint32_t k = 0; k < top_k; ++k) {
            row.weights[k] = words(base + at_weights + (r * top + k) * grain)[row.weights[k]];
            sum += row.weights[k];
        }
        const uint64_t most = static_cast<uint64_t>(top_p) * sum;
        row.kept = row.total = 0;
        for (uint32_t k = 0; k < top_k; ++k) {
            if (k != 0 && ((cuts && (static_cast<uint64_t>(row.total) << 32) > most) || row.weights[k] < min_weight)) {
                break;
            }
            row.total += row.weights[k];
            ++row.kept;
        }
    };

    uint32_t a = 0, id = 0, resampled = 0;
    for (;; ++a) {
        Row& row = table_rows[a];
        build(row, a);
        if (a + 1 == rows) {
            id = draw_from(row, draws[a], top);
            break;
        }
        uint32_t at = 0;
        while (at < row.kept && row.ids[at] != drafts[a]) {
            ++at;
        }
        const uint32_t weight = at < row.kept ? row.weights[at] : 0;
        statistics[STAT_WEIGHT + a] = as_bits(static_cast<float>(weight));
        statistics[STAT_TOTAL + a] = as_bits(static_cast<float>(row.total));
        if (static_cast<uint64_t>(draws[a]) * row.total >= static_cast<uint64_t>(weight) << DRAW_BITS) {
            id = draw_from(row, draws[a + 1], at < row.kept ? at : top);
            resampled = 1;
            break;
        }
    }
    const uint32_t count = as_bits(static_cast<float>(a)), next = as_bits(static_cast<float>(id));
    statistics[STAT_RESAMPLED] = as_bits(static_cast<float>(resampled));
    statistics[STAT_ACCEPTED] = count;
    statistics[STAT_TOKEN] = next;
    statistics[STAT_DRAW] = as_bits(static_cast<float>(draws[a + resampled]));
    statistics[STAT_KEPT] = as_bits(static_cast<float>(table_rows[a].kept));

    // the outputs: the accepted drafts, the token, the sentinel, whose embedding is zero
    volatile tt_l1_ptr uint32_t* lanes = words(base + at_lanes);
    for (uint32_t j = 0; j < 32; ++j) {
        lanes[j] = j < a ? words(base + at_drafts)[j] : j == a ? next : sentinel;
    }
    const auto table = tensor(table_args, 8);
    for (uint32_t r = 0; r <= a; ++r) {
        const uint32_t token = r < a ? drafts[r] : id;
        noc_async_read(table.get_noc_addr(token), base + at_embedding + r * embed_bytes, embed_bytes);
    }
    for (uint32_t w = (a + 1) * embed_bytes / 4; w < rows * embed_bytes / 4; ++w) {
        words(base + at_embedding)[w] = 0;
    }
    words(base + at_tile)[0] = count;
    volatile tt_l1_ptr uint32_t* scalars = words(base + at_scalars);
    scalars[0] = count;
    scalars[16] = a;
    scalars[32] = next;
    settle(base + at_scalars + 128);
    noc_async_write(base + at_lanes, tensor(lanes_args, 0).get_noc_addr(0), 128);
    noc_async_write(base + at_tile, tensor(tile_args, 2).get_noc_addr(0), FP32_TILE);
    noc_async_write(base + at_scalars, tensor(lane_args, 3).get_noc_addr(0), 4);
    noc_async_write(base + at_scalars + 64, tensor(index_args, 4).get_noc_addr(0), 4);
    noc_async_write(base + at_scalars + 128, tensor(next_args, 5).get_noc_addr(0), 4);
    noc_async_write(base + at_statistics, tensor(statistics_args, 11).get_noc_addr(0), grain);
    noc_async_write(base + at_state, tensor(state_args, 12).get_noc_addr(0), grain);
    line.close();
    noc_async_read_barrier();
    step[0] = 2;
    write_embedding(base, 0, embed_tiles / 2);
    noc_async_full_barrier();
    noc_semaphore_wait_min(sent, 1);
    write_call_counter(get_arg_val<uint32_t>(5), call + 1);
#endif
}
