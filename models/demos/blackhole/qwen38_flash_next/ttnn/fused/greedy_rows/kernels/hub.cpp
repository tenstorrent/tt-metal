// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// greedy_rows hub (NCRISC backward, BRISC forward on the device line, row_ccl's landing slots and call counters):
// the scan cores' pairs -> this device's pair per row -> one exchange -> the global greedy id per row, the first
// maximum of value - owner x tie_break in owner order (float32, round to nearest even: the op chain's arithmetic).
// NCRISC then writes the outputs that are asked for:
//   lanes      fp32 ROW_MAJOR [1, 1, 1, 32]: the ids, then the sentinel; or [1, 1, 1, 1]: the id of row 0, or of the
//   row
//              that `pick` (uint32) names
//   accept     a = how many drafts match the ids before the first mismatch: fp32 tile, fp32 lane, uint32 index, and
//              the id of row a as an fp32 lane
//   embedding  row r = the embedding row of id r (or of the one id picked), rows 0 .. of a [1, 1, 32, 640] bf16 tile
//   row
// Compile-time args: 0 rows, 1 one lane, 2 accept, 3 pick, 4 embedding, 5 cb, 6 vocabulary per device, 7 tie break
//   (float bits), 8 sentinel (float bits), accessors (lanes, drafts, accept tile, accept lane, accept index, next
//   token, pick, table, embedding, maxima).
// Define GREEDY_MAXIMA: this device's pairs are the first words of the rows' pages of `maxima`; no core scans.
// Runtime args: 0 rank, 1 slots, 2 slot stride, 3-4 arrival counters (per parity), 5 call counter, 6 landing buffer,
//   7 scan cores, 8-17 the accessors' buffers, then the fabric connection.

#include "../../row_ccl/kernels/row_ccl.h"
#include "../../kernels/settle.h"
#include "greedy_rows.h"

using namespace greedy_rows;

constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr bool one_lane = get_compile_time_arg_val(1) != 0, accept = get_compile_time_arg_val(2) != 0;
constexpr bool pick = get_compile_time_arg_val(3) != 0, embed = get_compile_time_arg_val(4) != 0;
constexpr uint32_t cb = get_compile_time_arg_val(5), local_vocab = get_compile_time_arg_val(6);
constexpr uint32_t tie_bits = get_compile_time_arg_val(7), sentinel = get_compile_time_arg_val(8);
constexpr auto lanes_args = TensorAccessorArgs<9>();
constexpr auto drafts_args = TensorAccessorArgs<lanes_args.next_compile_time_args_offset()>();
constexpr auto tile_args = TensorAccessorArgs<drafts_args.next_compile_time_args_offset()>();
constexpr auto lane_args = TensorAccessorArgs<tile_args.next_compile_time_args_offset()>();
constexpr auto index_args = TensorAccessorArgs<lane_args.next_compile_time_args_offset()>();
constexpr auto next_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();
constexpr auto pick_args = TensorAccessorArgs<next_args.next_compile_time_args_offset()>();
constexpr auto table_args = TensorAccessorArgs<pick_args.next_compile_time_args_offset()>();
constexpr auto embedding_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr auto maxima_args = TensorAccessorArgs<embedding_args.next_compile_time_args_offset()>();
constexpr uint32_t tensors_at = 8, connection_at = 18;
constexpr uint32_t embed_tiles = 20, embed_bytes = embed_tiles * 2 * ROW_HALF;
constexpr uint32_t embed_rows = one_lane ? 1 : rows;
// the hub's L1: a zero fp32 tile, lanes, small reads, scalars, the embedding rows
constexpr uint32_t at_tile = 0, at_lanes = FP32_TILE, at_drafts = at_lanes + 128, at_pick = at_drafts + 128;
constexpr uint32_t at_scalars = at_pick + 64, at_embedding = at_scalars + 192;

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
    const auto out = TensorAccessor(embedding_args, get_arg_val<uint32_t>(tensors_at + 8));
    for (uint32_t t = t0; t < t1; ++t) {
        const uint64_t page = out.get_noc_addr(t);
        for (uint32_t r = 0; r < embed_rows; ++r) {
            const uint32_t from = base + at_embedding + r * embed_bytes + t * 2 * ROW_HALF;
            noc_async_write(from, page + r * ROW_HALF, ROW_HALF);
            noc_async_write(from + ROW_HALF, page + FACE16 + r * ROW_HALF, ROW_HALF);
        }
    }
}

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
        multicast_packets<PACKED_BYTES>(line, own, own, counter);
    }
    line.close();
    if constexpr (embed) {
        noc_semaphore_wait_min(step, 2);
        write_embedding(base, embed_tiles / 2, embed_tiles);
    }
    noc_async_full_barrier();
    sent[0] = 1;
#else
    const auto tensor = [&](const auto& args, uint32_t i) {
        return TensorAccessor(args, get_arg_val<uint32_t>(tensors_at + i));
    };
    if constexpr (accept) {
        noc_async_read(tensor(drafts_args, 1).get_noc_addr(0), base + at_drafts, 128);
        for (uint32_t w = 0; w < FP32_TILE / 4; ++w) {
            words(base + at_tile)[w] = 0;
        }
    }
    if constexpr (pick) {
        noc_async_read(tensor(pick_args, 6).get_noc_addr(0), base + at_pick, 64);
    }
    const uint32_t landing = base + get_arg_val<uint32_t>(6), scanners = get_arg_val<uint32_t>(7);
#if defined(GREEDY_MAXIMA)
    const auto maxima = tensor(maxima_args, 9);
    for (uint32_t r = 0; r < rows; ++r) {
        noc_async_read(maxima.get_noc_addr(r), landing + r * PACKED_BYTES, PACKED_BYTES);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t r = 0; r < rows; ++r) {
        words(own)[2 * r] = words(landing + r * PACKED_BYTES)[0];
        words(own)[2 * r + 1] = words(landing + r * PACKED_BYTES)[1];
    }
#else
    noc_semaphore_wait_min(words(get_semaphore(SEM_POSTS)), scanners);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t best_key = 0, best_bits = 0, best_id = 0;
        for (uint32_t s = 0; s < scanners; ++s) {  // ascending ids
            const uint32_t* pair = reinterpret_cast<const uint32_t*>(landing + s * PACKED_BYTES + r * PAIR_BYTES);
            const uint32_t bits = pair[0], key = order_key(bits);
            if (key > best_key) {
                best_key = key;
                best_bits = bits;
                best_id = pair[1];
            }
        }
        words(own)[2 * r] = best_bits;
        words(own)[2 * r + 1] = best_id;
    }
#endif
    step[0] = 1;
    settle(own + (2 * rows - 1) * 4);
    if (line.has_peers) {
        multicast_packets<PACKED_BYTES>(line, own, own, counter);
    }
    wait_peers<DEVICES>(counter, call);
    invalidate_l1_cache();

    uint32_t ids[rows];
    const float tie_break = as_float(tie_bits);
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t owner = 0;
        float best = as_float(words(slots)[2 * r]);
        for (uint32_t d = 1; d < DEVICES; ++d) {
            const float ranked = as_float(words(slots + d * stride)[2 * r]) - static_cast<float>(d) * tie_break;
            if (ranked > best) {
                best = ranked;
                owner = d;
            }
        }
        ids[r] = words(slots + owner * stride)[2 * r + 1] + owner * local_vocab;
    }
    volatile tt_l1_ptr uint32_t* lanes = words(base + at_lanes);
    if constexpr (one_lane) {
        if constexpr (pick) {
            ids[0] = ids[words(base + at_pick)[0]];
        }
        lanes[0] = as_bits(static_cast<float>(ids[0]));
    } else {
        for (uint32_t j = 0; j < 32; ++j) {
            lanes[j] = j < rows ? as_bits(static_cast<float>(ids[j])) : sentinel;
        }
    }
    if constexpr (embed) {
        const auto table = tensor(table_args, 7);
        for (uint32_t r = 0; r < embed_rows; ++r) {
            noc_async_read(table.get_noc_addr(ids[r]), base + at_embedding + r * embed_bytes, embed_bytes);
        }
    }
    if constexpr (accept) {
        uint32_t a = 0;
        while (a + 1 < rows && lanes[a] == words(base + at_drafts)[a]) {
            ++a;
        }
        const uint32_t count = as_bits(static_cast<float>(a));
        words(base + at_tile)[0] = count;
        volatile tt_l1_ptr uint32_t* scalars = words(base + at_scalars);
        scalars[0] = count;
        scalars[16] = a;
        scalars[32] = lanes[a];
    }
    settle(accept ? base + at_scalars + 128 : base + at_lanes);
    noc_async_write(base + at_lanes, tensor(lanes_args, 0).get_noc_addr(0), one_lane ? 4 : 128);
    if constexpr (accept) {
        noc_async_write(base + at_tile, tensor(tile_args, 2).get_noc_addr(0), FP32_TILE);
        noc_async_write(base + at_scalars, tensor(lane_args, 3).get_noc_addr(0), 4);
        noc_async_write(base + at_scalars + 64, tensor(index_args, 4).get_noc_addr(0), 4);
        noc_async_write(base + at_scalars + 128, tensor(next_args, 5).get_noc_addr(0), 4);
    }
    line.close();
    if constexpr (embed) {
        noc_async_read_barrier();
        step[0] = 2;
        write_embedding(base, 0, embed_tiles / 2);
    }
    noc_async_full_barrier();
    noc_semaphore_wait_min(sent, 1);
    write_call_counter(get_arg_val<uint32_t>(5), call + 1);
#endif
}
