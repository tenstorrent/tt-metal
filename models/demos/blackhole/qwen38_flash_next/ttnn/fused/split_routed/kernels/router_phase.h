// Router phase, data-movement side (rows added for MTP verify / batches). Per chip,
// `rows` decode rows (1..ROWS_MAX) at once; every row is routed on its own:
//   router_mm  64 helper cores, helper (column c 0..15, K quarter q 0..3): x[20q..20q+19] . W[k][c] -> one fp32 tile
//              (rows 0..rows-1 valid); its row r (2 x 64 B) goes to row 4q of scan core c / 2's cb_part tile
//              2r + c % 2, then +1 on that core's `partials` semaphore (mm_send).
//   router_scan 8 scan cores, scan core s owns experts 64s .. 64s + 63: waits for 8 partial sets (scan_collect),
//              compute sums each tile in K order into 2 fp32 logit tiles per row, the RISC keeps each row's top-10
//              (scan_top, the order of router_select.h) and sends the rows' lists plus a flag word to the leader's
//              cb_cand slot s.
//   router_lead the leader (scan core 0) clears the slot flags at its start (lead_prepare), merges per row its own
//              lists and each other slot as it lands (lead_merge, explicit expert tie-break), builds the union of the
//              rows' experts (ascending expert id, so a row's routed sum runs in expert order whatever the other
//              rows chose), hands compute the softmax inputs (lead_softmax_inputs, row r in tile row r), and its
//              other RISC publishes the router record: multicast to the consumer rectangle at cb_rec's address, then
//              `route` = 1 by one semaphore multicast on the same NoC (lead_publish; with early publishing the weights
//              follow in a second record multicast and `weights`). Consumers wait with route_wait.
// Router record (at cb_rec's address on every rectangle core, REC_BYTES moved): word 0 the union size U, words 1-80 the
// union's experts (ascending), then per row r at 81 + 20r: 10 expert ids (descending weight) and 10 fp32 weights
// (softmax over the row's 10 logits). Every CB named here sits at one L1 address on every core of the program (every
// role declares every CB), and the helpers write into the scan cores' / the leader's CBs at their base addresses: the
// receivers never reserve them before the data lands (and raise `started` first: writer_split_routed.cpp).

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "router_lists.h"
#include "../../kernels/settle.h"

namespace router_phase {

// record accessors (rec = the record's L1 address)
inline uint32_t rec_union_count(uint32_t rec) { return words(rec)[REC_UNION_COUNT]; }
inline uint32_t rec_union(uint32_t rec, uint32_t s) { return words(rec)[REC_UNION + s]; }
inline uint32_t rec_id(uint32_t rec, uint32_t row, uint32_t k) {
    return words(rec)[REC_ROWS + REC_ROW_WORDS * row + k];
}
inline uint32_t rec_weight(uint32_t rec, uint32_t row, uint32_t k) {
    return words(rec)[REC_ROWS + REC_ROW_WORDS * row + TOP_K + k];
}
// row's fp32 weight bits for `expert`, 0 when the row did not select it
inline uint32_t rec_weight_of(uint32_t rec, uint32_t row, uint32_t expert) {
    for (uint32_t k = 0; k < TOP_K; ++k) {
        if (rec_id(rec, row, k) == expert) {
            return rec_weight(rec, row, k);
        }
    }
    return 0;
}

// helper: rows 0..rows-1 of compute's packed fp32 partial -> row 4q of the scan core's cb_part tile 2r + column slot
// (router_k_sum.h sums those rows), then +1 on its partials semaphore; `face_bytes`: from the partial's face 0 to face
// 1
template <uint32_t cb_p, uint32_t cb_part, uint32_t sem_partials, uint32_t face_bytes = FP32_FACE>
inline void mm_send(uint32_t scan_x, uint32_t scan_y, uint32_t column_slot, uint32_t quarter, uint32_t rows) {
    cb_wait_front(cb_p, 1);
    const uint32_t src = get_read_ptr(cb_p);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t dst =
            get_write_ptr(cb_part) + (COLS_PER_SCAN * r + column_slot) * FP32_TILE + quarter * 4 * ROW_HALF;
        noc_async_write(src + r * ROW_HALF, get_noc_addr(scan_x, scan_y, dst), ROW_HALF);
        noc_async_write(src + face_bytes + r * ROW_HALF, get_noc_addr(scan_x, scan_y, dst + FP32_FACE), ROW_HALF);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(scan_x, scan_y, get_semaphore(sem_partials)), 1);
    noc_async_atomic_barrier();
    cb_pop_front(cb_p, 1);
}

// scan core: wait for the 8 partial sets, then hand cb_part's 2 tiles per row to compute (sums into cb_log)
template <uint32_t cb_part, uint32_t sem_partials>
inline void scan_collect(uint32_t rows) {
    cb_reserve_back(cb_part, COLS_PER_SCAN * rows);
    noc_semaphore_wait_min(words(get_semaphore(sem_partials)), PARTIALS);
    cb_push_back(cb_part, COLS_PER_SCAN * rows);
}

// scan core: each row's top-10 of its 64 logits (row 0 of compute's two fp32 tiles for that row), experts
// first_expert + e, into bits / experts [row * TOP_K + k]
template <uint32_t cb_log, bool plain_loads = false>
inline void scan_top(uint32_t first_expert, uint32_t* bits, uint16_t* experts, uint32_t rows) {
    cb_wait_front(cb_log, COLS_PER_SCAN * rows);
    invalidate_l1_cache();
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t base = get_read_ptr(cb_log) + COLS_PER_SCAN * r * FP32_TILE;
        // plain_loads: the landed logits through a plain pointer (the cache was invalidated after the CB wait)
        const auto load = [&](uint32_t e) -> uint32_t {
            const uint32_t at = (e >> 5) * (FP32_TILE / 4) + router_select::face_offset(0, e & 31);
            if constexpr (plain_loads) {
                return reinterpret_cast<const uint32_t*>(base)[at];
            } else {
                return words(base)[at];
            }
        };
        const auto expert = [&](uint32_t e) -> uint32_t { return first_expert + e; };
        router_select::top_k<TOP_K>(load, expert, COLS_PER_SCAN * 32, bits + r * TOP_K, experts + r * TOP_K);
    }
    cb_pop_front(cb_log, COLS_PER_SCAN * rows);
}

// scan core, split top-10: each row's top-10 of logit column `column` (row 0 of compute's fp32 tile 2r + column at
// `logits`, experts first_expert + 32 column + j) into bits / experts [row * TOP_K + k]; the caller has waited for
// the logits and invalidated the cache
template <bool plain_loads = false, bool unrolled = false>
inline void scan_top_column(
    uint32_t logits, uint32_t column, uint32_t first_expert, uint32_t* bits, uint16_t* experts, uint32_t rows) {
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t base = logits + (COLS_PER_SCAN * r + column) * FP32_TILE;
        const auto load = [&](uint32_t e) -> uint32_t {
            const uint32_t at = router_select::face_offset(0, e);
            if constexpr (plain_loads) {
                return reinterpret_cast<const uint32_t*>(base)[at];
            } else {
                return words(base)[at];
            }
        };
        const auto expert = [&](uint32_t e) -> uint32_t { return first_expert + 32 * column + e; };
        if constexpr (unrolled) {
            router_select::top_k_unrolled<TOP_K>(load, expert, 32, bits + r * TOP_K, experts + r * TOP_K);
        } else {
            router_select::top_k<TOP_K>(load, expert, 32, bits + r * TOP_K, experts + r * TOP_K);
        }
    }
}

// scan core, split top-10: merge the other column's lists (at L1 `lists`, row r at r * LIST_WORDS words, rank order)
// into this RISC's lists (rank order): the running top-k ranks by value, then expert, so the result is the top-10 of
// both columns in the single scan's order
inline void merge_column_lists(uint32_t lists, uint32_t* bits, uint16_t* experts, uint32_t rows) {
    for (uint32_t r = 0; r < rows; ++r) {
        router_select::Running<TOP_K> running;
        for (uint32_t k = 0; k < TOP_K; ++k) {
            running.add(bits[r * TOP_K + k], experts[r * TOP_K + k]);
        }
        const uint32_t list = lists + r * LIST_WORDS * 4;
        for (uint32_t k = 0; k < TOP_K; ++k) {
            if (!running.add(words(list)[k], words(list)[TOP_K + k])) {
                break;
            }
        }
        for (uint32_t k = 0; k < TOP_K; ++k) {
            bits[r * TOP_K + k] = running.bits[k];
            experts[r * TOP_K + k] = running.index[k];
        }
    }
}

// scan core s > 0: its rows' lists into the leader's cb_cand slot s, then the slot's flag word (a second write on the
// same NoC to the same core lands after the lists). sem_lists is unused: the leader polls the flags.
template <uint32_t cb_cand, uint32_t sem_lists>
inline void scan_send(
    uint32_t slot, uint32_t leader_x, uint32_t leader_y, const uint32_t* bits, const uint16_t* experts, uint32_t rows) {
    const uint32_t at = get_write_ptr(cb_cand) + slot * SLOT_WORDS * 4;
    for (uint32_t r = 0; r < rows; ++r) {
        store_list(at + r * LIST_WORDS * 4, bits + r * TOP_K, experts + r * TOP_K);
    }
    const uint32_t flag_at = at + ROWS_MAX * LIST_WORDS * 4;
    words(flag_at)[0] = LIST_FLAG | slot;
    settle(flag_at);
    noc_async_write(at, get_noc_addr(leader_x, leader_y, at), rows * LIST_WORDS * 4);
    noc_async_write(flag_at, get_noc_addr(leader_x, leader_y, flag_at), 16);
    noc_async_write_barrier();
}

// leader, at its start: clear the slot flags (a previous program's flags stay in L1)
template <uint32_t cb_cand>
inline void lead_prepare() {
    const uint32_t base = get_write_ptr(cb_cand);
    for (uint32_t slot = 0; slot < SCAN_CORES; ++slot) {
        words(base + slot * SLOT_WORDS * 4 + ROWS_MAX * LIST_WORDS * 4)[0] = 0;
    }
}

// leader (scan core 0): per row, its own list, then each other slot's list as the slot's flag appears (any order: the
// running top-k breaks ties by expert), into bits / experts [row * TOP_K + k]; clears each flag it consumed
// stop_early: a list arrives in rank order, so once one of its candidates stays out, the rest of the list does too
template <uint32_t cb_cand, uint32_t sem_lists, bool stop_early = false>
inline void lead_merge(uint32_t* bits, uint16_t* experts, uint32_t rows) {
    router_select::Running<TOP_K> running[ROWS_MAX];
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t k = 0; k < TOP_K; ++k) {
            running[r].add(bits[r * TOP_K + k], experts[r * TOP_K + k]);
        }
    }
    const uint32_t base = get_write_ptr(cb_cand);
    uint32_t pending = ((1u << SCAN_CORES) - 1) & ~1u;
    while (pending != 0) {
        invalidate_l1_cache();
        for (uint32_t slot = 1; slot < SCAN_CORES; ++slot) {
            const uint32_t at = base + slot * SLOT_WORDS * 4;
            const uint32_t flag_at = at + ROWS_MAX * LIST_WORDS * 4;
            if (((pending >> slot) & 1u) && words(flag_at)[0] == (LIST_FLAG | slot)) {
                invalidate_l1_cache();
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t list = at + r * LIST_WORDS * 4;
                    for (uint32_t k = 0; k < TOP_K; ++k) {
                        if (!running[r].add(words(list)[k], words(list)[TOP_K + k]) && stop_early) {
                            break;
                        }
                    }
                }
                words(flag_at)[0] = 0;
                pending &= ~(1u << slot);
            }
        }
    }
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t k = 0; k < TOP_K; ++k) {
            bits[r * TOP_K + k] = running[r].bits[k];
            experts[r * TOP_K + k] = running[r].index[k];
        }
    }
}

// leader, kway: once every slot's flag is in, each row's top-10 as a merge of the eight rank-ordered lists (its own and
// the slots'); the same result as lead_merge; clears the flags
template <uint32_t cb_cand, bool heads_in_registers = false>
inline void lead_merge_kway(uint32_t* bits, uint16_t* experts, uint32_t rows) {
    const uint32_t base = get_write_ptr(cb_cand);
    const auto flag_at = [&](uint32_t slot) { return base + slot * SLOT_WORDS * 4 + ROWS_MAX * LIST_WORDS * 4; };
    for (uint32_t slot = 1; slot < SCAN_CORES; ++slot) {
        while (true) {
            invalidate_l1_cache();
            if (words(flag_at(slot))[0] == (LIST_FLAG | slot)) {
                break;
            }
        }
    }
    invalidate_l1_cache();
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t own_bits[TOP_K];
        uint16_t own_experts[TOP_K];
        for (uint32_t k = 0; k < TOP_K; ++k) {
            own_bits[k] = bits[r * TOP_K + k];
            own_experts[k] = experts[r * TOP_K + k];
        }
        const auto list = [&](uint32_t slot) { return base + slot * SLOT_WORDS * 4 + r * LIST_WORDS * 4; };
        const auto bits_of = [&](uint32_t s, uint32_t j) -> uint32_t {
            return s == 0 ? own_bits[j] : words(list(s))[j];
        };
        const auto expert_of = [&](uint32_t s, uint32_t j) -> uint32_t {
            return s == 0 ? own_experts[j] : words(list(s))[TOP_K + j];
        };
        if constexpr (heads_in_registers) {
            static_assert(SCAN_CORES == 8, "merge_ranked8 takes eight lists");
            router_select::merge_ranked8<TOP_K>(bits_of, expert_of, bits + r * TOP_K, experts + r * TOP_K);
        } else {
            router_select::merge_ranked<TOP_K, SCAN_CORES>(bits_of, expert_of, bits + r * TOP_K, experts + r * TOP_K);
        }
    }
    for (uint32_t slot = 1; slot < SCAN_CORES; ++slot) {
        words(flag_at(slot))[0] = 0;
    }
}

// leader, row split: clear the slot flags once every RISC has merged
template <uint32_t cb_cand>
inline void lead_clear_lists() {
    const uint32_t base = get_write_ptr(cb_cand);
    for (uint32_t slot = 1; slot < SCAN_CORES; ++slot) {
        words(base + slot * SLOT_WORDS * 4 + ROWS_MAX * LIST_WORDS * 4)[0] = 0;
    }
}

// leader: compute's softmax inputs (row r of cb_top: row r's 10 logits then -1e30; row r of cb_shift: its largest; the
// other rows are left as they are) and the record's union and ids in cb_rec (pushed: the publishing RISC waits for it).
// ids_first: the record is pushed before the softmax inputs are built (only the weights' second record waits for them)
template <uint32_t cb_top, uint32_t cb_shift, uint32_t cb_rec, bool ids_first = false, bool union_net = false>
inline void lead_softmax_inputs(const uint32_t* bits, const uint16_t* experts, uint32_t rows) {
    const auto inputs = [&]() {
        cb_reserve_back(cb_top, 1);
        cb_reserve_back(cb_shift, 1);
        const uint32_t top = get_write_ptr(cb_top), shift = get_write_ptr(cb_shift);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t col = 0; col < 32; ++col) {
                words(top)[router_select::face_offset(r, col)] = col < TOP_K ? bits[r * TOP_K + col] : PADDING;
                words(shift)[router_select::face_offset(r, col)] = bits[r * TOP_K];
            }
        }
        cb_push_back(cb_top, 1);
        cb_push_back(cb_shift, 1);
    };
    if constexpr (!ids_first) {
        inputs();
    }
    cb_reserve_back(cb_rec, 1);
    const uint32_t rec = get_write_ptr(cb_rec);
    // the union of the rows' experts, ascending (insertion into a sorted local list; at most 80 entries), then stored;
    // union_net with one row: its ten distinct experts through a 29-comparator sorting network on constant slots; with
    // more rows: one bit per expert, read back in ascending order
    uint16_t sorted[UNION_MAX];
    uint32_t count = 0;
    if (union_net && rows == 1) {
        uint32_t v[TOP_K];
#pragma GCC unroll 16
        for (uint32_t i = 0; i < TOP_K; ++i) {
            v[i] = experts[i];
        }
        constexpr uint8_t net[29][2] = {{4, 9}, {3, 8}, {2, 7}, {1, 6}, {0, 5}, {1, 4}, {6, 9}, {0, 3}, {5, 8}, {0, 2},
                                        {3, 6}, {7, 9}, {0, 1}, {2, 4}, {5, 7}, {8, 9}, {1, 2}, {4, 6}, {7, 8}, {3, 5},
                                        {2, 5}, {6, 8}, {1, 3}, {4, 7}, {2, 3}, {6, 7}, {3, 4}, {5, 6}, {4, 5}};
#pragma GCC unroll 32
        for (uint32_t c = 0; c < 29; ++c) {
            const uint32_t a = v[net[c][0]], b = v[net[c][1]];
            v[net[c][0]] = a < b ? a : b;
            v[net[c][1]] = a < b ? b : a;
        }
#pragma GCC unroll 16
        for (uint32_t i = 0; i < TOP_K; ++i) {
            sorted[i] = static_cast<uint16_t>(v[i]);
        }
        count = TOP_K;
    } else if (union_net) {
        // the lowest set bit's position by a de Bruijn multiply (no count-trailing-zeros instruction)
        constexpr uint8_t de_bruijn[32] = {0,  1,  28, 2,  29, 14, 24, 3, 30, 22, 20, 15, 25, 17, 4,  8,
                                           31, 27, 13, 23, 21, 19, 16, 7, 26, 12, 18, 6,  11, 5,  10, 9};
        uint32_t bitmap[EXPERT_WORDS] = {};
        for (uint32_t i = 0; i < rows * TOP_K; ++i) {
            bitmap[experts[i] >> 5] |= 1u << (experts[i] & 31);
        }
        for (uint32_t w = 0; w < EXPERT_WORDS; ++w) {
            for (uint32_t word = bitmap[w]; word != 0; word &= word - 1) {
                const uint32_t bit = de_bruijn[((word & (0u - word)) * 0x077CB531u) >> 27];
                sorted[count++] = static_cast<uint16_t>(32 * w + bit);
            }
        }
    }
    for (uint32_t i = 0; i < rows * TOP_K && !union_net; ++i) {
        const uint16_t e = experts[i];
        uint32_t pos = 0;
        while (pos < count && sorted[pos] < e) {
            ++pos;
        }
        if (pos < count && sorted[pos] == e) {
            continue;
        }
        for (uint32_t j = count; j > pos; --j) {
            sorted[j] = sorted[j - 1];
        }
        sorted[pos] = e;
        ++count;
    }
    for (uint32_t j = 0; j < count; ++j) {
        words(rec)[REC_UNION + j] = sorted[j];
    }
    words(rec)[REC_UNION_COUNT] = count;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t k = 0; k < TOP_K; ++k) {
            words(rec)[REC_ROWS + REC_ROW_WORDS * r + k] = experts[r * TOP_K + k];
        }
    }
    settle(rec + (REC_ROWS + REC_ROW_WORDS * (rows - 1) + TOP_K - 1) * 4);  // the other RISC sends it
    cb_push_back(cb_rec, 1);
    if constexpr (ids_first) {
        inputs();
    }
}

// leader, publishing RISC: the rows' softmax weights (compute's cb_wts, row r) into the record
template <uint32_t cb_wts>
inline void fill_weights(uint32_t rec, uint32_t rows) {
    cb_wait_front(cb_wts, 1);
    invalidate_l1_cache();
    const uint32_t wts = get_read_ptr(cb_wts);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t k = 0; k < TOP_K; ++k) {
            words(rec)[REC_ROWS + REC_ROW_WORDS * r + TOP_K + k] = words(wts)[router_select::face_offset(r, k)];
        }
    }
    settle(rec + (REC_ROWS + REC_ROW_WORDS * (rows - 1) + 2 * TOP_K - 1) * 4);
}

// leader, publishing RISC: the record to the consumer rectangle (NoC x0..x1, y0..y1, num_dests cores, the leader not
// among them) and to the aggregator at cb_rec's address, then `route` there. With `early`, the record goes out as soon
// as the union and ids are in and the rows' weights follow in a second multicast of the record, then `weights` on the
// rectangle (only the score fill reads them); otherwise the weights are in the first record.
template <uint32_t cb_wts, uint32_t cb_rec, uint32_t sem_route, uint32_t sem_weights, bool early>
inline uint32_t lead_publish(
    uint32_t x0,
    uint32_t y0,
    uint32_t x1,
    uint32_t y1,
    uint32_t num_dests,
    uint32_t rows,
    uint32_t agg_x,
    uint32_t agg_y) {
    cb_wait_front(cb_rec, 1);
    invalidate_l1_cache();
    const uint32_t rec = get_read_ptr(cb_rec);
    const bool far = noc_index != 0;  // NOC_1 multicasts from the bottom-right corner
    const uint64_t rec_mc =
        far ? get_noc_multicast_addr(x1, y1, x0, y0, rec) : get_noc_multicast_addr(x0, y0, x1, y1, rec);
    if constexpr (!early) {
        fill_weights<cb_wts>(rec, rows);
    }
    noc_async_write_barrier();
    noc_async_write_multicast(rec, rec_mc, REC_BYTES, num_dests);
    noc_async_writes_flushed();  // `route` follows it on the same path
    const uint32_t route = get_semaphore(sem_route);
    words(route)[0] = 1;
    settle(route);
    const uint64_t route_mc =
        far ? get_noc_multicast_addr(x1, y1, x0, y0, route) : get_noc_multicast_addr(x0, y0, x1, y1, route);
    noc_async_write_barrier();
    noc_semaphore_set_multicast(route, route_mc, num_dests);
    if constexpr (early) {
        fill_weights<cb_wts>(rec, rows);
        noc_async_write_barrier();
        noc_async_write_multicast(rec, rec_mc, REC_BYTES, num_dests);
        noc_async_write_barrier();
        const uint32_t weights = get_semaphore(sem_weights);
        words(weights)[0] = 1;
        settle(weights);
        const uint64_t weights_mc =
            far ? get_noc_multicast_addr(x1, y1, x0, y0, weights) : get_noc_multicast_addr(x0, y0, x1, y1, weights);
        noc_async_write_barrier();
        noc_semaphore_set_multicast(weights, weights_mc, num_dests);
        noc_async_write_barrier();
    }
    // the aggregator (outside the rectangle) counts the union's rounds from the record too; last, as its own
    // multicasts must not meet the ones above
    noc_async_write(rec, get_noc_addr(agg_x, agg_y, rec), REC_BYTES);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(agg_x, agg_y, route), 1);
    noc_async_atomic_barrier();
    cb_pop_front(cb_wts, 1);
    return rec;
}

// consumer: wait for the record; returns its L1 address (cb_rec's, never reserved on a consumer)
template <uint32_t cb_rec, uint32_t sem_route>
inline uint32_t route_wait() {
    noc_semaphore_wait_min(words(get_semaphore(sem_route)), 1);
    invalidate_l1_cache();
    return get_write_ptr(cb_rec);
}

}  // namespace router_phase
