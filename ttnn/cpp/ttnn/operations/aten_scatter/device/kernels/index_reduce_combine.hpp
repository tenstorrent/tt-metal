// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant index_copy with a reduce (regime dest_rmw_reduce, R4): the combine of a chunk's terms, pure
// scalar code on L1 (no NoC call), shared by the two data-movement RISCs (index_reduce.cpp) and the three TRISC helpers
// (index_reduce_helper.cpp) — Perf 1 (trisc_combine).
//
// Work split (HELPERS = 3 TRISC helpers): each data-movement RISC r (0 NCRISC, 1 BRISC) runs its chunk
// stream as before (index reads, sort, chunk generation, src / x reads, write-back: everything that needs the NoC) and
// publishes every chunk, once its reads have landed, as an item in its descriptor ring (cb_sync, SLOTS slots of 64 B
// per stream); the program semaphore SEM_PUB + r counts the items published. Every (unit, lane) of the stream has one
// *owner*: 0 the data-movement RISC, 1 + h TRISC helper h (2 bits per lane in the unit's `owners` word, chosen by the
// host's weighted sequence). Each worker walks the chunk's terms in list order and combines only its own lanes' terms
// (init on the lane's first term, finish at the unit block's FINISH item): a lane's terms are combined by one RISC in
// the same order as before, into disjoint accumulator words, so the result is bit-identical whatever the split.
// Helper h acks every item of stream r in the program semaphore SEM_ACK + 2 h + r (items completed); r waits for the
// acks before it reuses a staging buffer or a descriptor slot, re-sorts the index, and before the write-back. A stream
// ends with an END item (posted on every exit path).
//
// Helper note: no kernel_lib helper applies — the terms are single elements aimed by index data and combined in
// float32 on the RISC-V (reduce_math.hpp); the TRISCs run RISC-V scalar code on L1 only, never the unpacker, the math
// engine or the packer.

#pragma once

#include <cstdint>

#include "dest_rmw.hpp"
#include "index_reduce_args.hpp"
#include "reduce_math.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "hostdev/dev_msgs.h"
#endif

namespace index_reduce {

// ir_prefix (Perf 2): a bucket-list word carries its term's lane — id | lane << 16 — so a worker skips another owner's
// term with one L1 load (no entry lookup), and a chunk of a fine key (one band per bucket) skips the band test.
constexpr uint32_t LIST_ID_MASK = 0xFFFFu;  // a list word's entry id (E <= 8192)
constexpr uint32_t GEO_COARSE = 1u << 8;    // Item::geo: the chunk's key holds several bands (filter by band)
// the lane mask of a clamped position p (rows: R = 2^rlog rows; cols: 16 columns; outer: one lane)
template <uint32_t dim_kind>
inline __attribute__((always_inline)) uint32_t lane_mask_of(uint32_t rlog) {
    return dim_kind == OUTER ? 0u : (dim_kind == ROWS ? (1u << rlog) - 1u : 15u);
}
// a bucket-list word: the entry id and the lane of its clamped position p
inline __attribute__((always_inline)) uint32_t list_word(uint32_t i, uint32_t p, uint32_t lane_mask) {
    return i | ((p & lane_mask) << 16);
}

// The compile-time layout every kernel of the variant shares (aten_scatter_program_descriptor.py::_index_reduce_*).
namespace ct {
constexpr uint32_t dim_kind = 0;
constexpr uint32_t src_is_value = 1;
constexpr uint32_t elem = 2;  // reduce_math::Elem
constexpr uint32_t op = 3;    // reduce_math::Op
constexpr uint32_t include_self = 4;
constexpr uint32_t role = 5;  // 0 the reader config (NCRISC / NoC0), 1 the writer config (BRISC / NoC1), 2 the helpers
constexpr uint32_t tile_bytes = 6;
constexpr uint32_t face_bytes = 7;
constexpr uint32_t face_row_bytes = 8;
constexpr uint32_t index_tile_bytes = 9;
constexpr uint32_t index_face_bytes = 10;
constexpr uint32_t index_face_row_bytes = 11;
constexpr uint32_t cb_entries = 12;
constexpr uint32_t cb_buckets = 13;
constexpr uint32_t cb_units = 14;
constexpr uint32_t cb_stage = 15;
constexpr uint32_t partial_cols = 16;  // partial_tiles (R5): x's row width ends mid-tile (faces with padding columns)
constexpr uint32_t stage_bufs = 17;    // staging buffers per data-movement RISC (>= 2)
constexpr uint32_t cb_sync = 18;       // the descriptor rings (one per data-movement RISC)
constexpr uint32_t seq_len = 19;       // owner sequence length L (1..16)
constexpr uint32_t seq = 20;           // owner sequence: task q = unit * lanes + lane, owner (seq >> 2 (q % L)) & 3
constexpr uint32_t accessors = 21;     // TensorAccessorArgs of the index, src (x's for a number src), x
}  // namespace ct

// --- the helper protocol -------------------------------------------------------------------------------------------
constexpr uint32_t HELPERS = 3;  // the TRISCs (unpack, math, pack) as helpers 0, 1, 2
constexpr uint32_t SEM_PUB = 0;  // + r: items published by stream r
constexpr uint32_t SEM_ACK = 2;  // + 2 h + r: items of stream r completed by helper h
constexpr uint32_t HELPER_SEMS = SEM_ACK + 2 * 3;
// SLOTS (descriptor slots per stream) and SLOT_BYTES are in index_reduce_args.hpp: the host sizes cb_sync from them.
constexpr uint32_t ITEM_CHUNK = 1;
constexpr uint32_t ITEM_FINISH = 2;
constexpr uint32_t ITEM_END = 3;

// One item (16 words). CHUNK: list positions [m0, m1) of a unit (its terms of entry block eb in band `band`). FINISH
// (the unit block's write-back): m0 = units in the block, flags / acc / lanes = the per-unit arrays' bases (strides
// FLAG_BYTES / acc_bytes / LANE_BYTES). Per unit, its flag words: [0] touched, [1] owners, [2] x rows (L1), [3] vr | vc
// << 16.
struct Item {
    uint32_t kind;
    uint32_t m0;
    uint32_t m1;
    uint32_t eb;
    uint32_t band;
    uint32_t geo;  // a piece's offset geometry: ch | rh << 1 | f << 2 | r0 << 4, GEO_COARSE
    uint32_t stage;
    uint32_t entries;
    uint32_t list;
    uint32_t acc;
    uint32_t lanes;
    uint32_t xs;  // CHUNK: the unit's x rows; FINISH: the flag words' base
    uint32_t owners;
    uint32_t vrc;  // vr | vc << 16
    uint32_t piece_slot;
    uint32_t acc_bytes;
};
static_assert(sizeof(Item) == SLOT_BYTES, "one item per slot");

// Word copies of an item to / from its L1 slot (no memcpy: the kernels link no libc).
inline __attribute__((always_inline)) void store_item(uint32_t slot_l1, const Item& it) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(&it);
    tt_l1_ptr uint32_t* d = reinterpret_cast<tt_l1_ptr uint32_t*>(slot_l1);
#pragma GCC unroll 16
    for (uint32_t w = 0; w < SLOT_BYTES / 4; ++w) {
        d[w] = s[w];
    }
}
inline __attribute__((always_inline)) void load_item(Item& it, uint32_t slot_l1) {
    uint32_t* d = reinterpret_cast<uint32_t*>(&it);
    const tt_l1_ptr uint32_t* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(slot_l1);
#pragma GCC unroll 16
    for (uint32_t w = 0; w < SLOT_BYTES / 4; ++w) {
        d[w] = s[w];
    }
}

// --- L1 addresses and program semaphores, on either kind of RISC ---------------------------------------------------
#if defined(COMPILE_FOR_TRISC)
// TRISC firmware sets up no CB interface on the math thread and exposes no semaphore base: both come from this
// launch's kernel config (as scatter_route_route.hpp, R8).
inline const volatile tt_l1_ptr kernel_config_msg_t* ir_launch_config() {
    const uint32_t rd = *GET_MAILBOX_ADDRESS_DEV(launch_msg_rd_ptr);
    return &GET_MAILBOX_ADDRESS_DEV(launch[rd])->kernel_config;
}
inline uint32_t ir_cb_l1(uint32_t cb) {
    const volatile tt_l1_ptr kernel_config_msg_t* cfg = ir_launch_config();
    constexpr uint32_t words_per_cb = 4;
    return reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(
        cfg->kernel_config_base[ProgrammableCoreType::TENSIX] + cfg->local_cb_offset)[cb * words_per_cb];
}
inline uint32_t ir_sem_l1(uint32_t id) {
    const volatile tt_l1_ptr kernel_config_msg_t* cfg = ir_launch_config();
    return cfg->kernel_config_base[ProgrammableCoreType::TENSIX] + cfg->sem_offset[ProgrammableCoreType::TENSIX] +
           id * L1_ALIGNMENT;
}
#else
inline uint32_t ir_cb_l1(uint32_t cb) { return get_write_ptr(cb); }
inline uint32_t ir_sem_l1(uint32_t id) { return get_semaphore(id); }
#endif

inline __attribute__((always_inline)) void ir_fence() { asm volatile("fence" ::: "memory"); }
inline void ir_sem_post(uint32_t addr, uint32_t value) {
    ir_fence();  // this RISC's earlier stores reach L1 before the semaphore
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr) = value;
    ir_fence();
}
inline __attribute__((always_inline)) uint32_t ir_sem_read(uint32_t addr) {
    invalidate_l1_cache();
    return *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(addr);
}

// --- the combine ----------------------------------------------------------------------------------------------------
// A lane's valid elements as runs: f(base, count, stride) per run (rows: one row of 16 / vc; cols: one column of vr,
// stride 16; outer: the unit, or one run per row when partial).
template <uint32_t dim_kind, bool partial, typename F>
inline __attribute__((always_inline)) void for_each_lane_run(uint32_t lane, uint32_t vr, uint32_t vc, F&& f) {
    if constexpr (dim_kind == ROWS) {
        f(lane * LANES, partial ? vc : LANES, 1u);
    } else if constexpr (dim_kind == COLS) {
        f(lane, vr, LANES);
    } else if constexpr (!partial) {
        f(0u, vr * LANES, 1u);
    } else {
        for (uint32_t i = 0; i < vr; ++i) {
            f(i * LANES, vc, 1u);
        }
    }
}

// Batched init / finish (Perf 1, fast_f32_combine): four elements per step, their four L1 loads issued
// before any is used (data cache off: one dependent load per element otherwise waits out the full latency).
// A lane's first term: its accumulator words start at x's (include_self) or at the identity.
template <uint32_t dim_kind, bool partial, typename R, bool include_self, typename elem_t>
__attribute__((noinline)) void init_lane(
    tt_l1_ptr uint32_t* __restrict__ acc,
    const tt_l1_ptr elem_t* __restrict__ xs,
    uint32_t lane,
    uint32_t vr,
    uint32_t vc) {
    for_each_lane_run<dim_kind, partial>(
        lane, vr, vc, [&](uint32_t base, uint32_t count, uint32_t stride) __attribute__((always_inline)) {
            uint32_t k = 0;
#pragma GCC unroll 1
            for (; k + 4 <= count; k += 4) {
                const uint32_t e0 = base + k * stride, e1 = e0 + stride, e2 = e1 + stride, e3 = e2 + stride;
                if constexpr (include_self) {
                    const uint32_t v0 = xs[e0], v1 = xs[e1], v2 = xs[e2], v3 = xs[e3];
                    dest_rmw::compiler_barrier();
                    acc[e0] = R::widen(v0);
                    acc[e1] = R::widen(v1);
                    acc[e2] = R::widen(v2);
                    acc[e3] = R::widen(v3);
                } else {
                    acc[e0] = acc[e1] = acc[e2] = acc[e3] = R::identity();
                }
            }
#pragma GCC unroll 1
            for (; k < count; ++k) {
                const uint32_t e = base + k * stride;
                acc[e] = include_self ? R::widen(xs[e]) : R::identity();
            }
        });
}

// A lane's result, rounded once into the unit's copy of x (terms: its entries, plus one for x's own value).
template <uint32_t dim_kind, bool partial, typename R, typename elem_t>
__attribute__((noinline)) void finish_lane(
    const tt_l1_ptr uint32_t* __restrict__ acc,
    tt_l1_ptr elem_t* __restrict__ xs,
    uint32_t lane,
    uint32_t vr,
    uint32_t vc,
    uint32_t terms) {
    for_each_lane_run<dim_kind, partial>(
        lane, vr, vc, [&](uint32_t base, uint32_t count, uint32_t stride) __attribute__((always_inline)) {
            uint32_t k = 0;
#pragma GCC unroll 1
            for (; k + 4 <= count; k += 4) {
                const uint32_t e0 = base + k * stride, e1 = e0 + stride, e2 = e1 + stride, e3 = e2 + stride;
                const uint32_t a0 = acc[e0], a1 = acc[e1], a2 = acc[e2], a3 = acc[e3];
                dest_rmw::compiler_barrier();
                xs[e0] = static_cast<elem_t>(R::finish(a0, terms));
                xs[e1] = static_cast<elem_t>(R::finish(a1, terms));
                xs[e2] = static_cast<elem_t>(R::finish(a2, terms));
                xs[e3] = static_cast<elem_t>(R::finish(a3, terms));
            }
#pragma GCC unroll 1
            for (; k < count; ++k) {
                const uint32_t e = base + k * stride;
                xs[e] = static_cast<elem_t>(R::finish(acc[e], terms));
            }
        });
}

// One term into a lane: a src face row (rows: 16 elements at s), src column kc of the unit's rows (cols: s holds the
// rows), the unit's rows of a src face (outer), or the value (wv, widened) for a number src.
template <uint32_t dim_kind, typename R, bool src_is_value, typename elem_t>
__attribute__((noinline)) void combine_term(
    tt_l1_ptr uint32_t* __restrict__ acc,
    const tt_l1_ptr elem_t* __restrict__ s,
    uint32_t wv,
    uint32_t lane,
    uint32_t kc,
    uint32_t vr) {
    if constexpr (dim_kind == ROWS) {
        tt_l1_ptr uint32_t* __restrict__ a = acc + lane * LANES;
#pragma GCC unroll 1
        for (uint32_t j = 0; j < LANES; j += 2) {
            const uint32_t a0 = a[j], a1 = a[j + 1];
            const uint32_t b0 = src_is_value ? wv : R::widen(s[j]);
            const uint32_t b1 = src_is_value ? wv : R::widen(s[j + 1]);
            dest_rmw::compiler_barrier();  // both pairs' loads in flight before the combines
            a[j] = R::combine(a0, b0);
            a[j + 1] = R::combine(a1, b1);
        }
    } else if constexpr (dim_kind == COLS) {
#pragma GCC unroll 1
        for (uint32_t i = 0; i < vr; ++i) {
            acc[i * LANES + lane] = R::combine(acc[i * LANES + lane], src_is_value ? wv : R::widen(s[i * LANES + kc]));
        }
    } else {
        const uint32_t m = vr * LANES;
#pragma GCC unroll 1
        for (uint32_t e = 0; e < m; e += 2) {
            const uint32_t a0 = acc[e], a1 = acc[e + 1];
            const uint32_t b0 = src_is_value ? wv : R::widen(s[e]);
            const uint32_t b1 = src_is_value ? wv : R::widen(s[e + 1]);
            dest_rmw::compiler_barrier();
            acc[e] = R::combine(a0, b0);
            acc[e + 1] = R::combine(a1, b1);
        }
    }
}

// The tile offset of entry k's src piece (only its value mod 64 is used: the piece's landing offset in its slot).
template <uint32_t dim_kind, uint32_t face_bytes, uint32_t face_row_bytes>
inline __attribute__((always_inline)) uint32_t piece_offset(uint32_t k, uint32_t geo) {
    const uint32_t ch = geo & 1u, rh = (geo >> 1) & 1u, f = (geo >> 2) & 3u, r0 = (geo >> 4) & 15u;
    if constexpr (dim_kind == ROWS) {
        return (2 * ((k >> 4) & 1u) + ch) * face_bytes + (k & 15u) * face_row_bytes;
    } else if constexpr (dim_kind == COLS) {
        return (2 * rh + ((k >> 4) & 1u)) * face_bytes + r0 * face_row_bytes;
    } else {
        return f * face_bytes + r0 * face_row_bytes;
    }
}

// The terms of a CHUNK item whose lane is owned by worker `me`, combined into the unit's accumulator in list order.
// The lane rides in the list word (Perf 2): the next word's load is issued before this term is decided (one L1 load per
// skipped term, no entry lookup); the band test runs only for a coarse key's chunk.
template <
    uint32_t dim_kind,
    bool partial,
    typename R,
    bool include_self,
    bool src_is_value,
    uint32_t face_bytes,
    uint32_t face_row_bytes,
    typename elem_t>
__attribute__((noinline)) void combine_chunk(const Item& c, uint32_t me, uint32_t wv, uint32_t rlog) {
    const tt_l1_ptr int32_t* entries = reinterpret_cast<const tt_l1_ptr int32_t*>(c.entries);
    const tt_l1_ptr uint32_t* list = reinterpret_cast<const tt_l1_ptr uint32_t*>(c.list);
    tt_l1_ptr uint32_t* acc = reinterpret_cast<tt_l1_ptr uint32_t*>(c.acc);
    tt_l1_ptr uint32_t* lanes = reinterpret_cast<tt_l1_ptr uint32_t*>(c.lanes);
    const tt_l1_ptr elem_t* xs = reinterpret_cast<const tt_l1_ptr elem_t*>(c.xs);
    const uint32_t vr = c.vrc & 0xffffu;
    const uint32_t vc = c.vrc >> 16;
    const uint32_t owners = c.owners;
    const uint32_t band = c.band;
    const uint32_t eb = c.eb;
    const uint32_t geo = c.geo;
    const uint32_t stage = c.stage;
    const uint32_t piece_slot = c.piece_slot;
    const bool coarse = (geo & GEO_COARSE) != 0;
    const uint32_t m1 = c.m1;
    uint32_t piece = 0xFFFFFFFFu;
    uint32_t last = 0xFFFFFFFFu;
    uint32_t m = c.m0;
    if (m >= m1) {
        return;
    }
    uint32_t w = list[m];
#pragma GCC unroll 1
    for (; m < m1; ++m) {
        const uint32_t wn = list[m + 1];  // in flight (one word past the chunk is still the list's L1: never used)
        dest_rmw::compiler_barrier();
        const uint32_t kl = w & LIST_ID_MASK;
        const uint32_t lane = w >> 16;
        w = wn;
        if (coarse && band_of<dim_kind>(static_cast<uint32_t>(entries[kl]), rlog) != band) {
            continue;  // a coarse key's neighbour band
        }
        if constexpr (dim_kind == COLS) {
            const uint32_t pk = kl >> 4;  // the terms of one src column half share a piece
            if (pk != last) {
                ++piece;
                last = pk;
            }
        } else {
            ++piece;  // one piece per term
        }
        if (((owners >> (2 * lane)) & 3u) != me) {
            continue;
        }
        const uint32_t k = eb + kl;
        if (lanes[lane] == 0) {
            init_lane<dim_kind, partial, R, include_self>(acc, xs, lane, vr, vc);
        }
        uint32_t s_l1 = stage + piece * piece_slot;
        if constexpr (!src_is_value) {  // the piece sits at its DRAM offset mod 64 in its slot
            s_l1 += piece_offset<dim_kind, face_bytes, face_row_bytes>(k, geo) & 63u;
        }
        combine_term<dim_kind, R, src_is_value>(
            acc, reinterpret_cast<const tt_l1_ptr elem_t*>(s_l1), wv, lane, k & 15u, vr);
        ++lanes[lane];
    }
    (void)last;
}

// The lanes of a FINISH item's units owned by worker `me`, rounded once into the units' copies of x.
template <uint32_t dim_kind, bool partial, typename R, bool include_self, typename elem_t>
__attribute__((noinline)) void finish_block(const Item& c, uint32_t me, uint32_t lanes_per_unit) {
    for (uint32_t i = 0; i < c.m0; ++i) {
        const tt_l1_ptr uint32_t* flag = reinterpret_cast<const tt_l1_ptr uint32_t*>(c.xs + i * FLAG_BYTES);
        if (flag[0] == 0) {
            continue;
        }
        const uint32_t owners = flag[1];
        tt_l1_ptr elem_t* xs = reinterpret_cast<tt_l1_ptr elem_t*>(flag[2]);
        const uint32_t vr = flag[3] & 0xffffu;
        const uint32_t vc = flag[3] >> 16;
        const tt_l1_ptr uint32_t* lanes = reinterpret_cast<const tt_l1_ptr uint32_t*>(c.lanes + i * LANE_BYTES);
        const tt_l1_ptr uint32_t* acc = reinterpret_cast<const tt_l1_ptr uint32_t*>(c.acc + i * c.acc_bytes);
        for (uint32_t l = 0; l < lanes_per_unit; ++l) {
            const uint32_t terms = lanes[l];
            if (terms != 0 && ((owners >> (2 * l)) & 3u) == me) {
                finish_lane<dim_kind, partial, R>(acc, xs, l, vr, vc, terms + (include_self ? 1u : 0u));
            }
        }
    }
}

}  // namespace index_reduce
