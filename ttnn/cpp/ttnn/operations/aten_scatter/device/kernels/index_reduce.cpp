// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant index_copy with a reduce (regime dest_rmw_reduce, R4) — one source for both data-movement
// RISCs (CT `role`: 0 the reader config, NCRISC / NoC0; 1 the writer config, BRISC / NoC1). See index_reduce_args.hpp.
//
// A reduce makes the src-row axis dependent (rows sharing a destination combine), so the src-tile split of the plain
// variants would race; this regime owns destinations instead. Each RISC takes a contiguous half of its core's units
// (row groups of x faces) and, per unit block of U units resident in L1:
//   per entry block of E entries (one block whenever the index fits: it is then read and sorted once):
//     load_entries   — the block's entries (index tile j: face 0 row 0 = entries 0..15, face 1 row 0 = 16..31) into a
//                      contiguous int32 array. One block: one read per grid (Perf 2) — core 0's NCRISC reads every
//                      index tile and multicasts the array to the rectangle (kernel_lib McastArgs, defines
//                      INDEX_MCAST on the reader kernel); every core's NCRISC announces it to the core's BRISC
//                      (program semaphore SEM_IDX); several blocks: each RISC reads its own, one barrier.
//     bucket_entries — the ids whose band is one of this RISC's units' bands, by key ((band - first band) >>
//                      key_shift), in entry order, so a unit finds its terms without scanning the index: one range
//                      test per entry (an entry outside [0, D - 1] is clamped in place, signed, before it forms any
//                      address), kept ids straight into fixed-capacity buckets (a counting sort if one overflows);
//                      a kept id is listed with its lane (index_reduce_combine.hpp::list_word).
//                      The block's first chunk's src reads are issued from inside the sort as it meets them.
//     accumulate     — a stream of chunks (a unit's terms, at most stage_pieces src pieces each) over CT stage_bufs
//                      staging buffers on their own NoC read transaction ids: chunk i is published once its reads
//                      landed, then chunk i+1's reads (and, on a unit's first chunk, the unit's x rows) are issued,
//                      then chunk i is combined. A lane's first term initializes it from x (include_self) or the
//                      identity; every term is combined in float32 (reduce_math.hpp) into the unit's accumulator,
//                      element by element on the RISC-V. Perf 1 (trisc_combine): a published chunk goes
//                      to the TRISC helpers (index_reduce_helper.cpp; protocol in index_reduce_combine.hpp), and this
//                      RISC combines only the lanes it owns (owner 0 of the unit's owners word, from the host's
//                      sequence); a staging buffer is reused once every helper acked its previous chunk.
//   write_back       — every lane with a term rounds once into the unit's L1 copy of x (helpers: a FINISH item, each
//                      worker its own lanes, acked before the writes); the rows go back to x (the bytes read:
//                      untouched elements keep their bits, never unpacked).
//
// Only entries k < n are read as positions (the index's padding never is), only valid rows are combined or written
// (src's / x's padding rows never), and x's bytes outside touched lanes return with the bits they were read with.
// partial_tiles (R5): a row width ending mid-tile — a face with no valid column holds no unit's terms, and a lane's
// init / finish cover its face's valid columns only (vc), so neither src's padding columns nor an identity reach x's
// padding columns (a rows / outer term still combines all 16 columns into the accumulator; the padding ones are
// never finished).
//
// value_src (CT src_is_value): a Python-number src; no src reads, every term is the value's bits.
//
// Helper note: no kernel_lib helper computes the combine — the terms are rows / columns / faces aimed by index data and
// accumulated in float32 on the RISC-V (reduce_math.hpp); kernel_lib's set_read_trid / async_read_barrier_with_trid
// pipeline the reads. The src pieces are 1-packet reads issued on the read command buffer's registers (send_read:
// noc_async_read per piece costs ~2x; see there).

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "dest_rmw.hpp"
#include "index_reduce_args.hpp"
#include "index_reduce_combine.hpp"
#include "reduce_math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#if defined(INDEX_MCAST)
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#endif

// Per-stage device zones (permanent; free unless the kernel is built with the device profiler). Wait and work are
// separate zones: r_idx_wait / r_wait hold the NoC barriers, r_ack / r_ack_fin the waits for the helpers' acks,
// r_sort / r_pub / r_combine / r_finish the RISC-V payload, r_idx_issue / r_issue / r_wb_issue the issue loops. Per
// chunk: four zones (eight markers of the RISC's 250).
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#define REDUCE_ZONE(name) MaybeDeviceZoneScope(name)

using namespace index_reduce;
using dataflow_kernel_lib::async_read_barrier_with_trid;
using dataflow_kernel_lib::set_read_trid;

namespace {

// --- src-piece reads (Perf 1, dm_sort_issue) -----------------------------------------------------------------------
// One 1-packet read on this RISC's read command buffer whose length (NOC_AT_LEN_BE) and transaction id are already
// set: only the destination, the source address, the source coordinate and the command are written. The caller adds
// its reads to noc_reads_num_issued once. Helper note: bypasses noc_async_read, which programs every register and
// updates the issued count (a global store that makes the compiler reload every by-reference value) per read; the
// stateful one-packet API (set_state + with_state) would wait for the command buffer twice per read (measured flat).
// Measured justification (Perf 1, changelog "Helper bypasses"): moe_combine_topk 74.5 us with these register-level
// reads vs 77.0 us with noc_async_read per piece (median of 3, Blackhole p150b); NCRISC piece issue 17.8k -> 7.8k
// cycles. Do not "fix" this back to noc_async_read without re-measuring.
static_assert(noc_mode == DM_DEDICATED_NOC, "the issued-read count is kept in noc_reads_num_issued");
inline __attribute__((always_inline)) void set_read_len(uint32_t bytes) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, bytes);
}
inline __attribute__((always_inline)) void send_read(uint64_t src_noc_addr, uint32_t dst_l1) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, dst_l1);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, static_cast<uint32_t>(src_noc_addr));
    NOC_CMD_BUF_WRITE_REG(
        noc_index,
        read_cmd_buf,
        NOC_TARG_ADDR_COORDINATE,
        static_cast<uint32_t>(src_noc_addr >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

// The src page of entry k for a chunk's unit: page_base + (k >> page_shift) * page_mul (rows: the src tile row k / 32
// of the unit's tile column; cols: the src tile column k / 32; outer: src slice k), and its tile offset.
struct PieceGeo {
    uint32_t page_base;
    uint32_t page_mul;
    uint32_t off_base;
};
template <uint32_t dim_kind, uint32_t face_bytes, uint32_t face_row_bytes>
inline __attribute__((always_inline)) uint32_t piece_page(const PieceGeo& g, uint32_t k) {
    return g.page_base + (k >> (dim_kind == OUTER ? 0u : 5u)) * g.page_mul;
}
template <uint32_t dim_kind, uint32_t face_bytes, uint32_t face_row_bytes>
inline __attribute__((always_inline)) uint32_t piece_tile_offset(const PieceGeo& g, uint32_t k) {
    if constexpr (dim_kind == ROWS) {
        return g.off_base + ((k >> 4) & 1u) * (2 * face_bytes) + (k & 15u) * face_row_bytes;
    } else if constexpr (dim_kind == COLS) {
        return g.off_base + ((k >> 4) & 1u) * face_bytes;
    } else {
        return g.off_base;
    }
}

// One chunk's src-piece reads (list positions [m0, m1) of a unit in band `band`), from a non-inlined loop whose
// invariants are all registers. coarse: a bucket holds several bands (key_shift > 0), so a listed entry is checked
// against the unit's band. cols: the terms of one src column half (16 entries) share one read. Returns the pieces.
template <uint32_t dim_kind, uint32_t face_bytes, uint32_t face_row_bytes, typename Acc>
__attribute__((noinline)) uint32_t issue_pieces(
    const Acc& src_in,
    bool coarse,
    const tt_l1_ptr uint32_t* __restrict__ list,
    const tt_l1_ptr int32_t* __restrict__ entries,
    uint32_t m0,
    uint32_t m1,
    uint32_t band,
    uint32_t rlog,
    uint32_t eb,
    PieceGeo g,
    uint32_t dst_slot,
    uint32_t piece_slot,
    uint32_t bytes) {
    const Acc src = src_in;
    set_read_len(bytes);
    uint32_t pieces = 0;
    uint32_t last = 0xFFFFFFFFu;
#pragma GCC unroll 1
    for (uint32_t m = m0; m < m1; ++m) {
        const uint32_t kl = list[m] & LIST_ID_MASK;
        if (coarse && band_of<dim_kind>(static_cast<uint32_t>(entries[kl]), rlog) != band) {
            continue;
        }
        if constexpr (dim_kind == COLS) {
            const uint32_t pk = kl >> 4;
            if (pk == last) {
                continue;
            }
            last = pk;
        }
        const uint32_t k = eb + kl;
        const uint32_t offset = piece_tile_offset<dim_kind, face_bytes, face_row_bytes>(g, k);
        send_read(
            src.get_noc_addr(piece_page<dim_kind, face_bytes, face_row_bytes>(g, k), offset),
            dst_slot + (offset & 63u));
        dst_slot += piece_slot;
        ++pieces;
    }
    noc_reads_num_issued[noc_index] += pieces;
    return pieces;
}

// The first chunk's reads issued from inside the sort (dm_sort_issue): the sort calls `fn` on each entry of bucket
// key0 as it meets them — entry order, i.e. the bucket's first `left` ids, one piece per term (rows / outer, one band
// per bucket) — so the reads land while the sort goes on. The read length and transaction id are set before the sort;
// nothing else uses the read command buffer meanwhile. Type-erased (one sort instantiation).
constexpr uint32_t NO_FIX = 0xFFFFFFFFu;  // the bucket layout of a counting-sorted block (else cshift)
struct PreHook {
    void (*fn)(void*, uint32_t);
    void* ctx;
    uint32_t key0;  // 0xFFFFFFFF: no hook
};
template <uint32_t dim_kind, uint32_t face_bytes, uint32_t face_row_bytes, typename Acc>
struct PreIssue {
    const Acc* src;
    PieceGeo g;
    uint32_t eb, dst, piece_slot, left;
    static __attribute__((noinline)) void call(void* ctx, uint32_t i) {
        PreIssue& p = *static_cast<PreIssue*>(ctx);
        if (p.left == 0) {
            return;
        }
        --p.left;
        const uint32_t k = p.eb + i;
        const uint32_t offset = piece_tile_offset<dim_kind, face_bytes, face_row_bytes>(p.g, k);
        send_read(
            p.src->get_noc_addr(piece_page<dim_kind, face_bytes, face_row_bytes>(p.g, k), offset),
            p.dst + (offset & 63u));
        p.dst += p.piece_slot;
    }
};

// --- the sort (dm_sort_issue)
// ----------------------------------------------------------------------------------------- Bucket one entry block's
// ids by this RISC's bands: bucket key ((band - band_lo) >> key_shift) = list[key << cshift .. bounds[key]), 2^cshift
// slots per bucket (the caller's largest power of two that fits `keys` buckets in the list words), the ids of the
// entries aimed at it in entry order. Only the range test runs per entry: the RISC's positions are one interval
// [pos_lo, pos_lo + lim] of [0, D - 1] (its bands' rows / columns / slices), so an entry inside [0, D - 1] needs no
// clamp and one unsigned compare decides it — the common, out-of-range case falls through (no taken branch); an entry
// outside [0, D - 1] (rare) is clamped (signed, to [0, D - 1]) out of line and stored back. A kept entry's band must
// also be one of the RISC's units' bands (`mask`, bit band - band_lo, when the range spans < 32 bands: a RISC whose
// units cross an x tile spans bands it never uses). Four entries are loaded at once (data cache off: an L1 load's
// result is ~8 cycles away; a load of a word just stored ~15). bounds[key] is the bucket's cursor: no count or scatter
// pass. Returns false if a bucket would overflow (a skewed index): the caller then sorts the block with
// bucket_entries_counting (the hook has already seen every entry of key0).
template <uint32_t dim_kind>
__attribute__((noinline)) bool bucket_entries(
    tt_l1_ptr int32_t* __restrict__ entries,
    uint32_t ne,
    int32_t d_last,
    uint32_t rlog,
    uint32_t band_lo,
    uint32_t band_hi,
    uint32_t mask,
    uint32_t key_shift,
    uint32_t keys,
    uint32_t cshift,
    tt_l1_ptr uint32_t* __restrict__ bounds,
    tt_l1_ptr uint32_t* __restrict__ list,
    PreHook pre) {
    const uint32_t bshift = dim_kind == OUTER ? 0u : (dim_kind == ROWS ? rlog : 4u);
    const uint32_t span = band_hi - band_lo;
    const uint32_t pos_lo = band_lo << bshift;
    const uint32_t pos_end = ((band_hi + 1) << bshift) - 1;
    const uint32_t lim = (pos_end < static_cast<uint32_t>(d_last) ? pos_end : static_cast<uint32_t>(d_last)) - pos_lo;
    const uint32_t cap = 1u << cshift;
    const uint32_t lmask = lane_mask_of<dim_kind>(rlog);
#pragma GCC unroll 1
    for (uint32_t key = 0; key < keys; ++key) {
        bounds[key] = key << cshift;
    }
    bool overflow = false;
    auto keep = [&](uint32_t rel, uint32_t i, uint32_t pos) __attribute__((always_inline)) {
        const uint32_t key = rel >> key_shift;
        const uint32_t p = bounds[key];
        if (__builtin_expect(p - (key << cshift) < cap, 1)) {
            list[p] = list_word(i, pos, lmask);
            bounds[key] = p + 1;
        } else {
            overflow = true;
        }
        if (key == pre.key0) {
            pre.fn(pre.ctx, i);  // the first chunk's read, issued while the sort goes on
        }
    };
    auto test = [&](int32_t e, uint32_t i) __attribute__((always_inline)) {
        const uint32_t u = static_cast<uint32_t>(e);
        const uint32_t d = u - pos_lo;
        if (__builtin_expect(d <= lim, 0)) {
            const uint32_t rel = d >> bshift;
            if ((mask >> (rel & 31u)) & 1u) {
                keep(rel, i, u);
            }
        } else if (__builtin_expect(u > static_cast<uint32_t>(d_last), 0)) {
            const int32_t c = e < 0 ? 0 : d_last;
            const uint32_t rel = band_of<dim_kind>(static_cast<uint32_t>(c), rlog) - band_lo;
            if (rel <= span && ((mask >> (rel & 31u)) & 1u)) {
                entries[i] = c;
                keep(rel, i, static_cast<uint32_t>(c));
            }
        }
    };
    uint32_t i = 0;
#pragma GCC unroll 1
    for (; i + 4 <= ne; i += 4) {
        const int32_t e0 = entries[i], e1 = entries[i + 1], e2 = entries[i + 2], e3 = entries[i + 3];
        dest_rmw::compiler_barrier();
        test(e0, i);
        test(e1, i + 1);
        test(e2, i + 2);
        test(e3, i + 3);
    }
#pragma GCC unroll 1
    for (; i < ne; ++i) {
        test(entries[i], i);
    }
    return !overflow;
}

// The counting sort (HEAD's; the fallback of bucket_entries when a fixed-capacity bucket would overflow): clamp one
// entry block in place and counting-sort the ids whose band lies in [band_lo, band_lo + span] by key
// ((band - band_lo) >> key_shift): bounds[key] ends bucket key (bucket key = [bounds[key - 1] or 0, bounds[key])),
// list holds the ids in entry order within each bucket.
template <uint32_t dim_kind>
__attribute__((noinline)) void bucket_entries_counting(
    tt_l1_ptr int32_t* __restrict__ entries,
    uint32_t ne,
    int32_t d_last,
    uint32_t rlog,
    uint32_t band_lo,
    uint32_t span,
    uint32_t key_shift,
    uint32_t keys,
    tt_l1_ptr uint32_t* __restrict__ bounds,
    tt_l1_ptr uint32_t* __restrict__ list) {
    for (uint32_t key = 0; key <= keys; ++key) {
        bounds[key] = 0;
    }
    // clamp + count, the next entry's load ahead of this one's counter read-modify-write
    int32_t e = ne != 0 ? entries[0] : 0;
#pragma GCC unroll 1
    for (uint32_t i = 0; i < ne; ++i) {
        const int32_t c = e < 0 ? 0 : (e > d_last ? d_last : e);
        e = i + 1 < ne ? entries[i + 1] : 0;
        dest_rmw::compiler_barrier();
        entries[i] = c;
        const uint32_t rel = band_of<dim_kind>(static_cast<uint32_t>(c), rlog) - band_lo;
        if (rel <= span) {
            ++bounds[(rel >> key_shift) + 1];
        }
    }
    for (uint32_t key = 1; key < keys; ++key) {
        bounds[key] += bounds[key - 1];  // bounds[key] = the first slot of bucket key
    }
#pragma GCC unroll 1
    for (uint32_t i = 0; i < ne; ++i) {
        const uint32_t rel = band_of<dim_kind>(static_cast<uint32_t>(entries[i]), rlog) - band_lo;
        if (rel <= span) {
            list[bounds[rel >> key_shift]++] =
                list_word(i, static_cast<uint32_t>(entries[i]), lane_mask_of<dim_kind>(rlog));
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t dim_kind = get_compile_time_arg_val(ct::dim_kind);
    constexpr bool src_is_value = get_compile_time_arg_val(ct::src_is_value) != 0;
    constexpr uint32_t elem = get_compile_time_arg_val(ct::elem);
    constexpr uint32_t op = get_compile_time_arg_val(ct::op);
    constexpr bool include_self = get_compile_time_arg_val(ct::include_self) != 0;
    constexpr uint32_t role = get_compile_time_arg_val(ct::role);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::tile_bytes);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::face_bytes);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::face_row_bytes);
    constexpr uint32_t index_tile_bytes = get_compile_time_arg_val(ct::index_tile_bytes);
    constexpr uint32_t index_face_bytes = get_compile_time_arg_val(ct::index_face_bytes);
    constexpr uint32_t index_face_row_bytes = get_compile_time_arg_val(ct::index_face_row_bytes);
    constexpr uint32_t cb_entries = get_compile_time_arg_val(ct::cb_entries);
    constexpr uint32_t cb_buckets = get_compile_time_arg_val(ct::cb_buckets);
    constexpr uint32_t cb_units = get_compile_time_arg_val(ct::cb_units);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(ct::cb_stage);
    constexpr bool partial_cols = get_compile_time_arg_val(ct::partial_cols) != 0;
    constexpr uint32_t NB = get_compile_time_arg_val(ct::stage_bufs);
    constexpr uint32_t cb_sync = get_compile_time_arg_val(ct::cb_sync);
    constexpr uint32_t seq_len = get_compile_time_arg_val(ct::seq_len);
    constexpr uint32_t seq = get_compile_time_arg_val(ct::seq);
    constexpr auto index_args = TensorAccessorArgs<ct::accessors>();
    constexpr auto src_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();
    constexpr auto x_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    static_assert(NB >= 2 && NB <= 8, "staging buffers (NoC read transaction ids 1..NB)");

    constexpr uint32_t face_rows = face_bytes / face_row_bytes;  // 16
    constexpr uint32_t elem_bytes = face_row_bytes / face_rows;  // 2 (bf16)
    using elem_t = std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>;
    using R = reduce_math::Reducer<elem, op>;
    static_assert(face_row_bytes <= ROW_PIECE_SLOT, "a src face row fits its 64-B slot");
    constexpr uint32_t entries_per_face_row = index_face_row_bytes / sizeof(int32_t);  // 16
    constexpr uint32_t index_slot_bytes = 2 * index_face_row_bytes;                    // 32 entries

    // this stream's descriptor ring and its helpers' acks
    const uint32_t ring_l1 = get_write_ptr(cb_sync) + role * SLOTS * SLOT_BYTES;
    const uint32_t pub_sem = get_semaphore(SEM_PUB + role);
    uint32_t published = 0;
    auto wait_acks = [&](uint32_t target) {
        for (uint32_t h = 0; h < HELPERS; ++h) {
            const uint32_t a = get_semaphore(SEM_ACK + 2 * h + role);
            while (ir_sem_read(a) < target) {
            }
        }
        ir_fence();
        invalidate_l1_cache();
    };
    // the next item's slot (its previous item acked by every helper)
    auto next_slot = [&]() -> uint32_t {
        if (published >= SLOTS) {
            wait_acks(published + 1 - SLOTS);
        }
        return ring_l1 + (published % SLOTS) * SLOT_BYTES;
    };
    auto post = [&]() {
        ++published;
        ir_sem_post(pub_sem, published);
    };
    auto post_end = [&]() {
        *reinterpret_cast<tt_l1_ptr uint32_t*>(next_slot()) = ITEM_END;
        post();
    };

    // Perf 2 (ir_prefix): one index read per grid when the index is one entry block — core 0's NCRISC reads every
    // index tile into its shared entry array (role 0's region) and multicasts the array over the rectangle (kernel_lib
    // McastArgs, no handshake: the region is this launch's own, written by nobody else); every other core's NCRISC
    // receives it. Each NCRISC then announces it to its BRISC (program semaphore SEM_IDX), which waits for it before
    // sorting. Replaces every core reading the same index tiles at the same moment (110 x 32 small DRAM requests in
    // the startup's request-bound burst). Done before any early exit.
    constexpr uint32_t SEM_IDX = HELPER_SEMS;  // the index has landed in this core's shared entry array
    const bool shared_index =
        get_common_arg_val<uint32_t>(common_arg::n) <= get_common_arg_val<uint32_t>(common_arg::entry_block);
#if defined(INDEX_MCAST)
    static_assert(role == 0, "the index multicast channel is the reader's");
    if (shared_index) {
        const uint32_t n_all = get_common_arg_val<uint32_t>(common_arg::n);
        const uint32_t T = (n_all + 31) / 32;
        const uint32_t base = get_write_ptr(cb_entries);
        constexpr auto imc = dataflow_kernel_lib::McastArgs<
            get_named_compile_time_arg_val("imc_ct_offset"),
            get_named_compile_time_arg_val("imc_rt_offset")>();
        Noc noc;
        if (auto sender = imc.optional_sender(noc)) {
            const auto index_sh =
                TensorAccessor(index_args, get_common_arg_val<uint32_t>(common_arg::index_addr), index_tile_bytes);
            {
                REDUCE_ZONE("r_idx_issue");
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t slot = base + t * index_slot_bytes;
                    noc_async_read(index_sh.get_noc_addr(t, 0), slot, index_face_row_bytes);
                    if (n_all - 32 * t > entries_per_face_row) {
                        noc_async_read(
                            index_sh.get_noc_addr(t, index_face_bytes),
                            slot + index_face_row_bytes,
                            index_face_row_bytes);
                    }
                }
            }
            {
                REDUCE_ZONE("r_idx_wait");
                noc_async_read_barrier();
            }
            REDUCE_ZONE("r_idx_mcast");
            sender->send(base, base, T * index_slot_bytes);
        } else if (auto receiver = imc.optional_receiver(noc)) {
            REDUCE_ZONE("r_idx_wait");
            receiver->receive();
        }
        ir_sem_post(get_semaphore(SEM_IDX), 1);
    }
#endif
    // this RISC's half of the core's units: the reader takes the first ceil(count / 2)
    const uint32_t core_units = get_arg_val<uint32_t>(core_arg::u_count);
    const uint32_t first_half = (core_units + 1) / 2;
    const uint32_t u_begin = get_arg_val<uint32_t>(core_arg::u_begin) + (role == 0 ? 0 : first_half);
    const uint32_t u_count = role == 0 ? first_half : core_units - first_half;
    if (u_count == 0) {
        post_end();
        return;
    }

    const uint32_t n = get_common_arg_val<uint32_t>(common_arg::n);
    const uint32_t D = get_common_arg_val<uint32_t>(common_arg::D);
    const uint32_t src_Ht = get_common_arg_val<uint32_t>(common_arg::src_Ht);
    const uint32_t src_Wt = get_common_arg_val<uint32_t>(common_arg::src_Wt);
    const uint32_t key_shift = get_common_arg_val<uint32_t>(common_arg::key_shift);
    const uint32_t E = get_common_arg_val<uint32_t>(common_arg::entry_block);
    const uint32_t U = get_common_arg_val<uint32_t>(common_arg::unit_block);
    const uint32_t CAP = get_common_arg_val<uint32_t>(common_arg::stage_pieces);
    const uint32_t rlog = get_common_arg_val<uint32_t>(common_arg::unit_rows_log2);
    const uint32_t wv = R::widen(get_common_arg_val<uint32_t>(common_arg::value_bits));
    const uint32_t lanes_per_unit = dim_kind == OUTER ? 1u : (dim_kind == ROWS ? (1u << rlog) : LANES);

    UnitWalk<dim_kind> walk;
    walk.H = get_common_arg_val<uint32_t>(common_arg::H);
    walk.Ht = get_common_arg_val<uint32_t>(common_arg::Ht);
    walk.Wt = get_common_arg_val<uint32_t>(common_arg::Wt);
    walk.Wv = get_common_arg_val<uint32_t>(common_arg::Wv);
    walk.inner = get_common_arg_val<uint32_t>(common_arg::inner);
    walk.D = D;
    walk.rlog = rlog;
    walk.groups = 1u << (4 - rlog);
    const uint32_t Wt = walk.Wt;
    const uint32_t Ht = walk.Ht;
    const uint32_t inner = walk.inner;

    const auto index =
        TensorAccessor(index_args, get_common_arg_val<uint32_t>(common_arg::index_addr), index_tile_bytes);
    const auto src = TensorAccessor(src_args, get_common_arg_val<uint32_t>(common_arg::src_addr), tile_bytes);
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(common_arg::x_addr), tile_bytes);

    // This RISC's scratch regions (raw: one kernel owns both ends of each; no push / pop).
    const L1Layout lay = l1_layout(
        dim_kind, E, get_common_arg_val<uint32_t>(common_arg::num_keys), U, CAP, 1u << rlog, face_row_bytes, NB);
    const uint32_t entries_l1 = get_write_ptr(cb_entries) + (shared_index ? 0 : role * lay.entries_bytes);
    const uint32_t buckets_l1 = get_write_ptr(cb_buckets) + role * lay.buckets_bytes;
    const uint32_t units_l1 = get_write_ptr(cb_units) + role * lay.units_bytes;
    const uint32_t stage_l1 = get_write_ptr(cb_stage) + role * lay.stage_bytes;
    tt_l1_ptr int32_t* entries = reinterpret_cast<tt_l1_ptr int32_t*>(entries_l1);
    tt_l1_ptr uint32_t* bounds = reinterpret_cast<tt_l1_ptr uint32_t*>(buckets_l1);
    const uint32_t acc_row_l1 = units_l1 + U * lay.xslot_bytes;
    const uint32_t acc_bytes = (1u << rlog) * ACC_ROW_BYTES;
    const uint32_t lanes_l1 = acc_row_l1 + U * acc_bytes;
    const uint32_t flags_l1 = lanes_l1 + U * LANE_BYTES;
    auto acc_of = [&](uint32_t i) { return acc_row_l1 + i * acc_bytes; };
    auto lanes_of = [&](uint32_t i) { return reinterpret_cast<tt_l1_ptr uint32_t*>(lanes_l1 + i * LANE_BYTES); };
    auto flag_of = [&](uint32_t i) { return reinterpret_cast<tt_l1_ptr uint32_t*>(flags_l1 + i * FLAG_BYTES); };
    auto stage_slot = [&](uint32_t buf, uint32_t piece) { return stage_l1 + (buf * CAP + piece) * lay.piece_slot; };
    // a unit's x rows: tile offset (face f, row r0) and the L1 copy at the same offset mod 64
    auto x_offset = [&](const Unit& un) { return un.f * face_bytes + un.r0 * face_row_bytes; };
    auto x_rows_l1 = [&](uint32_t i, const Unit& un) { return units_l1 + i * lay.xslot_bytes + (x_offset(un) & 63u); };
    // the owners of unit j's lanes (j: the unit's index in this stream)
    auto owners_of = [&](uint32_t j) -> uint32_t {
        uint32_t w = 0;
        for (uint32_t l = 0; l < lanes_per_unit; ++l) {
            const uint32_t q = j * lanes_per_unit + l;
            w |= ((seq >> (2 * (q % seq_len))) & 3u) << (2 * l);
        }
        return w;
    };

    const int32_t d_last = static_cast<int32_t>(D) - 1;
    const bool one_entry_block = n <= E;  // the index is loaded and sorted once, for every unit block

    // this RISC's band range: only entries aimed at it are sorted
    uint32_t band_lo = 0xFFFFFFFFu, band_hi = 0;
    walk.seek(u_begin);
    for (uint32_t u = 0; u < u_count; ++u, walk.next()) {
        const Unit un = walk.unit();
        if (un.vr != 0 && (!partial_cols || un.vc != 0)) {
            band_lo = un.band < band_lo ? un.band : band_lo;
            band_hi = un.band > band_hi ? un.band : band_hi;
        }
    }
    if (band_lo > band_hi) {
        post_end();
        return;  // every unit of this RISC is x's padding
    }
    const uint32_t span = band_hi - band_lo;
    const bool fine = key_shift == 0;  // every bucket is one band: a listed entry is always in its unit's band
    // the bands of this RISC's units, bit (band - band_lo), when the range is narrower than 32 bands (else all)
    uint32_t band_mask = 0xFFFFFFFFu;
    if (span < 32) {
        band_mask = 0;
        walk.seek(u_begin);
        for (uint32_t u = 0; u < u_count; ++u, walk.next()) {
            const Unit un = walk.unit();
            if (un.vr != 0 && (!partial_cols || un.vc != 0)) {
                band_mask |= 1u << (un.band - band_lo);
            }
        }
    }
    uint32_t cshift = NO_FIX;  // the sort's bucket layout (bucket_entries: fixed-capacity buckets of 2^cshift slots)
    const uint32_t keys = (span >> key_shift) + 1;
    tt_l1_ptr uint32_t* list = bounds + keys + 1;

    // a unit's src pieces: entry k's page = page_base + (k >> page_shift) * page_mul, tile offset from off_base
    // (piece_page / piece_tile_offset); rows: (lead * src_Ht + k / 32) * Wt + c, face 2 ((k >> 4) & 1) + ch, row k &
    // 15; cols: (lead * Ht + t) * src_Wt + k / 32, face 2 rh + ((k >> 4) & 1), rows r0..; outer: (((a_out * n + k) *
    // inner + a_in) * Ht + t) * Wt + c, the unit's own offset
    auto piece_geo = [&](const Unit& un) -> PieceGeo {
        PieceGeo g;
        if constexpr (dim_kind == ROWS) {
            g.page_base = un.lead * src_Ht * Wt + un.c;
            g.page_mul = Wt;
            g.off_base = un.ch * face_bytes;
        } else if constexpr (dim_kind == COLS) {
            g.page_base = (un.lead * Ht + un.t) * src_Wt;
            g.page_mul = 1;
            g.off_base = 2 * un.rh * face_bytes + un.r0 * face_row_bytes;
        } else {
            const uint32_t a_in = un.lead % inner;
            const uint32_t a_out = un.lead / (inner * D);
            g.page_base = (a_out * n * inner + a_in) * Ht * Wt + un.t * Wt + un.c;
            g.page_mul = inner * Ht * Wt;
            g.off_base = x_offset(un);
        }
        return g;
    };
    // a new staging piece per term, except cols: the terms of one src face column half share one read
    auto piece_key = [&](uint32_t k_local) -> uint32_t { return dim_kind == COLS ? (k_local >> 4) : k_local; };
    auto in_band = [&](uint32_t kl, uint32_t band) {
        return band_of<dim_kind>(static_cast<uint32_t>(entries[kl]), rlog) == band;
    };

    // A chunk: bucket list positions [m0, m1) of unit ui (of the unit block): the entries matching its band.
    struct Chunk {
        Unit un;
        uint32_t ui;
        uint32_t m0;
        uint32_t m1;
    };

    // a unit's first chunk: its flags, its lanes' term counts zeroed, its x rows read (on the current read trid)
    auto start_unit = [&](uint32_t ui, const Unit& un, uint32_t ub_) __attribute__((noinline)) {
        tt_l1_ptr uint32_t* flag = flag_of(ui);
        flag[0] = 1;
        flag[1] = owners_of(ub_ + ui);
        flag[2] = x_rows_l1(ui, un);
        flag[3] = un.vr | (un.vc << 16);
        tt_l1_ptr uint32_t* lanes = lanes_of(ui);
        for (uint32_t l = 0; l < LANES; ++l) {
            lanes[l] = 0;
        }
        noc_async_read(x.get_noc_addr(un.g, x_offset(un)), x_rows_l1(ui, un), un.vr * face_row_bytes);
    };

    // per staging buffer, the item that last used it (0: none) — reused once every helper acked it
    uint32_t buf_item[NB];
    for (uint32_t b = 0; b < NB; ++b) {
        buf_item[b] = 0;
    }

    UnitWalk<dim_kind> block_walk = walk;
    block_walk.seek(u_begin);
    for (uint32_t ub = 0; ub < u_count; ub += U) {
        const uint32_t nb = u_count - ub < U ? u_count - ub : U;
        if (ub != 0) {
            noc_async_writes_flushed();  // the previous unit block's rows have left their slots
        }
        for (uint32_t i = 0; i < nb; ++i) {
            *flag_of(i) = 0;
        }

        for (uint32_t eb = 0; eb < n; eb += E) {
            const uint32_t ne = n - eb < E ? n - eb : E;

            // the block's first chunk when it was issued from inside the sort
            Chunk pre_chunk;
            bool have_pre = false;
            // load_entries + bucket_entries (one entry block: once, the sorted ids persist across unit blocks)
            if (!one_entry_block || ub == 0) {
                {
                    REDUCE_ZONE("r_ack");
                    wait_acks(published);  // no helper still reads the previous entry block
                }
                const uint32_t t0 = eb / 32;
                const uint32_t t1 = (eb + ne + 31) / 32;
                if (shared_index) {
                    REDUCE_ZONE("r_idx_wait");
                    if constexpr (role != 0) {
                        while (ir_sem_read(get_semaphore(SEM_IDX)) < 1) {  // the multicast index has landed
                        }
                    }
                } else {
                    REDUCE_ZONE("r_idx_issue");
                    for (uint32_t t = t0; t < t1; ++t) {
                        const uint32_t slot = entries_l1 + (t - t0) * index_slot_bytes;
                        noc_async_read(index.get_noc_addr(t, 0), slot, index_face_row_bytes);
                        if (n - 32 * t > entries_per_face_row) {
                            noc_async_read(
                                index.get_noc_addr(t, index_face_bytes),
                                slot + index_face_row_bytes,
                                index_face_row_bytes);
                        }
                    }
                }
                if (!shared_index) {
                    REDUCE_ZONE("r_idx_wait");
                    noc_async_read_barrier();
                }
                REDUCE_ZONE("r_sort");
                invalidate_l1_cache();
                dest_rmw::compiler_barrier();
                // fixed-capacity buckets of 2^fix_shift slots when two or more fit per key (else the counting sort)
                const uint32_t per_key = (lay.buckets_bytes / 4 - (keys + 1)) / keys;
                const uint32_t fix_shift = per_key >= 2 ? 31 - __builtin_clz(per_key) : NO_FIX;
                PreHook hook{nullptr, nullptr, 0xFFFFFFFFu};
                using PI = PreIssue<dim_kind, face_bytes, face_row_bytes, std::remove_cv_t<decltype(src)>>;
                PI pi{};
                uint32_t key0 = 0;
                if constexpr (dim_kind != COLS && !src_is_value) {
                    if (fine && fix_shift != NO_FIX && ub == 0 && eb == 0) {
                        // the block's first unit with rows (its band is in range): its first-chunk prologue (flags,
                        // x rows) now, its first chunk's piece reads from inside the sort
                        UnitWalk<dim_kind> w0 = block_walk;
                        uint32_t ui0 = 0;
                        Unit un0 = w0.unit();
                        while (ui0 + 1 < nb && (un0.vr == 0 || (partial_cols && un0.vc == 0))) {
                            ++ui0;
                            w0.next();
                            un0 = w0.unit();
                        }
                        if (un0.vr != 0 && (!partial_cols || un0.vc != 0)) {
                            set_read_trid(Noc(), 1);  // staging buffer 0
                            start_unit(ui0, un0, ub);
                            pi.src = &src;
                            pi.g = piece_geo(un0);
                            pi.eb = eb;
                            pi.dst = stage_slot(0, 0);
                            pi.piece_slot = lay.piece_slot;
                            pi.left = CAP;
                            set_read_len(dim_kind == ROWS ? face_row_bytes : un0.vr * face_row_bytes);
                            key0 = (un0.band - band_lo) >> key_shift;
                            hook = PreHook{&PI::call, &pi, key0};
                            pre_chunk.un = un0;
                            pre_chunk.ui = ui0;
                        }
                    }
                }
                const bool fixed = fix_shift != NO_FIX && bucket_entries<dim_kind>(
                                                              entries,
                                                              ne,
                                                              d_last,
                                                              rlog,
                                                              band_lo,
                                                              band_hi,
                                                              band_mask,
                                                              key_shift,
                                                              keys,
                                                              fix_shift,
                                                              bounds,
                                                              list,
                                                              hook);
                if (fixed) {
                    cshift = fix_shift;
                } else {
                    REDUCE_ZONE("r_sort_cnt");  // a bucket overflowed (or none fits): the counting sort
                    cshift = NO_FIX;
                    bucket_entries_counting<dim_kind>(
                        entries, ne, d_last, rlog, band_lo, span, key_shift, keys, bounds, list);
                }
                if (hook.fn != nullptr) {
                    const uint32_t got = CAP - pi.left;  // the first chunk: bucket key0's first `got` ids
                    noc_reads_num_issued[noc_index] += got;
                    set_read_trid(Noc(), 0);
                    pre_chunk.m0 = cshift != NO_FIX ? key0 << cshift : (key0 == 0 ? 0 : bounds[key0 - 1]);
                    pre_chunk.m1 = pre_chunk.m0 + got;
                    have_pre = got != 0;
                    if (got == 0) {
                        async_read_barrier_with_trid(Noc(), 1);  // the x rows land before any finish
                    }
                }
                dest_rmw::compiler_barrier();
            }

            // the chunk stream over the unit block
            UnitWalk<dim_kind> gen_walk = block_walk;
            uint32_t gen_ui = 0;
            uint32_t gen_m = 0;
            uint32_t gen_me = 0;
            Unit gen_un;
            auto gen_load = [&]() __attribute__((noinline)) {
                gen_un = gen_walk.unit();
                const uint32_t rel = gen_un.band - band_lo;
                if (gen_un.vr == 0 || (partial_cols && gen_un.vc == 0) || rel > span) {
                    gen_m = gen_me = 0;  // x's padding rows / columns: no terms
                    return;
                }
                const uint32_t key = rel >> key_shift;
                gen_m = cshift != NO_FIX ? key << cshift : (key == 0 ? 0 : bounds[key - 1]);
                gen_me = bounds[key];
            };
            gen_load();
            auto next_chunk = [&](Chunk& c) -> bool {
                while (gen_ui < nb) {
                    if (gen_m >= gen_me) {
                        if (++gen_ui < nb) {
                            gen_walk.next();
                            gen_load();
                        }
                        continue;
                    }
                    c.un = gen_un;
                    c.ui = gen_ui;
                    c.m0 = gen_m;
                    if (fine && dim_kind != COLS) {  // one bucket = one band, one piece per term: no list walk
                        gen_m = gen_me - gen_m > CAP ? gen_m + CAP : gen_me;
                        c.m1 = gen_m;
                        return true;
                    }
                    uint32_t pieces = 0;
                    uint32_t last = 0xFFFFFFFFu;
                    bool any = false;
                    while (gen_m < gen_me) {
                        const uint32_t kl = list[gen_m] & LIST_ID_MASK;
                        if (!in_band(kl, gen_un.band)) {
                            ++gen_m;  // a coarse key's neighbour band
                            continue;
                        }
                        const uint32_t pk = piece_key(kl);
                        if (pk != last) {
                            if (pieces == CAP) {
                                break;
                            }
                            ++pieces;
                            last = pk;
                        }
                        any = true;
                        ++gen_m;
                    }
                    c.m1 = gen_m;
                    if (any) {
                        return true;
                    }
                }
                return false;
            };
            // issue a chunk's reads into staging buffer `buf` (and the unit's x rows on its first chunk)
            auto issue = [&](const Chunk& c, uint32_t buf) __attribute__((noinline)) {
                if (buf_item[buf] != 0) {
                    REDUCE_ZONE("r_ack");
                    wait_acks(buf_item[buf]);  // every helper is done with the buffer's previous chunk
                }
                REDUCE_ZONE("r_issue");
                set_read_trid(Noc(), buf + 1);
                if (*flag_of(c.ui) == 0) {
                    start_unit(c.ui, c.un, ub);
                }
                if constexpr (!src_is_value) {
                    const uint32_t bytes = dim_kind == ROWS ? face_row_bytes : c.un.vr * face_row_bytes;
                    issue_pieces<dim_kind, face_bytes, face_row_bytes>(
                        src,
                        !fine,
                        list,
                        entries,
                        c.m0,
                        c.m1,
                        c.un.band,
                        rlog,
                        eb,
                        piece_geo(c.un),
                        stage_slot(buf, 0),
                        lay.piece_slot,
                        bytes);
                }
                set_read_trid(Noc(), 0);
            };
            // a chunk's reads waited on: publish it to the helpers (its item), then (own) this RISC's own lanes
            auto publish = [&](const Chunk& c, uint32_t buf, Item& it) {
                {
                    REDUCE_ZONE("r_wait");
                    async_read_barrier_with_trid(Noc(), buf + 1);
                }
                REDUCE_ZONE("r_pub");
                invalidate_l1_cache();
                dest_rmw::compiler_barrier();
                const tt_l1_ptr uint32_t* flag = flag_of(c.ui);
                it.kind = ITEM_CHUNK;
                it.m0 = c.m0;
                it.m1 = c.m1;
                it.eb = eb;
                it.band = c.un.band;
                it.geo = c.un.ch | (c.un.rh << 1) | (c.un.f << 2) | (c.un.r0 << 4) | (fine ? 0u : GEO_COARSE);
                it.stage = stage_slot(buf, 0);
                it.entries = entries_l1;
                it.list = reinterpret_cast<uint32_t>(list);
                it.acc = acc_of(c.ui);
                it.lanes = reinterpret_cast<uint32_t>(lanes_of(c.ui));
                it.xs = flag[2];
                it.owners = flag[1];
                it.vrc = flag[3];
                it.piece_slot = lay.piece_slot;
                it.acc_bytes = acc_bytes;
                store_item(next_slot(), it);
                post();
                buf_item[buf] = published;
            };
            auto own = [&](const Item& it) {
                REDUCE_ZONE("r_combine");
                combine_chunk<
                    dim_kind,
                    partial_cols,
                    R,
                    include_self,
                    src_is_value,
                    face_bytes,
                    face_row_bytes,
                    elem_t>(it, 0u, wv, rlog);
                dest_rmw::compiler_barrier();
            };

            // The chunk stream (dm_sort_issue): each step publishes a chunk (its reads waited on) before it issues the
            // next chunk's reads, which land while this RISC combines its own lanes of the published chunk; chunk i
            // uses staging buffer i mod NB. The block's first chunk may already be issued (from inside the sort).
            Chunk cur, nxt;
            Item it;
            uint32_t buf = 0;
            bool have;
            if (have_pre) {
                cur = pre_chunk;  // staging buffer 0; the generator resumes after it
                have = true;
                while (gen_ui < pre_chunk.ui) {
                    ++gen_ui;
                    gen_walk.next();
                }
                gen_load();
                gen_m = pre_chunk.m1;
            } else {
                have = next_chunk(cur);
                if (have) {
                    issue(cur, buf);
                }
            }
            while (have) {
                publish(cur, buf, it);
                const uint32_t nbuf = buf + 1 == NB ? 0 : buf + 1;
                const bool have_next = next_chunk(nxt);
                if (have_next) {
                    issue(nxt, nbuf);  // lands while this chunk is combined
                }
                own(it);
                cur = nxt;
                have = have_next;
                buf = nbuf;
            }
        }

        // write_back: every touched lane rounds once into the unit's copy of x (each worker its own lanes); the rows
        // go back
        {
            REDUCE_ZONE("r_finish");
            Item it;
            it.kind = ITEM_FINISH;
            it.m0 = nb;
            it.xs = flags_l1;
            it.acc = acc_row_l1;
            it.acc_bytes = acc_bytes;
            it.lanes = lanes_l1;
            store_item(next_slot(), it);
            post();
            finish_block<dim_kind, partial_cols, R, include_self, elem_t>(it, 0u, lanes_per_unit);
            dest_rmw::compiler_barrier();
        }
        {
            REDUCE_ZONE("r_ack_fin");
            wait_acks(published);  // every helper's lanes are finished
        }
        invalidate_l1_cache();  // the stores reach L1 before the NoC reads the rows
        {
            REDUCE_ZONE("r_wb_issue");
            UnitWalk<dim_kind> wb_walk = block_walk;
            for (uint32_t i = 0; i < nb; ++i, wb_walk.next()) {
                if (*flag_of(i) == 0) {
                    continue;
                }
                const Unit un = wb_walk.unit();
                noc_async_write(x_rows_l1(i, un), x.get_noc_addr(un.g, x_offset(un)), un.vr * face_row_bytes);
            }
        }
        for (uint32_t i = 0; i < nb; ++i) {
            block_walk.next();  // the next unit block's first unit
        }
    }
    post_end();
    REDUCE_ZONE("r_wb_wait");
    noc_async_write_barrier();
}
