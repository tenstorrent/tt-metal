// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant scatter (regime scatter_route): the sender on the two data-movement RISCs — routers 0
// (NCRISC, the reader kernel, NoC0) and 1 (BRISC, the writer kernel, NoC1) of scatter_route_route.hpp. Besides routing
// their own slices they issue every read of the core: a TRISC router can't reach the NoC, so the data-movement router
// issuer_of(q) reads TRISC router q's slice (index rows on their own transaction id, src rows untagged) and posts
// SEM_LANDED once its index rows have landed. Both kernels share one compile-time layout (ct::), so this header reads
// its arguments itself.
//
// A counting sort in two passes over this router's slice (R3: no staging copy of the records):
//   count pass   — per sender block of `block_tiles` index tiles, the valid-row span of each index tile (rows < v,
//                  from tile offset 0; rows of the slice's first / last tile only, as exact face rows) is read into
//                  this router's slots of cb_index_block in transaction-id groups of `read_group_tiles` tiles,
//                  `read_groups_ahead` groups in flight; each group is counted as soon as its id retires (count_tile:
//                  clamp the entry (signed, to [0, D - 1]) before any address, x's tile page g by dim kind (CT), the
//                  virtual owner floor(g / Q) (a multiply), this router's count of that owner bumped). With one block
//                  the src rows ride along (untagged, after the index groups): src's tile at the same coordinates
//                  (src's own geometry: page (lb_s * Ht_s + ht) * Wt_s + wt) into cb_src_block. A number src
//                  (value_src) reads no src: its bits come from a runtime arg. The TRISC slices this router reads are
//                  issued around block 0's first groups.
// Then every read this router issued lands, the routers exchange their counts (Router::exchange_counts: program
// semaphores; the last router also writes the table {bucket address, count} per owner), and:
//   place pass   — per element (place_tile): the same route again, plus the in-tile position and the element offset
//                  in its owner's image; the record (RecordFormat) goes straight to its bucket. One block: the slots
//                  still hold it. Several blocks (only with the two data-movement routers): each block is read again.
// The writer then waits for every other router's "placed": the core's buckets and table are final, and it joins the
// global barrier.
//
// Only rows < v and columns < vc of an index tile are entries (the index's padding rows and, partial_tiles (R5), the
// padding columns of its last tile column, vc = Wv_i, are never read as entries) and only those elements of src are
// values (src's padding never reaches a record; src may be larger than the index: its own geometry).

#pragma once

#include <cstdint>

#include "api/dataflow/noc.h"
#include "dest_rmw.hpp"
#include "scatter_route_args.hpp"
#include "scatter_route_route.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

namespace scatter_route {

using dataflow_kernel_lib::async_read_barrier_with_trid;
using dataflow_kernel_lib::set_read_trid;

constexpr uint32_t MAX_TRID = 15;  // NoC read transaction ids 1 .. 15 (0 = untagged)
// Landing group g of TRISC router q's index reads (G groups per slice): the top of the id range (the read pipeline
// uses 1 .. read_groups_ahead, which the host caps below these)
inline uint32_t trisc_trid(uint32_t q, uint32_t g, uint32_t G) { return MAX_TRID - ((q - DM_ROUTERS) * G + g); }

// Push / pop one signal page (no payload: the push is the message).
inline void signal(uint32_t cb) {
    cb_reserve_back(cb, 1);
    cb_push_back(cb, 1);
}
inline void await(uint32_t cb) {
    cb_wait_front(cb, 1);
    cb_pop_front(cb, 1);
}

// The data-movement router of this kernel (ct::half). On return its records are in their buckets; the writer has also
// seen every other router's "placed", so the core's buckets and table are final.
inline void run_sender_half() {
    constexpr uint32_t P = get_compile_time_arg_val(ct::routers);
    constexpr uint32_t half = get_compile_time_arg_val(ct::half);
    constexpr bool src_is_value = get_compile_time_arg_val(ct::src_is_value) != 0;
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::tile_bytes);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::face_bytes);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::face_row_bytes);
    constexpr uint32_t index_tile_bytes = get_compile_time_arg_val(ct::index_tile_bytes);
    constexpr uint32_t index_face_bytes = get_compile_time_arg_val(ct::index_face_bytes);
    constexpr uint32_t index_face_row_bytes = get_compile_time_arg_val(ct::index_face_row_bytes);
    constexpr auto index_args = TensorAccessorArgs<ct::accessors>();
    constexpr auto src_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();
    static_assert(P >= DM_ROUTERS && P <= MAX_ROUTERS, "routers: the two data-movement RISCs plus 0 .. 3 TRISCs");

    Router<P, half> R;
    R.init();
    const uint32_t Ht_s = get_common_arg_val<uint32_t>(common_arg::Ht_s);
    const uint32_t Wt_s = get_common_arg_val<uint32_t>(common_arg::Wt_s);
    const uint32_t tight_rows = get_common_arg_val<uint32_t>(common_arg::tight_rows);
    const uint32_t index_tight_rows = get_common_arg_val<uint32_t>(common_arg::index_tight_rows);
    const uint32_t group_tiles = get_common_arg_val<uint32_t>(common_arg::read_group_tiles);
    const uint32_t ahead = get_common_arg_val<uint32_t>(common_arg::read_groups_ahead);
    const uint32_t land_groups = get_common_arg_val<uint32_t>(common_arg::trisc_land_groups);
    const uint32_t flip = get_arg_val<uint32_t>(core_arg::issuer_flip);
    const uint32_t block_tiles = R.block_tiles;

    const auto index =
        TensorAccessor(index_args, get_common_arg_val<uint32_t>(common_arg::index_addr), index_tile_bytes);
    const auto src = TensorAccessor(src_args, get_common_arg_val<uint32_t>(common_arg::src_addr), tile_bytes);

    R.zero_counts();

    // the reads of the tile at cursor w, rows [r0, r1), into slot t of router q's region: its index rows and / or its
    // src rows
    auto read_tile =
        [&](const TileWalk& w, uint32_t q, uint32_t t, uint32_t r0, uint32_t r1, bool with_index, bool with_src) {
            const uint32_t v = tile_valid_rows(R.H_i, w.ht);
            if (with_index) {
                const uint32_t idx_slot = R.idx_l1(q) + t * R.idx_slot_bytes;
                for_each_rows_range_transfer<index_face_bytes, index_face_row_bytes>(
                    r0, r1, v, index_tight_rows, [&](uint32_t offset, uint32_t bytes) {
                        noc_async_read<NOC_MAX_BURST_SIZE>(
                            index.get_noc_addr(w.page, offset), idx_slot + offset, bytes);
                    });
            }
            if constexpr (!src_is_value) {
                if (with_src) {
                    const uint32_t src_page = (w.lead.lb_s * Ht_s + w.ht) * Wt_s + w.wt;
                    const uint32_t src_slot = R.src_l1(q) + t * R.src_slot_bytes;
                    for_each_rows_range_transfer<face_bytes, face_row_bytes>(
                        r0, r1, v, tight_rows, [&](uint32_t offset, uint32_t bytes) {
                            noc_async_read<NOC_MAX_BURST_SIZE>(
                                src.get_noc_addr(src_page, offset), src_slot + offset, bytes);
                        });
                }
            }
        };

    // The TRISC slices this router reads (q >= 2 with issuer_of(q, flip) == half): one block each (the host guarantees
    // it). Index rows go in landing groups, each on its own transaction id; src rows untagged.
    auto read_slice = [&](uint32_t q, bool with_index, bool with_src) {
        const Slice s = R.slice_of_router(q);
        TileWalk w = R.walk;
        w.seek(R.s_begin + s.first);
        uint32_t g = 0;
        for (uint32_t k = 0; k < s.tiles; ++k) {
            if (with_index) {
                while (k >= land_group_begin(g + 1, s.tiles, land_groups)) {
                    ++g;
                }
                set_read_trid(Noc(), trisc_trid(q, g, land_groups));
            }
            read_tile(w, q, k, s.row_lo(k), s.row_hi(k), with_index, with_src);
            w.step();
        }
        set_read_trid(Noc(), 0);
    };
    auto issue_trisc_index = [&]() {
        for (uint32_t q = DM_ROUTERS; q < P; ++q) {
            if (issuer_of(q, flip) == half) {
                read_slice(q, true, false);
            }
        }
    };
    // after this router's first read groups are in flight: the TRISC slices' src rows (untagged: they land by the
    // count exchange)
    auto issue_trisc_src = [&]() {
        if constexpr (P > DM_ROUTERS) {
            SCATTER_ZONE("s_trisc_issue");
            for (uint32_t q = DM_ROUTERS; q < P; ++q) {
                if (issuer_of(q, flip) == half) {
                    read_slice(q, false, true);
                }
            }
        }
    };
    // A TRISC counts a landing group of its slice once its index rows have landed: posted (in group order) as soon as
    // this router sees the group's transaction id retire, checked between this router's own tiles (no wait), then
    // waited for after its own count pass.
    uint32_t landed[MAX_ROUTERS] = {0, 0, 0, 0, 0};  // landing groups posted per TRISC router this router reads
    uint32_t landing = 0;                            // landing groups this router still owes
    for (uint32_t q = DM_ROUTERS; q < P; ++q) {
        if (issuer_of(q, flip) == half) {
            landing += land_groups;
        }
    }
    auto post_landed = [&](bool wait) {
        if constexpr (P > DM_ROUTERS) {
            for (uint32_t q = DM_ROUTERS; q < P; ++q) {
                if (issuer_of(q, flip) != half) {
                    continue;
                }
                const uint32_t before = landed[q];
                while (landed[q] < land_groups) {
                    const uint32_t trid = trisc_trid(q, landed[q], land_groups);
                    if (wait) {
                        async_read_barrier_with_trid(Noc(), trid);
                    } else if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid)) {
                        break;
                    }
                    ++landed[q];
                    --landing;
                }
                if (landed[q] != before) {
                    invalidate_l1_cache();
                    sem_post(SEM_LANDED + q - DM_ROUTERS, landed[q]);
                }
            }
        }
    };

    // One pass over block b of this router's slice: its reads pipelined with process(t, k) per tile (the walk at the
    // tile; t its slot, k its place in the slice). Groups of `group_tiles` tiles, each tagged with a transaction id of
    // a ring of `ahead` ids; `ahead` groups stay in flight and group k is processed as soon as its id retires (the next
    // group's reads are issued first). `src_mode`: SRC_NONE, SRC_IN_GROUPS (processed with the index), SRC_BEHIND
    // (untagged, after every index group: for the next pass). The trivial setting (group_tiles >= block, ahead 1) is
    // one batch and one wait per block. `after_prologue` runs once the first `ahead` groups are issued.
    constexpr uint32_t SRC_NONE = 0, SRC_IN_GROUPS = 1, SRC_BEHIND = 2;
    auto pipelined_pass = [&](uint32_t b, uint32_t src_mode, auto&& process, auto&& after_prologue) {
        const uint32_t k0 = b * block_tiles;  // first tile of the block in the slice
        const uint32_t first = R.s_begin + R.slice.first + k0;
        const uint32_t extent = block_extent(R.slice.tiles, block_tiles, b);
        const uint32_t groups = (extent + group_tiles - 1) / group_tiles;
        TileWalk iwalk = R.walk;  // the issue cursor runs ahead of the process cursor
        iwalk.seek(first);
        R.walk.seek(first);
        uint32_t issued = 0;  // groups issued
        auto issue_group = [&]() {
            set_read_trid(Noc(), issued % ahead + 1);
            const uint32_t t_end = (issued + 1) * group_tiles < extent ? (issued + 1) * group_tiles : extent;
            for (uint32_t t = issued * group_tiles; t < t_end; ++t) {
                read_tile(
                    iwalk, half, t, R.slice.row_lo(k0 + t), R.slice.row_hi(k0 + t), true, src_mode == SRC_IN_GROUPS);
                iwalk.step();
            }
            ++issued;
            if (src_mode == SRC_BEHIND && issued == groups) {
                set_read_trid(Noc(), 0);
                iwalk.seek(first);
                for (uint32_t t = 0; t < extent; ++t) {
                    read_tile(iwalk, half, t, R.slice.row_lo(k0 + t), R.slice.row_hi(k0 + t), false, true);
                    iwalk.step();
                }
            }
        };
        while (issued < groups && issued < ahead) {
            issue_group();
        }
        set_read_trid(Noc(), 0);
        after_prologue();
        for (uint32_t k = 0; k < groups; ++k) {
            async_read_barrier_with_trid(Noc(), k % ahead + 1);  // group k's slots are in L1
            if (issued < groups) {
                issue_group();  // reuses group k's id, just retired
                set_read_trid(Noc(), 0);
            }
            dest_rmw::compiler_barrier();
            const uint32_t t_end = (k + 1) * group_tiles < extent ? (k + 1) * group_tiles : extent;
            for (uint32_t t = k * group_tiles; t < t_end; ++t) {
                process(t, k0 + t);
                R.walk.step();
            }
            dest_rmw::compiler_barrier();
        }
    };
    auto count_one = [&](uint32_t t, uint32_t k) {
        if (landing != 0) {  // before the tile: the TRISC index rows were issued ahead of this router's own
            post_landed(false);
        }
        R.count_one(t, k);
    };
    auto place_one = [&](uint32_t t, uint32_t k) { R.place_one(t, k); };
    auto nothing = []() {};

    // count pass (one block: the src rows ride behind it for the place pass)
    const uint32_t blocks = R.slice.tiles == 0 ? 0 : num_blocks(R.slice.tiles, block_tiles);
    issue_trisc_index();
    {
        SCATTER_ZONE("s_count");
        for (uint32_t b = 0; b < blocks; ++b) {
            if (b == 0) {
                pipelined_pass(b, blocks == 1 ? SRC_BEHIND : SRC_NONE, count_one, issue_trisc_src);
            } else {
                pipelined_pass(b, SRC_NONE, count_one, nothing);
            }
        }
        if (blocks == 0) {
            issue_trisc_src();
        }
    }
    {
        SCATTER_ZONE("s_trisc_land");
        post_landed(true);
    }

    // every read this router issued has landed (its src rows, the TRISC slices' src rows): then its counts are final
    noc_async_read_barrier();
    invalidate_l1_cache();
    dest_rmw::compiler_barrier();
    R.exchange_counts();

    // place pass
    {
        SCATTER_ZONE("s_place");
        if (blocks == 1) {  // the slots still hold the block; its src rows were read behind the count pass
            R.template walk_slice<true>();
        } else {
            for (uint32_t b = 0; b < blocks; ++b) {
                pipelined_pass(b, SRC_IN_GROUPS, place_one, nothing);
            }
        }
    }
    dest_rmw::compiler_barrier();
    sem_post(SEM_PHASE + half, PHASE_PLACED);  // this router's records are in L1
    if constexpr (half == 1) {
        SCATTER_ZONE("s_placedwait");
        for (uint32_t q = 0; q < P; ++q) {
            if (q != half) {
                sem_wait_ge(SEM_PHASE + q, PHASE_PLACED);
            }
        }
    }
}

}  // namespace scatter_route
