// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// fold writer of the channels-first regimes (TripleTranspose, ContiguousStripe, LocalStripes and
// LocalStripes+OwnerPacks): it stores the NEOs' output entries as runs of whole result rows.
//
// Result row p = (n * H' + i) * W' + j holds C' elements. A unit (n, ib, jb) owns rows i = ib * I_u + i_local,
// i_local < I_valid = min(I_u, H' - ib * I_u), and positions j = (jb * jbt + jt) * 32 + jj < W'. Per j-tile jt the
// NEO's entries are, by out mode:
//   faces  one entry of K tiles; tile k holds i_local 2k then 2k + 1 (the compute's within-face transpose keeps a
//          tile's faces in result order), so i_local's 32 rows jj = 0..31 are one 1-KiB run at i_local * 1 KiB
//          (two runs a tile, where a tile in plain face order would be four runs of 512 B)
//   rows   I_u entries; entry i_local is 32 rows of C' elements, jj = 0..31: one run
//   wide   one entry of 32 rows of K * 32 elements; row jj holds i_local's C' elements at i_local * C': one write
//          a result row
// A run is split where it crosses a shard boundary (rows p with p % out_shard_rows = 0; out_shard_rows = 1 for an
// interleaved result, whose pages each live in their own bank). Addresses: the rows of one shard are contiguous at
// the aligned row size, so the writer keeps the base address of the shard it last wrote and looks the accessor up
// only when a run starts in another shard; each entry's runs are issued in increasing row order. Rows past I_valid or
// W' are never written; every other element of the result is written by exactly one unit (a recomputed unit writes the
// same bytes again).
//
// Dealing (STRIDED ring, W harts, C NEOs): hart w drains NEOs w, w + W, ... one entry each in strict rotation.
// Explicit sync (the host lists cb_out in disable_dfb_implicit_sync_for): an entry leaves in several writes. Every
// write carries this hart's user transaction id; a flush (the entry's bytes have left L1) before each pop, one
// barrier at the end.
//
// LocalStripes+OwnerPacks (CT arg `owner`): the NEO packs every result row-group of a j-tile pair
// that lies in its cluster's own output shard straight into the shard (fold_owner_rule.h, the same rule from the same
// arguments); this writer writes only the others. The NEO's j-tiles come in descending order, two entries a pair (row-
// groups 0 .. K - 1, then K .. 2K - 1), each row-group a whole 2-KiB tile of the pair's 32 + j_valid(hi) consecutive
// result rows: one write. With W = C an entry pair the NEO did not push (every row-group in place) is skipped.
//
// Raw dataflow API: no kernel-library helper writes runs of rows from an entry to a sharded accessor.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "fold_owner_rule.h"

namespace {
constexpr uint32_t OUT_FACES = 0;
constexpr uint32_t OUT_ROWS = 1;
constexpr uint32_t min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }
}  // namespace

void kernel_main() {
    const uint32_t unit_start = get_arg(args::unit_start);
    const uint32_t num_units = get_arg(args::num_units);
    constexpr uint32_t W = get_arg(args::writer_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t group = C / W;  // NEOs this hart drains
    static_assert(group >= 1 && group * W == C, "W must divide C");

    constexpr uint32_t out_h = get_arg(args::out_h);
    constexpr uint32_t out_w = get_arg(args::out_w);
    constexpr uint32_t I_u = get_arg(args::row_groups_per_unit);
    constexpr uint32_t num_ib = get_arg(args::num_i_blocks);
    constexpr uint32_t num_jb = get_arg(args::num_j_blocks);
    constexpr uint32_t jbt = get_arg(args::j_block_tiles);
    constexpr uint32_t K = get_arg(args::b_tiles);
    constexpr uint32_t out_mode = get_arg(args::out_mode);
    constexpr uint32_t co = get_arg(args::out_row_elems);
    constexpr uint32_t elem = get_arg(args::elem_bytes);
    constexpr uint32_t tile_rows = get_arg(args::tile_rows);
    constexpr uint32_t face_rows = get_arg(args::face_rows);
    constexpr uint32_t shard_rows = get_arg(args::out_shard_rows);
    constexpr uint32_t row_bytes = co * elem;
    constexpr uint32_t wide_row_bytes = K * tile_rows * elem;  // one row of a wide entry
    static_assert(out_mode != OUT_FACES || co == face_rows, "faces mode: a face row is one result row");
    constexpr uint32_t i_run_bytes = tile_rows * row_bytes;  // faces mode: one i_local's rows of a j-tile entry
    // Faces mode, where runs split into many writes (shards of fewer than 32 rows; an interleaved result's rows are
    // one write each): at most max_in_flight writes outstanding a hart (4 runs of 16 rows). An entry of a j-tile is
    // up to I_u * 32 one-row writes, and the simulator stops past 16,384 NoC commands waiting on the part. (The bound
    // is applied only where runs split: applied to every entry it slows the calls whose runs are whole.)
    constexpr uint32_t max_in_flight = 4 * face_rows;
    // LocalStripes+OwnerPacks: this cluster's own result shard rows [own_first, own_end)
    constexpr bool owner = get_arg(args::owner) != 0;
    static_assert(!owner || out_mode == OUT_FACES, "OwnerPacks: faces mode");
    const uint32_t own_first = get_arg(args::out_first);
    const uint32_t own_end = own_first + get_arg(args::out_rows);
    constexpr bool skip_empty = W == C;  // hart w drains NEO w alone: the entries both sides skip stay aligned

    const uint32_t thread = get_my_thread_id();
    // writer_trid_count ids from writer_trid_base, shared round-robin when the reader holds more (fold_lists_reader)
    const NocOptVals txn = {.trid = get_arg(args::writer_trid_base) + thread % get_arg(args::writer_trid_count)};
    DataflowBuffer ring(dfb::out);
    Noc noc;
    const auto acc = TensorAccessor(tensor::output);

    // The NoC address of result row p, through the cached base of p's shard.
    uint32_t shard_first = 0xFFFFFFFFu;  // first row of the cached shard
    uint64_t shard_base = 0;
    auto row_addr = [&](uint32_t p) -> uint64_t {
        const uint32_t first = p - p % shard_rows;
        if (first != shard_first) {
            shard_first = first;
            shard_base = acc.get_noc_addr(first);
        }
        return shard_base + static_cast<uint64_t>(p - first) * row_bytes;
    };
    // `cnt` consecutive result rows from row p0, from the entry at byte `src`, split at shard boundaries.
    uint32_t in_flight = 0;
    auto write_run = [&](uint32_t src, uint32_t p0, uint32_t cnt) {
        while (cnt) {
            const uint32_t n = min_u32(cnt, shard_rows - p0 % shard_rows);
            if constexpr (out_mode == OUT_FACES && shard_rows < tile_rows) {
                if (in_flight == max_in_flight) {
                    noc.async_writes_flushed<NocOptions::TXN_ID>(txn);
                    in_flight = 0;
                }
                ++in_flight;
            }
            noc.async_write<NocOptions::TXN_ID>(
                ring, PrecomposedUnicastEndpoint{}, n * row_bytes, {.offset_bytes = src}, {.noc_addr = row_addr(p0)},
                txn);
            src += n * row_bytes;
            p0 += n;
            cnt -= n;
        }
    };

    const uint32_t rounds = (num_units + C - 1) / C;  // the same for every NEO of the cluster
    for (uint32_t round = 0; round < rounds; ++round) {
        uint32_t row_i0[group], i_valid[group], j_first[group], o_first[group], o_end[group];
        for (uint32_t j = 0; j < group; ++j) {
            const uint32_t local = round * C + thread + j * W;
            const uint32_t u = unit_start + (local < num_units ? local : round * C);
            const uint32_t jb = u % num_jb;
            const uint32_t rest = u / num_jb;
            const uint32_t ib = rest % num_ib;
            const uint32_t n = rest / num_ib;
            row_i0[j] = n * out_h + ib * I_u;  // (n * H' + i) for i_local = 0
            i_valid[j] = min_u32(I_u, out_h - ib * I_u);
            j_first[j] = jb * jbt * tile_rows;
            // OwnerPacks: a NEO repeating the round's first unit packs nothing in place (fold_compute.cpp)
            o_first[j] = local < num_units ? own_first : 0;
            o_end[j] = local < num_units ? own_end : 0;
        }
        for (uint32_t x = 0; x < jbt; ++x) {
            const uint32_t jt = owner ? jbt - 1 - x : x;  // OwnerPacks: the NEO's descending j-tile order
            if constexpr (out_mode == OUT_FACES) {
                for (uint32_t j = 0; j < group; ++j) {
                    const uint32_t jbase = j_first[j] + jt * tile_rows;
                    const uint32_t j_valid = jbase < out_w ? min_u32(tile_rows, out_w - jbase) : 0;
                    [[maybe_unused]] const uint32_t row0 = row_i0[j] * out_w + j_first[j];
                    if constexpr (owner && skip_empty) {
                        if (!owner::pair_hazard(row0, i_valid[j], jt, out_w, tile_rows, o_first[j], o_end[j])) {
                            continue;  // the NEO packed every row-group of this pair in place and pushed nothing
                        }
                    }
                    ring.wait_front(1);
                    if constexpr (owner) {
                        // the pair's entries hold its row-groups not packed in place as whole 2-KiB tiles, the hi
                        // entry (x even) row-groups 0 .. K - 1, the lo entry K .. 2K - 1; tile il is the pair's v =
                        // 32 + j_valid(hi) consecutive rows of row-group il: one write.
                        const uint32_t e = x & 1u;
                        const uint32_t jlo = j_first[j] + (jt & ~1u) * tile_rows;
                        const uint32_t v = min_u32(2 * tile_rows, out_w - jlo);
                        const uint32_t il_end = min_u32(e * K + K, i_valid[j]);
                        const owner::Range r =
                            owner::pair_range(row0, i_valid[j], jt, out_w, tile_rows, o_first[j], o_end[j]);
                        for (uint32_t i_local = e * K; i_local < il_end; ++i_local) {
                            if (i_local < r.lo || i_local >= r.hi) {
                                write_run((i_local - e * K) * 2 * i_run_bytes, (row_i0[j] + i_local) * out_w + jlo, v);
                            }
                        }
                    } else if (j_valid) {
                        for (uint32_t i_local = 0; i_local < i_valid[j]; ++i_local) {
                            write_run(i_local * i_run_bytes, (row_i0[j] + i_local) * out_w + jbase, j_valid);
                        }
                    }
                    noc.async_writes_flushed<NocOptions::TXN_ID>(txn);  // the entry's bytes have left L1
                    in_flight = 0;
                    ring.pop_front(1);
                }
            } else if constexpr (out_mode == OUT_ROWS) {
                for (uint32_t e = 0; e < I_u; ++e) {
                    for (uint32_t j = 0; j < group; ++j) {
                        const uint32_t jbase = j_first[j] + jt * tile_rows;
                        const uint32_t j_valid = jbase < out_w ? min_u32(tile_rows, out_w - jbase) : 0;
                        ring.wait_front(1);
                        if (e < i_valid[j] && j_valid) {
                            write_run(0, (row_i0[j] + e) * out_w + jbase, j_valid);
                        }
                        noc.async_writes_flushed<NocOptions::TXN_ID>(txn);
                        ring.pop_front(1);
                    }
                }
            } else {
                for (uint32_t j = 0; j < group; ++j) {
                    const uint32_t jbase = j_first[j] + jt * tile_rows;
                    const uint32_t j_valid = jbase < out_w ? min_u32(tile_rows, out_w - jbase) : 0;
                    ring.wait_front(1);
                    for (uint32_t e = 0; e < i_valid[j]; ++e) {
                        for (uint32_t jj = 0; jj < j_valid; ++jj) {
                            noc.async_write<NocOptions::TXN_ID>(
                                ring, PrecomposedUnicastEndpoint{}, row_bytes,
                                {.offset_bytes = jj * wide_row_bytes + e * row_bytes},
                                {.noc_addr = row_addr((row_i0[j] + e) * out_w + jbase + jj)}, txn);
                        }
                    }
                    noc.async_writes_flushed<NocOptions::TXN_ID>(txn);
                    ring.pop_front(1);
                }
            }
        }
    }
    noc.async_write_barrier<NocOptions::TXN_ID>(txn);  // every write landed before the kernel ends
    noc_async_write_set_trid(0, noc.get_noc_id());
}
