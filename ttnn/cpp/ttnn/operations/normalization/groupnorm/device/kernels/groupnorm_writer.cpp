// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

// group_norm writer (BRISC; NoC1, NoC0 on the DRAM odd-column cores: the program factory's "NoC pairing").
//
// Per block:
//   gather   : rows 0 (hi) and 1 (lo) of the 2 local partial tiles (group lanes of S1 / S2), one 128 B write per
//              face -> rows 2*slot, 2*slot + 1 of the root's dfb::gathered_partials tile pair 2*slot/32
//              (GATHER_ROWS_PER_CORE = 2; the root's sender sum adds every row in fp32, so hi + lo arrive whole:
//              compute split_partial_vector, a Float32 input's exact plan. 1: row 0 -> row slot - a bf16 /
//              bfloat8_b plan, or an exact plan the pair would push off L1), then a semaphore increment
//              on the root. SHARDED: one pair
//              per image of the unit (R pairs each); a core sends each of its image segments' partials to that
//              image's pairs and zero rows (from MEM_ZEROS) to the unit images it holds no rows of.
//   root     : wait for cpi arrivals, publish the gathered tiles to compute; multicast [rstd, mean] per image from
//              dfb::stats_out into every unit core's dfb::group_stats (McastArgs; cpi == 1 is a local copy).
//              GN_STATS_OUT: the unit's group lanes of [mean, rstd] (dfb::stats_export) -> their elements of the
//              [1, 1, N, G] mean / rstd tensors.
//   receiver : take the multicast into dfb::group_stats.
//   output   : this RISC's share of the pass-2 chunks -> DRAM via TensorAccessor. Compute packs each chunk for
//              whichever DM RISC has a free output slot (this one's dfb::output_tiles preferred, else the reader's
//              dfb::output_b) and names its pass-2 index q (resident tail first, then the re-read head) on
//              dfb::out_seq_a here; END closes the block. The reader writes the other share on its NoC.
//              SHARDED: compute writes the output shard directly (zero-copy CB); the writer only drains the
//              credits (RM: the head-skip credits compute pushes first, then every chunk), and (RM ragged) copies
//              each staged tile row's valid sticks from dfb::rm_stage_out back into the output shard.
//
// Unused gather rows (rows >= GATHER_ROWS_PER_CORE * cpi in the last tile pair) are zeroed once with NoC zeros;
// senders never touch them, so they stay zero across blocks.

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "ckernel.h"
#include "api/semaphore.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args_metal2.hpp"
#include "vendor/gn_perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/groupnorm_args.hpp"

namespace {
namespace gn_args = ::groupnorm_kernel_args;
constexpr uint32_t OUT_SEQ_END = gn_args::OUT_SEQ_END;

constexpr uint32_t F32_TILE_BYTES = gn_args::F32_TILE_BYTES;
constexpr uint32_t F32_FACE_BYTES = 1024;
constexpr uint32_t F32_FACE_ROW_BYTES = 64;  // 16 fp32 lanes

// Byte offset of tile row `row`'s first half (lanes 0..15) in a 32x32 fp32 tile; the second half
// (lanes 16..31) is one face further.
FORCE_INLINE uint32_t face_row_lo(uint32_t row) {
    return row < 16 ? row * F32_FACE_ROW_BYTES : 2 * F32_FACE_BYTES + (row - 16) * F32_FACE_ROW_BYTES;
}

#ifdef GN_STATS_OUT
// Face-ordered element index of (row, col) in a 32x32 tile.
FORCE_INLINE uint32_t tile_element(uint32_t row, uint32_t col) {
    return (row / 16) * 512 + (col / 16) * 256 + (row % 16) * 16 + (col % 16);
}

// One dfb::stats_export page (group lane l on row 0, column l) -> element (n, g0 + l) of a [1, 1, N, G] TILE tensor,
// for lanes l < lanes. Each value is stored at its element's offset in the same page and the NoC write reads it back
// from that offset, so source and destination share their alignment. The lanes are read before any store: row 0 of
// the page is also where image rows n % 32 == 0 land.
template <typename E, typename Accessor>
FORCE_INLINE void export_stats_page(
    const Noc& noc, uint32_t page, const Accessor& acc, uint32_t n, uint32_t g0, uint32_t lanes, uint32_t tiles_w) {
    volatile tt_l1_ptr E* elems = reinterpret_cast<volatile tt_l1_ptr E*>(page);
    E lane_vals[gn_args::MAX_GROUP_LANES];
    for (uint32_t l = 0; l < lanes; ++l) {
        lane_vals[l] = elems[tile_element(0, l)];
    }
    for (uint32_t l = 0; l < lanes; ++l) {
        const uint32_t g = g0 + l;
        const uint32_t idx = tile_element(n % 32, g % 32);
        elems[idx] = lane_vals[l];
        // The NoC reads L1 past this RISC's store queue: the store must land first.
        (void)ckernel::load_blocking(elems + idx);
        const uint32_t page_id = (n / 32) * tiles_w + g / 32;
        noc.async_write(
            CoreLocalMem<E>(page + idx * sizeof(E)),
            acc,
            sizeof(E),
            {},
            {.page_id = page_id, .offset_bytes = static_cast<uint32_t>(idx * sizeof(E))});
    }
}
#endif
}  // namespace

void kernel_main() {
    constexpr uint32_t W = get_arg(args::w);
    constexpr uint32_t CHUNK_HT = get_arg(args::chunk_ht);
    constexpr uint32_t R = get_arg(args::r);
    constexpr uint32_t WT_TOTAL = get_arg(args::wt_total);
    constexpr uint32_t HT = get_arg(args::ht);
    constexpr uint32_t GX = get_arg(args::gx);
    constexpr uint32_t OUT_PAGE_BYTES = get_arg(args::out_page_bytes);
    constexpr bool IS_RM = get_arg(args::is_rm) != 0;
    constexpr bool SHARDED = get_arg(args::sharded) != 0;
    constexpr uint32_t NU = get_arg(args::nu);  // images per statistic unit
    constexpr bool HAS_STAGE = get_arg(args::has_stage) != 0;
    constexpr bool OPS = get_arg(args::ops_path) != 0;  // sharded, fully resident pieces
    // Sharded RM, partial residency: the chunks a full shard holds (dfb::output_rm spans the shard); 0 otherwise.
    constexpr uint32_t SHARD_CHUNKS = get_arg(args::shard_chunks);
    constexpr uint32_t P = get_arg(args::map_period);   // sharded RM: the stick's channels
    // Interleaved, C % 32 != 0: the last column slice's valid channels -> its W_LAST output tiles.
    constexpr uint32_t VC_LAST = get_arg(args::vc_last);
    constexpr uint32_t W_LAST = (VC_LAST + 31) / 32;
    // Gathered rows per sender (the plan's gather_rows, which sizes R). 2: each sender's
    // partial carries every lane as hi (row 0, tf32-exact) + lo (row 1) and fills 2 consecutive gathered rows (an
    // exact-moments plan); 1: row 0 alone (a plan the pair would push off L1).
    constexpr uint32_t GATHER_ROWS_PER_CORE = get_arg(args::gather_rows_per_core);
    static_assert(GATHER_ROWS_PER_CORE == 1 || GATHER_ROWS_PER_CORE == 2, "gather rows per sender: 1 or 2");
    constexpr auto mc = MCAST_ARGS(mcast);
    using McastT = std::remove_cv_t<decltype(mc)>;

    constexpr uint32_t T = CHUNK_HT * W;
    constexpr uint32_t PAIR_BYTES = 2 * F32_TILE_BYTES;
    // dfb::group_stats pages: [rstd, mean*rstd] per image, then e; only the image pairs are multicast.
    constexpr uint32_t N_STATS = 2 * NU + 1;

    const uint32_t out_addr = gn_args::local_base_address(tensor::out);
    const uint32_t unit_start = get_arg(args::unit_start);
    const uint32_t num_blocks = get_arg(args::num_blocks);
    const uint32_t row_start = get_arg(args::row_start);
    const uint32_t rows_core = get_arg(args::rows_core);
    const uint32_t resident_chunks = get_arg(args::resident_chunks);
    const uint32_t slot = get_arg(args::slot);
    const uint32_t root_x = get_arg(args::root_x);
    const uint32_t root_y = get_arg(args::root_y);
    const uint32_t cpi = get_arg(args::cpi);
    const bool is_root = get_arg(args::is_root) != 0;  // the unit root: gathers, finalizes and multicasts
    // NU == 1 (every unit holds one image: all even shards, DRAM) folds the per-image loops to their constant trip.
    const uint32_t n_img_rt = get_arg(args::n_img);        // images of this core's unit (<= NU)
    const uint32_t n_seg_rt = get_arg(args::n_seg);        // this core's image segments
    const uint32_t seg_img0_rt = get_arg(args::seg_img0);  // unit image of its first segment
    const uint32_t n_img = NU == 1 ? 1 : n_img_rt;
    const uint32_t n_seg = NU == 1 ? 1 : n_seg_rt;
    const uint32_t seg_img0 = NU == 1 ? 0 : seg_img0_rt;
    const uint32_t rm_credit_pages = get_arg(args::rm_credit_pages);
    const uint32_t n_staged = get_arg(args::n_staged);  // RM staged rows: (stick, position, sticks)
    [[maybe_unused]] const auto staged_rows = get_arg(args::staged_rows);

    const auto out_acc = TensorAccessor(tensor::out);
#ifdef GN_STATS_OUT
    // Interleaved plans only, where every unit holds one image and the root writes its unit's groups.
    static_assert(!SHARDED && NU == 1, "mean / rstd are exported by interleaved plans");
    constexpr uint32_t STATS_G = get_arg(args::stats_g);
    constexpr uint32_t STATS_G_CORE = get_arg(args::stats_g_core);
    constexpr uint32_t STATS_TILES_W = (STATS_G + 31) / 32;
    constexpr uint32_t STATS_PAGE_BYTES = get_arg(args::stats_page_bytes);
    using StatsElem = std::conditional_t<get_arg(args::stats_elem) == 4, uint32_t, uint16_t>;
    // Bound only for the tensors requested; GN_STATS_MEAN / GN_STATS_RSTD say which.
    [[maybe_unused]] const auto mean_acc = gn_args::optional_tensor_accessor(tensor::get_token_if_present<"mean">());
    [[maybe_unused]] const auto rstd_acc = gn_args::optional_tensor_accessor(tensor::get_token_if_present<"rstd">());
#endif
    Noc noc = gn_args::runtime_noc(get_arg(args::noc));

    // CBs are allocated identically on every used core, so the local base is the root's base too.
    DataflowBuffer gathered_dfb(dfb::gathered_partials);
    DataflowBuffer group_stats_dfb(dfb::group_stats);
    const uint32_t gathered_base = gathered_dfb.get_write_ptr();
    const uint32_t group_stats_base = group_stats_dfb.get_write_ptr();
    Semaphore<> gather_sem(sem::gather);

    // Destination of this core's partial rows inside the root's gathered tile pair (of unit image 0; image i is R
    // pairs further): GATHER_ROWS_PER_CORE consecutive rows, which stay in one face (the first is even).
    const uint32_t row_g = GATHER_ROWS_PER_CORE * slot;
    const uint32_t dst_row = gathered_base + (row_g / 32) * PAIR_BYTES + face_row_lo(row_g % 32);

    {
        // e = 1.0 (page 2*NU of dfb::group_stats; only column 0 counts, the rest must be finite). Written once: the CB
        // moves N_STATS pages per block, so that page is always these bytes.
        volatile tt_l1_ptr uint32_t* e =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(group_stats_base + NU * PAIR_BYTES);
        for (uint32_t i = 0; i < F32_TILE_BYTES / 4; ++i) {
            e[i] = 0x3F800000u;
        }
        // compute unpacks the page once the root's stats multicast lands, which does not wait for these stores.
        (void)ckernel::load_blocking(e + F32_TILE_BYTES / 4 - 1);
    }
    if (is_root) {
        const uint32_t first_unused = (GATHER_ROWS_PER_CORE * cpi) % 32;
        if (first_unused != 0) {
            // Zero rows first_unused..31 of both tiles of the last pair (the sender sum adds whole 4-row groups).
            // Per face: faces 0/1 hold rows 0..15, faces 2/3 rows 16..31; zero that face's rows >= first_unused.
            for (uint32_t i = 0; i < n_img; ++i) {
                const uint32_t last_pair = (i * R + R - 1) * PAIR_BYTES;
                for (uint32_t face = 0; face < 8; ++face) {  // 2 tiles x 4 faces
                    const uint32_t f = face & 3;
                    const uint32_t first_row = f < 2 ? first_unused : (first_unused > 16 ? first_unused - 16 : 0);
                    if (first_row < 16) {
                        const uint32_t lo = first_row * F32_FACE_ROW_BYTES;
                        noc.async_write_zeros(
                            gathered_dfb,
                            F32_FACE_BYTES - lo,
                            {.offset_bytes = last_pair + (face >> 2) * F32_TILE_BYTES + f * F32_FACE_BYTES + lo});
                    }
                }
            }
            noc.write_zeros_l1_barrier();
        }
    }

    const uint32_t num_chunks = (rows_core + CHUNK_HT - 1) / CHUNK_HT;
    const uint32_t K = resident_chunks < num_chunks ? resident_chunks : num_chunks;
    const uint32_t first_resident = num_chunks - K;

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        const uint32_t unit = unit_start + blk;
        const uint32_t n = unit / GX;
        const uint32_t wt0 = (unit % GX) * W;
        const uint32_t w_blk = unit % GX == GX - 1 ? W_LAST : W;  // the slice's tiles in the output row

        // ---------------- gather: local partial row(s) -> root ----------------
        DataflowBuffer local_partials_dfb(dfb::local_partials);
        if (is_root) {
            gathered_dfb.reserve_back(2 * R * NU);
        }
        {
            // Pass 1 + collapse on this core's compute (the writer idles until the local partials exist).
            MaybeDeviceZoneScope("w_wait_partials");
            local_partials_dfb.wait_front(2 * n_seg);
        }
        {
            MaybeDeviceZoneScope("w_gather_send");
            // Rows 0 (hi) and 1 (lo) of each partial tile's faces 0 / 1 (lanes 0..15 / 16..31), contiguous ->
            // rows 2*slot, 2*slot + 1 of the image's pair (GATHER_ROWS_PER_CORE 1: row 0 -> row slot); zeros
            // (MEM_ZEROS) for the unit images this core holds no rows of.
            const uint32_t src0 = local_partials_dfb.get_read_ptr();
            for (uint32_t i = 0; i < n_img; ++i) {
                const bool own = i >= seg_img0 && i < seg_img0 + n_seg;
                const uint32_t src = own ? src0 + (i - seg_img0) * PAIR_BYTES : MEM_ZEROS_BASE;
                const uint32_t dst = dst_row + i * R * PAIR_BYTES;
                for (uint32_t k = 0; k < 4; ++k) {
                    const uint32_t off = (k >> 1) * F32_TILE_BYTES + (k & 1) * F32_FACE_BYTES;
                    noc.async_write(
                        CoreLocalMem<uint32_t>(own ? src + off : src),
                        UnicastEndpoint{},
                        GATHER_ROWS_PER_CORE * F32_FACE_ROW_BYTES,
                        {},
                        {.noc_x = root_x, .noc_y = root_y, .addr = dst + off});
                }
            }
            noc.async_write_barrier();  // the rows must land before the root sees the increment
            gather_sem.up(noc, root_x, root_y, 1);
        }
        local_partials_dfb.pop_front(2 * n_seg);

        // ---------------- combine / broadcast ----------------
        if (is_root) {
            DataflowBuffer stats_out_dfb(dfb::stats_out);
            {
                // The slowest unit core's pass 1 + collapse + gather write.
                MaybeDeviceZoneScope("w_wait_gather");
                gather_sem.wait_min(cpi);
            }
            gather_sem.set(0);
            gathered_dfb.push_back(2 * R * NU);

            {
                MaybeDeviceZoneScope("w_wait_finalize");
                stats_out_dfb.wait_front(2 * n_img);
            }
            group_stats_dfb.reserve_back(N_STATS);
            if constexpr (McastT::sender_available) {
                MaybeDeviceZoneScope("w_mcast_send");
                mc.sender(noc).send(stats_out_dfb.get_read_ptr(), group_stats_base, n_img * PAIR_BYTES);
            }
            group_stats_dfb.push_back(N_STATS);
            stats_out_dfb.pop_front(2 * n_img);
#ifdef GN_STATS_OUT
            {
                MaybeDeviceZoneScope("w_stats_export");
                // Group lane l of slice s is group s * G_core + l; the last slice's lanes past G are padding.
                const uint32_t g0 = (unit % GX) * STATS_G_CORE;
                const uint32_t lanes = STATS_G - g0 < STATS_G_CORE ? STATS_G - g0 : STATS_G_CORE;
                DataflowBuffer stats_export_dfb(dfb::stats_export);
                stats_export_dfb.wait_front(2);
                invalidate_l1_cache();
                const uint32_t stats_page = stats_export_dfb.get_read_ptr();
#ifdef GN_STATS_MEAN
                export_stats_page<StatsElem>(noc, stats_page, mean_acc, n, g0, lanes, STATS_TILES_W);
#endif
#ifdef GN_STATS_RSTD
                export_stats_page<StatsElem>(noc, stats_page + STATS_PAGE_BYTES, rstd_acc, n, g0, lanes, STATS_TILES_W);
#endif
                // compute packs the next image's pages over these once they are popped.
                noc.async_writes_flushed();
                stats_export_dfb.pop_front(2);
            }
#endif
        } else {
            // Member cores exist only when cpi > 1.
            group_stats_dfb.reserve_back(N_STATS);
            if constexpr (McastT::receiver_available) {
                // The combine round trip seen from a member: gather -> root finalize -> mcast.
                MaybeDeviceZoneScope("w_mcast_recv");
                mc.receiver(noc).receive();
            }
            group_stats_dfb.push_back(N_STATS);
        }

        // ---------------- output: pass-2 order (resident tail first, then the re-read head) ----------------
        MaybeDeviceZoneScope("w_output");
        if constexpr (SHARDED) {
            constexpr uint32_t cb_out = IS_RM ? uint32_t{dfb::output_rm} : uint32_t{dfb::output_tiles};
            if constexpr (HAS_STAGE) {
                // Staged tile rows: compute untilizes each into dfb::rm_stage_out (in op order, between the shard's
                // own tile rows); its valid sticks go back to the output shard by a local NoC copy.
                // A sharded ROW_MAJOR page is one shard stick (P channels): bf16 2 P bytes, Float32 4 P.
                constexpr uint32_t STICK = OUT_PAGE_BYTES;
                // kernel_main is not a template: a discarded if-constexpr branch still evaluates its static_assert.
                static_assert(
                    !HAS_STAGE || STICK == P * 2 || STICK == P * 4, "sharded RM: the output page is one shard stick");
                for (uint32_t i = 0; i < n_staged; ++i) {
                    DataflowBuffer rm_stage_out_dfb(dfb::rm_stage_out);
                    const uint32_t row = gn_args::STAGED_ROW_WORDS * i;
                    const uint32_t dst = staged_rows[row] * STICK;
                    const uint32_t pos = staged_rows[row + 1] * STICK;
                    const uint32_t len = staged_rows[row + 2] * STICK;
                    rm_stage_out_dfb.wait_front(W);
                    noc.async_write(
                        CoreLocalMem<uint32_t>(rm_stage_out_dfb.get_read_ptr() + pos),
                        CoreLocalMem<uint32_t>(out_addr + dst),
                        len,
                        {},
                        {});
                    noc.async_write_barrier();
                    rm_stage_out_dfb.pop_front(W);
                }
            }
            // The shard's own pieces (compute packs them in place): drain the credits.
            DataflowBuffer out_dfb(cb_out);
            if constexpr (IS_RM && !OPS) {
                // Partial residency: the head-skip credits (and a short core's tail pad) wrap the shard FIFO, so
                // drain chunk by chunk.
                const uint32_t tail_chunks = first_resident > 0 ? SHARD_CHUNKS - num_chunks : 0;
                for (uint32_t c = 0; c < first_resident + num_chunks + tail_chunks; ++c) {
                    out_dfb.wait_front(T);
                    out_dfb.pop_front(T);
                }
            } else {
                const uint32_t pages = IS_RM ? rm_credit_pages : num_chunks * T;
                if (pages > 0) {
                    out_dfb.wait_front(pages);
                    out_dfb.pop_front(pages);
                }
            }
            continue;
        }
        for (;;) {
            DataflowBuffer out_seq_a_dfb(dfb::out_seq_a);
            DataflowBuffer output_tiles_dfb(dfb::output_tiles);
            out_seq_a_dfb.wait_front(1);
            invalidate_l1_cache();
            const uint32_t jj = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_seq_a_dfb.get_read_ptr());
            out_seq_a_dfb.pop_front(1);
            if (jj == OUT_SEQ_END) {
                break;
            }
            const uint32_t j = jj < K ? first_resident + jj : jj - K;
            const uint32_t row0 = row_start + j * CHUNK_HT;
            const uint32_t rows_left = rows_core - j * CHUNK_HT;
            const uint32_t rows_valid = rows_left < CHUNK_HT ? rows_left : CHUNK_HT;
            output_tiles_dfb.wait_front(T);
            const uint32_t src0 = output_tiles_dfb.get_read_ptr();
            for (uint32_t r = 0; r < rows_valid; ++r) {
                const uint32_t tile0 = (n * HT + row0 + r) * WT_TOTAL + wt0;
                uint32_t src = src0 + r * W * OUT_PAGE_BYTES;
                for (uint32_t wt = 0; wt < w_blk; ++wt) {
                    noc.async_write(CoreLocalMem<uint32_t>(src), out_acc, OUT_PAGE_BYTES, {}, {.page_id = tile0 + wt});
                    src += OUT_PAGE_BYTES;
                }
            }
            noc.async_writes_flushed();
            output_tiles_dfb.pop_front(T);
        }
    }
    MaybeDeviceZoneScope("w_final_barrier");
    noc.async_write_barrier();
    noc.async_atomic_barrier();
}
