// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar layer_norm (Welford) reader: R DM harts feed C NEOs through STRIDED rings.
//
// Ring geometry (host): dfb::in / gamma / beta have R producers and C consumers, so producer hart p owns
// entries p, p+R, ... and its k-th push lands with consumer (p + (k mod C/R) * R). Hart p therefore feeds
// NEOs p, p+R, p+2R, ... in strict rotation, one tile each, and keeps those NEOs' streams in lock-step.
// Every NEO runs rounds = NCHt / C rows (the host deals rows in groups of C); NEO t's round-k row is
// row_start + k*C + t.
//
// Per row, in the order the compute consumes:
//   pass 1:  in <- tiles 0..Wt-1
//   pass 2:  per block of block_size tiles in processing order p: in <- src(p) for p >= tail (reload of
//            the head; none when the whole row is resident), then gamma <- src(p), then beta <- src(p)
//            (with FUSED, beta instead goes once per kernel, in tile order, before the first row)
//   where tail (host compile-time arg) = cb_length / 2, a divisor of Wt and src(p) = (Wt - tail + p) mod Wt; both
//   mappings live in layernorm_welford_common.hpp, shared with the compute and writer kernels.
//
// in / gamma / beta use DFB implicit sync (noc.async_read<TXN_ID>, DM0 ISR posts credits in half-window
// batches); eps is filled by the RISC and pushed explicitly, so the host opts it out of implicit sync.
//
// Compile-time args: Wt, cb_length, tail, block_size, compute_threads   Runtime args: row_start, NCHt, eps
// Defines: FUSE_GAMMA, FUSE_BETA, XMM_ROW (pass 2 stage by stage: reload, gamma, beta in turn),
//          FUSED (the fused / split compute kernels: no eps tile, beta once per kernel),
//          SPLIT (a row is split across the NEOs: NEO t's tiles are t, t + C, ...; relay their statistics)

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
#include "ttnn/operations/experimental/quasar/layernorm/device/kernels/layernorm_welford_common.hpp"

void kernel_main() {
    const uint32_t row_start = get_arg(args::row_start);
    const uint32_t NCHt = get_arg(args::NCHt);
#ifndef FUSED
    const uint32_t eps_bits = get_arg(args::eps);
#endif
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t cb_length = get_arg(args::cb_length);
    constexpr uint32_t tail = get_arg(args::tail);
    constexpr uint32_t blk = get_arg(args::block_size);
    constexpr uint32_t C = get_arg(args::compute_threads);
    static_assert(tail == cb_length / 2 && tail <= Wt && Wt % tail == 0, "tail must be half the window and divide Wt");

    const uint32_t p = get_my_thread_id();
    const uint32_t R = get_num_threads();
    const uint32_t group = C / R;  // NEOs fed by this hart: p, p+R, ...
#ifdef SPLIT
    const uint32_t rounds = NCHt;  // every NEO works on every row: NEO t takes tiles t, t + C, ... of it
#else
    const uint32_t rounds = NCHt / C;  // the host deals rows in groups of C
#endif

    Noc noc;
    const auto in_acc = TensorAccessor(tensor::input);
    DataflowBuffer in(dfb::in);
#ifdef SPLIT
    constexpr uint32_t stats_tile_bytes = get_arg(args::stats_tile_bytes);
    DataflowBuffer pstat(dfb::pstat);
    DataflowBuffer pall(dfb::pall);
    const uint32_t relay_trid = 1 + get_my_thread_id();  // user transaction ids are [1, USER_TXN_ID_MAX]
#endif
#ifndef FUSED
    DataflowBuffer eps(dfb::eps);  // the fused compute kernel takes eps as a runtime arg instead
#endif
#ifdef FUSE_GAMMA
    const auto gamma_acc = TensorAccessor(tensor::gamma);
    DataflowBuffer gamma(dfb::gamma);
#endif
#ifdef FUSE_BETA
    const auto beta_acc = TensorAccessor(tensor::beta);
    DataflowBuffer beta(dfb::beta);
#endif

    // Row of NEO t in round k, and source tile of processing position q (shared definitions).
    [[maybe_unused]] auto row_of = [&](uint32_t t, uint32_t k) __attribute__((always_inline)) {
        return qsr_layernorm::row_of(row_start, C, t, k);
    };
    constexpr auto src_of = qsr_layernorm::src_of<Wt, tail>;
    // DRAM page of tile `tile` (0..Wt-1 of the NEO's share) of NEO u's round-k row, and of its gamma / beta tile.
#ifdef SPLIT
    auto in_page = [&](uint32_t u, uint32_t k, uint32_t tile)
                       __attribute__((always_inline)) { return (row_start + k) * (Wt * C) + tile * C + u; };
    auto affine_page = [&](uint32_t u, uint32_t tile) __attribute__((always_inline)) { return tile * C + u; };
#else
    auto in_page = [&](uint32_t u, uint32_t k, uint32_t tile)
                       __attribute__((always_inline)) { return row_of(u, k) * Wt + tile; };
    auto affine_page = [&]([[maybe_unused]] uint32_t u, uint32_t tile) __attribute__((always_inline)) { return tile; };
#endif

    // One eps column-scalar tile per NEO in this hart's group (explicit sync, pushed in rotation order).
#ifndef FUSED
    for (uint32_t j = 0; j < group; ++j) {
        generate_bcast_col_scalar(eps, eps_bits);
    }
#endif
#if defined(FUSED) && defined(FUSE_BETA)
    // The fused compute kernel expands beta to whole tiles once: Wt tiles per NEO, in tile order, once.
    for (uint32_t w = 0; w < Wt; ++w) {
        for (uint32_t j = 0; j < group; ++j) {
            noc.async_read<NocOptions::TXN_ID>(beta_acc, beta, {.page_id = affine_page(p + j * R, w)}, {});
        }
    }
#endif

    for (uint32_t k = 0; k < rounds; ++k) {
        // pass 1: the whole row, rotating over the group per tile
        for (uint32_t w = 0; w < Wt; ++w) {
            for (uint32_t j = 0; j < group; ++j) {
                noc.async_read<NocOptions::TXN_ID>(in_acc, in, {.page_id = in_page(p + j * R, k, w)}, {});
            }
        }
#ifdef SPLIT
        // Relay the partial statistics of this hart's NEOs (mean then var each, in rotation order) into the
        // ring every NEO reads whole: with every hart relaying, entries 0..C-1 are the means and C..2C-1 the
        // variances.
        for (uint32_t s = 0; s < 2 * group; ++s) {
            pstat.wait_front(1);
            pall.reserve_back(1);
            // A tagged local read under an id of this hart's own: an untagged transfer issued after the
            // implicit-sync reads would go out under their sticky transaction id and be credited to their ring.
            noc.async_read<NocOptions::TXN_ID>(
                UnicastEndpoint{},
                pall,
                stats_tile_bytes,
                {.noc_x = static_cast<uint32_t>(my_x[noc.get_noc_id()]),
                 .noc_y = static_cast<uint32_t>(my_y[noc.get_noc_id()]),
                 .addr = pstat.get_read_ptr()},
                {.offset_bytes = 0},
                {.trid = relay_trid});
            noc.async_read_barrier<NocOptions::TXN_ID>({.trid = relay_trid});
            pall.push_back(1);
            pstat.pop_front(1);
        }
#endif
#ifdef XMM_ROW
        // pass 2 runs stage by stage over the row: all the reloaded head tiles, then all of gamma, then all
        // of beta, in the order the compute consumes them.
        for (uint32_t q = tail; q < Wt; ++q) {
            for (uint32_t j = 0; j < group; ++j) {
                noc.async_read<NocOptions::TXN_ID>(in_acc, in, {.page_id = in_page(p + j * R, k, src_of(q))}, {});
            }
        }
#ifdef FUSE_GAMMA
        for (uint32_t q = 0; q < Wt; ++q) {
            for (uint32_t j = 0; j < group; ++j) {
                noc.async_read<NocOptions::TXN_ID>(
                    gamma_acc, gamma, {.page_id = affine_page(p + j * R, src_of(q))}, {});
            }
        }
#endif
#if defined(FUSE_BETA) && !defined(FUSED)
        for (uint32_t q = 0; q < Wt; ++q) {
            for (uint32_t j = 0; j < group; ++j) {
                noc.async_read<NocOptions::TXN_ID>(beta_acc, beta, {.page_id = affine_page(p + j * R, src_of(q))}, {});
            }
        }
#endif
#else
        // pass 2: per block, reload the head tiles, then gamma, then beta
        for (uint32_t bp = 0; bp < Wt; bp += blk) {
            const uint32_t nb = (Wt - bp) < blk ? (Wt - bp) : blk;
            for (uint32_t i = 0; i < nb; ++i) {
                const uint32_t q = bp + i;
                if (q >= tail) {
                    for (uint32_t j = 0; j < group; ++j) {
                        noc.async_read<NocOptions::TXN_ID>(
                            in_acc, in, {.page_id = in_page(p + j * R, k, src_of(q))}, {});
                    }
                }
            }
#ifdef FUSE_GAMMA
            for (uint32_t i = 0; i < nb; ++i) {
                for (uint32_t j = 0; j < group; ++j) {
                    noc.async_read<NocOptions::TXN_ID>(
                        gamma_acc, gamma, {.page_id = affine_page(p + j * R, src_of(bp + i))}, {});
                }
            }
#endif
#if defined(FUSE_BETA) && !defined(FUSED)
            for (uint32_t i = 0; i < nb; ++i) {
                for (uint32_t j = 0; j < group; ++j) {
                    noc.async_read<NocOptions::TXN_ID>(
                        beta_acc, beta, {.page_id = affine_page(p + j * R, src_of(bp + i))}, {});
                }
            }
#endif
        }
#endif  // XMM_ROW
    }

    // No finish() calls: each ~DataflowBuffer() (reverse declaration order) tops up a partial ISR batch
    // and drains the ring. The host sizes the windows so no ring ever ends on a partial batch, so
    // the drains cannot deadlock on each other (see the program factory).
}
