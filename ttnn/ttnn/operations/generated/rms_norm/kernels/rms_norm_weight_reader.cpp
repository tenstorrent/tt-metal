// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rms_norm weight reader (block operation `prepare_constants`): one thread per cluster, producer of two ALL
// rings that every NEO of the cluster consumes (each NEO sees every entry), resident for the kernel's life.
//
//   reduce_scaler  1.0 (or 1/W, `scaler_bits`) in row 0 of each face (prepare_reduce_scaler, SUM / REDUCE_ROW
//                  layout). First, so the
//                  NEOs' first Σx² pass and reduce are not held up by the gamma fetch. W not a multiple of 32: a
//                  second entry, the column mask (1.0 in the first W % 32 columns of row 0 of every face).
//   gamma_tiles    Wt tiles; tile w holds gamma[32w .. 32w+31] in row 0 of every face, the layout a row
//                  broadcast reads (faces 0 and 2: gamma[32w .. 32w+15], faces 1 and 3: gamma[32w+16 .. 32w+31]).
//
// The weight is row-major [..., ceil(W/32), 32]: page w is one stick of the 32 gammas of tile column w (gamma[j] =
// weight.reshape(-1)[j]). Each stick is read once per landing (the tiles are not zeroed first: no reader of a gamma or
// beta tile reads past row 0 of the faces landed, and a zero pass and its barrier would stand ahead of the reads on the
// weight's path), each read landing so that one of its two 16-value halves is row 0 of a face:
//     +0                          face 0 row 0  <- gamma[0..15]   (the other half lands in face 0 row 1)
//     +face - face_row            face 1 row 0  <- gamma[16..31]  (the other half lands in face 0 row 15)
//     +2 face                     face 2 row 0  <- gamma[0..15]   (... face 2 row 1)
//     +3 face - face_row          face 3 row 0  <- gamma[16..31]  (... face 2 row 15)
// The rows the extra halves land in are never read by the row broadcast. Nor are faces 2 and 3 (the Quasar unpack's
// ROW source face is `face % faces_per_row`): `stick_landings` (host knob GAMMA_STICK_LANDINGS) is 2 to land each
// stick in faces 0 and 1 only (two reads; faces 2 and 3 are never read), 4 for every face. Every source is a whole page
// (aligned as the tensor's pages are) and every destination offset is a multiple of 16 B. This read form needs no
// RISC-V access to NoC-written L1 (whose cache invalidate is a no-op on the Quasar DM); the copy form below needs none
// either (its copies are NoC reads), and replaces it on cores holding a row of gamma or a wide slice.
//
// A tile-layout weight `[..., W]` (`gamma_tiled`) is those tiles already: gamma[32w .. 32w+31] is row 0 of faces 0 and
// 1 of its page w, and the row broadcast reads row 0 of faces 0 and 1 only (the Quasar unpack's ROW source face is
// `face % faces_per_row`, llk_unpack_binary_broadcast_operands.h). `row_read_bytes` (host knob GAMMA_TILE_ROW_READ)
// selects how much of each page is fetched, in the same one batch:
//     == page_bytes   the whole page into its tile slot: one read per tile, no zero pass;
//     <  page_bytes   only the head of faces 0 and 1 (row 0, widened to the source's alignment):
//                     two reads per tile at the same offsets in the page and in the slot (1/16 of the bytes).
//
// The core reads the Wt pages from `gamma_tile_start` on: the whole weight on an interleaved input, its own
// column slice of it on a width-sharded one. The reduce scaler is made only where a reduce runs
// (`makes_scaler`: every core of an interleaved input, the combiner of a sharded one).
//
// No weight (define RMS_NORM_NO_GAMMA): only the reduce scaler is made; there is no gamma ring and no weight tensor
// (none of the gamma compile-time arguments exist).
//
// No scaler (define RMS_NORM_ROWS_STAT_IN_DEST): the rows path's statistic takes its scaler from a face the SFPU stores
// in DEST (rms_norm_compute.cpp), so no reduce_scaler entry is made: gamma_tiles holds gamma only and its landing is
// this kernel's first act. Without a weight and a bias the kernel then has no ring, and the host does not build it.
//
// A bias (define RMS_NORM_BETA): beta is landed exactly as gamma (`land_affine`, the same paths for both layouts, its
// own page size and read window: `beta_tiled`, `beta_page_bytes`, `beta_row_read_bytes`) into the second ALL ring,
// beta_tiles, after gamma (it is needed after gamma by every block: the add follows x * gamma * rinv). Never multicast:
// every core reads its own beta (its column slice on the sharded and split paths).
//
// One read per stick (host knob GAMMA_STICK_COPIES, from GAMMA_STICK_COPIES_MIN_TILES tiles a core): each stick is read
// once to the head of its tile slot (face 0 row 0 <- gamma[0..15]; gamma[16..31] lands in face 0 row 1), and the other
// landings are local L1 -> L1 copies of one 16-value half (self-aimed NoC reads, local_copy_helpers_dataflow.hpp),
// after one read barrier: face 1 row 0 <- +face_row (and with 4 landings face 2 row 0 <- +0, face 3 row 0 <-
// +face_row). Same tiles, a quarter (or half) of the DRAM reads.
//
// Gamma multicast (define RMS_NORM_GAMMA_MCAST, host knob GAMMA_MULTICAST): gamma is shared by the clusters of the rows
// path, so one cluster (the channel's sender) fetches and assembles the Wt tiles as above and sends the finished block,
// one kernel-lib multicast channel (MCAST_ARRAY_ARGS(gamma), ttnn.Mcast on the host), into the same ring slots of every
// other engaged cluster; the receivers fetch nothing. Every core's gamma ring is fresh (nothing reserved before), so
// its write pointer is the ring's base on every core: the same address on the sender and the receivers. Off on the host
// (slower than every cluster reading its own sticks: a tile carries 32x the bytes of its gamma, and the block lands in
// every cluster's L1 beside the activation; rms_norm_program_artifacts.py, GAMMA_MULTICAST).
//
// Self rings (define RMS_NORM_SELF_RINGS): this kernel binds no ring. gamma lands in the compute's scratch ring by
// address (its L1 address read from the `ring_base_w` semaphore word, which the compute's first statement sets; gamma
// is the ring's first Wt tiles), through the same landing forms (land_affine takes the destination as a region and its
// base), and the compute is told by the `weights_ready` word (set to 1 after the reads' barrier; the compute's unpack
// thread polls it ahead of its first x * gamma and sets it back to 0).
//
// Protocol: both rings are explicit sync (listed in this kernel's disable_dfb_implicit_sync_for);
// every NoC transfer carries the user transaction id 0, and the read and write tags are set to the user id
// first and handed back last, so neither a predecessor's sticky ring tag nor ours leaks across programs.

#include <cstdint>

#ifdef RMS_NORM_SELF_RINGS
#include "api/core_local_mem.h"
#include "api/semaphore.h"
#endif
#ifdef RMS_NORM_SR_ZONES
#include "api/debug/kernel_profiler.hpp"
#define SR_ZONE(name) DeviceZoneScopedN(name)
#else
#define SR_ZONE(name)
#endif
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "rms_norm_land.hpp"
#ifdef RMS_NORM_GAMMA_MCAST
#include "rms_norm_mcast_args.hpp"
#endif

void kernel_main() {
    // 1.0, or 1/W when the host folds the mean's 1/W into the reduce (W a power of two: exact).
    constexpr float scaler = __builtin_bit_cast(float, static_cast<uint32_t>(get_arg(args::scaler_bits)));
#if defined(RMS_NORM_ROWS_STAT_IN_DEST) || defined(RMS_NORM_NO_SCALER)
    // The rows path's in-DEST statistic, or a combine call whose statistic reads none (RMS_NORM_NO_SCALER): no scaler
    // tile at all (the statistic's scaler is a face the SFPU stores in DEST): gamma_tiles holds gamma only, and its
    // landing is the first thing this kernel does.
    (void)scaler;
#elif defined(RMS_NORM_SCALER_IN_GAMMA)
    // The scaler (and the mask) are gamma_tiles' first entries, made on every core (the compute's gamma indexing is one
    // offset for every core), pushed ahead of the gamma batch as before.
    constexpr bool makes_scaler = true;
    DataflowBuffer gamma_tiles(dfb::gamma_tiles);
    auto& reduce_scaler = gamma_tiles;
#define RMS_NORM_SCALER_RING dfb::gamma_tiles
#else
#ifdef RMS_NORM_SHARDED
    const bool makes_scaler = get_arg(args::makes_scaler) != 0;
#else
    constexpr bool makes_scaler = true;  // a reduce on every core
#endif
    DataflowBuffer reduce_scaler(dfb::reduce_scaler);
#define RMS_NORM_SCALER_RING dfb::reduce_scaler
#endif
    Noc noc;
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());

    // W % 32: the valid columns of a row's last tile, 0 when W is a multiple of 32. Non-zero, the column mask follows
    // the scaler: 1.0 in the first W % 32 columns of row 0 of every face, 0 elsewhere, which the compute broadcasts
    // down the rows to zero the padding of the row's last tile before it is squared. Written by prepare_reduce_scaler
    // with the value 1.0 and W % 32 valid elements: the same fill as prepare_reduce_mask<REDUCE_ROW>, which builds its
    // own DataflowBuffer (on Quasar that one would drain at scope exit, i.e. block until the compute pops the mask at
    // its end, holding up the gamma fetch below).
    constexpr uint32_t width_partial = get_arg(args::width_partial);
#if defined(RMS_NORM_ROWS_STAT_IN_DEST) || defined(RMS_NORM_NO_SCALER)
    static_assert(width_partial == 0, "no scaler tile: a W of whole tiles (no column mask)");
#else
    if (makes_scaler) {
        dataflow_kernel_lib::prepare_reduce_scaler<RMS_NORM_SCALER_RING, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
            reduce_scaler, scaler);
        if constexpr (width_partial != 0) {
            dataflow_kernel_lib::prepare_reduce_scaler<RMS_NORM_SCALER_RING, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
                reduce_scaler, 1.0f, width_partial);
        }
    }
#endif

#if !defined(RMS_NORM_NO_GAMMA) || defined(RMS_NORM_BETA)
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t stick_landings = get_arg(args::stick_landings);  // row-major: faces landed, from face 0
    constexpr bool stick_copies = get_arg(args::stick_copies) != 0;     // row-major: one read, local copies
    constexpr NocOptVals user_txn = {.trid = 0};
#ifdef RMS_NORM_SHARDED
    const uint32_t gamma_tile_start = get_arg(args::gamma_tile_start);
#else
    constexpr uint32_t gamma_tile_start = 0;  // the whole weight
#endif
#endif

#ifndef RMS_NORM_NO_GAMMA
    constexpr bool gamma_tiled = get_arg(args::gamma_tiled) != 0;  // a tile-layout weight: pages are tiles
    constexpr uint32_t page_bytes = get_arg(args::page_bytes);     // one weight page: a tile, or a 32-gamma stick
    constexpr uint32_t row_read_bytes = get_arg(args::row_read_bytes);  // tiled: bytes read at each face head

#ifdef RMS_NORM_SELF_RINGS
    static_assert(sem::ring_base_w.id == get_arg(args::sr_sem_base), "semaphore ids: the order of the host's list");
    static_assert(sem::ring_base_w.scope != SemScope::DM_LOCAL_CACHED, "the compute reads the word in L1, not in the cached pool");
    static_assert(sem::weights_ready.scope != SemScope::DM_LOCAL_CACHED, "the compute reads the word in L1, not in the cached pool");
    constexpr uint32_t sr_tile_bytes = get_arg(args::tile_bytes);
    const auto acc_weight = TensorAccessor(tensor::weight);
    Semaphore<> ring_base(sem::ring_base_w);  // the weight reader's own word (one binder: never the cached pool)
    ring_base.wait_min(1);  // the compute's first statement
    const uint32_t sr_base = ring_base.value();  // the scratch ring's L1 address; gamma is its first Wt tiles
    CoreLocalMem<uint8_t> gamma_region(sr_base);
    {
        SR_ZONE("W-LAND");
        land_affine<gamma_tiled, page_bytes, row_read_bytes, stick_landings, stick_copies, Wt>(
            noc, acc_weight, gamma_region, gamma_tile_start, sr_tile_bytes, sr_base);
    }
    {
        SR_ZONE("W-BARRIER");
        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
    }
    Semaphore<>(sem::weights_ready).set(1);
#else
#ifndef RMS_NORM_SCALER_IN_GAMMA
    DataflowBuffer gamma_tiles(dfb::gamma_tiles);
#endif
    const auto acc_weight = TensorAccessor(tensor::weight);

    // The whole weight is one batch: the NEOs wait for all Wt tiles at their first normalize block anyway, and
    // every read in flight and one barrier keep the fetch throughput-bound (a barrier per tile
    // made it latency-bound and put it on the critical path of a one-row call).
    gamma_tiles.reserve_back(Wt);
#ifdef RMS_NORM_GAMMA_MCAST
    constexpr auto gamma_mcast = MCAST_ARRAY_ARGS(gamma);
    const bool fetches = gamma_mcast.can_send();  // the sender fetches; a receiver is sent the finished tiles
#else
    constexpr bool fetches = true;
#endif
    if (!fetches) {
#ifdef RMS_NORM_GAMMA_MCAST
        gamma_mcast.receiver(noc).receive();
#endif
    } else {
        land_affine<gamma_tiled, page_bytes, row_read_bytes, stick_landings, stick_copies, Wt>(
            noc, acc_weight, gamma_tiles, gamma_tile_start, gamma_tiles.get_tile_size(), gamma_tiles.get_write_ptr());
    }
    if (fetches) {
        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
#ifdef RMS_NORM_GAMMA_MCAST
        // The finished block (landed above) into every receiver's ring, at the same address.
        const uint32_t base = gamma_tiles.get_write_ptr();
        const uint32_t gamma_tile_bytes = gamma_tiles.get_tile_size();
        gamma_mcast.sender(noc).send(base, base, Wt * gamma_tile_bytes);
#endif
    }
    gamma_tiles.push_back(Wt);
#endif  // RMS_NORM_SELF_RINGS
#endif  // RMS_NORM_NO_GAMMA

#ifdef RMS_NORM_BETA
    constexpr bool beta_tiled = get_arg(args::beta_tiled) != 0;
    constexpr uint32_t beta_page_bytes = get_arg(args::beta_page_bytes);
    constexpr uint32_t beta_row_read_bytes = get_arg(args::beta_row_read_bytes);
    DataflowBuffer beta_tiles(dfb::beta_tiles);
    const auto acc_bias = TensorAccessor(tensor::bias);
    beta_tiles.reserve_back(Wt);
    land_affine<beta_tiled, beta_page_bytes, beta_row_read_bytes, stick_landings, stick_copies, Wt>(
        noc, acc_bias, beta_tiles, gamma_tile_start, beta_tiles.get_tile_size(), beta_tiles.get_write_ptr());
    noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
    beta_tiles.push_back(Wt);
#endif  // RMS_NORM_BETA

    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
}
