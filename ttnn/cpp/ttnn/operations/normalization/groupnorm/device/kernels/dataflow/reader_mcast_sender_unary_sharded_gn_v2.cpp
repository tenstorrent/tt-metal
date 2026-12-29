// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/groupnorm_constants.hpp"
#include "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/groupnorm_zero_fill.hpp"

// split REDUCE across cores
void kernel_main() {
    constexpr uint32_t num_mcast_cores = get_arg(args::num_mcast_cores);
    constexpr uint32_t num_batch_group = get_arg(args::num_batch_group);

    constexpr uint32_t per_core_N = get_arg(args::per_core_N);
    const uint32_t per_core_N_bytes = get_arg(args::per_core_N_bytes);
    const uint32_t per_core_N_bytes_with_stride = get_arg(args::per_core_N_bytes_with_stride);
    constexpr uint32_t datum_size_bytes = get_arg(args::datum_size_bytes);
    // Per-core slots in dfb_ex_external are hardcoded to a dfb_ex_external_slot_pitch_bytes
    // pitch (see the `l1_write_addr_external += dfb_ex_external_slot_pitch_bytes`
    // increments below). Each NOC read writes datum_size_bytes into its slot, so
    // datum_size_bytes > dfb_ex_external_slot_pitch_bytes would overflow into the
    // next core's slot and silently corrupt the reduction. The slot pitch itself
    // would need to grow to support larger datums.
    static_assert(
        datum_size_bytes <= dfb_ex_external_slot_pitch_bytes,
        "dfb_ex_external slot pitch is hardcoded; "
        "datum_size_bytes must be <= dfb_ex_external_slot_pitch_bytes or per-slot writes will overflow");
    constexpr uint32_t per_core_M = get_arg(args::per_core_M);
    constexpr uint32_t tile_height = get_arg(args::tile_height);

    const bool has_mcast_first_group = get_arg(args::has_mcast_first_group) == 1;
    const bool has_mcast_last_group = get_arg(args::has_mcast_last_group) == 1;

    // mid mcast group
    const uint32_t mcast_dest_noc_start_x = get_arg(args::mcast_dest_noc_start_x);
    const uint32_t mcast_dest_noc_start_y = get_arg(args::mcast_dest_noc_start_y);
    const uint32_t mcast_dest_noc_end_x = get_arg(args::mcast_dest_noc_end_x);
    const uint32_t mcast_dest_noc_end_y = get_arg(args::mcast_dest_noc_end_y);
    const uint32_t num_mcast_cores_mid_group = get_arg(args::num_mcast_cores_mid_group);

    // first mcast group
    uint32_t mcast_first_group_dest_noc_start_x = 0;
    uint32_t mcast_first_group_dest_noc_start_y = 0;
    uint32_t mcast_first_group_dest_noc_end_x = 0;
    uint32_t mcast_first_group_dest_noc_end_y = 0;
    // last mcast group
    uint32_t mcast_last_group_dest_noc_start_x = 0;
    uint32_t mcast_last_group_dest_noc_start_y = 0;
    uint32_t mcast_last_group_dest_noc_end_x = 0;
    uint32_t mcast_last_group_dest_noc_end_y = 0;
    // NOC x / y of every core in the mcast group, the sender first.
    const auto noc_coord_x = get_arg(args::noc_coord_x);
    const auto noc_coord_y = get_arg(args::noc_coord_y);

    // number of cores in mcast groups
    uint32_t num_mcast_cores_first_group = 0;
    uint32_t num_mcast_cores_last_group = 0;

    // first and last group mcast coordinates passed directly in async_write_multicast calls below

    if (has_mcast_first_group and has_mcast_last_group) {
        mcast_first_group_dest_noc_start_x = get_arg(args::mcast_first_group_dest_noc_start_x);
        mcast_first_group_dest_noc_start_y = get_arg(args::mcast_first_group_dest_noc_start_y);
        mcast_first_group_dest_noc_end_x = get_arg(args::mcast_first_group_dest_noc_end_x);
        mcast_first_group_dest_noc_end_y = get_arg(args::mcast_first_group_dest_noc_end_y);
        num_mcast_cores_first_group = get_arg(args::num_mcast_cores_first_group);

        mcast_last_group_dest_noc_start_x = get_arg(args::mcast_last_group_dest_noc_start_x);
        mcast_last_group_dest_noc_start_y = get_arg(args::mcast_last_group_dest_noc_start_y);
        mcast_last_group_dest_noc_end_x = get_arg(args::mcast_last_group_dest_noc_end_x);
        mcast_last_group_dest_noc_end_y = get_arg(args::mcast_last_group_dest_noc_end_y);
        num_mcast_cores_last_group = get_arg(args::num_mcast_cores_last_group);
    } else if (has_mcast_first_group and not has_mcast_last_group) {
        mcast_first_group_dest_noc_start_x = get_arg(args::mcast_first_group_dest_noc_start_x);
        mcast_first_group_dest_noc_start_y = get_arg(args::mcast_first_group_dest_noc_start_y);
        mcast_first_group_dest_noc_end_x = get_arg(args::mcast_first_group_dest_noc_end_x);
        mcast_first_group_dest_noc_end_y = get_arg(args::mcast_first_group_dest_noc_end_y);
        num_mcast_cores_first_group = get_arg(args::num_mcast_cores_first_group);
    } else if (not has_mcast_first_group and has_mcast_last_group) {
        mcast_last_group_dest_noc_start_x = get_arg(args::mcast_last_group_dest_noc_start_x);
        mcast_last_group_dest_noc_start_y = get_arg(args::mcast_last_group_dest_noc_start_y);
        mcast_last_group_dest_noc_end_x = get_arg(args::mcast_last_group_dest_noc_end_x);
        mcast_last_group_dest_noc_end_y = get_arg(args::mcast_last_group_dest_noc_end_y);
        num_mcast_cores_last_group = get_arg(args::num_mcast_cores_last_group);
    }

    const bool has_mid_receivers = num_mcast_cores_mid_group != 0;
    const bool has_first_receivers = has_mcast_first_group && num_mcast_cores_first_group != 0;

    const Noc noc;
    Semaphore<> reduce_receiver_sem(sem::reduce_receiver);
    Semaphore<> reduce_sender_sem(sem::reduce_sender);
    reduce_sender_sem.set(VALID);

#ifndef COMPUTE_OWNS_EX_PARTIAL
    DataflowBuffer dfb_ex_partial(dfb::ex_partial);
#endif
    DataflowBuffer dfb_ex(dfb::ex);
    DataflowBuffer dfb_ex_external(dfb::ex_external);
    DataflowBuffer dfb_ex_global(dfb::ex_global);
    DataflowBuffer dfb_in0(dfb::in0);
#ifdef READER_REPACK
    DataflowBuffer dfb_repack(dfb::repack);
    DataflowBuffer dfb_repack_out(dfb::repack_out);
#endif
    // Tile output with both gamma and beta: compute owns out0 (see the program factory), so it
    // isn't bound here.
#if defined(UNTILIZE_OUT) or not(defined(FUSE_GAMMA) and defined(FUSE_BETA))
    DataflowBuffer dfb_out0(dfb::out0);
#endif

#if defined(TILIZE_IN) and not defined(READER_REPACK)
    // The input shard is already in L1. Compute tilizes it without waiting but pops every page, so mark the
    // whole shard present here to keep in0's counts balanced.
    constexpr uint16_t in0_pages = per_core_M * per_core_N;
    dfb_in0.reserve_back(in0_pages);
    dfb_in0.push_back(in0_pages);
#endif

    // ex_global has the same tile size as ex_partial, and is bound here in every configuration.
    const uint32_t single_tile_size_bytes = dfb_ex_global.get_tile_size();
    const uint32_t num_bytes_read = datum_size_bytes;

#if defined(READER_REPACK) and defined(TILIZE_IN)
    uint32_t in0_l1_read_addr = dfb_in0.get_read_ptr();
    uint32_t src_addr_in0 = in0_l1_read_addr;
    UnicastEndpoint self_ep;
    for (uint32_t m = 0; m < per_core_M; ++m) {
        dfb_repack.reserve_back(per_core_N);
        uint32_t l1_write_addr_repack = dfb_repack.get_write_ptr();
        for (uint32_t i = 0; i < tile_height; ++i) {
            noc.async_read(
                self_ep,
                CoreLocalMem<uint32_t>(l1_write_addr_repack),
                per_core_N_bytes,
                {.noc_x = my_x[0], .noc_y = my_y[0], .addr = src_addr_in0},
                {});
            src_addr_in0 += per_core_N_bytes;
            l1_write_addr_repack += per_core_N_bytes_with_stride;
        }
        noc.async_read_barrier();
        dfb_repack.push_back(per_core_N);
    }
#endif

    // fp32 breaks the full-tile self-read's REDUCE_SCALAR packer-zero contract, so zero dfb_ex_external up front and
    // read each scalar at datum width; bf16 keeps the cheaper full-tile trick.
    constexpr bool stats_fp32_zero_fill = (datum_size_bytes >= 4);
    if constexpr (stats_fp32_zero_fill) {
        zero_whole_dfb(dfb_ex_external, noc);
    }

#ifdef COMPUTE_OWNS_EX_PARTIAL
    // One core per mcast group: compute reads its own partial statistics back as the global ones, so the
    // host binds ex_partial as a compute self-loop and this reader is not bound to it.
    static_assert(num_mcast_cores == 1);
#else
    if constexpr (num_mcast_cores > 1) {
        for (uint32_t m = 0; m < num_batch_group; ++m) {
            for (uint32_t n = 0; n < 2; ++n) {
                dfb_ex_partial.wait_front(1);

                const uint32_t l1_read_addr_ex_par = dfb_ex_partial.get_read_ptr();
                dfb_ex_external.reserve_back(1);
                uint32_t l1_write_addr_external = dfb_ex_external.get_write_ptr();

                // Self read uses single_tile_size_bytes (not num_bytes_read) on
                // purpose: it doubles as a free zero-init of every byte in the
                // reserved tile other than this core's own slot.
                // The producer of dfb_ex_partial (compute/groupnorm_sharded_v2.cpp)
                // pushes a tile produced by `reduce<PoolType::SUM, ReduceDim::REDUCE_SCALAR>`,
                // and the LLK packer for REDUCE_SCALAR is documented to write the
                // scalar result at face-0 [0, 0] and explicitly clear every other
                // datum in the tile via its edge masks.
                //
                // Therefore, after this read, dfb_ex_external's reserved tile contains:
                //   - bytes [0, datum_size_bytes): local core's scalar (slot 0).
                //   - bytes [datum_size_bytes, single_tile_size_bytes): exact zero.
                // The remote-core reads below then overwrite slot bytes
                // [dfb_ex_external_slot_pitch_bytes*i,
                //  dfb_ex_external_slot_pitch_bytes*i + datum_size_bytes) for
                // i = 1 .. num_mcast_cores-1.
                // All gap bytes, per-slot bytes
                // [datum_size_bytes, dfb_ex_external_slot_pitch_bytes) and any
                // trailing-tile bytes past slot num_mcast_cores-1, stay zero, so
                // the downstream reduce_tile sum on dfb_ex_external is not
                // polluted.
                const UnicastEndpoint remote_ep;
                // fp32: read self at datum width (gaps zeroed up front); bf16: full-tile self-read zero-inits the
                // reserved tile.
                noc.async_read(
                    remote_ep,
                    CoreLocalMem<uint32_t>(l1_write_addr_external),
                    stats_fp32_zero_fill ? num_bytes_read : single_tile_size_bytes,
                    {.noc_x = noc_coord_x[0], .noc_y = noc_coord_y[0], .addr = l1_read_addr_ex_par},
                    {});
                l1_write_addr_external += dfb_ex_external_slot_pitch_bytes;
                noc.async_read_barrier();

                reduce_receiver_sem.wait(num_mcast_cores - 1);
                reduce_receiver_sem.set(0);
                for (uint32_t i = 0; i < num_mcast_cores - 1; ++i) {
                    const UnicastEndpoint peer_ep;
                    noc.async_read(
                        peer_ep,
                        CoreLocalMem<uint32_t>(l1_write_addr_external),
                        num_bytes_read,
                        {.noc_x = noc_coord_x[i + 1], .noc_y = noc_coord_y[i + 1], .addr = l1_read_addr_ex_par},
                        {});
                    l1_write_addr_external += dfb_ex_external_slot_pitch_bytes;
                    noc.async_read_barrier();
                }
                dfb_ex_external.push_back(1);

                dfb_ex.wait_front(1);
                dfb_ex_partial.pop_front(1);

                // Compute wrote the combined statistic into dfb_ex. The reader fills dfb_ex_global on every
                // core (here and in the receivers' reader), so compute only ever reads dfb_ex_global.
                // dfb_ex_global sits at the same address on every core and is pushed the same number of times,
                // so this core's write pointer is also each receiver's.
                const uint32_t l1_read_addr_ex = dfb_ex.get_read_ptr();
                dfb_ex_global.reserve_back(1);
                const UnicastEndpoint ex_self_ep;
                noc.async_read(
                    ex_self_ep,
                    CoreLocalMem<uint32_t>(dfb_ex_global.get_write_ptr()),
                    single_tile_size_bytes,
                    {.noc_x = my_x[noc.get_noc_id()], .noc_y = my_y[noc.get_noc_id()], .addr = l1_read_addr_ex},
                    {});
                if (has_mid_receivers) {
                    noc.async_write_multicast(
                        CoreLocalMem<uint32_t>(l1_read_addr_ex),
                        dfb_ex_global,
                        num_bytes_read,
                        num_mcast_cores_mid_group,
                        {},
                        {.noc_x_start = mcast_dest_noc_start_x,
                         .noc_y_start = mcast_dest_noc_start_y,
                         .noc_x_end = mcast_dest_noc_end_x,
                         .noc_y_end = mcast_dest_noc_end_y},
                        false);
                    // Wait until the value is in every receiver's L1 before sending VALID.
                    noc.async_write_barrier();
                    reduce_sender_sem.set_multicast(
                        noc,
                        mcast_dest_noc_start_x,
                        mcast_dest_noc_start_y,
                        mcast_dest_noc_end_x,
                        mcast_dest_noc_end_y,
                        num_mcast_cores_mid_group,
                        false);
                }

                if (has_first_receivers) {
                    noc.async_write_multicast(
                        CoreLocalMem<uint32_t>(l1_read_addr_ex),
                        dfb_ex_global,
                        num_bytes_read,
                        num_mcast_cores_first_group,
                        {},
                        {.noc_x_start = mcast_first_group_dest_noc_start_x,
                         .noc_y_start = mcast_first_group_dest_noc_start_y,
                         .noc_x_end = mcast_first_group_dest_noc_end_x,
                         .noc_y_end = mcast_first_group_dest_noc_end_y},
                        false);
                    noc.async_write_barrier();
                    reduce_sender_sem.set_multicast(
                        noc,
                        mcast_first_group_dest_noc_start_x,
                        mcast_first_group_dest_noc_start_y,
                        mcast_first_group_dest_noc_end_x,
                        mcast_first_group_dest_noc_end_y,
                        num_mcast_cores_first_group,
                        false);
                }

                if (has_mcast_last_group) {
                    noc.async_write_multicast(
                        CoreLocalMem<uint32_t>(l1_read_addr_ex),
                        dfb_ex_global,
                        num_bytes_read,
                        num_mcast_cores_last_group,
                        {},
                        {.noc_x_start = mcast_last_group_dest_noc_start_x,
                         .noc_y_start = mcast_last_group_dest_noc_start_y,
                         .noc_x_end = mcast_last_group_dest_noc_end_x,
                         .noc_y_end = mcast_last_group_dest_noc_end_y},
                        false);
                    noc.async_write_barrier();
                    reduce_sender_sem.set_multicast(
                        noc,
                        mcast_last_group_dest_noc_start_x,
                        mcast_last_group_dest_noc_start_y,
                        mcast_last_group_dest_noc_end_x,
                        mcast_last_group_dest_noc_end_y,
                        num_mcast_cores_last_group,
                        false);
                }
                noc.async_write_barrier();
                noc.async_read_barrier();
                dfb_ex_global.push_back(1);
                dfb_ex.pop_front(1);
            }
        }
    }
#endif

#if defined(READER_REPACK) and defined(UNTILIZE_OUT)
    uint32_t l1_write_addr_repack = dfb_out0.get_write_ptr();
    for (uint32_t m = 0; m < per_core_M; ++m) {
        dfb_repack_out.wait_front(per_core_N);
        uint32_t in0_l1_read_addr = dfb_repack_out.get_read_ptr();
        uint32_t src_addr_in0 = in0_l1_read_addr;
        UnicastEndpoint self_ep;
        for (uint32_t i = 0; i < tile_height; ++i) {
            noc.async_read(
                self_ep,
                CoreLocalMem<uint32_t>(l1_write_addr_repack),
                per_core_N_bytes,
                {.noc_x = my_x[0], .noc_y = my_y[0], .addr = src_addr_in0},
                {});
            src_addr_in0 += per_core_N_bytes_with_stride;
            l1_write_addr_repack += per_core_N_bytes;
        }
        noc.async_read_barrier();
        dfb_repack_out.pop_front(per_core_N);
    }
#endif

#if not(defined(READER_REPACK) and defined(UNTILIZE_OUT)) and \
    not(not defined(UNTILIZE_OUT) and defined(FUSE_GAMMA) and defined(FUSE_BETA))
    // out0 is the output shard. Compute pushes the whole block into it and nothing reads it as a stream, so
    // drain it here once compute is done. Skipped where compute pushes nothing into out0 (repack writes it
    // directly) and where compute owns it (tile output with both gamma and beta).
    constexpr uint16_t out0_pages = per_core_M * per_core_N;
    dfb_out0.wait_front(out0_pages);
    dfb_out0.pop_front(out0_pages);
#endif
}
