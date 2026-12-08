// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
#include "reshard_writer.hpp"
#include "interleaved_block_io.hpp"
#include "api/tensor/noc_traits.h"
#ifdef DO_COL_MASK
#include "col_mask_dataflow.h"
#endif

void kernel_main() {
    // An idle core sits in a hole of a non-rectangular shard grid. It carries this program's dataflow
    // buffers and semaphores so the reduction's multicast has somewhere to land, and does no work of
    // its own, so its whole body is compiled out.
#ifndef IDLE_CORE

    constexpr auto block_w = get_arg(args::block_w);

    // This core's first tile index along the width (the normalized dimension): width_index * block_w,
    // the start of this core's width shard. Used by the gamma read, the beta read, and the column mask,
    // which all index off this same per-core width offset.
    const uint32_t width_shard_tile_start_id = get_arg(args::width_shard_tile_start_id);

    // Reshard writer
#ifndef SKIP_WRITE_BACK
    constexpr auto worker_core_stride_w_bytes = get_arg(args::worker_core_stride_w_bytes);
    constexpr auto storage_core_stride_w_bytes = get_arg(args::storage_core_stride_w_bytes);
    constexpr auto block_ht = get_arg(args::block_ht);

    const uint32_t num_segments_to_write_back = get_arg(args::num_segments_to_write_back);
    const uint32_t storage_core_start_offset = get_arg(args::storage_core_start_offset);
    // One segment per storage core this block spans, two values each: the byte count and the
    // destination output shard id. The count varies per core, so the block is positional and the
    // local copy is sized by the longest block any core was given.
    constexpr auto max_write_back_segments = get_arg(args::max_write_back_segments);
    uint32_t segment_values[2 * max_write_back_segments];
    for (uint32_t i = 0; i < 2 * num_segments_to_write_back; ++i) {
        segment_values[i] = get_vararg(i);
    }
    tt_l1_ptr uint32_t* segment_args = reinterpret_cast<tt_l1_ptr uint32_t*>(segment_values);
#endif

    const Noc noc;

    // Interleaved input/output (sharded program config over interleaved tensors): this core's block starts at tile row
    // tile_row_start and tile column width_shard_tile_start_id of the [Mt, Kt] tile grid.
    constexpr bool in0_interleaved = get_arg(args::in0_interleaved) == 1;
    constexpr bool out_interleaved = get_arg(args::out_interleaved) == 1;
    constexpr auto io_Kt = get_arg(args::io_Kt);
    constexpr auto io_block_ht = get_arg(args::io_block_ht);
    const uint32_t io_first_tile_id = (get_arg(args::tile_row_start) * io_Kt) + width_shard_tile_start_id;
    if constexpr (in0_interleaved) {
        // The input is not resident in this core's L1: read the block into in0, which compute waits on.
        read_interleaved_block<io_block_ht, block_w, io_Kt>(
            noc, *dfb::get_token_if_present<"in0">(), *tensor::get_token_if_present<"src">(), io_first_tile_id);
    }
#ifdef FUSE_GAMMA
    DataflowBuffer dfb_gamma_obj(dfb::gamma);
#endif
#ifdef FUSE_BETA
    DataflowBuffer dfb_beta_obj(dfb::beta);
#endif
#ifndef SKIP_WRITE_BACK
    DataflowBuffer dfb_out_obj(dfb::out);
#endif

#ifndef USE_WELFORD
    // One DataflowBuffer per constant tile, for the whole kernel: on Quasar a DataflowBuffer drains when it goes
    // out of scope (#60848), and the compute kernel pops these only at its end, after it has consumed the gamma
    // and beta this kernel pushes below. Scoping them to the block below would block it there.
    DataflowBuffer dfb_scaler_obj(dfb::scaler);
    DataflowBuffer dfb_eps_obj(dfb::eps);
    DataflowBuffer dfb_scaler_global_obj(dfb::scaler_global);
#ifdef DO_COL_MASK
    DataflowBuffer dfb_col_mask_obj(dfb::col_mask);
#endif
    {
        const uint32_t scalar_w_bits = get_arg(args::scalar_w);
        const float scalar_w_f = __builtin_bit_cast(float, scalar_w_bits);
        dataflow_kernel_lib::prepare_reduce_scaler<dfb::scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
            dfb_scaler_obj, scalar_w_f);
#ifdef SCALER_SELF_LOOP
        // After the all-gather nothing consumes the per-core scaler: this kernel holds both ends of it.
        // Pop the tile it just pushed so the buffer is left balanced.
        dfb_scaler_obj.wait_front(1);
        dfb_scaler_obj.pop_front(1);
#endif

        const uint32_t eps = get_arg(args::eps);
        generate_bcast_col_scalar(dfb_eps_obj, eps);

#ifdef DO_COL_MASK
        generate_col_mask(dfb_col_mask_obj, block_w, get_arg(args::logical_K), width_shard_tile_start_id);
#endif

        // Only the all-to-all group combines across cores, so only its build is given the cross-core
        // scaler; an `if constexpr` would still look the argument up in the other build.
#ifdef IS_ALLGATHER_WORKER
        {
            const uint32_t scalar_c_bits = get_arg(args::scalar_c);
            const float scalar_c_f = __builtin_bit_cast(float, scalar_c_bits);
            dataflow_kernel_lib::
                prepare_reduce_scaler<dfb::scaler_global, ckernel::PoolType::AVG, ckernel::ReduceDim::REDUCE_ROW>(
                    dfb_scaler_global_obj, scalar_c_f);
        }
#endif
    }
#endif

#ifdef FUSE_GAMMA
    {
        const uint32_t gamma_tile_bytes = dfb_gamma_obj.get_tile_size();
        const auto gamma = TensorAccessor(tensor::gamma);

        dfb_gamma_obj.reserve_back(block_w);
        for (uint32_t w = 0; w < block_w; w++) {
            const uint32_t tile_id = width_shard_tile_start_id + w;
            noc.async_read(
                gamma, dfb_gamma_obj, gamma_tile_bytes, {.page_id = tile_id}, {.offset_bytes = w * gamma_tile_bytes});
        }
        noc.async_read_barrier();
        dfb_gamma_obj.push_back(block_w);
    }
#endif

#ifdef FUSE_BETA
    {
        const uint32_t beta_tile_bytes = dfb_beta_obj.get_tile_size();
        const auto beta = TensorAccessor(tensor::beta);

        dfb_beta_obj.reserve_back(block_w);
        for (uint32_t w = 0; w < block_w; w++) {
            uint32_t tile_id = width_shard_tile_start_id + w;
            noc.async_read(
                beta, dfb_beta_obj, beta_tile_bytes, {.page_id = tile_id}, {.offset_bytes = w * beta_tile_bytes});
        }
        noc.async_read_barrier();
        dfb_beta_obj.push_back(block_w);
    }
#endif

#ifndef SKIP_WRITE_BACK
    // The output tensor addressed by shard: each segment names the storage core's shard it lands in.
    // No data moves through a buffer here: the writes go straight from this core's output buffer to the
    // storage cores.
    const auto output = TensorAccessor(tensor::dst);
    write_resharded_data(
        noc,
        dfb_out_obj,
        output,
        num_segments_to_write_back,
        storage_core_start_offset,
        segment_args,
        worker_core_stride_w_bytes,
        storage_core_stride_w_bytes,
        block_ht);
#endif

    if constexpr (out_interleaved) {
        write_interleaved_block<io_block_ht, block_w, io_Kt>(
            noc, *dfb::get_token_if_present<"out">(), *tensor::get_token_if_present<"dst">(), io_first_tile_id);
    }

#endif  // IDLE_CORE
}
