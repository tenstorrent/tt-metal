// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/global_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "hostdevcommon/common_values.hpp"
#include "api/buffer_types.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "cpp/ttnn/operations/ccl/shared_with_host/hetergeneous_data_structs.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "cpp/ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
#include "reshard_writer.hpp"
#include <cstdint>
#include <optional>
#include <utility>
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
void kernel_main() {
    constexpr bool is_all_to_all_worker = get_arg(args::is_all_to_all_worker) == 1;
    constexpr uint32_t cb_in_2 = dfb::scaler;
    constexpr uint32_t cb_in_4 = dfb::scaler_global;
    constexpr uint32_t tensor0_page_size = get_arg(args::tensor0_page_size);
    constexpr uint32_t num_targets_forward_direction = get_arg(args::num_targets_forward_direction);
    constexpr uint32_t num_targets_backward_direction = get_arg(args::num_targets_backward_direction);
    constexpr uint32_t num_links = get_arg(args::num_links);

    constexpr uint32_t block_w = get_arg(args::block_w);

    // Circular Buffer CTs
    constexpr uint32_t post_cb_in_4 = dfb::post_scaler_global;

    // Data type CTs
    constexpr bool FLOAT32_DTYPE_GAMMA = get_arg(args::float32_dtype_gamma) == 1;

    // Reshard writer
    constexpr uint32_t worker_core_stride_w_bytes = get_arg(args::worker_core_stride_w_bytes);
    constexpr uint32_t storage_core_stride_w_bytes = get_arg(args::storage_core_stride_w_bytes);
    // num_mcast_dests = num_x * num_y, the cell count of the multicast bounding
    // box. For non-rectangular shard grids this differs from num_blocks (the
    // worker count). The NoC ack counter must be credited against the
    // rectangle size or noc_async_write_barrier() will wait forever.
    constexpr uint32_t num_mcast_dests = get_arg(args::num_mcast_dests);

    Noc noc_obj;
    DataflowBuffer cb_to_allgather_writer_obj(dfb::to_allgather);
    DataflowBuffer cb_signaling(dfb::signaling);
    DataflowBuffer cb_gamma_obj(dfb::gamma);
#ifdef ALL_GATHER_CORE
    DataflowBuffer cb_eps_obj(dfb::eps);
#endif
    DataflowBuffer cb_in_2_obj(dfb::scaler);
#ifndef SKIP_WRITE_BACK
    DataflowBuffer cb_out_obj(dfb::out);
#endif
    std::optional<DataflowBufferAnyPattern> cb_in_4_obj;
    std::optional<DataflowBufferAnyPattern> post_cb_in_4_obj;

    Semaphore<> stats_set_sem(sem::stats_filled);

    const uint32_t mcast_dest_noc_start_x = get_arg(args::mcast_dest_noc_start_x);
    const uint32_t mcast_dest_noc_start_y = get_arg(args::mcast_dest_noc_start_y);
    const uint32_t mcast_dest_noc_end_x = get_arg(args::mcast_dest_noc_end_x);
    const uint32_t mcast_dest_noc_end_y = get_arg(args::mcast_dest_noc_end_y);
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        cb_in_2,
        ckernel::PoolType::AVG,
        ckernel::ReduceDim::REDUCE_ROW,
        block_w * tt::constants::TILE_WIDTH>(cb_in_2_obj);

    if constexpr (is_all_to_all_worker) {
        cb_in_4_obj.emplace(cb_in_4);
        post_cb_in_4_obj.emplace(post_cb_in_4);
        const uint32_t scalar_c_bits = get_arg(args::scalar_c);
        float scalar_c_f = __builtin_bit_cast(float, scalar_c_bits);
        dataflow_kernel_lib::prepare_reduce_scaler<cb_in_4, ckernel::PoolType::AVG, ckernel::ReduceDim::REDUCE_ROW>(
            *cb_in_4_obj, scalar_c_f);
        const uint32_t post_scalar_c_bits = get_arg(args::post_scalar_c);
        float post_scalar_c_f = __builtin_bit_cast(float, post_scalar_c_bits);
        dataflow_kernel_lib::
            prepare_reduce_scaler<post_cb_in_4, ckernel::PoolType::AVG, ckernel::ReduceDim::REDUCE_ROW>(
                *post_cb_in_4_obj, post_scalar_c_f);
    }
    const uint32_t gamma_tile_start_id = get_arg(args::gamma_tile_start_id);

    // Reshard writer
#ifndef SKIP_WRITE_BACK
    const uint32_t num_segments_to_write_back = get_arg(args::num_segments_to_write_back);
    const uint32_t storage_core_start_offset = get_arg(args::storage_core_start_offset);
#endif

    // Start the all gather part: only on the sender core, which also publishes eps for its compute
#ifdef ALL_GATHER_CORE
    generate_bcast_col_scalar(cb_eps_obj, get_arg(args::eps));
    {
        GlobalSemaphore out_ready_sem(global_sem::out_ready);
        const uint32_t out_ready_sem_wait_value = get_arg(args::out_ready_sem_wait_value);
        const uint32_t stats_shard_id = get_arg(args::stats_shard_id);
        const uint32_t stats_shard_offset_bytes = get_arg(args::stats_shard_tile_offset) * tensor0_page_size;
        const uint8_t out_ready_sem_noc0_x = get_arg(args::out_ready_sem_noc0_x);
        const uint8_t out_ready_sem_noc0_y = get_arg(args::out_ready_sem_noc0_y);
        auto fabric_connection = FabricConnectionManager::build_from_optional_bindings<
            FabricConnectionManager::BUILD_AND_OPEN_CONNECTION_START_ONLY>(
            fabric::get_token_if_present<"forward">(), fabric::get_token_if_present<"backward">());

        volatile PACKET_HEADER_TYPE* pkt_hdr_forward = PacketHeaderPool::allocate_header();
        volatile PACKET_HEADER_TYPE* pkt_hdr_backward = PacketHeaderPool::allocate_header();
        fabric_connection.open_finish();
        // 1. mcast via fabric to remote tensor addresses: data and the semaphore increment in one packet
        const auto stats = TensorAccessor(tensor::stats);
        const ShardView stats_shards(stats);
        // Fabric packets carry NOC0 addresses.
        const Noc fabric_noc(0);
        cb_to_allgather_writer_obj.wait_front(1);
        noc_obj.async_write(
            cb_to_allgather_writer_obj,
            stats_shards.shard(stats_shard_id, noc_obj.get_noc_id()),
            tensor0_page_size,
            {},
            {.offset_bytes = stats_shard_offset_bytes});
        const auto stats_shard_noc0 = stats_shards.shard(stats_shard_id, fabric_noc.get_noc_id());
        if (fabric_connection.has_forward_connection()) {
            out_ready_sem.write_and_up(
                fabric_connection.get_forward_connection(),
                pkt_hdr_forward,
                GlobalSemaphore::ToChips{1, static_cast<uint8_t>(num_targets_forward_direction)},
                fabric_noc,
                cb_to_allgather_writer_obj,
                {},
                stats_shard_noc0,
                {.offset_bytes = stats_shard_offset_bytes},
                tensor0_page_size,
                out_ready_sem_noc0_x,
                out_ready_sem_noc0_y,
                1,
                false);
        }
        if (fabric_connection.has_backward_connection()) {
            out_ready_sem.write_and_up(
                fabric_connection.get_backward_connection(),
                pkt_hdr_backward,
                GlobalSemaphore::ToChips{1, static_cast<uint8_t>(num_targets_backward_direction)},
                fabric_noc,
                cb_to_allgather_writer_obj,
                {},
                stats_shard_noc0,
                {.offset_bytes = stats_shard_offset_bytes},
                tensor0_page_size,
                out_ready_sem_noc0_x,
                out_ready_sem_noc0_y,
                1,
                false);
        }

        fabric_connection.close_start();
        cb_to_allgather_writer_obj.pop_front(1);
        // increment locally
        if constexpr (num_links == 1) {
            // We deduct the local increment from the target semaphore value as we don't need internal synchronization
            out_ready_sem.wait(out_ready_sem_wait_value - 1);
        } else {
            // if multiple links then we need to also ensure the local ones have completed by having them also
            // increment the semaphore and including them in the total
            out_ready_sem.up(noc_obj, out_ready_sem_noc0_x, out_ready_sem_noc0_y, 1);
            out_ready_sem.wait(out_ready_sem_wait_value);
        }

        // 4. global semaphore reset
        out_ready_sem.set(0);
        // Signal the other local cores that the semaphore has returned

        stats_set_sem.set(VALID);
        // num_dests counts the multicast bounding-box cells (loopback includes
        // self), not the worker count.
        stats_set_sem.set_multicast<NocOptions::MCAST_INCL_SRC>(
            noc_obj,
            mcast_dest_noc_start_x,
            mcast_dest_noc_start_y,
            mcast_dest_noc_end_x,
            mcast_dest_noc_end_y,
            num_mcast_dests);
        noc_obj.async_write_barrier();
        fabric_connection.close_finish();  // Includes a noc async write barrier
    }
#else
    // Wait for the signal that the stats semaphore was written in the all gather core
    stats_set_sem.wait(VALID);
#endif
    // Tell the compute kernel it is ok to proceed
    cb_signaling.reserve_back(1);
    cb_signaling.push_back(1);

    {
        const uint32_t gamma_tile_bytes = cb_gamma_obj.get_tile_size();
        const auto gamma = TensorAccessor(tensor::gamma);

        constexpr uint32_t bytes_in_faceline = FLOAT32_DTYPE_GAMMA ? 64 : 32;
        constexpr uint32_t bytes_in_two_facelines = bytes_in_faceline * 2;
        constexpr uint32_t mask_read_tile_offset_bytes = FLOAT32_DTYPE_GAMMA ? 1024 : 512;

        const UnicastEndpoint local_ep;
        cb_gamma_obj.reserve_back(block_w);
        for (uint32_t w = 0; w < block_w; w++) {
            uint32_t tile_id = gamma_tile_start_id + w;
            noc_obj.async_read(
                gamma,
                cb_gamma_obj,
                bytes_in_two_facelines,
                {.page_id = tile_id},
                {.offset_bytes = w * gamma_tile_bytes});
            noc_obj.async_read_barrier();  // might be faster to do two separate read instead of barrier.
            noc_obj.async_read(
                local_ep,
                cb_gamma_obj,
                bytes_in_faceline,
                {.noc_x = my_x[noc_obj.get_noc_id()],
                 .noc_y = my_y[noc_obj.get_noc_id()],
                 .addr = cb_gamma_obj.get_write_ptr() + (w * gamma_tile_bytes) + bytes_in_faceline},
                {.offset_bytes = (w * gamma_tile_bytes) + mask_read_tile_offset_bytes});
        }
        noc_obj.async_read_barrier();
        cb_gamma_obj.push_back(block_w);
    }

#ifndef SKIP_WRITE_BACK
    write_minimal_resharded_data<worker_core_stride_w_bytes, storage_core_stride_w_bytes>(
        noc_obj, cb_out_obj, TensorAccessor(tensor::output), num_segments_to_write_back, storage_core_start_offset);
#endif
}
