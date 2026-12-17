// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// NOTE: A Metal 2.0 fork of this kernel lives beside it, as
// welford_reader_mcast_sender_unary_gn_metal2.cpp. Ops ported to Metal 2.0 bind the fork; this file serves
// the consumers still on the legacy API. Until the last of them migrates and
// this file is retired, changes here likely belong in the fork too.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "welford_combine.h"
#include "noc_parameters.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "two_pass_read_stats.h"
#include "ckernel.h"
#include "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/gn_runtime_size_args.h"

void kernel_main() {
    constexpr std::uint32_t reduce_receiver_semaphore_id =
        get_named_compile_time_arg_val("reduce_receiver_semaphore_id");
    constexpr std::uint32_t reduce_sender_semaphore_id = get_named_compile_time_arg_val("reduce_sender_semaphore_id");

    constexpr std::uint32_t num_batch_group = get_named_compile_time_arg_val("num_batch_group");
    constexpr std::uint32_t num_batches = get_named_compile_time_arg_val("num_batches");
    constexpr std::uint32_t num_groups = num_batch_group / num_batches;

    constexpr std::uint32_t per_core_N = get_named_compile_time_arg_val("per_core_N");
    const std::uint32_t per_core_N_bytes = get_named_compile_time_arg_val("per_core_N_bytes");
    const std::uint32_t per_core_N_bytes_with_stride = get_named_compile_time_arg_val("per_core_N_bytes_with_stride");
    constexpr std::uint32_t tile_height = get_named_compile_time_arg_val("TILE_HEIGHT");
    constexpr std::uint32_t tile_width = get_named_compile_time_arg_val("TILE_WIDTH");
    constexpr std::uint32_t block_w = get_named_compile_time_arg_val("block_w");
    // These are numbers in absolute terms, on a per batch, per group, per core basis without tiling
    constexpr std::uint32_t num_channels_per_group = get_named_compile_time_arg_val("num_channels_per_group");

#ifdef GN_RUNTIME_SIZE_ARGS
    const std::uint32_t num_mcast_cores = get_common_arg_val<std::uint32_t>(gn_size_args::NUM_MCAST_CORES);
    const std::uint32_t base_rows = get_common_arg_val<std::uint32_t>(gn_size_args::BASE_ROWS);
    const std::uint32_t num_tall_cores = get_common_arg_val<std::uint32_t>(gn_size_args::NUM_TALL_CORES);
    // The sender is the first core of its group, so it holds one row more when
    // any core does.
    const std::uint32_t block_h = base_rows + (num_tall_cores > 0 ? 1 : 0);
    const std::uint32_t per_core_M = block_h;
    const std::uint32_t num_tiles_per_batch = block_h * get_arg_val<std::uint32_t>(4);
    constexpr std::uint32_t num_out_blocks = 1;
    const std::uint32_t num_rows_per_group = block_h * tile_height;
    const std::uint32_t pad_row_first_page = get_common_arg_val<std::uint32_t>(gn_size_args::PAD_ROW_FIRST_PAGE);
    const std::uint32_t pad_row_valid_rows = get_common_arg_val<std::uint32_t>(gn_size_args::PAD_ROW_VALID_ROWS);
    const float pad_stats_scale =
        __builtin_bit_cast(float, get_common_arg_val<std::uint32_t>(gn_size_args::PAD_STATS_SCALE));
    const float mesh_pad_stats_scale =
        __builtin_bit_cast(float, get_common_arg_val<std::uint32_t>(gn_size_args::MESH_PAD_STATS_SCALE));
#else
    constexpr std::uint32_t num_mcast_cores = get_named_compile_time_arg_val("num_cores_per_mcast_group");
    constexpr std::uint32_t per_core_M = get_named_compile_time_arg_val("per_core_M");
    constexpr std::uint32_t block_h = get_named_compile_time_arg_val("block_h");
    constexpr std::uint32_t num_tiles_per_batch = get_named_compile_time_arg_val("num_tiles_per_batch");
    constexpr std::uint32_t num_out_blocks = get_named_compile_time_arg_val("num_out_blocks");
    constexpr std::uint32_t num_rows_per_group = get_named_compile_time_arg_val("num_rows_per_group");
#endif

    constexpr auto src0_args = TensorAccessorArgs<0>();

#ifdef GN_DISTRIBUTED_AG
    // Fabric all-gather (cross-device Chan merge over cluster_axis). ring_size == 1 never sets
    // GN_DISTRIBUTED_AG, so the fused op's local path compiles this file's stock text verbatim.
    constexpr uint32_t ring_size = get_named_compile_time_arg_val("ring_size");
    constexpr uint32_t stick_bytes = get_named_compile_time_arg_val("stick_bytes");
    constexpr uint32_t num_chunks_per_device = get_named_compile_time_arg_val("num_chunks_per_device");
    constexpr uint32_t fwd_arrival_sem_id = get_named_compile_time_arg_val("fwd_arrival_sem_id");
    constexpr uint32_t go_sem_id = get_named_compile_time_arg_val("go_sem_id");
    constexpr uint32_t packet_cb_id = get_named_compile_time_arg_val("packet_cb_id");
    constexpr uint32_t stats_local_cb_id = get_named_compile_time_arg_val("stats_local_cb_id");
    constexpr uint32_t stats_gathered_cb_id = get_named_compile_time_arg_val("stats_gathered_cb_id");
    // Per-device element count per group, the per-subgroup COUNT_PER_VALUE for the cross-device
    // combine. num_rows_per_group is PER CORE, so scale by the mcast-group core
    // count. With GN_RUNTIME_SIZE_ARGS the cores' rows differ, so count the
    // column's rows instead.
#ifdef GN_RUNTIME_SIZE_ARGS
    const uint32_t count_per_device =
        num_channels_per_group * tile_height * (base_rows * num_mcast_cores + num_tall_cores);
#else
    constexpr uint32_t count_per_device = num_channels_per_group * num_rows_per_group * num_mcast_cores;
#endif
    // The gathered stats sticks are bf16 [mean, var] pairs; an fp32 stats CB would need a different
    // stick layout and stride. Fail the build rather than silently misread the gather.
    static_assert(
        get_named_compile_time_arg_val("stats_is_fp32") == 0,
        "GN_DISTRIBUTED_AG requires bf16 stats CBs (stats_is_fp32 == 0)");
    // Appended after src0's positional accessor block.
    constexpr auto stats_dram_args = TensorAccessorArgs<decltype(src0_args)::next_compile_time_args_offset()>();
#ifdef GN_DISTRIBUTED_AG_2D
    // A second exchange runs over the other mesh axis and carries the stats
    // already merged over the first. A second forwarder lands its sticks in
    // pages [ring_size, ring_size + second_ring_size).
#ifndef GN_RUNTIME_SIZE_ARGS
#error "GN_DISTRIBUTED_AG_2D requires GN_RUNTIME_SIZE_ARGS"
#endif
    constexpr uint32_t second_ring_size = get_named_compile_time_arg_val("second_ring_size");
    constexpr uint32_t second_arrival_sem_id = get_named_compile_time_arg_val("second_arrival_sem_id");
    constexpr uint32_t second_go_sem_id = get_named_compile_time_arg_val("second_go_sem_id");
#endif
#endif

    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_id = get_arg_val<uint32_t>(2);
    const uint32_t num_channels_tiles = get_arg_val<uint32_t>(4);

    const bool has_mcast_first_group = get_arg_val<std::uint32_t>(5) == 1;
    const bool has_mcast_last_group = get_arg_val<std::uint32_t>(6) == 1;

    // mid mcast group
    const auto mcast_dest_noc_start_x = get_arg_val<std::uint32_t>(7);
    const auto mcast_dest_noc_start_y = get_arg_val<std::uint32_t>(8);
    const auto mcast_dest_noc_end_x = get_arg_val<std::uint32_t>(9);
    const auto mcast_dest_noc_end_y = get_arg_val<std::uint32_t>(10);
    const auto num_mcast_cores_mid_group = get_arg_val<std::uint32_t>(11);

    // first mcast group
    std::uint32_t mcast_first_group_dest_noc_start_x = 0;
    std::uint32_t mcast_first_group_dest_noc_start_y = 0;
    std::uint32_t mcast_first_group_dest_noc_end_x = 0;
    std::uint32_t mcast_first_group_dest_noc_end_y = 0;
    // last mcast group
    std::uint32_t mcast_last_group_dest_noc_start_x = 0;
    std::uint32_t mcast_last_group_dest_noc_start_y = 0;
    std::uint32_t mcast_last_group_dest_noc_end_x = 0;
    std::uint32_t mcast_last_group_dest_noc_end_y = 0;

    tt_l1_ptr uint32_t* noc_coord_x;
    tt_l1_ptr uint32_t* noc_coord_y;
    uint32_t noc_arg_base;

    // number of cores in mcast groups
    std::uint32_t num_mcast_cores_first_group = 0;
    std::uint32_t num_mcast_cores_last_group = 0;

    // first and last group mcast coordinates passed directly in async_write_multicast calls below

    if (has_mcast_first_group and has_mcast_last_group) {
        mcast_first_group_dest_noc_start_x = get_arg_val<std::uint32_t>(12);
        mcast_first_group_dest_noc_start_y = get_arg_val<std::uint32_t>(13);
        mcast_first_group_dest_noc_end_x = get_arg_val<std::uint32_t>(14);
        mcast_first_group_dest_noc_end_y = get_arg_val<std::uint32_t>(15);
        num_mcast_cores_first_group = get_arg_val<std::uint32_t>(16);

        mcast_last_group_dest_noc_start_x = get_arg_val<std::uint32_t>(17);
        mcast_last_group_dest_noc_start_y = get_arg_val<std::uint32_t>(18);
        mcast_last_group_dest_noc_end_x = get_arg_val<std::uint32_t>(19);
        mcast_last_group_dest_noc_end_y = get_arg_val<std::uint32_t>(20);
        num_mcast_cores_last_group = get_arg_val<std::uint32_t>(21);

        noc_arg_base = 22;

    } else if (has_mcast_first_group and not has_mcast_last_group) {
        mcast_first_group_dest_noc_start_x = get_arg_val<std::uint32_t>(12);
        mcast_first_group_dest_noc_start_y = get_arg_val<std::uint32_t>(13);
        mcast_first_group_dest_noc_end_x = get_arg_val<std::uint32_t>(14);
        mcast_first_group_dest_noc_end_y = get_arg_val<std::uint32_t>(15);
        num_mcast_cores_first_group = get_arg_val<std::uint32_t>(16);

        noc_arg_base = 17;

    } else if (not has_mcast_first_group and has_mcast_last_group) {
        mcast_last_group_dest_noc_start_x = get_arg_val<std::uint32_t>(12);
        mcast_last_group_dest_noc_start_y = get_arg_val<std::uint32_t>(13);
        mcast_last_group_dest_noc_end_x = get_arg_val<std::uint32_t>(14);
        mcast_last_group_dest_noc_end_y = get_arg_val<std::uint32_t>(15);
        num_mcast_cores_last_group = get_arg_val<std::uint32_t>(16);

        noc_arg_base = 17;

    } else {
        noc_arg_base = 12;
    }

    noc_coord_x = reinterpret_cast<tt_l1_ptr uint32_t*>(get_arg_addr(static_cast<int>(noc_arg_base)));
    noc_coord_y = reinterpret_cast<tt_l1_ptr uint32_t*>(get_arg_addr(static_cast<int>(noc_arg_base + num_mcast_cores)));

    const bool has_mid_receivers = num_mcast_cores_mid_group != 0;
    const bool has_first_receivers = has_mcast_first_group && num_mcast_cores_first_group != 0;

    const Noc noc;
    Semaphore<> reduce_receiver_sem(reduce_receiver_semaphore_id);
    Semaphore<> reduce_sender_sem(reduce_sender_semaphore_id);
    reduce_sender_sem.set(VALID);

    constexpr std::uint32_t dfb_ex_partial_id = tt::CBIndex::c_8;
    constexpr std::uint32_t dfb_ex_global_id = tt::CBIndex::c_15;
    constexpr std::uint32_t dfb_in0_id = tt::CBIndex::c_0;
    constexpr std::uint32_t dfb_repack_id = tt::CBIndex::c_26;
    constexpr std::uint32_t dfb_repack_out_id = tt::CBIndex::c_31;
    constexpr std::uint32_t dfb_out0_id = tt::CBIndex::c_16;
    // Welford-fp32 alias for dfb_in0. Shares SRAM with dfb_in0 but has its own buffer index
    // configured with UnpackToDestFp32, plus its own read/write pointers.
    // The Welford section of compute reads the alias to get full fp32 into DEST, while later
    // FPU consumers read dfb_in0 directly. When welford_fp32_alias is false, cb_in0_welford_id
    // == cb_in0_id and the gated pushes below are skipped.
    constexpr std::uint32_t dfb_in0_welford_id = get_named_compile_time_arg_val("cb_in0_welford");
    constexpr bool welford_fp32_alias = get_named_compile_time_arg_val("welford_fp32_alias") != 0;
    // When set, stats CBs hold fp32; the Welford combine reads/writes them as float not bf16, and the cross-core stride
    // is in fp32 elements.
    constexpr bool stats_is_fp32 = get_named_compile_time_arg_val("stats_is_fp32") != 0;
    constexpr bool sfpu_two_pass_l1_replay = get_named_compile_time_arg_val("sfpu_two_pass_l1_replay") != 0;

    DataflowBuffer dfb_ex_partial(dfb_ex_partial_id);
    DataflowBuffer dfb_ex_global(dfb_ex_global_id);
    DataflowBuffer dfb_in0(dfb_in0_id);
    DataflowBuffer dfb_in0_welford(dfb_in0_welford_id);
    DataflowBuffer dfb_repack(dfb_repack_id);
    DataflowBuffer dfb_repack_out(dfb_repack_out_id);
    const DataflowBuffer dfb_out0(dfb_out0_id);

    constexpr std::uint32_t single_tile_size_bytes = get_tile_size(dfb_ex_partial_id);
    constexpr std::uint32_t src0_tile_bytes = get_tile_size(dfb_in0_id);

    constexpr uint32_t local_stride = 2;
    // Cross-core stats packed at NOC alignment; element stride = byte gap / element size.
    constexpr uint32_t stats_elem_size = stats_is_fp32 ? 4 : 2;
    constexpr uint32_t global_stride = NOC_L1_READ_ALIGNMENT_BYTES / stats_elem_size;

    // Combine overload picked by pointer type: const float* -> fp32 combine, volatile uint16_t* -> bf16.
    using stats_read_t = std::conditional_t<stats_is_fp32, const float, volatile uint16_t>;
    using stats_write_t = std::conditional_t<stats_is_fp32, float, uint16_t>;
    constexpr uint32_t single_row_size_bytes = single_tile_size_bytes / tile_height;
    constexpr uint32_t local_stride_per_group = local_stride * single_row_size_bytes;

    const auto src_a = TensorAccessor(src0_args, src_addr);

#ifdef GN_DISTRIBUTED_AG
    // ---- Fabric all-gather setup ----
    const uint32_t fabric_base = noc_arg_base + 2u * num_mcast_cores;
    const uint32_t stats_dram_addr = get_arg_val<uint32_t>(fabric_base + 0);
    const uint32_t fwd_x = get_arg_val<uint32_t>(fabric_base + 1);
    const uint32_t fwd_y = get_arg_val<uint32_t>(fabric_base + 2);
    const uint32_t my_slot = get_arg_val<uint32_t>(fabric_base + 3);
    const uint32_t my_forwarder_index = get_arg_val<uint32_t>(fabric_base + 4);
    DataflowBuffer dfb_packet(packet_cb_id);
    DataflowBuffer dfb_stats_local(stats_local_cb_id);
    DataflowBuffer dfb_stats_gathered(stats_gathered_cb_id);
    Semaphore<> fwd_arrival_sem(fwd_arrival_sem_id);
    Semaphore<> go_sem(go_sem_id);
    // The packet CB is created on the whole grid, so the forwarder's copy is at this same address.
    const uint32_t fwd_packet_buf_addr = dfb_packet.get_write_ptr();
    const auto stats_dram = TensorAccessor(stats_dram_args, stats_dram_addr);
#ifdef GN_DISTRIBUTED_AG_2D
    const uint32_t second_fwd_x = get_arg_val<uint32_t>(fabric_base + 5);
    const uint32_t second_fwd_y = get_arg_val<uint32_t>(fabric_base + 6);
    Semaphore<> second_fwd_arrival_sem(second_arrival_sem_id);
    Semaphore<> second_go_sem(second_go_sem_id);
#endif
#endif

#if defined(READER_REPACK) and defined(TILIZE_IN)
    std::uint32_t in0_l1_read_addr = dfb_in0.get_read_ptr();
    std::uint32_t src_addr_in0 = in0_l1_read_addr;
    UnicastEndpoint self_ep;
    for (std::uint32_t m = 0; m < per_core_M; ++m) {
        dfb_repack.reserve_back(per_core_N);
        std::uint32_t l1_write_addr_repack = dfb_repack.get_write_ptr();
        for (std::uint32_t i = 0; i < tile_height; ++i) {
            noc.async_read(
                self_ep,
                CoreLocalMem<std::uint32_t>(l1_write_addr_repack),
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

    const std::uint32_t out_block_h_normal = block_h / num_out_blocks;
    std::uint32_t num_out_blocks_padded = num_out_blocks;
    bool extra_out_block = false;
    std::uint32_t out_block_h_last = out_block_h_normal;
    if (block_h % num_out_blocks != 0) {
        extra_out_block = true;
        num_out_blocks_padded++;
        out_block_h_last = block_h % num_out_blocks;
    }

    std::uint32_t index_b_offset = 0;
#if (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)) && !defined(TILIZE_IN) && !defined(GN_DISTRIBUTED_AG)
    const std::uint32_t input_ring_end = dfb_in0.get_write_ptr() + dfb_in0.get_total_size_bytes();
#endif
    for (std::uint32_t b = 0; b < num_batches; ++b) {
        std::uint32_t mt_offset = 0;
        constexpr std::uint32_t num_stats_passes = sfpu_two_pass_l1_replay ? 1 : 2;
        for (std::uint32_t stats_pass = 0; stats_pass < num_stats_passes; ++stats_pass) {
            mt_offset = 0;
            for (std::uint32_t out_block_index = 0; out_block_index < num_out_blocks_padded; out_block_index++) {
                std::uint32_t out_block_h_actual;
                if (extra_out_block && (out_block_index == (num_out_blocks_padded - 1))) {
                    out_block_h_actual = out_block_h_last;
                } else {
                    out_block_h_actual = out_block_h_normal;
                }

#if !defined(READER_REPACK) or !defined(TILIZE_IN)
#if (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)) && !defined(TILIZE_IN) && !defined(GN_DISTRIBUTED_AG)
                if constexpr (!sfpu_two_pass_l1_replay) {
                    read_two_pass_stats_block<per_core_N, src0_tile_bytes, welford_fp32_alias>(
                        noc,
                        src_a,
                        dfb_in0,
                        dfb_in0_welford,
                        input_ring_end,
                        start_id + index_b_offset + mt_offset,
                        num_channels_tiles,
                        out_block_h_actual
#ifdef GN_RUNTIME_SIZE_ARGS
                        ,
                        pad_row_first_page,
                        pad_row_valid_rows
#endif
                    );
                    mt_offset += out_block_h_actual * num_channels_tiles;
                } else
#endif
                {
                    for (std::uint32_t mt = 0; mt < out_block_h_actual; ++mt) {
#ifdef GN_RUNTIME_SIZE_ARGS
                        const bool pad_row = start_id + index_b_offset + mt_offset >= pad_row_first_page &&
                                             pad_row_valid_rows < tile_height;
#endif
                        for (std::uint32_t nt = 0; nt < per_core_N; ++nt) {
                            dfb_in0.reserve_back(1);
                            const std::uint32_t l1_write_addr = dfb_in0.get_write_ptr();
                            noc.async_read(
                                src_a,
                                CoreLocalMem<std::uint32_t>(l1_write_addr),
                                src0_tile_bytes,
                                {.page_id = start_id + index_b_offset + mt_offset + nt},
                                {});
                            noc.async_read_barrier();
#ifdef GN_RUNTIME_SIZE_ARGS
                            // Only bfloat16 and float32 tiles are zeroed. The
                            // fused op uses bfloat16.
                            if constexpr (src0_tile_bytes == 32 * 32 * 2 || src0_tile_bytes == 32 * 32 * 4) {
                                if (pad_row) {
                                    zero_tile_rows_from<src0_tile_bytes / (32 * 32)>(l1_write_addr, pad_row_valid_rows);
                                }
                            }
#endif
                            dfb_in0.push_back(1);
                            if constexpr (welford_fp32_alias) {
                                dfb_in0_welford.reserve_back(1);
                                dfb_in0_welford.push_back(1);
                            }
                        }
                        mt_offset += num_channels_tiles;
                    }
                }
#endif
            }
        }

        dfb_ex_partial.wait_front(2);
        auto local_means_ptr = dfb_ex_partial.get_read_ptr();
        auto local_vars_ptr = local_means_ptr + single_tile_size_bytes;

        dfb_ex_global.reserve_back(2 * num_groups);
        const auto global_base_ptr = dfb_ex_global.get_write_ptr();
        auto global_means_ptr = global_base_ptr;
        auto global_vars_ptr = global_means_ptr + single_tile_size_bytes;

#ifdef GN_DISTRIBUTED_AG
        // Per-device stats stick (bf16 [mean, var] per group), staged for the fabric AG.
        dfb_stats_local.reserve_back(1);
        volatile tt_l1_ptr uint16_t* stick_u16 =
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dfb_stats_local.get_write_ptr());

        // Batched intra-device handshake: wait ONCE for every receiver to have published ALL of its
        // groups' partials (each receiver signals once, after its per-group loop). The mcast-back is
        // deferred to a single batched broadcast after the fabric exchange, so the per-group
        // signal/wait lock-step below (which would deadlock a single exchange) is batched here and
        // in the receiver. Sync granularity only: the arithmetic and the mcast'd bytes are identical.
        if (num_mcast_cores > 1) {
            reduce_receiver_sem.wait(num_mcast_cores - 1);
            reduce_receiver_sem.set(0);
        }
#endif

        for (uint32_t m = 0; m < num_groups; ++m) {
            // Read mean and variance arrays from dfb_ex_partial, then combine using Welford
            auto* p_local_means = reinterpret_cast<stats_read_t*>(local_means_ptr);
            auto* p_local_vars = reinterpret_cast<stats_read_t*>(local_vars_ptr);

#ifdef WELFORD_SFPU_LOCAL_COMBINE
            const auto local_result =
                make_welford_stats(p_local_means[0], p_local_vars[0], num_channels_per_group * num_rows_per_group);
#elif defined(GN_RUNTIME_SIZE_ARGS)
            static_assert(!stats_is_fp32, "GN_RUNTIME_SIZE_ARGS supports bf16 stats only");
            const auto local_result = combine_welford_stats<local_stride>(
                p_local_means, p_local_vars, tile_width, num_channels_per_group * num_rows_per_group / tile_width);
#else
            const auto local_result = combine_welford_stats<
                tile_width,
                num_channels_per_group * num_rows_per_group / tile_width,
                local_stride>(p_local_means, p_local_vars);
#endif

            // Write this to dfb_ex_global
            auto* p_global_means = reinterpret_cast<volatile stats_write_t*>(global_means_ptr);
            auto* p_global_vars = reinterpret_cast<volatile stats_write_t*>(global_vars_ptr);
            p_global_means[0] = local_result.mean;
            p_global_vars[0] = local_result.variance;

            if (num_mcast_cores > 1) {
#ifndef GN_DISTRIBUTED_AG
                // Wait until all other cores have signaled that their partial data is ready.
                // (GN_DISTRIBUTED_AG hoists this to a single batched wait before the loop.)
                reduce_receiver_sem.wait(num_mcast_cores - 1);
                reduce_receiver_sem.set(0);
#endif

                for (std::uint32_t i = 1; i < num_mcast_cores; ++i) {
                    const UnicastEndpoint remote_ep;
                    noc.async_read(
                        remote_ep,
                        CoreLocalMem<std::uint32_t>(global_means_ptr + (i * NOC_L1_READ_ALIGNMENT_BYTES)),
                        NOC_L1_READ_ALIGNMENT_BYTES,
                        {.noc_x = noc_coord_x[i], .noc_y = noc_coord_y[i], .addr = global_means_ptr},
                        {});
                    noc.async_read(
                        remote_ep,
                        CoreLocalMem<std::uint32_t>(global_vars_ptr + (i * NOC_L1_READ_ALIGNMENT_BYTES)),
                        NOC_L1_READ_ALIGNMENT_BYTES,
                        {.noc_x = noc_coord_x[i], .noc_y = noc_coord_y[i], .addr = global_vars_ptr},
                        {});
                }
                noc.async_read_barrier();
            }

            // Read dfb_ex_global through read-typed views; the writes below reuse the write-typed pointers (same L1
            // addresses).
            auto* p_global_means_read = reinterpret_cast<stats_read_t*>(global_means_ptr);
            auto* p_global_vars_read = reinterpret_cast<stats_read_t*>(global_vars_ptr);
#ifdef GN_RUNTIME_SIZE_ARGS
            // The group's cores are in the order of their tile rows; the first
            // num_tall_cores hold one row more than the others.
            auto global_result = combine_welford_stats_two_counts<global_stride>(
                p_global_means_read,
                p_global_vars_read,
                num_mcast_cores,
                num_tall_cores,
                num_channels_per_group * (base_rows + 1) * tile_height,
                num_channels_per_group * base_rows * tile_height);
            // The device's statistics so far include the zeroed padding rows.
            // Every device holds the same padded and logical extents, so the
            // cross-device merge below can use these corrected statistics with
            // equal weights.
            if (pad_row_valid_rows < tile_height) {
                global_result = unpad_welford_stats(global_result, pad_stats_scale);
            }
#ifndef GN_DISTRIBUTED_AG
            // Without a cross-device merge, these are already the group's
            // statistics over the mesh.
            if (mesh_pad_stats_scale > 1.0f) {
                global_result = unpad_welford_stats(global_result, mesh_pad_stats_scale);
            }
#endif
#else
            auto global_result =
                combine_welford_stats<num_mcast_cores, num_channels_per_group * num_rows_per_group, global_stride>(
                    p_global_means_read, p_global_vars_read);
#endif

            // Write this to dfb_ex_global
            p_global_means[0] = global_result.mean;
            p_global_vars[0] = global_result.variance;

#ifdef GN_DISTRIBUTED_AG
            // Stage the DEVICE-GLOBAL stat (post intra-device combine) for the fabric AG — not the
            // per-core local, so the cross-device Chan merge sees full per-device statistics.
            stick_u16[m * 2 + 0] = global_result.mean;
            stick_u16[m * 2 + 1] = global_result.variance;
            // A RISC-V store can retire before it lands in L1. load_blocking reads the mean and variance
            // back, which makes those stores land before the NoC write to the forwarder reads this stick.
            (void)ckernel::load_blocking(&stick_u16[m * 2]);
            (void)ckernel::load_blocking(&stick_u16[m * 2 + 1]);
#endif

#ifndef GN_DISTRIBUTED_AG
            // A RISC-V store can retire before it lands in L1. load_blocking reads the mean and variance
            // back, which makes those stores land before the NoC multicast reads this L1.
            (void)ckernel::load_blocking(p_global_means);
            (void)ckernel::load_blocking(p_global_vars);

            if (num_mcast_cores > 1) {
                // mcast to other cores
                const uint32_t global_means_offset = global_means_ptr - global_base_ptr;
                if (has_mid_receivers) {
                    noc.async_write_multicast(
                        CoreLocalMem<std::uint32_t>(global_means_ptr),
                        dfb_ex_global,
                        2 * single_tile_size_bytes,
                        num_mcast_cores_mid_group,
                        {},
                        {.noc_x_start = mcast_dest_noc_start_x,
                         .noc_y_start = mcast_dest_noc_start_y,
                         .noc_x_end = mcast_dest_noc_end_x,
                         .noc_y_end = mcast_dest_noc_end_y,
                         .offset_bytes = global_means_offset},
                        true);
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
                        CoreLocalMem<std::uint32_t>(global_means_ptr),
                        dfb_ex_global,
                        2 * single_tile_size_bytes,
                        num_mcast_cores_first_group,
                        {},
                        {.noc_x_start = mcast_first_group_dest_noc_start_x,
                         .noc_y_start = mcast_first_group_dest_noc_start_y,
                         .noc_x_end = mcast_first_group_dest_noc_end_x,
                         .noc_y_end = mcast_first_group_dest_noc_end_y,
                         .offset_bytes = global_means_offset},
                        true);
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
                        CoreLocalMem<std::uint32_t>(global_means_ptr),
                        dfb_ex_global,
                        2 * single_tile_size_bytes,
                        num_mcast_cores_last_group,
                        {},
                        {.noc_x_start = mcast_last_group_dest_noc_start_x,
                         .noc_y_start = mcast_last_group_dest_noc_start_y,
                         .noc_x_end = mcast_last_group_dest_noc_end_x,
                         .noc_y_end = mcast_last_group_dest_noc_end_y,
                         .offset_bytes = global_means_offset},
                        true);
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
            }
#endif

            local_means_ptr += local_stride_per_group;
            local_vars_ptr += local_stride_per_group;
            global_means_ptr += 2 * single_tile_size_bytes;
            global_vars_ptr += 2 * single_tile_size_bytes;
        }

#ifdef GN_DISTRIBUTED_AG
        // ---- Cross-device all-gather + Welford (Chan) merge over cluster_axis ----
        // dfb_ex_global holds this device's per-group DEVICE-GLOBAL (mean, var). Publish this
        // master's sub-stick, ring-gather every device's, and Chan-merge into the GLOBAL stat.

        // 1. Publish this master's sub-stick to the forwarder packet buffer + signal arrival.
        dfb_stats_local.push_back(1);
        dfb_stats_local.wait_front(1);
        UnicastEndpoint fwd_ep;
        noc.async_write(
            CoreLocalMem<uint32_t>(dfb_stats_local.get_read_ptr()),
            fwd_ep,
            stick_bytes,
            {},
            {.noc_x = fwd_x, .noc_y = fwd_y, .addr = fwd_packet_buf_addr + my_slot * stick_bytes});
        noc.async_write_barrier();
        fwd_arrival_sem.up(noc, fwd_x, fwd_y, 1);
        dfb_stats_local.pop_front(1);

        // 2. Wait for the ring gather to land in DRAM (forwarder increments our go-sem).
        go_sem.wait_min(1);
        go_sem.set(0);

        // 3. Read the ring_size sub-sticks (our slot) from DRAM into the gathered CB.
        dfb_stats_gathered.reserve_back(ring_size);
        const uint32_t gbase = dfb_stats_gathered.get_write_ptr();
        for (uint32_t d = 0; d < ring_size; d++) {
            const uint32_t page_idx = d * num_chunks_per_device + my_forwarder_index;
            noc.async_read(
                stats_dram,
                CoreLocalMem<uint32_t>(gbase + d * stick_bytes),
                stick_bytes,
                {.page_id = page_idx, .offset_bytes = my_slot * stick_bytes},
                {});
        }
        noc.async_read_barrier();
        dfb_stats_gathered.push_back(ring_size);

        // 4. Chan-merge the ring_size per-device stats per group; overwrite dfb_ex_global.
        dfb_stats_gathered.wait_front(ring_size);
        auto gathered_u16 = reinterpret_cast<volatile uint16_t*>(gbase);
        constexpr uint32_t stick_stride_u16 = stick_bytes / 2;  // uint16 elements per device stick
#ifdef GN_DISTRIBUTED_AG_2D
        // The merged stats also go into a new stick for the second exchange.
        dfb_stats_local.reserve_back(1);
        volatile tt_l1_ptr uint16_t* second_stick_u16 =
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dfb_stats_local.get_write_ptr());
#endif
        auto out_ptr = global_base_ptr;
        for (uint32_t m = 0; m < num_groups; ++m) {
#if defined(GN_RUNTIME_SIZE_ARGS) && !defined(GN_DISTRIBUTED_AG_2D)
            // The last merge: the statistics now cover the whole mesh. The
            // correction takes them before they are rounded to bfloat16.
            WelfordStats<std::uint16_t> merged;
            {
                const auto merged_fp32 = combine_welford_stats_fp32<stick_stride_u16>(
                    gathered_u16 + m * 2, gathered_u16 + m * 2 + 1, ring_size, count_per_device);
                merged = mesh_pad_stats_scale > 1.0f
                             ? unpad_welford_stats(merged_fp32, mesh_pad_stats_scale)
                             : make_welford_stats<std::uint16_t>(
                                   fp32_to_bf16_truncate(merged_fp32.mean),
                                   fp32_to_bf16_truncate(merged_fp32.variance),
                                   merged_fp32.count);
            }
#elif defined(GN_RUNTIME_SIZE_ARGS)
            auto merged = combine_welford_stats<stick_stride_u16>(
                gathered_u16 + m * 2, gathered_u16 + m * 2 + 1, ring_size, count_per_device);
#else
            auto merged = combine_welford_stats<ring_size, count_per_device, stick_stride_u16>(
                gathered_u16 + m * 2, gathered_u16 + m * 2 + 1);
#endif
            auto p_out_means = reinterpret_cast<volatile uint16_t*>(out_ptr);
            auto p_out_vars = reinterpret_cast<volatile uint16_t*>(out_ptr + single_tile_size_bytes);
            p_out_means[0] = merged.mean;
            p_out_vars[0] = merged.variance;
            // A RISC-V store can retire before it lands in L1. load_blocking reads the mean and variance
            // back, which makes those stores land before the multicast reads this L1.
            (void)ckernel::load_blocking(p_out_means);
            (void)ckernel::load_blocking(p_out_vars);
#ifdef GN_DISTRIBUTED_AG_2D
            second_stick_u16[m * 2 + 0] = merged.mean;
            second_stick_u16[m * 2 + 1] = merged.variance;
            // Same for the second stick, before the NoC write to the second forwarder reads it.
            (void)ckernel::load_blocking(&second_stick_u16[m * 2]);
            (void)ckernel::load_blocking(&second_stick_u16[m * 2 + 1]);
#endif
            out_ptr += 2 * single_tile_size_bytes;
        }
        dfb_stats_gathered.pop_front(ring_size);

#ifdef GN_DISTRIBUTED_AG_2D
        // 5. Repeat the exchange over the second mesh axis with the stats
        //    merged over the first. Publish to the second forwarder, wait for
        //    its
        //    gather, read second_ring_size sticks from pages [ring_size,
        //    ring_size + second_ring_size) and merge them into dfb_ex_global.
        //    Each of those sticks covers ring_size devices.
        dfb_stats_local.push_back(1);
        dfb_stats_local.wait_front(1);
        noc.async_write(
            CoreLocalMem<uint32_t>(dfb_stats_local.get_read_ptr()),
            fwd_ep,
            stick_bytes,
            {},
            // The second forwarder is another core with its own copy of the
            // same packet CB.
            {.noc_x = second_fwd_x, .noc_y = second_fwd_y, .addr = fwd_packet_buf_addr + my_slot * stick_bytes});
        noc.async_write_barrier();
        second_fwd_arrival_sem.up(noc, second_fwd_x, second_fwd_y, 1);
        dfb_stats_local.pop_front(1);

        second_go_sem.wait_min(1);
        second_go_sem.set(0);

        dfb_stats_gathered.reserve_back(second_ring_size);
        const uint32_t second_gbase = dfb_stats_gathered.get_write_ptr();
        for (uint32_t d = 0; d < second_ring_size; d++) {
            const uint32_t page_idx = (ring_size + d) * num_chunks_per_device + my_forwarder_index;
            noc.async_read(
                stats_dram,
                CoreLocalMem<uint32_t>(second_gbase + d * stick_bytes),
                stick_bytes,
                {.page_id = page_idx, .offset_bytes = my_slot * stick_bytes},
                {});
        }
        noc.async_read_barrier();
        dfb_stats_gathered.push_back(second_ring_size);

        dfb_stats_gathered.wait_front(second_ring_size);
        auto second_gathered_u16 = reinterpret_cast<volatile uint16_t*>(second_gbase);
        out_ptr = global_base_ptr;
        for (uint32_t m = 0; m < num_groups; ++m) {
            // The last merge: the statistics now cover the whole mesh. The
            // correction takes them before they are rounded to bfloat16.
            const auto merged_fp32 = combine_welford_stats_fp32<stick_stride_u16>(
                second_gathered_u16 + m * 2,
                second_gathered_u16 + m * 2 + 1,
                second_ring_size,
                count_per_device * ring_size);
            const auto merged = mesh_pad_stats_scale > 1.0f
                                    ? unpad_welford_stats(merged_fp32, mesh_pad_stats_scale)
                                    : make_welford_stats<std::uint16_t>(
                                          fp32_to_bf16_truncate(merged_fp32.mean),
                                          fp32_to_bf16_truncate(merged_fp32.variance),
                                          merged_fp32.count);
            auto p_out_means = reinterpret_cast<volatile uint16_t*>(out_ptr);
            auto p_out_vars = reinterpret_cast<volatile uint16_t*>(out_ptr + single_tile_size_bytes);
            p_out_means[0] = merged.mean;
            p_out_vars[0] = merged.variance;
            // A RISC-V store can retire before it lands in L1. load_blocking reads the mean and variance
            // back, which makes those stores land before the multicast reads this L1.
            (void)ckernel::load_blocking(p_out_means);
            (void)ckernel::load_blocking(p_out_vars);
            out_ptr += 2 * single_tile_size_bytes;
        }
        dfb_stats_gathered.pop_front(second_ring_size);
#endif

        // Batched mcast-back: broadcast the whole dfb_ex_global region (the GLOBAL stat for every
        // group) to the receiver cores in one shot, then release them with one semaphore multicast.
        if (num_mcast_cores > 1) {
            constexpr uint32_t mcast_bytes = 2 * num_groups * single_tile_size_bytes;
            noc.async_write_multicast(
                CoreLocalMem<uint32_t>(global_base_ptr),
                dfb_ex_global,
                mcast_bytes,
                num_mcast_cores_mid_group,
                {},
                {.noc_x_start = mcast_dest_noc_start_x,
                 .noc_y_start = mcast_dest_noc_start_y,
                 .noc_x_end = mcast_dest_noc_end_x,
                 .noc_y_end = mcast_dest_noc_end_y},
                true);
            reduce_sender_sem.set_multicast(
                noc,
                mcast_dest_noc_start_x,
                mcast_dest_noc_start_y,
                mcast_dest_noc_end_x,
                mcast_dest_noc_end_y,
                num_mcast_cores_mid_group,
                false);

            if (has_mcast_first_group) {
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(global_base_ptr),
                    dfb_ex_global,
                    mcast_bytes,
                    num_mcast_cores_first_group,
                    {},
                    {.noc_x_start = mcast_first_group_dest_noc_start_x,
                     .noc_y_start = mcast_first_group_dest_noc_start_y,
                     .noc_x_end = mcast_first_group_dest_noc_end_x,
                     .noc_y_end = mcast_first_group_dest_noc_end_y},
                    true);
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
                    CoreLocalMem<uint32_t>(global_base_ptr),
                    dfb_ex_global,
                    mcast_bytes,
                    num_mcast_cores_last_group,
                    {},
                    {.noc_x_start = mcast_last_group_dest_noc_start_x,
                     .noc_y_start = mcast_last_group_dest_noc_start_y,
                     .noc_x_end = mcast_last_group_dest_noc_end_x,
                     .noc_y_end = mcast_last_group_dest_noc_end_y},
                    true);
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
        }
#endif

        dfb_ex_partial.pop_front(2);
        dfb_ex_global.push_back(2 * num_groups);

        if constexpr (!sfpu_two_pass_l1_replay) {
            mt_offset = 0;
            for (std::uint32_t out_block_index = 0; out_block_index < num_out_blocks_padded; out_block_index++) {
                std::uint32_t out_block_h_actual;
                if (extra_out_block && (out_block_index == (num_out_blocks_padded - 1))) {
                    out_block_h_actual = out_block_h_last;
                } else {
                    out_block_h_actual = out_block_h_normal;
                }
#if !defined(READER_REPACK) or !defined(TILIZE_IN)
                for (std::uint32_t mt = 0; mt < out_block_h_actual; ++mt) {
                    for (std::uint32_t nt = 0; nt < per_core_N; ++nt) {
                        dfb_in0.reserve_back(1);
                        const std::uint32_t l1_write_addr = dfb_in0.get_write_ptr();
                        noc.async_read(
                            src_a,
                            CoreLocalMem<std::uint32_t>(l1_write_addr),
                            src0_tile_bytes,
                            {.page_id = start_id + index_b_offset + mt_offset + nt},
                            {});
                        noc.async_read_barrier();
                        dfb_in0.push_back(1);
                        if constexpr (welford_fp32_alias) {
                            // Mirror the dfb_in0 push on the alias. They share SRAM (multi-buffer-index
                            // alias) so the noc.async_read above already filled both views; this is
                            // purely bookkeeping so compute's welford section can wait_front
                            // on dfb_in0_welford independently of dfb_in0.
                            dfb_in0_welford.reserve_back(1);
                            dfb_in0_welford.push_back(1);
                        }
                    }
                    mt_offset += num_channels_tiles;
                }
#endif
            }
        }
        index_b_offset += num_tiles_per_batch;
    }

#if defined(READER_REPACK) and defined(UNTILIZE_OUT)
    std::uint32_t l1_write_addr_repack = dfb_out0.get_write_ptr();
    for (std::uint32_t m = 0; m < per_core_M; ++m) {
        dfb_repack_out.wait_front(per_core_N);
        std::uint32_t in0_l1_read_addr = dfb_repack_out.get_read_ptr();
        std::uint32_t src_addr_in0 = in0_l1_read_addr;
        UnicastEndpoint self_ep;
        for (std::uint32_t i = 0; i < tile_height; ++i) {
            noc.async_read(
                self_ep,
                CoreLocalMem<std::uint32_t>(l1_write_addr_repack),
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
}
