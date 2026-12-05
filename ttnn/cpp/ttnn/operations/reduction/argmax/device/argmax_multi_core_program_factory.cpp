// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "argmax_device_operation.hpp"
#include "ttnn/operations/reduction/reduce_op_validation.hpp"

#include <algorithm>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>

#include <cmath>
#include <utility>

namespace ttnn::prim {

using namespace tt::tt_metal;

/**
 * @brief Distributes work across cores for argmax reduction operations
 *
 * If a sub_core_grids is provided, it will be used to distribute the work evenly across the cores.
 * Otherwise, we distribute to maximum of two core groups, with each core group getting a minimum of
 * `min_red_dim_units_per_core` elements to process, except where the reduction dim runs out.
 * @param device The mesh device
 * @param red_dim_units Total units in the reduction dimension
 * @param min_red_dim_units_per_core Minimum units per core (for alignment)
 * @param sub_core_grids Optional core grid specification
 * @return Tuple containing distribution parameters:
 *         - all_cores: CoreRangeSet of all cores
 *         - cores0: First group of cores
 *         - cores1: Second group of cores (if any)
 *         - red_dim_units0: Nominal per-core units for the first group: the offset stride and CB page size.
 *           The units a core actually processes are clamped against what is left (see units_for_core).
 *         - red_dim_units1: Same, for the second group
 */
static inline std::tuple<CoreRangeSet, CoreRangeSet, CoreRangeSet, uint32_t, uint32_t> distribute_work_to_cores(
    const tt::tt_metal::distributed::MeshDevice& device,
    const uint32_t red_dim_units,
    const uint32_t min_red_dim_units_per_core,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    CoreRangeSet all_cores, cores0, cores1;
    uint32_t red_dim_units0 = 0, red_dim_units1 = 0;

    if (sub_core_grids.has_value()) {
        all_cores = sub_core_grids.value();
        // If there are two core groups, assign to cores0 and cores1
        // Otherwise, assign to cores0
        // Ensure red_dim is divided in blocks of min_red_dim_units_per_core
        const uint32_t total_blocks = tt::div_up(red_dim_units, min_red_dim_units_per_core);

        if (all_cores.size() == 2) {
            cores0 = CoreRangeSet(all_cores.ranges().at(0));
            cores1 = CoreRangeSet(all_cores.ranges().at(1));

            // Ensure red_dim is divided in blocks of min_red_dim_units_per_core, equally to all cores
            const uint32_t total_cores = cores0.num_cores() + cores1.num_cores();
            const uint32_t blocks_per_core = tt::div_up(total_blocks, total_cores);

            red_dim_units0 = blocks_per_core * min_red_dim_units_per_core;
            red_dim_units1 = blocks_per_core * min_red_dim_units_per_core;
        } else {
            // If there is only one core group, assign to cores0, keep cores1 empty
            cores0 = all_cores;
            cores1 = CoreRangeSet();

            const auto total_cores = cores0.num_cores();
            const uint32_t blocks_per_core = tt::div_up(total_blocks, total_cores);

            red_dim_units0 = blocks_per_core * min_red_dim_units_per_core;
            red_dim_units1 = 0;
        }
    } else {
        // We pick as many cores as possible, but each core will read a multiple of min_red_dim_units_per_core
        const auto core_grid = device.compute_with_storage_grid_size();
        uint32_t num_total_cores;
        std::tie(num_total_cores, all_cores, cores0, cores1, red_dim_units0, red_dim_units1) =
            tt::tt_metal::split_work_to_cores(core_grid, tt::div_up(red_dim_units, min_red_dim_units_per_core));
        red_dim_units0 *= min_red_dim_units_per_core;
        red_dim_units1 *= min_red_dim_units_per_core;
    }

    return {all_cores, cores0, cores1, red_dim_units0, red_dim_units1};
}

/*
 * Design of argmax_multi_core:
 *
 * The argmax operation is split across multiple cores to handle large tensors efficiently.
 * Each core processes a portion of the reduction dimension, finding local maxima and their indices.
 *
 * Dataflow Buffers (DFBs):
 * 1. Input DFB:
 *    - Size depends on input tensor shape and number of cores
 *    - Used for reading input tensor data
 *
 * 2. Worker Output DFB (indices):
 *    - Size depends on final output shape and number of worker cores
 *    - Used by worker cores to store local maxima indices
 *
 * 3. Worker Output DFB (values):
 *    - Size depends on final output shape and number of worker cores
 *    - Used by worker cores to store local maxima values
 *
 * 4. Final Output DFB:
 *    - Size depends on final output tensor shape
 *    - Used only by reduce core to write final global argmax results
 *
 * Core Roles:
 * 1. Worker Cores:
 *    - Process assigned portion of reduction dimension
 *    - Find local maxima and their indices
 *    - Write results to output DFB
 *
 * 2. Reduce Core:
 *    - Collects results from all worker cores
 *    - Performs final reduction to find global maxima
 *    - Writes final results to DRAM
 *
 * Semaphore Usage:
 * 1. Semaphore 1 (start):
 *    - Controls output buffer availability for writing results
 *    - Worker cores wait before writing results
 *    - Set by reduce core (multicast)
 *
 * 2. Semaphore 2 (done):
 *    - Controls output buffer availability for reading results
 *    - Worker cores signal completion (increment)
 *    - Reduce core waits for all workers
 *
 * Multicast Design:
 *
 * 1. Core Groups:
 *    - Cores are split into two groups (cores0 and cores1) for balanced workload
 *    - Each group handles a different portion of the reduction dimension
 *    - cores0 handles red_dim_units0 elements
 *    - cores1 handles red_dim_units1 elements
 *    - Each core gets a minimum of `min_red_dim_units_per_core` elements, except where the reduction dim runs out
 *
 * 2. Core Layout:
 *    - Cores are arranged in a grid pattern
 *    - Example for 4x4 grid:
 *
 *      +---+---+---+---+
 *      |R0 |W1 |W2 |W3 |
 *      +---+---+---+---+
 *      |W4 |W5 |W6 |W7 |
 *      +---+---+---+---+
 *      |W8 |W9 |W10|W11|
 *      +---+---+---+---+
 *      |W12|W13|W14|W15|
 *      +---+---+---+---+
 *
 *    Where R0 is reduce core, W* are worker cores
 *    There may be two grids (based on the number of cores)
 *
 *    Refer to the kernel code for info on compile time args and runtime args
 */
ttnn::device_operation::ProgramArtifacts ArgMaxMultiCoreProgramFactory::create_program_artifacts(
    const ArgmaxParams& operation_attributes, const ArgmaxInputs& tensor_args, Tensor& tensor_return_value) {
    const auto& input = tensor_args.input.mesh_tensor();
    const auto& output = tensor_return_value.mesh_tensor();
    const auto& dim = operation_attributes.dim;
    const bool keepdim = operation_attributes.keepdim;
    const auto& sub_core_grids = operation_attributes.sub_core_grids;
    const auto& enable_secondary_dm = operation_attributes.enable_secondary_dm;

    // Resource names. Declared function-locally: both argmax factories share a unity-build
    // translation unit, and namespace-scope `const` objects would collide by name there.
    const KernelSpecName READER0{"reader0"};
    const KernelSpecName READER1{"reader1"};
    const KernelSpecName READER0_SECONDARY{"reader0_secondary"};
    const KernelSpecName READER1_SECONDARY{"reader1_secondary"};
    const DFBSpecName SRC0{"src0"};
    const DFBSpecName SRC1{"src1"};
    const DFBSpecName DST{"dst"};
    const DFBSpecName RED_IDXS{"red_idxs"};
    const DFBSpecName RED_VALS{"red_vals"};
    const SemaphoreSpecName START{"start"};
    const SemaphoreSpecName DONE{"done"};
    const SemaphoreSpecName PARTIAL_READY{"partial_ready"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    const auto input_dfb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());
    const auto input_unit_size = input.element_size();
    auto output_dfb_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    const auto output_unit_size = output.element_size();

    const auto& input_shape = input.padded_shape();
    const auto rank = input_shape.size();
    const bool reduce_all = not dim.has_value();

    // Last dimension in input i.e. reduction dimension
    const auto red_dim_units = input_shape[rank - 1];

    // Last dimension in output i.e. the dim left after reduction
    const auto output_last_dim = reduce_all or keepdim or (rank < 2) ? 1 : input_shape[rank - 2];

    const tt::tt_metal::distributed::MeshDevice& device = output.device();

    // The argmax output (and the intermediate index DFB) is raw 4-byte index storage. Quasar validates
    // DFB data formats against the arch and rejects UInt32 (it supports Int32 / RawUInt32), so map the
    // index DFB format to the byte-identical RawUInt32 there. The output *tensor* dtype is unchanged
    // (still UINT32) -- this only affects the DFB's declared data format, not the bytes written/read.
    if (device.arch() == tt::ARCH::QUASAR && output_dfb_data_format == tt::DataFormat::UInt32) {
        output_dfb_data_format = tt::DataFormat::RawUInt32;
    }

    const auto src_is_dram = input.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM;

    // NOC transactions need to be aligned.
    // So, for bfloat16 dtype, we need at least 16/32 units per core (depending on alignment) to avoid unaligned
    // accesses.
    const auto props = tt::tt_metal::experimental::get_device_properties(device);
    const auto alignment = src_is_dram ? props.dram_alignment() : props.node_local_mem_alignment();
    const auto min_red_dim_units_per_core = alignment / sizeof(bfloat16);

    // More cores shrink the scan but grow the serial merge, so cap near sqrt(scan_units)/2, rounded up to a pow2.
    // enable_secondary_dm == false opts out entirely, which also skips the core-count rule below.
    const bool split_supported = (not reduce_all) && (output_last_dim >= 2);
    // An explicit request is never silently dropped.
    TT_FATAL(
        split_supported || (enable_secondary_dm != true),
        "enable_secondary_dm needs at least two output rows; reduce_all, keepdim=True and rank < 2 leave one");
    const bool split_eligible = split_supported && (enable_secondary_dm != false);
    auto effective_core_grids = sub_core_grids;
    if (split_eligible && not sub_core_grids.has_value()) {
        const auto grid = device.compute_with_storage_grid_size();
        const uint32_t max_cores =
            std::min<uint32_t>(tt::div_up(red_dim_units, min_red_dim_units_per_core), grid.x * grid.y);
        // The scan is bandwidth bound, so count bytes; the constant was calibrated on 2-byte elements.
        const auto scan_units = red_dim_units * input_unit_size / sizeof(bfloat16);
        const auto target = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(scan_units)) / 2.0));
        uint32_t target_cores = 1;
        while (target_cores < target && target_cores < max_cores) {
            target_cores *= 2;
        }
        if (target_cores < max_cores) {
            effective_core_grids = tt::tt_metal::num_cores_to_corerangeset(target_cores, grid, /*row_wise=*/true);
        }
    }

    const uint32_t dfb_alignment = device.allocator()->get_alignment(tt::tt_metal::BufferType::DRAM);
    const auto dfb_alloc_size = [dfb_alignment](uint64_t n) {
        return tt::align(n, static_cast<uint64_t>(dfb_alignment));
    };
    const auto lowest_occupied_l1 = device.lowest_occupied_compute_l1_address();
    const uint64_t dfb_region_end =
        lowest_occupied_l1.has_value() ? lowest_occupied_l1.value() : device.l1_size_per_core();
    const uint64_t dfb_region_base = device.allocator()->get_base_allocator_addr(HalMemType::L1);
    const uint64_t l1_available = dfb_region_end > dfb_region_base ? dfb_region_end - dfb_region_base : 0;

    // Every core keeps an index and a value for each output row until the merge, so with many rows use
    // fewer cores until the buffers fit.
    if (not sub_core_grids.has_value()) {
        const auto grid = device.compute_with_storage_grid_size();
        const uint32_t red_dim_blocks = tt::div_up(red_dim_units, min_red_dim_units_per_core);
        const auto l1_needed = [&](uint32_t num_cores) {
            const uint32_t src_units = tt::div_up(red_dim_blocks, num_cores) * min_red_dim_units_per_core;
            const uint32_t row_bytes = round_up_to_mul32(output_last_dim * output_unit_size);
            return dfb_alloc_size(round_up_to_mul32(src_units * input_unit_size)) + dfb_alloc_size(row_bytes) +
                   dfb_alloc_size(uint64_t{row_bytes} * num_cores) +
                   dfb_alloc_size(uint64_t{round_up_to_mul32(output_last_dim * input_unit_size)} * num_cores);
        };
        const uint32_t planned_cores = effective_core_grids.has_value()
                                           ? effective_core_grids->num_cores()
                                           : std::min<uint32_t>(red_dim_blocks, grid.x * grid.y);
        uint32_t num_cores = planned_cores;
        while (num_cores > 1 && l1_needed(num_cores) > l1_available) {
            num_cores /= 2;
        }
        if (num_cores < planned_cores) {
            effective_core_grids = tt::tt_metal::num_cores_to_corerangeset(num_cores, grid, /*row_wise=*/true);
        }
    }

    // Distribute work to cores
    auto [all_cores, cores0, cores1, red_dim_units0, red_dim_units1] =
        distribute_work_to_cores(device, red_dim_units, min_red_dim_units_per_core, effective_core_grids);

    const uint32_t num_cores0 = cores0.num_cores();
    const uint32_t num_cores1 = cores1.num_cores();
    const uint32_t num_total_cores = num_cores0 + num_cores1;

    TT_FATAL(num_total_cores > 0, "Argmax multicore requires at least one worker core");
    validate_reduce_op_program_grid(
        "Argmax multicore",
        all_cores,
        device.compute_with_storage_grid_size(),
        sub_core_grids.has_value() ? &sub_core_grids.value() : nullptr,
        true,
        {});

    // Page sizes for input and output tensors based on the ROW_MAJOR layout
    const auto src_page_size = tt::round_up(red_dim_units * input_unit_size, 32u);
    const auto dst_page_size = tt::round_up(output_last_dim * output_unit_size, 32u);

    // DFBs are declared in the order the pre-Metal-2.0 factory declared its circular buffers. The
    // allocator walks this list in order and gives each DFB one L1 address across every node it
    // spans, so preserving the order preserves the resulting addresses.
    const auto inner_dim_units = output_last_dim;
    const auto out_idxs_page_size = tt::round_up(output_last_dim * output_unit_size, 32u) * num_total_cores;
    const auto out_vals_page_size = tt::round_up(output_last_dim * input_unit_size, 32u) * num_total_cores;
    const auto src_dfb_entry_size0 = tt::round_up(red_dim_units0 * input_unit_size, 32u);
    const auto src_dfb_entry_size1 = num_cores1 > 0 ? tt::round_up(red_dim_units1 * input_unit_size, 32u) : 0u;

    // Only src is duplicated. Charge it against the region the DFBs actually get, with each one
    // rounded to the DRAM alignment.
    const uint64_t shared_dfb_bytes =
        dfb_alloc_size(dst_page_size) + dfb_alloc_size(out_idxs_page_size) + dfb_alloc_size(out_vals_page_size);
    // A core belongs to one src group, so charge the larger.
    const uint64_t dual_src_dfb_bytes =
        std::max(dfb_alloc_size(2ull * src_dfb_entry_size0), dfb_alloc_size(2ull * src_dfb_entry_size1));

    // Split the inner (j) loop across both DM processors; reduce_all is excluded, it needs a merge not a partition.
    const bool l1_fits_secondary_dm = (dual_src_dfb_bytes + shared_dfb_bytes) <= l1_available;
    if (enable_secondary_dm == true) {
        // Explicitly requested, so not fitting L1 is an error rather than a silent fallback.
        TT_FATAL(
            l1_fits_secondary_dm,
            "enable_secondary_dm was requested but the dataflow buffers need {} B of the {} B available in L1",
            dual_src_dfb_bytes + shared_dfb_bytes,
            l1_available);
    }
    const bool use_secondary_dm = split_eligible && l1_fits_secondary_dm;
    const uint32_t src_dfb_copies = use_secondary_dm ? 2 : 1;

    // Even split, biased to the secondary when odd. Shared by a whole core group, so it cannot be
    // tuned per core.
    const uint32_t primary_j_end = use_secondary_dm ? (inner_dim_units / 2) : inner_dim_units;

    Group<DataflowBufferSpec> dataflow_buffers;

    // Input DFB to read reduction dim worth of data at once (split across all cores). The two core
    // groups get different per-core block counts, so group 1 needs its own (differently sized) DFB.
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SRC0,
        .entry_size = src_dfb_copies * src_dfb_entry_size0,
        .num_entries = 1,
        .data_format_metadata = input_dfb_data_format,
    });

    // We only create the second input DFB if there are some cores assigned to the second group
    if (num_cores1 > 0) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = SRC1,
            .entry_size = src_dfb_copies * src_dfb_entry_size1,
            .num_entries = 1,
            .data_format_metadata = input_dfb_data_format,
        });
    }

    // Create output DFB based on the output shape's last dimension
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = DST,
        .entry_size = dst_page_size,
        .num_entries = 1,
        .data_format_metadata = output_dfb_data_format,
    });

    // Create intermediate DFB for indices based on number of cores and output shape's last dimension
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = RED_IDXS,
        .entry_size = out_idxs_page_size,
        .num_entries = 1,
        .data_format_metadata = output_dfb_data_format,
    });

    // Create intermediate DFB for values based on number of cores and output shape's last dimension
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = RED_VALS,
        .entry_size = out_vals_page_size,
        .num_entries = 1,
        .data_format_metadata = input_dfb_data_format,
    });

    const auto outer_dim_units = input.logical_volume() / inner_dim_units / red_dim_units;

    // Get physical coordinates of the reduce core that collates the intermediate outputs
    const uint32_t reduce_core_id = 0;  // We can do perf optimization by tuning this in the future
    const auto cores = corerange_to_cores(all_cores, num_total_cores, true);
    const auto reduce_core = device.worker_core_from_logical_core(cores.at(reduce_core_id));

    // Get first and last core's coordinates for the at max two groups of cores in all_cores
    const auto group0 = all_cores.ranges().at(0);
    const auto group1 = all_cores.size() > 1 ? all_cores.ranges().at(1) : CoreRange(CoreCoord(0, 0), CoreCoord(0, 0));

    const auto start_core0 = device.worker_core_from_logical_core(group0.start_coord);
    const auto end_core0 = device.worker_core_from_logical_core(group0.end_coord);
    const auto start_core1 = device.worker_core_from_logical_core(group1.start_coord);
    const auto end_core1 = device.worker_core_from_logical_core(group1.end_coord);

    const auto num_cores_range0 = group0.size();
    const auto num_cores_range1 = all_cores.size() > 1 ? group1.size() : 0;

    // Two semaphores for synchronization (cores -> reducer core) and (reducer core -> cores).
    // Semaphores are zero-initialized, which is the initial value the kernel handshake assumes.
    SemaphoreSpec start_sem{.unique_id = START, .target_nodes = all_cores};
    SemaphoreSpec done_sem{.unique_id = DONE, .target_nodes = all_cores};
    // Secondary -> primary handoff, local to one core.
    SemaphoreSpec partial_ready_sem{.unique_id = PARTIAL_READY, .target_nodes = all_cores};

    // Clamp each slice to the units left
    const auto units_for_core = [red_dim_units](const uint32_t red_dim_offset, const uint32_t units_per_core) {
        return red_dim_offset >= red_dim_units ? 0u : std::min(units_per_core, red_dim_units - red_dim_offset);
    };

    // Common compile time args for all cores.
    // Names are the reader kernel's own variable names; refer to the kernel code for what each means.
    //
    // start_core_*/end_core_* carry the multicast rectangle corners. WH/BH NOC1 addresses a multicast
    // rectangle end-corner-first, so the "start" arg gets the group's *end* coord and the "end" arg its
    // *start* (the deliberate swap). Quasar is single-NOC / non-torus: a descending [max..min] rectangle
    // degenerates and the multicast SENDER blocks forever (waypoint NMLW) — so normalize to ascending
    // [min..max] there (porting recipe §11; same class as the fused-conv / craq-sim mcast-corner fixes).
    // Only matters when num_cores > 1 (the kernel guards the mcast on that), which is exactly the case
    // that hung argmax on the emulator while the single-core path passed.
    const bool mcast_ascending = device.arch() == tt::ARCH::QUASAR;
    const uint32_t s0x = static_cast<uint32_t>(start_core0.x), e0x = static_cast<uint32_t>(end_core0.x);
    const uint32_t s0y = static_cast<uint32_t>(start_core0.y), e0y = static_cast<uint32_t>(end_core0.y);
    const uint32_t s1x = static_cast<uint32_t>(start_core1.x), e1x = static_cast<uint32_t>(end_core1.x);
    const uint32_t s1y = static_cast<uint32_t>(start_core1.y), e1y = static_cast<uint32_t>(end_core1.y);
    const KernelSpec::CompileTimeArgs reader_compile_args = {
        // The reader sizes its transfers from the src_read_size runtime argument, so it never reads
        // src_page_size. Emitted anyway, unchanged from the pre-Metal-2.0 argument list.
        {"src_page_size", src_page_size},
        {"dst_page_size", dst_page_size},
        {"red_idx_size_per_core", out_idxs_page_size / num_total_cores},
        {"red_val_size_per_core", out_vals_page_size / num_total_cores},
        {"outer_dim_units", outer_dim_units},
        {"inner_dim_units", inner_dim_units},
        {"red_dim_units", red_dim_units},
        {"reduce_all", static_cast<uint32_t>(reduce_all)},
        {"num_cores", num_total_cores},
        {"reduce_core_id", reduce_core_id},
        {"reduce_core_x", static_cast<uint32_t>(reduce_core.x)},
        {"reduce_core_y", static_cast<uint32_t>(reduce_core.y)},
        {"start_core_x0", mcast_ascending ? std::min(s0x, e0x) : e0x},
        {"start_core_y0", mcast_ascending ? std::min(s0y, e0y) : e0y},
        {"end_core_x0", mcast_ascending ? std::max(s0x, e0x) : s0x},
        {"end_core_y0", mcast_ascending ? std::max(s0y, e0y) : s0y},
        {"start_core_x1", mcast_ascending ? std::min(s1x, e1x) : e1x},
        {"start_core_y1", mcast_ascending ? std::min(s1y, e1y) : e1y},
        {"end_core_x1", mcast_ascending ? std::max(s1x, e1x) : s1x},
        {"end_core_y1", mcast_ascending ? std::max(s1y, e1y) : s1y},
        {"num_cores0", static_cast<uint32_t>(num_cores_range0)},
        {"num_cores1", static_cast<uint32_t>(num_cores_range1)},
    };

    const std::filesystem::path reader_source =
        "ttnn/cpp/ttnn/operations/reduction/argmax/device/kernels/reader_argmax_interleaved_multicore.cpp";

    // Every DFB this reader binds is touched by the reader alone, through a raw write pointer, with
    // no FIFO operation anywhere in the kernel — so each is bound self-loop (the one toucher is both
    // producer and consumer). The two readers cover disjoint node sets, so a DFB they both bind
    // still sees exactly one instance of each endpoint per node.
    //
    // The cross-core writes into the reducer's L1 do not add an endpoint: their destination is a
    // bare NoC address, not a binding.
    auto make_reader = [&](const KernelSpecName& unique_id,
                           const DFBSpecName& src_dfb,
                           uint32_t j_start,
                           uint32_t j_end,
                           uint32_t src_dfb_offset,
                           bool owns_reduction,
                           tt::tt_metal::DataMovementProcessor processor,
                           tt::tt_metal::NOC noc) {
        // A local DFB needs one producer and one consumer per node; the role is metadata, both still read and write.
        const bool self_loop = not use_secondary_dm;
        const auto bind = [&](const DFBSpecName& name, const char* accessor) {
            Group<DFBBinding> out;
            if (self_loop || owns_reduction) {
                out.push_back(DFBBinding{
                    .dfb_spec_name = name, .accessor_name = accessor, .endpoint_type = DFBEndpointType::PRODUCER});
            }
            if (self_loop || not owns_reduction) {
                out.push_back(DFBBinding{
                    .dfb_spec_name = name, .accessor_name = accessor, .endpoint_type = DFBEndpointType::CONSUMER});
            }
            return out;
        };
        Group<DFBBinding> bindings;
        for (const auto& [name, accessor] : std::initializer_list<std::pair<DFBSpecName, const char*>>{
                 {src_dfb, "src"}, {DST, "dst"}, {RED_IDXS, "red_idxs"}, {RED_VALS, "red_vals"}}) {
            for (auto& b : bind(name, accessor)) {
                bindings.push_back(b);
            }
        }
        KernelSpec::CompileTimeArgs args = reader_compile_args;
        args["j_start"] = j_start;
        args["j_end"] = j_end;
        args["src_dfb_offset"] = src_dfb_offset;
        args["owns_reduction"] = static_cast<uint32_t>(owns_reduction);
        args["has_secondary_dm"] = static_cast<uint32_t>(use_secondary_dm);
        return KernelSpec{
            .unique_id = unique_id,
            .source = reader_source,
            .dfb_bindings = std::move(bindings),
            .semaphore_bindings =
                {
                    SemaphoreBinding{.semaphore_spec_name = START, .accessor_name = "start"},
                    SemaphoreBinding{.semaphore_spec_name = DONE, .accessor_name = "done"},
                    SemaphoreBinding{.semaphore_spec_name = PARTIAL_READY, .accessor_name = "partial_ready"},
                },
            .tensor_bindings =
                {
                    TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"},
                    TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"},
                },
            .compile_time_args = std::move(args),
            .runtime_arg_schema =
                {
                    .runtime_arg_names =
                        {"core_id", "src_offset", "red_dim_offset", "src_read_size", "red_dim_units_this_core"},
                },
            // Not the reader default placement (that is NOC_0): this kernel is pinned to RISCV_1 on
            // NOC_1, reproduced field-by-field from the pre-Metal-2.0 config.
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = processor,
                            .noc = noc,
                            .noc_mode = tt::tt_metal::NOC_MODE::DM_DEDICATED_NOC,
                        },
                },
        };
    };

    Group<KernelSpec> kernels;
    Group<WorkUnitSpec> work_units;
    Group<KernelRunArgs> kernel_run_args;

    const auto primary_of = [&](const KernelSpecName& id, const DFBSpecName& src) {
        return make_reader(
            id,
            src,
            0,
            primary_j_end,
            0,
            /*owns_reduction=*/true,
            tt::tt_metal::DataMovementProcessor::RISCV_1,
            tt::tt_metal::NOC::NOC_1);
    };
    const auto secondary_of = [&](const KernelSpecName& id, const DFBSpecName& src, uint32_t entry_size) {
        return make_reader(
            id,
            src,
            primary_j_end,
            inner_dim_units,
            entry_size,
            /*owns_reduction=*/false,
            tt::tt_metal::DataMovementProcessor::RISCV_0,
            tt::tt_metal::NOC::NOC_0);
    };

    kernels.push_back(primary_of(READER0, SRC0));
    if (use_secondary_dm) {
        kernels.push_back(secondary_of(READER0_SECONDARY, SRC0, src_dfb_entry_size0));
        work_units.push_back(
            WorkUnitSpec{.name = "group0", .kernels = {READER0, READER0_SECONDARY}, .target_nodes = cores0});
    } else {
        work_units.push_back(WorkUnitSpec{.name = "group0", .kernels = {READER0}, .target_nodes = cores0});
    }

    const auto cores_coords0 = corerange_to_cores(cores0, num_cores0, true);
    const auto cores_coords1 = corerange_to_cores(cores1, num_cores1, true);

    // Set runtime args for cores0 and cores1, only offsets (src and red_dim_units) are different
    // Refer to the kernel code for explanation of the args
    // Both processors on a core take identical runtime args; only their compile time args differ.
    KernelRunArgs reader_run_args0{.kernel = READER0};
    KernelRunArgs secondary_run_args0{.kernel = READER0_SECONDARY};
    uint32_t assigned_red_dim_units = 0;
    for (uint32_t i = 0; i < num_cores0; ++i) {
        const CoreCoord& core = cores_coords0.at(i);
        const uint32_t red_dim_offset = i * red_dim_units0;
        const uint32_t red_dim_units_this_core = units_for_core(red_dim_offset, red_dim_units0);
        const uint32_t src_offset = static_cast<uint32_t>(std::min(red_dim_offset, red_dim_units) * input_unit_size);
        const uint32_t src_read_size = static_cast<uint32_t>(red_dim_units_this_core * input_unit_size);
        AddRuntimeArgsForNode(
            reader_run_args0.runtime_arg_values,
            core,
            {{"core_id", i},
             {"src_offset", src_offset},
             {"red_dim_offset", red_dim_offset},
             {"src_read_size", src_read_size},
             {"red_dim_units_this_core", red_dim_units_this_core}});
        if (use_secondary_dm) {
            AddRuntimeArgsForNode(
                secondary_run_args0.runtime_arg_values,
                core,
                {{"core_id", i},
                 {"src_offset", src_offset},
                 {"red_dim_offset", red_dim_offset},
                 {"src_read_size", src_read_size},
                 {"red_dim_units_this_core", red_dim_units_this_core}});
        }
        assigned_red_dim_units += red_dim_units_this_core;
    }
    kernel_run_args.push_back(std::move(reader_run_args0));
    if (use_secondary_dm) {
        kernel_run_args.push_back(std::move(secondary_run_args0));
    }

    if (num_cores1 > 0) {
        kernels.push_back(primary_of(READER1, SRC1));
        if (use_secondary_dm) {
            kernels.push_back(secondary_of(READER1_SECONDARY, SRC1, src_dfb_entry_size1));
            work_units.push_back(
                WorkUnitSpec{.name = "group1", .kernels = {READER1, READER1_SECONDARY}, .target_nodes = cores1});
        } else {
            work_units.push_back(WorkUnitSpec{.name = "group1", .kernels = {READER1}, .target_nodes = cores1});
        }

        const uint32_t red_dim_offset1 = static_cast<uint32_t>(red_dim_units0 * num_cores0);

        KernelRunArgs reader_run_args1{.kernel = READER1};
        KernelRunArgs secondary_run_args1{.kernel = READER1_SECONDARY};
        for (uint32_t i = 0; i < num_cores1; ++i) {
            const CoreCoord& core = cores_coords1.at(i);
            const uint32_t core_index = static_cast<uint32_t>(num_cores0 + i);
            const uint32_t red_dim_offset = red_dim_offset1 + (i * red_dim_units1);
            const uint32_t red_dim_units_this_core = units_for_core(red_dim_offset, red_dim_units1);
            const uint32_t src_offset =
                static_cast<uint32_t>(std::min(red_dim_offset, red_dim_units) * input_unit_size);
            const uint32_t src_read_size = static_cast<uint32_t>(red_dim_units_this_core * input_unit_size);
            AddRuntimeArgsForNode(
                reader_run_args1.runtime_arg_values,
                core,
                {{"core_id", core_index},
                 {"src_offset", src_offset},
                 {"red_dim_offset", red_dim_offset},
                 {"src_read_size", src_read_size},
                 {"red_dim_units_this_core", red_dim_units_this_core}});
            if (use_secondary_dm) {
                AddRuntimeArgsForNode(
                    secondary_run_args1.runtime_arg_values,
                    core,
                    {{"core_id", core_index},
                     {"src_offset", src_offset},
                     {"red_dim_offset", red_dim_offset},
                     {"src_read_size", src_read_size},
                     {"red_dim_units_this_core", red_dim_units_this_core}});
            }
            assigned_red_dim_units += red_dim_units_this_core;
        }
        kernel_run_args.push_back(std::move(reader_run_args1));
        if (use_secondary_dm) {
            kernel_run_args.push_back(std::move(secondary_run_args1));
        }
    }

    // The per-core slices must tile the reduction dim exactly: no gaps (dropped elements) and no
    // overlap (double-counted elements).
    TT_FATAL(
        assigned_red_dim_units == red_dim_units,
        "Argmax work split covers {} of {} reduction units",
        assigned_red_dim_units,
        red_dim_units);

    ProgramSpec spec{
        .name = "argmax_multi_core",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .semaphores = {std::move(start_sem), std::move(done_sem), std::move(partial_ready_sem)},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()},
            },
        .work_units = std::move(work_units),
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = std::move(kernel_run_args);
    run_args.tensor_args = {
        {INPUT, input},
        {OUTPUT, output},
    };

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ttnn::command_list::CmdListBindings ArgMaxMultiCoreProgramFactory::map_cmd_list_parameters(
    const ArgmaxParams&,
    const ArgmaxInputs&,
    const tt::tt_metal::ProgramSpec& spec,
    const tt::tt_metal::ProgramRunArgs& run_params) {
    ttnn::command_list::CmdListBinder binder{spec, run_params};
    binder.tensor(/*invoke_name=*/"input_tensor", /*program_spec_param_name=*/tt::tt_metal::TensorParamName{"input"});
    binder.tensor(/*invoke_name=*/"output_tensor", /*program_spec_param_name=*/tt::tt_metal::TensorParamName{"output"});
    return binder.finish();
}

}  // namespace ttnn::prim
