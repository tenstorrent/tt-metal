// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "concat_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "concat_program_factory.hpp"
#include "ttnn/operations/common/hash_without_rows.hpp"

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/data_movement/clone/clone.hpp"
#include "ttnn/operations/core/core.hpp"  // for to_layout
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

using namespace tt::tt_metal;

namespace ttnn::prim {

namespace {
// True when the op can use a factory that aliases a shard directly as a circular buffer.
// Those factories require L1; any DRAM-sharded input or output must use the generic factory.
bool uses_zero_copy_sharded_factory(const std::vector<Tensor>& input_tensors, const MemoryConfig& output_mem_config) {
    if (!input_tensors[0].is_sharded()) {
        return false;
    }
    for (const auto& input_tensor : input_tensors) {
        if (input_tensor.memory_config().buffer_type() == BufferType::DRAM) {
            return false;
        }
    }
    return !(output_mem_config.is_sharded() && output_mem_config.buffer_type() == BufferType::DRAM);
}
}  // namespace

ConcatDeviceOperation::program_factory_t ConcatDeviceOperation::select_program_factory(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (tensor_args.input_tensors.empty()) {
        TT_FATAL(false, "ConcatDeviceOperation: input_tensors cannot be empty");
    }

    const auto& input_tensors = tensor_args.input_tensors;
    const bool input_is_sharded = input_tensors[0].is_sharded();

    if (!uses_zero_copy_sharded_factory(input_tensors, args.output_mem_config)) {
        // The launch infra allocates the output tensor before factory selection, so the
        // allocator's free window already accounts for it.
        if (args.runtime_shapes && !input_is_sharded &&
            can_use_tiled_row_shift_concat(
                input_tensors, args.dim, args.groups, args.output_mem_config, args.sub_core_grids)) {
            return ConcatTiledRowShiftProgramFactory{};
        }
        if (!input_is_sharded &&
            can_use_tiled_unaligned_concat(
                input_tensors, args.dim, args.groups, args.output_mem_config, /*output_already_allocated=*/true)) {
            return ConcatTiledUnalignedProgramFactory{};
        }
        return ConcatProgramFactory{};
    }

    // concat_impl stages an interleaved output for L1-sharded inputs through a sharded result, and
    // validation rejects this pairing, so no device op call reaches here with an interleaved output.
    TT_FATAL(
        args.output_mem_config.is_sharded(),
        "ConcatDeviceOperation: L1-sharded inputs need a sharded output with the inputs' memory layout; "
        "ttnn.concat converts to an interleaved output with to_memory_config.");

    const bool input_nd_sharded = (TensorMemoryLayout::ND_SHARDED == input_tensors[0].memory_config().memory_layout());
    const bool output_nd_sharded = (TensorMemoryLayout::ND_SHARDED == args.output_mem_config.memory_layout());
    if (!input_nd_sharded && !output_nd_sharded) {
        const auto memory_layout = input_tensors[0].memory_config().memory_layout();
        const uint32_t rank = input_tensors[0].logical_shape().rank();
        // The s2s factories all index shape[-2], so they need a 2D-or-higher shape; a rank-1
        // width concat stays on the default factory. is_height_concat already implies rank >= 2.
        const bool width_concat = rank >= 2 && is_width_concat(rank, args.dim);
        const bool height_concat = is_height_concat(rank, args.dim);

        if (memory_layout == TensorMemoryLayout::BLOCK_SHARDED) {
            return ConcatBlockShardedProgramFactory{};
        }

        // specific cases for 2 tensors
        if (input_tensors.size() == 2) {
            if (input_tensors[0].layout() == input_tensors[1].layout()) {
                if (width_concat) {
                    if (input_tensors[0].layout() == Layout::ROW_MAJOR &&
                        0 == input_tensors[0].padded_shape()[-1] % args.groups &&
                        0 == input_tensors[1].padded_shape()[-1] % args.groups) {
                        return ConcatS2SRMProgramFactory{};
                    }
                    if (input_tensors[0].shard_spec().has_value() && input_tensors[1].shard_spec().has_value()) {
                        return ConcatS2STiledProgramFactory{};
                    }
                }
            }
        }

        // Sharded-to-sharded on the last two dims (no ND sharding).
        if (width_concat || height_concat) {
            return ConcatS2SMultiProgramFactory{};
        }
    }

    // default factory
    // including ND sharded tensors
    return ConcatProgramFactory{};
}

ttsl::hash::hash_t ConcatDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    // can_use_tiled_unaligned_concat (reached via select_program_factory) reads live L1 occupancy,
    // so the factory choice is not a pure function of operation_attributes/tensor_args and the
    // default hash (which only combines those two) can't tell apart two calls with identical specs
    // but different allocator state. Mixing in the selected factory's index forces a cache miss
    // whenever the decision flips, instead of replaying a cached program built for the other
    // factory -- silently pinning the slow fallback, or worse, replaying a native program whose CB
    // addresses were baked in for a free L1 window into a window a live tensor now occupies.
    auto factory = select_program_factory(operation_attributes, tensor_args);

    if (std::holds_alternative<ttnn::prim::ConcatTiledRowShiftProgramFactory>(factory)) {
        // The program takes every row count at run time, so the inputs' rows
        // stay out of the key.
        std::vector<ttsl::hash::hash_t> input_hashes;
        input_hashes.reserve(tensor_args.input_tensors.size());
        for (const auto& input : tensor_args.input_tensors) {
            input_hashes.push_back(ttnn::operations::common::hash_spec_without_rows(input));
        }
        return tt::tt_metal::operation::hash_operation<ConcatDeviceOperation>(
            operation_attributes, input_hashes, factory.index());
    }

    return tt::tt_metal::operation::hash_operation<ConcatDeviceOperation>(
        operation_attributes, tensor_args, factory.index());
}

void ConcatDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    using namespace tt::constants;

    const auto& input_tensors = tensor_args.input_tensors;
    TT_FATAL(!input_tensors.empty(), "need 1 or more tensors");

    const auto& first_input = input_tensors[0];
    auto shape_first = first_input.logical_shape();
    TT_FATAL(args.dim < shape_first.rank(), "ConcatDeviceOperation dim specified is larger than input tensor rank.");
    shape_first[args.dim] = 0;
    bool shard_first = input_tensors[0].is_sharded();
    bool warn_about_alignment = false;

    for (const auto& in_ref : input_tensors) {
        TT_FATAL(in_ref.buffer(), "Operand to concat needs to be allocated in a buffer on device.");
        TT_FATAL(in_ref.device(), "Operand to concat needs to be on device.");
        TT_FATAL(in_ref.device() == first_input.device(), "Operands to concat need to be on the same device.");
        TT_FATAL(in_ref.layout() == first_input.layout(), "All Tensors should have same layouts.");
        TT_FATAL(in_ref.dtype() == first_input.dtype(), "All Tensors should have same dtypes.");
        auto curr_shape = in_ref.logical_shape();
        TT_FATAL(curr_shape.rank() == shape_first.rank(), "Input tensor ranks must be equal");
        curr_shape[args.dim] = 0;
        // last tensor can support without any kernel changes
        if (in_ref.layout() == Layout::TILE) {
            const uint32_t logical_dim = in_ref.logical_shape()[args.dim];
            const uint32_t padded_dim = in_ref.padded_shape()[args.dim];
            if (logical_dim != padded_dim) {
                warn_about_alignment = true;
            }
        }
        TT_FATAL(curr_shape == shape_first, "concat tensors differ in shape across non-concat dimensions.");
        TT_FATAL(in_ref.is_sharded() == shard_first, "All tensors must be sharded or all must be interleaved");
        if (shard_first) {
            TT_FATAL(in_ref.shard_spec().has_value(), "Sharded tensors must have a shard spec.");
            TT_FATAL(
                in_ref.shard_spec().value().grid == first_input.shard_spec().value().grid,
                "Sharded tensors must have the same grid.");
            TT_FATAL(
                in_ref.memory_config().memory_layout() == first_input.memory_config().memory_layout(),
                "Sharded tensors must have the same memory layout.");
            TT_FATAL(
                in_ref.shard_spec().value().orientation == first_input.shard_spec().value().orientation,
                "Sharded tensors must have the same shard orientation.");
        }
    }
    if (warn_about_alignment &&
        !(args.runtime_shapes &&
          can_use_tiled_row_shift_concat(
              input_tensors, args.dim, args.groups, args.output_mem_config, args.sub_core_grids)) &&
        !can_use_tiled_unaligned_concat(
            input_tensors, args.dim, args.groups, args.output_mem_config, /*output_already_allocated=*/true)) {
        log_warning(
            tt::LogOp,
            "ttnn.concat: Tile padding along concatenated dim ({}) is not "
            "directly supported. ttnn.concat will proceed by converting to "
            "row-major then retilizing. This may have adverse performance impacts.",
            args.dim);
    }
    // The output-shard-matching and dim-compatibility constraints below are requirements of
    // the dedicated zero-copy sharded factories (each hardcodes a specific shard-vs-dim
    // relationship). They don't apply when DRAM sharding routes concat through the generic,
    // TensorAccessor-based factory instead, which can write any requested output_mem_config
    // (sharded or not, any dim) directly.
    if (shard_first && uses_zero_copy_sharded_factory(input_tensors, args.output_mem_config)) {
        const auto memory_layout = first_input.memory_config().memory_layout();
        TT_FATAL(
            args.output_mem_config.memory_layout() == memory_layout,
            "Sharded output and inputs must have the same memory layout.");
        TT_FATAL(
            args.output_mem_config.shard_spec().value().grid == first_input.shard_spec().value().grid,
            "Sharded output and inputs must have the same grid.");
        TT_FATAL(
            args.output_mem_config.shard_spec().value().orientation == first_input.shard_spec().value().orientation,
            "Sharded output and inputs must have the same shard orientation.");
        const uint32_t rank = shape_first.rank();
        if (is_width_concat(rank, args.dim)) {
            TT_FATAL(
                memory_layout == TensorMemoryLayout::HEIGHT_SHARDED ||
                    memory_layout == TensorMemoryLayout::BLOCK_SHARDED,
                "Only support width concat on height-sharded or block-sharded tensors.");
            if (memory_layout == TensorMemoryLayout::HEIGHT_SHARDED) {
                // The height-sharded zero-copy factories alias one input shard per core and write a
                // single input-shard-height row band into that core's output shard. Which logical
                // rows that band lands in is decided by the OUTPUT shard's height: a taller output
                // shard maps fewer shards onto the grid, so every band after the first lands in
                // the wrong rows, the tail of each shard is left unwritten, and the input shards
                // beyond the logical output's shard count are dropped. TensorSpec accepts such a
                // spec whenever the shard count still fits the grid, so the copy would be silently
                // wrong; reject it instead. BLOCK_SHARDED has its own check below.
                //
                // The one mismatch that stays correct is a tensor smaller than a single shard:
                // every row is then on core 0 at offset 0 in both layouts, so an output shard
                // taller than the input shard only adds padding. The output shard must still be
                // big enough to hold the input shard's whole write band, or the copy would run
                // past the end of it.
                const auto& output_shard_spec = args.output_mem_config.shard_spec().value();
                const uint32_t output_shard_height = output_shard_spec.shape[0];
                const uint64_t flat_height = first_input.physical_volume() / first_input.padded_shape()[-1];
                for (size_t i = 0; i < input_tensors.size(); i++) {
                    const uint32_t input_shard_height = input_tensors[i].shard_spec().value().shape[0];
                    if (flat_height <= input_shard_height) {
                        TT_FATAL(
                            output_shard_height >= input_shard_height,
                            "Output shard is too small to hold the concatenated input shards");
                        continue;
                    }
                    TT_FATAL(
                        output_shard_height == input_shard_height,
                        "Height-sharded width concat requires the output shard height to match the "
                        "input shard heights (output shard is [{}, {}], input {} has shard height "
                        "{}). Any other output shard height maps the per-core row bands to the "
                        "wrong logical rows. Use an output shard of [{}, {}].",
                        output_shard_height,
                        output_shard_spec.shape[1],
                        i,
                        input_shard_height,
                        input_shard_height,
                        output_shard_spec.shape[1]);
                }
            } else if (memory_layout == TensorMemoryLayout::BLOCK_SHARDED) {
                // The block-sharded width-concat plan copies output_shard_h rows from each source
                // shard's row 0 into each output shard (concat_block_sharded_program_factory.cpp:
                // 273-315), so the output shard height has to identify the same rows as each
                // input shard's height; otherwise the copy reads the wrong source rows (and, when
                // the output shard is taller, past the end of the source shard). The concat
                // dimension (width) is laid out by the column plan and may differ.
                // A tensor that fits in a single shard is exempt when the rows it copies also fit
                // inside the source shard, which keeps a partial shard's extra capacity usable.
                const auto& output_shard_spec = args.output_mem_config.shard_spec().value();
                const uint32_t output_shard_height = output_shard_spec.shape[0];
                const uint64_t flat_height = first_input.physical_volume() / first_input.padded_shape()[-1];
                for (size_t i = 0; i < input_tensors.size(); i++) {
                    const uint32_t input_shard_height = input_tensors[i].shard_spec().value().shape[0];
                    const bool single_shard =
                        flat_height <= output_shard_height && output_shard_height <= input_shard_height;
                    TT_FATAL(
                        single_shard || output_shard_height == input_shard_height,
                        "Block-sharded width concat requires the output shard height to match the "
                        "input shard heights (output shard is [{}, {}], input {} has shard height "
                        "{}). Any other output shard height copies the wrong source rows. Use an "
                        "output shard of [{}, {}].",
                        output_shard_height,
                        output_shard_spec.shape[1],
                        i,
                        input_shard_height,
                        input_shard_height,
                        output_shard_spec.shape[1]);
                }
            }
        } else if (is_height_concat(rank, args.dim)) {
            TT_FATAL(
                memory_layout == TensorMemoryLayout::WIDTH_SHARDED ||
                    memory_layout == TensorMemoryLayout::BLOCK_SHARDED,
                "Only support height concat on width-sharded or block-sharded tensors.");
            if (memory_layout == TensorMemoryLayout::BLOCK_SHARDED) {
                // The block-sharded height-concat plan copies output_shard_w columns from each
                // source shard's column 0 into each output shard
                // (concat_block_sharded_program_factory.cpp:320-383), so the output shard width
                // has to identify the same columns as each input shard's width. The concat
                // dimension (height) is laid out by the row plan and may differ.
                // The same single-shard allowance applies: a tensor narrower than a shard can
                // take an output shard no wider than the source shard.
                const auto& output_shard_spec = args.output_mem_config.shard_spec().value();
                const uint32_t output_shard_width = output_shard_spec.shape[1];
                const uint32_t flat_width = first_input.padded_shape()[-1];
                for (size_t i = 0; i < input_tensors.size(); i++) {
                    const uint32_t input_shard_width = input_tensors[i].shard_spec().value().shape[1];
                    const bool single_shard =
                        flat_width <= output_shard_width && output_shard_width <= input_shard_width;
                    TT_FATAL(
                        single_shard || output_shard_width == input_shard_width,
                        "Block-sharded height concat requires the output shard width to match the "
                        "input shard widths (output shard is [{}, {}], input {} has shard width "
                        "{}). Any other output shard width copies the wrong source columns. Use an "
                        "output shard of [{}, {}].",
                        output_shard_spec.shape[0],
                        output_shard_width,
                        i,
                        input_shard_width,
                        output_shard_spec.shape[0],
                        input_shard_width);
                }
            }
        } else {
            TT_FATAL(false, "Only width or height concat on sharded tensors");
        }
        TT_FATAL(
            args.groups == 1 || memory_layout == TensorMemoryLayout::HEIGHT_SHARDED,
            "Groups > 1 is only supported on height-sharded tensors (groups={} and memory_layout={} was provided)",
            args.groups,
            memory_layout);
        if (memory_layout == TensorMemoryLayout::BLOCK_SHARDED) {
            TT_FATAL(
                tensor_args.input_tensors.size() <= 16,
                "Block-sharded concat supports a maximum of 16 input tensors (got {}). "
                "Batching is not supported for block-sharded concat.",
                tensor_args.input_tensors.size());
            TT_FATAL(
                first_input.shard_spec().value().grid.ranges().size() == 1,
                "Block-sharded concat requires a single contiguous rectangular CoreRange.");
            if (is_width_concat(rank, args.dim)) {
                // Each input starts at the sum of the widths before it, a byte offset inside the
                // destination shard, and a NOC transfer cannot start unaligned -- it copies the
                // wrong bytes rather than failing. Only ragged widths reach this: the factory's
                // shard-row check already forces an exact width to a multiple of the alignment.
                // The last input is unconstrained, since nothing starts after it.
                //
                // The quantity wanted is the NOC alignment (NOC_L1_{READ,WRITE}_ALIGNMENT_BYTES),
                // not the L1 allocation alignment: they agree at 16 B on Wormhole and Blackhole,
                // but Quasar decouples them and shifts the data, so its NOC alignment is 1 B.
                // Hal::get_read_alignment is unreachable from TTNN (same limitation noted in
                // all_gather.cpp), so this is conservative on Quasar.
                const uint32_t element_size = first_input.element_size();
                const uint32_t l1_alignment =
                    tt::tt_metal::experimental::get_device_properties(*first_input.device()).node_local_mem_alignment();
                uint32_t prefix_w = 0;
                for (size_t i = 0; i + 1 < tensor_args.input_tensors.size(); i++) {
                    prefix_w += tensor_args.input_tensors[i].logical_shape()[-1];
                    TT_FATAL(
                        (prefix_w * element_size) % l1_alignment == 0,
                        "Width concat: input {} starts at column {} ({} bytes), not L1-aligned ({} "
                        "bytes). A ragged width puts the boundary inside a shard and the NOC cannot "
                        "write at an unaligned offset. Pad each width to a multiple of {} elements, "
                        "or concat before sharding.",
                        i + 1,
                        prefix_w,
                        prefix_w * element_size,
                        l1_alignment,
                        l1_alignment / element_size);
                }
            }
        }
    } else if (shard_first) {
        // Grouped concat is implemented only by the zero-copy sharded factories; the generic
        // factory ignores `groups` and would silently produce a plain concat instead.
        TT_FATAL(
            args.groups == 1,
            "Groups > 1 is not supported for DRAM-sharded concat (groups={} was provided). "
            "Move the inputs and output to L1 sharding, or unshard them first.",
            args.groups);
    }
}

tt::tt_metal::TensorSpec ConcatDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const Tensor& ref_in_tensor = tensor_args.input_tensors.at(0);
    ttnn::Shape shape_out = ref_in_tensor.logical_shape();
    shape_out[args.dim] = 0;
    for (const Tensor& in_ref : tensor_args.input_tensors) {
        ttnn::Shape curr_shape = in_ref.logical_shape();
        shape_out[args.dim] += curr_shape[args.dim];
    }

    return tt::tt_metal::TensorSpec(
        shape_out, TensorLayout(ref_in_tensor.dtype(), PageConfig(ref_in_tensor.layout()), args.output_mem_config));
}

Tensor ConcatDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    auto output_spec = compute_output_specs(operation_attributes, tensor_args);
    return create_device_tensor(output_spec, tensor_args.input_tensors[0].device());
}

tt::tt_metal::operation::OpPerformanceModelGeneral<std::vector<Tensor>>
ConcatDeviceOperation::create_op_performance_model(
    const std::vector<Tensor>& input_tensors,
    const std::vector<std::optional<const Tensor>>& /*optional_input_tensors*/,
    std::vector<Tensor>& output_tensors) {
    TT_FATAL(
        !input_tensors.empty(), "ConcatDeviceOperation::create_op_performance_model: input_tensors cannot be empty");
    TT_FATAL(
        !output_tensors.empty(), "ConcatDeviceOperation::create_op_performance_model: output_tensors cannot be empty");

    const auto& input_tensor = input_tensors.at(0);
    const auto& output_tensor = output_tensors.at(0);

    // Use common_tm_bw_model with concat_op=true for concat-specific bandwidth modeling
    int ideal_dev_clock_cycles =
        operations::data_movement::common_tm_bw_model(input_tensor, output_tensor, false, 0, false, false, false, true);

    tt::tt_metal::operation::OpPerformanceModelGeneral<std::vector<Tensor>> result(
        input_tensors, output_tensors, ideal_dev_clock_cycles);
    return result;
}
}  // namespace ttnn::prim

namespace ttnn::operations::data_movement {

namespace {

using namespace tt::constants;

// Calculate maximum tensors per concat based on runtime args limit
uint32_t calculate_max_tensors_per_concat(
    const std::vector<Tensor>& input_tensors, const MemoryConfig& output_mem_config) {
    // Runtime args are limited by available L1 kernel config memory.
    // The general limit is 341 uint32_t args (from kernel_types.hpp:max_runtime_args),
    // but concat kernels are compiled with NUM_RUNTIME_ARGS=256.
    //
    // NOTE: The limit applies to the COMBINED total of compile-time + runtime args.
    //
    // Args breakdown for concat_multi_core (interleaved, non-sharded):
    //   Compile-time args:
    //     - src0_cb_index: 1
    //     - num_input_tensors: 1
    //     - page_size_per_tensor[N]: N
    //     - TensorAccessorArgs[N]: 2*N (args_config + aligned_page_size per tensor)
    //   Total compile-time: 2 + 3N
    //
    //   Runtime args per core:
    //     - num_pages_per_core: 1
    //     - curr_tensor: 1
    //     - curr_tensor_id: 1
    //     - src_addr[N]: N
    //     - num_pages_per_block[N]: N
    //     - page_id_per_tensor[N]: N
    //   Total runtime: 3 + 3N
    //
    //   TOTAL ARGS: (2 + 3N) + (3 + 3N) = 5 + 6N
    //
    // Theoretical limit: 5 + 6N <= 256  =>  N <= 41.8  =>  N_max = 41
    //
    // Empirical testing shows N=47 works across all dispatch core types.
    // We use 47 as a universal safe limit for interleaved concat.
    //
    // IMPORTANT: This limit does NOT depend on:
    //   - Tensor shape/size (only number of tensors matters)
    //   - Tensor dtype (bfloat16 vs float32, etc.)
    //
    // It DOES depend on:
    //   - Memory layout (sharded vs interleaved - different kernels)

    // Sharding alone isn't enough: a DRAM-sharded concat is dispatched to the generic
    // (interleaved) kernel, so it is bound by that kernel's argument budget, not the
    // sharded kernels'.
    const bool is_sharded = ttnn::prim::uses_zero_copy_sharded_factory(input_tensors, output_mem_config);

    if (is_sharded) {
        const auto memory_layout = input_tensors[0].memory_config().memory_layout();

        if (memory_layout == TensorMemoryLayout::BLOCK_SHARDED) {
            // Block-sharded concat is capped at 16 inputs. Its kernel compiles one copy of the
            // copy loop per input (with_input), and at 16 inputs it already takes about 10.7 KB
            // of NCRISC's 16 KB kernel space with Watcher on, so raising the cap needs a look at
            // binary size.
            constexpr uint32_t block_sharded_max = 16;
            log_debug(tt::LogOp, "ttnn.concat: Block-sharded concat - max_tensors = {}", block_sharded_max);
            return block_sharded_max;
        }

        // Other sharded layouts (height/width) go to ConcatS2SMultiProgramFactory:
        //   Compile-time: page_size, output_stride, output_block_stride, block_start,
        //                 block_count                                                  = 5
        //   Runtime arrays per RISC, one element per input: pages_per_stick, num_sticks,
        //                 write_offset, read_offset, block_stride                      = 5N
        // Total 5 + 5N against the 256 the concat kernels are built with.
        constexpr uint32_t effective_args_limit = 256;
        constexpr uint32_t base_args = 5;
        constexpr uint32_t args_per_tensor = 5;

        uint32_t theoretical_max = (effective_args_limit - base_args) / args_per_tensor;
        uint32_t safe_max = static_cast<uint32_t>(theoretical_max * 0.9);

        // Not the binding limit in practice: that factory caps itself at 16 inputs
        // (max_input_tensors), so it asserts above 16 long before the arg budget runs out. Capping this at 16 to make
        // it batch instead does not help -- the batching path below hands every batch the *final* output_mem_config,
        // whose shard height is sized for all N inputs, so a 16-input batch is asked for an N-input shard and fails in
        // TensorSpec. That is why the block-sharded path rejects batching outright. Left as the arg model it claims to
        // be; the 16-input ceiling reports itself clearly.
        log_debug(
            tt::LogOp, "ttnn.concat: Sharded concat - theoretical_max = {}, safe_max = {}", theoretical_max, safe_max);

        return std::max(2u, safe_max);
    }

    // Universal safe limit for interleaved concat across all dispatch core types.
    // See GitHub issue #42105 for details on why per-dispatch-type limits were unreliable.
    constexpr uint32_t max_tensors = 47;

    log_debug(tt::LogOp, "ttnn.concat: Interleaved concat - max_tensors = {}", max_tensors);

    return max_tensors;
}
}  // anonymous namespace

Tensor concat_impl(
    const std::vector<Tensor>& input_tensors,
    const std::int64_t dim,
    const unsigned int groups,
    const MemoryConfig& output_mem_config,
    const std::optional<ttnn::CoreRangeSet>& sub_core_grids,
    const bool runtime_shapes) {
    TT_FATAL(!input_tensors.empty(), "need 1 or more tensors");

    for (const auto& input_tensor : input_tensors) {
        TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Input tensor must be on device");
    }
    if (input_tensors.size() == 1) {
        // Single tensor case - just ensure it has the correct memory config
        const auto& input = input_tensors[0];
        if (input.memory_config() != output_mem_config) {
            return ttnn::clone(input, std::nullopt, output_mem_config, std::nullopt);
        }
        return input;
    }

    // Handle large number of tensors by splitting into batches
    // calculate_max_tensors_per_concat returns the maximum safe value (47 for interleaved)
    // We batch when we have MORE than the safe limit, using batches of exactly the safe limit
    const uint32_t max_tensors_per_concat = calculate_max_tensors_per_concat(input_tensors, output_mem_config);
    if (input_tensors.size() > max_tensors_per_concat) {
        TT_FATAL(
            !(input_tensors[0].is_sharded() &&
              input_tensors[0].memory_config().memory_layout() == TensorMemoryLayout::BLOCK_SHARDED),
            "Block-sharded concat supports at most 16 input tensors (got {}). "
            "Batching with intermediate shard specs is not supported for block-sharded concat.",
            input_tensors.size());
        // Split into batches and concat each batch
        std::vector<Tensor> intermediate_results;
        const size_t num_batches = tt::div_up(input_tensors.size(), max_tensors_per_concat);
        intermediate_results.reserve(num_batches);

        log_debug(
            tt::LogOp,
            "ttnn.concat: Processing {} tensors in {} batches of up to {} tensors each",
            input_tensors.size(),
            num_batches,
            max_tensors_per_concat);

        for (size_t i = 0; i < input_tensors.size(); i += max_tensors_per_concat) {
            size_t batch_size =
                std::min(static_cast<size_t>(max_tensors_per_concat), static_cast<size_t>(input_tensors.size() - i));

            // Create batch vector with references to input tensors
            std::vector<Tensor> batch;
            batch.reserve(batch_size);
            for (size_t j = i; j < i + batch_size; ++j) {
                batch.push_back(input_tensors[j]);
            }

            // Recursively concat this batch
            Tensor batch_result = concat_impl(batch, dim, groups, output_mem_config, sub_core_grids, runtime_shapes);
            intermediate_results.push_back(std::move(batch_result));

            // Clear batch to release references
            batch.clear();
        }

        // Final concat
        return concat_impl(intermediate_results, dim, groups, output_mem_config, sub_core_grids, runtime_shapes);
    }

    uint32_t ref_rank = input_tensors[0].logical_shape().rank();
    uint32_t normalized_dim = input_tensors[0].logical_shape().get_normalized_index(dim);

    if (input_tensors[0].is_sharded()) {
        // DRAM sharding on either side disqualifies the zero-copy shard-as-CB factories
        // (circular buffers require L1), so select_program_factory routes those through the
        // generic TensorAccessor-based factory instead.
        const bool routes_to_generic_factory =
            !ttnn::prim::uses_zero_copy_sharded_factory(input_tensors, output_mem_config);
        // Rejected here and not only in validate_on_program_cache_miss: the ROW_MAJOR fallback
        // below unshards before re-entering, so by the time the device op validates, the inputs
        // are interleaved and its sharded-path groups check is unreachable.
        TT_FATAL(
            !routes_to_generic_factory || groups == 1,
            "Groups > 1 is not supported for DRAM-sharded concat (groups={} was provided). "
            "Move the inputs and output to L1 sharding, or unshard them first.",
            groups);
        // The generic factory reads and writes whole rows per page in ROW_MAJOR. Interleaved
        // and height-sharded RM buffers page that way too, but width-, block- and ND-sharded
        // ones page by shard width, so neither side can be handed to it directly.
        const bool rm_pages_are_full_rows =
            input_tensors[0].layout() != Layout::ROW_MAJOR ||
            (input_tensors[0].memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
             (!output_mem_config.is_sharded() ||
              output_mem_config.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED));
        if (routes_to_generic_factory && !rm_pages_are_full_rows) {
            // Unshard to interleaved and re-enter: the interleaved path below already knows how
            // to stage a width/block-sharded RM output through an interleaved result. This costs
            // an extra round-trip through DRAM per input, and is the expected cost of the only
            // page layout the generic factory can consume -- not a regression.
            log_debug(
                tt::LogOp,
                "ttnn.concat: {} ROW_MAJOR inputs page by shard width, which the generic factory "
                "cannot read directly; unsharding to interleaved first.",
                input_tensors[0].memory_config().memory_layout());
            auto interleaved_config = MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
            std::vector<Tensor> interleaved_inputs;
            interleaved_inputs.reserve(input_tensors.size());
            for (const auto& input_tensor : input_tensors) {
                interleaved_inputs.push_back(ttnn::to_memory_config(input_tensor, interleaved_config, std::nullopt));
            }
            return concat_impl(interleaved_inputs, dim, groups, output_mem_config, sub_core_grids);
        }
        if (output_mem_config.is_sharded() || routes_to_generic_factory) {
            // Sharded->sharded always goes straight through the device op, and so can a
            // DRAM-sharded input with an interleaved output: the generic factory addresses
            // the requested output_mem_config directly, so it needs neither the L1 staging
            // shard nor the dim-compatibility restriction the L1 path below relies on.
            return ttnn::prim::concat(input_tensors, dim, groups, output_mem_config);
        }
        // Sharded inputs (L1) with interleaved output:
        // Do sharded concat with a computed sharded output config, then convert to interleaved.
        // Only valid when sharding type is compatible with the concat dimension:
        //   width concat (dim=-1) → HEIGHT_SHARDED or BLOCK_SHARDED
        //   height concat (dim=-2) → WIDTH_SHARDED or BLOCK_SHARDED
        const bool width_concat = ttnn::prim::is_width_concat(ref_rank, normalized_dim);
        const bool height_concat = ttnn::prim::is_height_concat(ref_rank, normalized_dim);
        const auto memory_layout = input_tensors[0].memory_config().memory_layout();
        const bool shard_dim_compatible = (width_concat && (memory_layout == TensorMemoryLayout::HEIGHT_SHARDED ||
                                                            memory_layout == TensorMemoryLayout::BLOCK_SHARDED)) ||
                                          (height_concat && (memory_layout == TensorMemoryLayout::WIDTH_SHARDED ||
                                                             memory_layout == TensorMemoryLayout::BLOCK_SHARDED));
        if (shard_dim_compatible) {
            const auto& first_shard = input_tensors[0].shard_spec().value();
            auto output_shard_shape = first_shard.shape;
            const uint32_t shard_concat_idx = width_concat ? 1 : 0;
            output_shard_shape[shard_concat_idx] = 0;
            for (const auto& t : input_tensors) {
                output_shard_shape[shard_concat_idx] += t.shard_spec().value().shape[shard_concat_idx];
            }
            auto temp_shard_spec = ShardSpec(first_shard.grid, output_shard_shape, first_shard.orientation);
            auto temp_sharded_config =
                MemoryConfig(input_tensors[0].memory_config().memory_layout(), BufferType::L1, temp_shard_spec);

            auto sharded_result = ttnn::prim::concat(input_tensors, dim, groups, temp_sharded_config);
            return ttnn::to_memory_config(sharded_result, output_mem_config, std::nullopt);
        }
        // Incompatible shard type + dim, or non-H/W dim: unshard inputs, then interleaved concat
        log_warning(
            tt::LogOp,
            "ttnn.concat: Sharded inputs with dim={} are not natively supported for {} layout. "
            "Falling back to interleaved concat (inputs will be unsharded). "
            "For best performance, unshard inputs explicitly or concat on supported dimensions (height or width).",
            normalized_dim,
            memory_layout);
        std::vector<Tensor> interleaved_inputs;
        interleaved_inputs.reserve(input_tensors.size());
        for (const auto& input_tensor : input_tensors) {
            interleaved_inputs.push_back(ttnn::to_memory_config(input_tensor, output_mem_config, std::nullopt));
        }
        return concat_impl(interleaved_inputs, dim, groups, output_mem_config, sub_core_grids);
    }
    // Determine target layout by checking all inputs
    // Start with first input's layout, but may need to fall back to ROW_MAJOR
    Layout target_layout = input_tensors[0].layout();

    // Check all inputs - if any ROW_MAJOR input cannot be tiled, use ROW_MAJOR for all
    for (const auto& input_tensor : input_tensors) {
        if (input_tensor.layout() == Layout::ROW_MAJOR) {
            const auto& input_shape = input_tensor.padded_shape();
            if (input_shape.rank() < 2 || input_shape[-2] % TILE_HEIGHT != 0 || input_shape[-1] % TILE_WIDTH != 0) {
                target_layout = Layout::ROW_MAJOR;
                break;
            }
        }
    }

    // Format all inputs to target layout
    std::vector<Tensor> formatted_tensors;
    formatted_tensors.reserve(input_tensors.size());

    for (const auto& input_tensor : input_tensors) {
        if (input_tensor.layout() == target_layout) {
            // Already in target layout
            formatted_tensors.push_back(input_tensor);
        } else {
            // Pass sub_core_grids to to_layout if provided (now supported for INTERLEAVED tensors)
            formatted_tensors.push_back(
                ttnn::to_layout(input_tensor, target_layout, std::nullopt, std::nullopt, sub_core_grids));
        }
    }

    // Post-conversion RM width-concat NOC rule: output alignment also counts (writer lands in output pages).
    if (target_layout == Layout::ROW_MAJOR && normalized_dim == ref_rank - 1) {
        const uint32_t common_align = rm_width_concat_common_alignment(formatted_tensors, output_mem_config);
        for (const auto& t : formatted_tensors) {
            TT_FATAL(
                (static_cast<uint64_t>(t.padded_shape()[normalized_dim]) * t.element_size()) % common_align == 0,
                "ttnn.concat: RM width-concat requires every input's last dim to be a multiple of the max buffer "
                "alignment across inputs and the output (got {} elements, element size {}, max alignment {}).",
                t.padded_shape()[normalized_dim],
                t.element_size(),
                common_align);
        }
    }

    if (output_mem_config.is_sharded() && target_layout == Layout::ROW_MAJOR &&
        output_mem_config.memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED) {
        // For width/block-sharded RM output the buffer page width equals the shard width,
        // which is narrower than the full-row pages the concat pipeline produces.
        // Fall back to interleaved concat + to_memory_config for these cases.
        // Height-sharded RM pages span the full tensor width (same as interleaved),
        // so they flow through ConcatProgramFactory natively via TensorAccessor.
        auto interleaved_config = MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
        auto interleaved_result =
            ttnn::prim::concat(formatted_tensors, dim, groups, interleaved_config, sub_core_grids, runtime_shapes);
        return ttnn::to_memory_config(interleaved_result, output_mem_config, std::nullopt);
    }
    return ttnn::prim::concat(formatted_tensors, dim, groups, output_mem_config, sub_core_grids, runtime_shapes);
}

uint32_t rm_width_concat_common_alignment(
    const std::vector<Tensor>& tensors, const tt::tt_metal::MemoryConfig& output_mem_config) {
    uint32_t align = 0;
    for (const auto& t : tensors) {
        TT_FATAL(
            t.storage_type() == ttnn::StorageType::DEVICE,
            "ttnn.concat: expected device storage, got storage type {}",
            t.storage_type());
        align = std::max<uint32_t>(align, t.mesh_buffer().alignment());
    }
    TT_FATAL(!tensors.empty(), "ttnn.concat: expected at least one input tensor");
    const uint32_t out_align = tt::tt_metal::experimental::get_device_properties(*tensors.front().device())
                                   .alignment(output_mem_config.buffer_type());
    return std::max(align, out_align);
}

}  // namespace ttnn::operations::data_movement

namespace ttnn::prim {
ttnn::prim::ConcatDeviceOperation::tensor_return_value_t concat(
    const std::vector<Tensor>& input_tensors,
    std::int64_t dim,
    unsigned int groups,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<ttnn::CoreRangeSet>& sub_core_grids,
    bool runtime_shapes) {
    using OperationType = ttnn::prim::ConcatDeviceOperation;
    uint32_t normalized_dim = input_tensors[0].logical_shape().get_normalized_index(dim);
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .dim = normalized_dim,
            .groups = groups,
            .output_mem_config = output_mem_config,
            .sub_core_grids = sub_core_grids,
            .runtime_shapes = runtime_shapes,
        },
        OperationType::tensor_args_t{.input_tensors = input_tensors});
}
}  // namespace ttnn::prim
