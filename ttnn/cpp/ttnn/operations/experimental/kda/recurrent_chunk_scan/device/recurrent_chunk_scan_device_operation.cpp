// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "recurrent_chunk_scan_device_operation.hpp"

#include <array>

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/kda/factory/kda_factory_utils.hpp"
#include "ttnn/operations/experimental/kda/kda_performance_model.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {
namespace {

void check_protocol_tensor(
    const Tensor& tensor, std::string_view name, bool allow_bf16, std::string_view operation_name) {
    using namespace kda_factory_detail;
    check_allocated_device_tensor(tensor, operation_name, name);
    check_layout(tensor, Layout::TILE, operation_name, name);
    if (allow_bf16) {
        constexpr std::array accepted_dtypes = {DataType::FLOAT32, DataType::BFLOAT16};
        check_dtype_in(tensor, accepted_dtypes, "FLOAT32 or BFLOAT16", operation_name, name);
    } else {
        check_dtype(tensor, DataType::FLOAT32, operation_name, name);
    }
    check_interleaved(tensor, operation_name, name);
}

void check_shape(const Tensor& tensor, const Shape& shape, std::string_view name, std::string_view operation_name) {
    TT_FATAL(tensor.logical_shape() == shape, "{}: {} shape mismatch", operation_name, name);
}

}  // namespace

RecurrentChunkScanOperation::program_factory_t RecurrentChunkScanOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return RecurrentChunkScanProgramFactory{};
}

// A cache hit matches every attribute and tensor spec the miss validated: only the buffers can differ.
void RecurrentChunkScanOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    const std::string_view operation_name =
        attrs.mode == RecurrentChunkScanMode::RECURRENT ? "recurrent_chunk_scan" : "summarize_chunk_recurrence";
    kda_factory_detail::check_allocated_on_device(
        in.v_beta,
        {{&in.v_beta, "v_beta"},
         {&in.kd, "kd"},
         {&in.q_decay, "q_decay"},
         {&in.intra, "intra"},
         {&in.k_dec_t, "k_dec_t"},
         {&in.final_decay, "final_decay"},
         {&in.t_inv, "t_inv"},
         {in.group_entry_states ? &*in.group_entry_states : nullptr, "group_entry_states"},
         {in.tail_entry_states ? &*in.tail_entry_states : nullptr, "tail_entry_states"},
         {&in.actual_start, "actual_start"},
         {in.actual_end ? &*in.actual_end : nullptr, "actual_end"}},
        operation_name);
}

void RecurrentChunkScanOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    using namespace kda_factory_detail;
    const std::string_view operation_name =
        attrs.mode == RecurrentChunkScanMode::RECURRENT ? "recurrent_chunk_scan" : "summarize_chunk_recurrence";
    kda_factory_detail::check_actual_start(in.t_inv, in.actual_start, operation_name);
    if (in.actual_end) {
        kda_factory_detail::check_actual_start(in.actual_start, *in.actual_end, "recurrent_chunk_scan");
    }
    check_protocol_tensor(in.v_beta, "v_beta", true, operation_name);
    check_protocol_tensor(in.kd, "kd", true, operation_name);
    check_protocol_tensor(in.q_decay, "q_decay", true, operation_name);
    check_protocol_tensor(in.intra, "intra", false, operation_name);
    check_protocol_tensor(in.k_dec_t, "k_dec_t", true, operation_name);
    check_protocol_tensor(in.final_decay, "final_decay", true, operation_name);
    check_protocol_tensor(in.t_inv, "t_inv", false, operation_name);

    for (const auto& [tensor, name] : std::array{
             std::pair{&in.kd, "kd"},
             std::pair{&in.q_decay, "q_decay"},
             std::pair{&in.intra, "intra"},
             std::pair{&in.k_dec_t, "k_dec_t"},
             std::pair{&in.final_decay, "final_decay"},
             std::pair{&in.t_inv, "t_inv"}}) {
        check_same_device(in.v_beta, *tensor, operation_name, name);
    }
    if (attrs.mode == RecurrentChunkScanMode::RECURRENT) {
        check_output_interleaved(attrs.output_mem_config, operation_name);
    }
    check_compute_config(attrs.compute_kernel_config, operation_name);
    check_fp32_dest_acc(
        attrs.compute_kernel_config, operation_name, "the recurrent state is carried in FP32 through DST");
    TT_FATAL(attrs.batch_heads > 0, "{}: batch_heads must be positive", operation_name);
    TT_FATAL(attrs.num_chunks > 0, "{}: num_chunks must be positive", operation_name);
    TT_FATAL(attrs.groups_per_head > 0, "{}: groups_per_head must be positive", operation_name);
    TT_FATAL(
        attrs.batch_heads % attrs.groups_per_head == 0,
        "{}: groups_per_head {} must divide the folded leading dimension {}",
        operation_name,
        attrs.groups_per_head,
        attrs.batch_heads);
    TT_FATAL(
        attrs.key_dim > 0 && attrs.value_dim > 0 && attrs.key_dim % tt::constants::TILE_WIDTH == 0 &&
            attrs.value_dim % tt::constants::TILE_WIDTH == 0,
        "{}: K and V must be positive and tile aligned",
        operation_name);

    constexpr uint32_t chunk_size = tt::constants::TILE_HEIGHT;
    const auto BH = attrs.batch_heads;
    const auto NC = attrs.num_chunks;
    const auto K = attrs.key_dim;
    const auto V = attrs.value_dim;
    TT_FATAL(
        !attrs.parallel_paths || (attrs.emit_outputs && K == 128 && V == 128),
        "{}: parallel_paths requires an emitting summary with 128 key and value channels",
        operation_name);
    TT_FATAL(
        !attrs.share_state_storage ||
            (attrs.mode == RecurrentChunkScanMode::SUMMARY && attrs.emit_outputs && K == 128 && V == 128),
        "{}: share_state_storage requires an emitting summary with 128 key and value channels",
        operation_name);
    check_shape(in.v_beta, Shape({BH, NC, chunk_size, V}), "v_beta", operation_name);
    check_shape(in.kd, Shape({BH, NC, chunk_size, K}), "kd", operation_name);
    check_shape(in.q_decay, Shape({BH, NC, chunk_size, K}), "q_decay", operation_name);
    check_shape(in.intra, Shape({BH, NC, chunk_size, chunk_size}), "intra", operation_name);
    check_shape(in.k_dec_t, Shape({BH, NC, K, chunk_size}), "k_dec_t", operation_name);
    check_shape(in.final_decay, Shape({BH, NC, K, 1}), "final_decay", operation_name);
    check_shape(in.t_inv, Shape({BH, NC, chunk_size, chunk_size}), "t_inv", operation_name);

    if (attrs.mode == RecurrentChunkScanMode::RECURRENT) {
        TT_FATAL(in.group_entry_states.has_value(), "{}: group_entry_states is required", operation_name);
        check_protocol_tensor(*in.group_entry_states, "group_entry_states", false, operation_name);
        check_same_device(in.v_beta, *in.group_entry_states, operation_name, "group_entry_states");
        check_shape(*in.group_entry_states, Shape({BH, K, V}), "group_entry_states", operation_name);
        // The wrap needs no extra entry slot. The head seed is this chip's own entry
        // state; the tail seed is the prefix's final carry, which every chip already
        // derives identically from the gathered summaries.
        TT_FATAL(in.tail_entry_states.has_value(), "{}: tail_entry_states is required", operation_name);
        check_protocol_tensor(*in.tail_entry_states, "tail_entry_states", false, operation_name);
        check_same_device(in.v_beta, *in.tail_entry_states, operation_name, "tail_entry_states");
        check_shape(
            *in.tail_entry_states, Shape({BH / attrs.groups_per_head, K, V}), "tail_entry_states", operation_name);
    } else {
        TT_FATAL(!in.group_entry_states.has_value(), "{}: group_entry_states is not accepted", operation_name);
        TT_FATAL(K == V, "{}: K must equal V", operation_name);
        check_summary_memory_layout(attrs.output_mem_config, operation_name, "memory_config");
        // Per-core value blocks wider than DST are not validated on device, and nothing checks that their FP32
        // state ring, carry and value buffers fit L1, so they stay rejected.
        const auto value_tiles = V / tt::constants::TILE_WIDTH;
        const auto distribution = kda_factory_detail::distribute_value_blocks(
            in.v_beta.device()->compute_with_storage_grid_size(),
            BH,
            attrs.parallel_paths ? 2 * value_tiles : value_tiles);
        TT_FATAL(
            !attrs.parallel_paths || distribution.value_tiles_per_core == 1,
            "{}: parallel_paths needs eight workers in a line per head",
            operation_name);
        const uint32_t dest_tiles = ttnn::get_dest_reg_count(attrs.compute_kernel_config);
        TT_FATAL(
            distribution.value_tiles_per_core <= dest_tiles,
            "{}: a summary core's {} value tiles exceed the {} destination-register tiles of this compute config",
            operation_name,
            distribution.value_tiles_per_core,
            dest_tiles);
    }
    TT_FATAL(
        attrs.mode == RecurrentChunkScanMode::SUMMARY || (!attrs.tail && attrs.init),
        "{}: tail and init apply only to the summary",
        operation_name);
    TT_FATAL(
        !attrs.emit_outputs || (attrs.mode == RecurrentChunkScanMode::SUMMARY && attrs.groups_per_head == 1),
        "{}: emit_outputs requires a summary with one group per head",
        operation_name);
    if (attrs.emit_outputs) {
        const uint32_t block = emit_block_chunks(attrs);
        TT_FATAL(
            block > 0 && attrs.num_chunks % block == 0,
            "{}: an emitted terms block of {} chunks must divide the {} chunks",
            operation_name,
            block,
            attrs.num_chunks);
    }
}

RecurrentChunkScanOperation::spec_return_value_t RecurrentChunkScanOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t&) {
    const bool summary = attrs.mode == RecurrentChunkScanMode::SUMMARY;
    const auto output_dtype = DataType::BFLOAT16;
    const auto output_layout = TensorLayout(output_dtype, PageConfig(Layout::TILE), attrs.output_mem_config);
    const auto state_layout = TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), attrs.output_mem_config);
    // Summary structure is independent of actual_start: one [E | B] slot per segment kind.
    if (summary) {
        const uint32_t slots = attrs.tail ? 2 : 1;
        spec_return_value_t specs = {TensorSpec(
            Shape({slots, attrs.batch_heads, attrs.key_dim, attrs.key_dim + attrs.value_dim}), output_layout)};
        if (attrs.emit_outputs) {
            const auto fp32_layout = TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), attrs.output_mem_config);
            const auto emit_layout = TensorLayout(
                DataType::FLOAT32, PageConfig(Layout::TILE), attrs.emit_mem_config.value_or(attrs.output_mem_config));
            const uint32_t block = emit_block_chunks(attrs);
            specs.push_back(TensorSpec(
                Shape(
                    {attrs.batch_heads * (attrs.num_chunks / block),
                     2,
                     block * tt::constants::TILE_HEIGHT,
                     attrs.value_dim}),
                emit_layout));
            specs.push_back(TensorSpec(Shape({attrs.batch_heads, attrs.key_dim, attrs.value_dim}), fp32_layout));
            specs.push_back(TensorSpec(Shape({attrs.batch_heads, attrs.key_dim, attrs.value_dim}), fp32_layout));
        }
        return specs;
    }
    return {
        TensorSpec(
            Shape({attrs.batch_heads, attrs.num_chunks * tt::constants::TILE_HEIGHT, attrs.value_dim}), output_layout),
        TensorSpec(Shape({attrs.batch_heads, attrs.key_dim, attrs.value_dim}), state_layout)};
}

RecurrentChunkScanOperation::tensor_return_value_t RecurrentChunkScanOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    tensor_return_value_t outputs;
    for (const auto& spec : compute_output_specs(attrs, in)) {
        outputs.push_back(create_device_tensor(spec, in.v_beta.device()));
    }
    return outputs;
}

tt::tt_metal::operation::OpPerformanceModelGeneral<RecurrentChunkScanOperation::tensor_return_value_t>
RecurrentChunkScanOperation::create_op_performance_model(
    const operation_attributes_t& attrs, const tensor_args_t& in, tensor_return_value_t& outputs) {
    using namespace kda_performance_model;

    constexpr double chunk = tt::constants::TILE_HEIGHT;
    const double batch_heads = attrs.batch_heads;
    const double instances = batch_heads * attrs.num_chunks;
    const double key_dim = attrs.key_dim;
    const double value_dim = attrs.value_dim;
    KdaFpuWork work;
    if (attrs.mode == RecurrentChunkScanMode::RECURRENT) {
        work = {
            .fpu_matrix_flops = instances * (6.0 * chunk * key_dim * value_dim + 4.0 * chunk * chunk * value_dim),
            .fpu_multiply_ops = instances * key_dim * value_dim,
            // v_beta - kd S and the output add. The state update's matmul accumulates in DST and the packer adds the
            // change onto the state in L1, so neither is an FPU add.
            .fpu_add_ops = instances * 2.0 * chunk * value_dim,
        };
    } else {
        // As in the recurrence, the state update adds no FPU work beyond its matmul and multiply; publishing
        // E = (A + B) - B - I takes SFPU subtractions, which this FPU model does not count.
        work = {
            .fpu_matrix_flops = instances * (8.0 * chunk * key_dim * value_dim + 4.0 * chunk * chunk * value_dim),
            .fpu_multiply_ops = instances * 2.0 * key_dim * value_dim,
            .fpu_add_ops = instances * 2.0 * chunk * value_dim,
        };
        if (attrs.emit_outputs) {
            // compute_summary also emits q_decay @ S + intra @ v_new on both the zero and identity paths.
            work.fpu_matrix_flops += instances * 4.0 * chunk * (key_dim + chunk) * value_dim;
            work.fpu_add_ops += instances * 2.0 * chunk * value_dim;
        }
    }
    std::vector<const Tensor*> inputs = {
        &in.v_beta, &in.kd, &in.q_decay, &in.intra, &in.k_dec_t, &in.final_decay, &in.t_inv};
    if (in.group_entry_states) {
        inputs.push_back(&*in.group_entry_states);
    }
    if (in.tail_entry_states) {
        inputs.push_back(&*in.tail_entry_states);
    }

    return make_profiler_model(work, inputs, outputs, attrs.compute_kernel_config.math_fidelity);
}

std::vector<Tensor> recurrent_chunk_scan(
    const Tensor& v_beta,
    const Tensor& kd,
    const Tensor& q_decay,
    const Tensor& intra,
    const Tensor& k_dec_t,
    const Tensor& final_decay,
    const Tensor& t_inv,
    const std::optional<Tensor>& group_entry_states,
    const std::optional<Tensor>& tail_entry_states,
    RecurrentChunkScanMode mode,
    uint32_t groups_per_head,
    const MemoryConfig& output_mem_config,
    const DeviceComputeKernelConfig& compute_kernel_config,
    const Tensor& actual_start,
    uint32_t sequence_parallel_axis,
    const std::optional<Tensor>& actual_end,
    bool tail,
    bool init,
    bool emit_outputs,
    const std::optional<MemoryConfig>& emit_mem_config,
    bool parallel_paths,
    bool share_state_storage) {
    const auto& value_shape = v_beta.logical_shape();
    const auto& key_shape = kd.logical_shape();
    const std::string_view operation_name =
        mode == RecurrentChunkScanMode::RECURRENT ? "recurrent_chunk_scan" : "summarize_chunk_recurrence";
    TT_FATAL(value_shape.rank() == 4 && key_shape.rank() == 4, "{}: v_beta and kd must be rank 4", operation_name);
    return ttnn::device_operation::launch<RecurrentChunkScanOperation>(
        RecurrentChunkScanParams{
            .batch_heads = value_shape[0],
            .num_chunks = value_shape[1],
            .key_dim = key_shape[3],
            .value_dim = value_shape[3],
            .groups_per_head = groups_per_head,
            .mode = mode,
            .tail = tail,
            .init = init,
            .emit_outputs = emit_outputs,
            .parallel_paths = parallel_paths,
            .share_state_storage = share_state_storage,
            .emit_mem_config = emit_mem_config,
            .sequence_parallel_axis = sequence_parallel_axis,
            .output_mem_config = output_mem_config,
            .compute_kernel_config = compute_kernel_config},
        RecurrentChunkScanInputs{
            .v_beta = v_beta,
            .kd = kd,
            .q_decay = q_decay,
            .intra = intra,
            .k_dec_t = k_dec_t,
            .final_decay = final_decay,
            .t_inv = t_inv,
            .group_entry_states = group_entry_states,
            .tail_entry_states = tail_entry_states,
            .actual_start = actual_start,
            .actual_end = actual_end});
}

}  // namespace ttnn::experimental::prim
