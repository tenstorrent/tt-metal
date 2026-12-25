// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/kda/factory/chronology_binding.hpp"

#include "ttnn/operations/experimental/kda/recurrent_chunk_scan/device/recurrent_chunk_scan_program_factory.hpp"

#include <algorithm>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/specification/dataflow_buffer_spec.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/specification/semaphore_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/kda/factory/kda_factory_utils.hpp"

namespace ttnn::experimental::prim {
ttnn::device_operation::MeshWorkloadArtifacts RecurrentChunkScanProgramFactory::create_mesh_workload_artifacts(
    const RecurrentChunkScanParams& attrs,
    const RecurrentChunkScanInputs& in,
    std::vector<Tensor>& outputs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    const auto& v_beta_tensor = in.v_beta.mesh_tensor();
    const auto& kd_tensor = in.kd.mesh_tensor();
    const auto& q_decay_tensor = in.q_decay.mesh_tensor();
    const auto& intra_tensor = in.intra.mesh_tensor();
    const auto& k_dec_t_tensor = in.k_dec_t.mesh_tensor();
    const auto& final_decay_tensor = in.final_decay.mesh_tensor();
    const auto& t_inv_tensor = in.t_inv.mesh_tensor();
    const auto& device = v_beta_tensor.device();

    const uint32_t BH = attrs.batch_heads;
    const uint32_t NC = attrs.num_chunks;
    constexpr uint32_t Ct = 1;
    const uint32_t Kt = attrs.key_dim / tt::constants::TILE_WIDTH;
    const uint32_t Vt_full = attrs.value_dim / tt::constants::TILE_WIDTH;
    const bool summary = attrs.mode == RecurrentChunkScanMode::SUMMARY;
    // The summary also emits each chunk's output terms, which read q_decay and intra like the recurrence.
    const bool emit = attrs.emit_outputs;
    const bool reads_queries = !summary || emit;
    // Each pair owns one physical value tile. The two workers compute F(0)
    // and F(I) independently, sharing the existing per-head multicasts.
    const bool parallel = attrs.parallel_paths;
    const auto distribution = kda_factory_detail::distribute_value_blocks(
        device.compute_with_storage_grid_size(), BH, parallel ? 2 * Vt_full : Vt_full);
    const auto& cores = distribution.core_set;
    const uint32_t Vt = distribution.value_tiles_per_core;
    const uint32_t value_blocks = distribution.value_blocks;
    // A head's value blocks share every V-independent chunk input: value block 0 reads it once and multicasts it.
    const bool mcast_shared = value_blocks > 1;
    // An emitting summary drains one output pair per chunk, like the recurrence. With a single value
    // tile per worker and only the decay spilled, move k_dec_t and final_decay to the writer's NoC.
    // A non-emitting summary has no per-chunk drain and must keep all operands on the reader.
    const bool split_emitting_scan = emit && Vt == 1 && in.k_dec_t.memory_config().buffer_type() == BufferType::L1 &&
                                     in.final_decay.memory_config().buffer_type() == BufferType::DRAM;
    const bool late_on_writer = mcast_shared && (!summary || split_emitting_scan);
    const uint32_t cc = Ct * Ct;
    const uint32_t ck = Ct * Kt;
    const uint32_t cv = Ct * Vt;
    const uint32_t kv = Kt * Vt;
    const uint32_t kc = Kt * Ct;
    // A serial summary carries two seeds per value tile. Each parallel worker carries just one.
    const uint32_t paths = summary && !parallel ? 2 : 1;
    const uint32_t state_tiles = paths * kv;
    // Scratch holds one chunk's state or value projection, or its corrected value: one tile row per path.
    const uint32_t scratch_entries = paths * cv;

    const tt::tt_metal::KernelSpecName reader_kernel_name{"reader"};
    const tt::tt_metal::KernelSpecName writer_kernel_name{"writer"};
    const tt::tt_metal::KernelSpecName compute_kernel_name{"compute"};
    const tt::tt_metal::DFBSpecName state_dfb_name{"state"};
    const tt::tt_metal::DFBSpecName t_inv_dfb_name{"t_inv"};
    const tt::tt_metal::DFBSpecName v_beta_dfb_name{"v_beta"};
    const tt::tt_metal::DFBSpecName kd_dfb_name{"kd"};
    const tt::tt_metal::DFBSpecName q_decay_dfb_name{"q_decay"};
    const tt::tt_metal::DFBSpecName intra_dfb_name{"intra"};
    const tt::tt_metal::DFBSpecName state_ring_dfb_name{"state_ring"};
    const tt::tt_metal::DFBSpecName value_new_dfb_name{"value_new"};
    const tt::tt_metal::DFBSpecName final_decay_dfb_name{"final_decay"};
    const tt::tt_metal::DFBSpecName output_dfb_name{"output"};
    const tt::tt_metal::DFBSpecName output_intermediate_dfb_name{"output_intermediate"};
    const tt::tt_metal::DFBSpecName query_projection_dfb_name{"query_projection"};
    const tt::tt_metal::DFBSpecName k_decay_transposed_dfb_name{"k_decay_transposed"};
    const tt::tt_metal::DFBSpecName final_state_dfb_name{"final_state"};
    const tt::tt_metal::DFBSpecName scratch_dfb_name{"scratch"};
    const tt::tt_metal::DFBSpecName state_carry_dfb_name{"state_carry"};
    const tt::tt_metal::DFBSpecName identity_dfb_name{"identity"};
    const tt::tt_metal::DFBSpecName summary_head_output_dfb_name{"summary_head_output"};
    const tt::tt_metal::DFBSpecName summary_head_state_dfb_name{"summary_head_state"};
    const tt::tt_metal::DFBSpecName tail_entry_states_dfb_name{"tail_entry_states"};
    const tt::tt_metal::DFBSpecName chunk_base_dfb_name{"chunk_base"};
    const tt::tt_metal::DFBSpecName final_e_dfb_name{"final_e"};
    const tt::tt_metal::DFBSpecName final_b_dfb_name{"final_b"};

    const tt::tt_metal::SemaphoreSpecName ready_semaphore_name{"ready"};
    const tt::tt_metal::SemaphoreSpecName valid_semaphore_name{"valid"};
    const tt::tt_metal::SemaphoreSpecName ready_late_semaphore_name{"ready_late"};
    const tt::tt_metal::SemaphoreSpecName valid_late_semaphore_name{"valid_late"};
    const tt::tt_metal::SemaphoreSpecName pair_ready{"pair_ready"};
    const tt::tt_metal::SemaphoreSpecName pair_valid{"pair_valid"};
    const tt::tt_metal::TensorParamName v_beta_tensor_name{"v_beta"};
    const tt::tt_metal::TensorParamName kd_tensor_name{"kd"};
    const tt::tt_metal::TensorParamName q_decay_tensor_name{"q_decay"};
    const tt::tt_metal::TensorParamName intra_tensor_name{"intra"};
    const tt::tt_metal::TensorParamName k_decay_transposed_tensor_name{"k_decay_transposed"};
    const tt::tt_metal::TensorParamName final_decay_tensor_name{"final_decay"};
    const tt::tt_metal::TensorParamName t_inv_tensor_name{"t_inv"};
    const tt::tt_metal::TensorParamName group_entry_states_tensor_name{"group_entry_states"};
    const tt::tt_metal::TensorParamName tail_entry_states_tensor_name{"tail_entry_states"};
    const tt::tt_metal::TensorParamName output_tensor_name{"output"};
    const tt::tt_metal::TensorParamName final_state_tensor_name{"final_state"};
    const tt::tt_metal::TensorParamName terms_tensor_name{"terms"};
    const tt::tt_metal::TensorParamName final_e_tensor_name{"final_e"};
    const tt::tt_metal::TensorParamName final_b_tensor_name{"final_b"};

    const auto fp32 = tt::DataFormat::Float32;
    const auto output_format = tt::DataFormat::Float16_b;
    const tt::tt_metal::DFBSpecName transport_state_dfb_name{"transport_state"};
    const tt::tt_metal::DFBSpecName zero_tile_dfb_name{"zero_tile"};
    const auto input_format = [](const Tensor& tensor) {
        return tt::tt_metal::datatype_to_dataformat_converter(tensor.dtype());
    };
    const auto make_dfb = [](const tt::tt_metal::DFBSpecName& name, uint32_t entries, tt::DataFormat format) {
        return tt::tt_metal::DataflowBufferSpec{
            .unique_id = name,
            .entry_size = tt::tile_size(format),
            .num_entries = entries,
            .data_format_metadata = format};
    };
    auto ring = make_dfb(state_ring_dfb_name, state_tiles, fp32);
    auto carry = make_dfb(state_carry_dfb_name, state_tiles, fp32);
    if (attrs.share_state_storage) {
        // Both buffers belong exclusively to the compute kernel. Accumulate
        // into the ring once and use the UnpackToDest view only at a segment
        // boundary, as in the relay's matmul and exact views of its seed.
        ring.advanced_options.alias_with = {state_carry_dfb_name};
        carry.advanced_options.alias_with = {state_ring_dfb_name};
    }
    const uint32_t split_head_tiles = summary ? Vt : 1;
    const uint32_t tail_entry_states_tiles = !summary ? kv : 1;
    tt::tt_metal::Group<tt::tt_metal::DataflowBufferSpec> dfbs = {
        make_dfb(state_dfb_name, state_tiles, fp32),
        make_dfb(t_inv_dfb_name, 2 * cc, input_format(in.t_inv)),
        make_dfb(v_beta_dfb_name, 2 * cv, input_format(in.v_beta)),
        make_dfb(kd_dfb_name, 2 * ck, input_format(in.kd)),
        make_dfb(q_decay_dfb_name, reads_queries ? 2 * ck : 1, reads_queries ? input_format(in.q_decay) : fp32),
        make_dfb(intra_dfb_name, reads_queries ? 2 * cc : 1, reads_queries ? input_format(in.intra) : fp32),
        // Exactly one state: the update pops it and re-reserves the same tiles, then accumulates onto them in place.
        std::move(ring),
        make_dfb(value_new_dfb_name, paths * cv, fp32),
        make_dfb(final_decay_dfb_name, 2 * Kt, input_format(in.final_decay)),
        make_dfb(output_dfb_name, summary ? kv : 2 * cv, output_format),
        // Two otherwise idle recurrence buffers carry the FP32 identity path
        // to its zero-path partner. Outbound final_state, inbound output_intermediate.
        make_dfb(output_intermediate_dfb_name, parallel ? kv : (summary ? 1 : cv), fp32),
        // The recurrence's q_decay @ state, computed early so its latency hides behind the dependent stages.
        make_dfb(query_projection_dfb_name, reads_queries ? paths * cv : 1, fp32),
        make_dfb(k_decay_transposed_dfb_name, 2 * kc, input_format(in.k_dec_t)),
        make_dfb(final_state_dfb_name, summary && !parallel ? 1 : state_tiles, fp32),
        make_dfb(transport_state_dfb_name, summary ? kv : 1, tt::DataFormat::Float16_b),
        make_dfb(scratch_dfb_name, scratch_entries, fp32),
        // UnpackToDest view for exact state export.
        std::move(carry),
        make_dfb(identity_dfb_name, 1, fp32),  // I, seeded by the reader in summary mode
        // ProgramSpec names must exist even when if-constexpr discards their
        // users. Give inactive-mode buffers one tile instead of reserving every
        // summary and recurrent restart payload simultaneously.
        make_dfb(summary_head_output_dfb_name, split_head_tiles, output_format),
        make_dfb(summary_head_state_dfb_name, split_head_tiles, output_format),
        make_dfb(tail_entry_states_dfb_name, tail_entry_states_tiles, fp32),
        // A zero tile from which the summary writer fills slots without a valid segment with the identity map (0, 0).
        make_dfb(zero_tile_dfb_name, 1, output_format),
        // The emitted output terms: a chunk's rows on both paths (F(0) and F(I)), and the last segment's FP32
        // transform.
        make_dfb(chunk_base_dfb_name, emit ? 2 * paths * cv : 1, fp32),
        make_dfb(final_e_dfb_name, emit ? kv : 1, fp32),
        make_dfb(final_b_dfb_name, emit ? kv : 1, fp32),
    };

    tt::tt_metal::KernelSpec reader{
        .unique_id = reader_kernel_name,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/kda/recurrent_chunk_scan/device/kernels/dataflow/"
            "reader_recurrent_chunk_scan.cpp",
        .dfb_bindings =
            {
                tt::tt_metal::ProducerOf(state_dfb_name, "state"),
                tt::tt_metal::ProducerOf(t_inv_dfb_name, "t_inv"),
                tt::tt_metal::ProducerOf(v_beta_dfb_name, "v_beta"),
                tt::tt_metal::ProducerOf(kd_dfb_name, "kd"),
                tt::tt_metal::ProducerOf(q_decay_dfb_name, "q_decay"),
                tt::tt_metal::ProducerOf(intra_dfb_name, "intra"),
                tt::tt_metal::ProducerOf(tail_entry_states_dfb_name, "tail_entry_states"),
                tt::tt_metal::ProducerOf(identity_dfb_name, "identity"),
            },
        .tensor_bindings =
            {
                tt::tt_metal::TensorBinding{v_beta_tensor_name, "v_beta"},
                tt::tt_metal::TensorBinding{kd_tensor_name, "kd"},
                tt::tt_metal::TensorBinding{k_decay_transposed_tensor_name, "k_decay_transposed"},
                tt::tt_metal::TensorBinding{final_decay_tensor_name, "final_decay"},
                tt::tt_metal::TensorBinding{t_inv_tensor_name, "t_inv"},
            },
        .compile_time_args =
            {{"Ct", Ct},
             {"Kt", Kt},
             {"Vt", Vt},
             {"Vt_full", Vt_full},
             {"summary", static_cast<uint32_t>(summary)},
             {"emit_outputs", static_cast<uint32_t>(emit)},
             {"parallel_paths", static_cast<uint32_t>(parallel)},
             {"groups_per_head", attrs.groups_per_head},
             {"mcast_shared", static_cast<uint32_t>(mcast_shared)},
             {"late_on_writer", static_cast<uint32_t>(late_on_writer)}},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"head", "value_block", "num_chunks", "peer_x0", "peer_y0", "peer_x1", "peer_y1", "receivers"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    reader.semaphore_bindings.push_back(tt::tt_metal::SemaphoreBinding{ready_semaphore_name, "ready"});
    reader.semaphore_bindings.push_back(tt::tt_metal::SemaphoreBinding{valid_semaphore_name, "valid"});
    // The queries feed the recurrence and the emitting summary; the entry states feed the recurrence. The discarded
    // branches are still parsed, so aliases provide their binding names without extra parameters.
    reader.tensor_bindings.push_back(
        tt::tt_metal::TensorBinding{reads_queries ? q_decay_tensor_name : v_beta_tensor_name, "q_decay"});
    reader.tensor_bindings.push_back(
        tt::tt_metal::TensorBinding{reads_queries ? intra_tensor_name : t_inv_tensor_name, "intra"});
    reader.tensor_bindings.push_back(tt::tt_metal::TensorBinding{
        summary ? v_beta_tensor_name : group_entry_states_tensor_name, "group_entry_states"});
    reader.tensor_bindings.push_back(
        tt::tt_metal::TensorBinding{summary ? v_beta_tensor_name : tail_entry_states_tensor_name, "tail_entry_states"});

    tt::tt_metal::KernelSpec writer{
        .unique_id = writer_kernel_name,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/kda/recurrent_chunk_scan/device/kernels/dataflow/"
            "writer_recurrent_chunk_scan.cpp",
        .dfb_bindings =
            {
                tt::tt_metal::ConsumerOf(output_dfb_name, "output"),
                tt::tt_metal::ConsumerOf(summary ? transport_state_dfb_name : final_state_dfb_name, "final_state"),
                tt::tt_metal::ConsumerOf(summary_head_output_dfb_name, "summary_head_output"),
                tt::tt_metal::ConsumerOf(summary_head_state_dfb_name, "summary_head_state"),
                tt::tt_metal::ConsumerOf(summary ? final_state_dfb_name : transport_state_dfb_name, "unused_state"),
                tt::tt_metal::ProducerOf(zero_tile_dfb_name, "zero_tile"),
                tt::tt_metal::ConsumerOf(zero_tile_dfb_name, "zero_tile"),
                tt::tt_metal::ConsumerOf(chunk_base_dfb_name, "chunk_base"),
                tt::tt_metal::ConsumerOf(final_e_dfb_name, "final_e"),
                tt::tt_metal::ConsumerOf(final_b_dfb_name, "final_b"),
            },
        // The packed summary is the only summary output; its writer still parses the recurrence's final_state.
        .tensor_bindings =
            {tt::tt_metal::TensorBinding{output_tensor_name, "output"},
             tt::tt_metal::TensorBinding{summary ? output_tensor_name : final_state_tensor_name, "final_state"}},
        .compile_time_args =
            {{"Ct", Ct},
             {"Kt", Kt},
             {"Vt", Vt},
             {"Vt_full", Vt_full},
             // Only the summary writer addresses slots by head count; keep the recurrence binary BH-independent.
             {"batch_heads", summary ? BH : 0},
             {"summary", static_cast<uint32_t>(summary)},
             {"tail", static_cast<uint32_t>(attrs.tail)},
             {"init", static_cast<uint32_t>(attrs.init)},
             {"emit_outputs", static_cast<uint32_t>(emit)},
             {"parallel_paths", static_cast<uint32_t>(parallel)},
             {"emit_block_chunks", emit ? emit_block_chunks(attrs) : 1},
             {"late_on_writer", static_cast<uint32_t>(late_on_writer)}},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"head",
                  "value_block",
                  "num_chunks",
                  "group",
                  "peer_x0",
                  "peer_y0",
                  "peer_x1",
                  "peer_y1",
                  "receivers",
                  "pair_x",
                  "pair_y"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // The state update's inputs come from whichever kernel multicasts them.
    auto& late_producer = late_on_writer ? writer : reader;
    late_producer.dfb_bindings.push_back(tt::tt_metal::ProducerOf(k_decay_transposed_dfb_name, "k_decay_transposed"));
    late_producer.dfb_bindings.push_back(tt::tt_metal::ProducerOf(final_decay_dfb_name, "final_decay"));
    writer.tensor_bindings.push_back(tt::tt_metal::TensorBinding{k_decay_transposed_tensor_name, "k_decay_transposed"});
    writer.tensor_bindings.push_back(tt::tt_metal::TensorBinding{final_decay_tensor_name, "final_decay"});
    writer.semaphore_bindings.push_back(tt::tt_metal::SemaphoreBinding{ready_late_semaphore_name, "ready_late"});
    writer.semaphore_bindings.push_back(tt::tt_metal::SemaphoreBinding{valid_late_semaphore_name, "valid_late"});
    // Semaphore binding tokens are unconditional in the kernel header. No
    // extra semaphores are allocated or accessed with the serial policy.
    writer.semaphore_bindings.push_back(
        tt::tt_metal::SemaphoreBinding{parallel ? pair_ready : ready_semaphore_name, "pair_ready"});
    writer.semaphore_bindings.push_back(
        tt::tt_metal::SemaphoreBinding{parallel ? pair_valid : valid_semaphore_name, "pair_valid"});

    // The emitted terms' tensors; without them the writer's names alias the output.
    const auto emitted = [&](const tt::tt_metal::TensorParamName& name) { return emit ? name : output_tensor_name; };
    writer.tensor_bindings.push_back(tt::tt_metal::TensorBinding{emitted(terms_tensor_name), "terms"});
    writer.tensor_bindings.push_back(tt::tt_metal::TensorBinding{emitted(final_e_tensor_name), "final_e"});
    writer.tensor_bindings.push_back(tt::tt_metal::TensorBinding{emitted(final_b_tensor_name), "final_b"});

    auto compute_hw = ttnn::to_compute_hardware_config(attrs.compute_kernel_config);
    auto& unpack_modes = compute_hw.unpack_modes;
    for (const auto& name :
         {t_inv_dfb_name,
          v_beta_dfb_name,
          kd_dfb_name,
          q_decay_dfb_name,
          intra_dfb_name,
          state_ring_dfb_name,
          value_new_dfb_name,
          final_decay_dfb_name,
          output_dfb_name,
          output_intermediate_dfb_name,
          query_projection_dfb_name,
          k_decay_transposed_dfb_name,
          final_state_dfb_name,
          scratch_dfb_name,
          summary_head_output_dfb_name,
          summary_head_state_dfb_name}) {
        unpack_modes[name] = tt::tt_metal::UnpackMode::UnpackToSrc;
    }
    // Seeds and the carry reach DST unrounded: they are only copied, never FPU operands, so the FP32 state is exact.
    // The identity tile is only copied too, as in affine_exclusive_scan.
    for (const auto& name : {state_dfb_name, tail_entry_states_dfb_name, state_carry_dfb_name, identity_dfb_name}) {
        unpack_modes[name] = tt::tt_metal::UnpackMode::UnpackToDest;
    }
    if (parallel) {
        unpack_modes[output_intermediate_dfb_name] = tt::tt_metal::UnpackMode::UnpackToDest;
    }
    tt::tt_metal::KernelSpec compute{
        .unique_id = compute_kernel_name,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/kda/recurrent_chunk_scan/device/kernels/compute/"
            "recurrent_chunk_scan.cpp",
        .compiler_options = {.opt_level = tt::tt_metal::KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                tt::tt_metal::ConsumerOf(state_dfb_name, "state"),
                tt::tt_metal::ConsumerOf(t_inv_dfb_name, "t_inv"),
                tt::tt_metal::ConsumerOf(v_beta_dfb_name, "v_beta"),
                tt::tt_metal::ConsumerOf(kd_dfb_name, "kd"),
                tt::tt_metal::ConsumerOf(q_decay_dfb_name, "q_decay"),
                tt::tt_metal::ConsumerOf(intra_dfb_name, "intra"),
                tt::tt_metal::ProducerOf(state_ring_dfb_name, "state_ring"),
                tt::tt_metal::ConsumerOf(state_ring_dfb_name, "state_ring"),
                tt::tt_metal::ProducerOf(value_new_dfb_name, "value_new"),
                tt::tt_metal::ConsumerOf(value_new_dfb_name, "value_new"),
                tt::tt_metal::ConsumerOf(final_decay_dfb_name, "final_decay"),
                tt::tt_metal::ProducerOf(output_dfb_name, "output"),
                tt::tt_metal::ConsumerOf(output_intermediate_dfb_name, "output_intermediate"),
                tt::tt_metal::ProducerOf(query_projection_dfb_name, "query_projection"),
                tt::tt_metal::ConsumerOf(query_projection_dfb_name, "query_projection"),
                tt::tt_metal::ConsumerOf(k_decay_transposed_dfb_name, "k_decay_transposed"),
                tt::tt_metal::ProducerOf(final_state_dfb_name, "final_state"),
                tt::tt_metal::ProducerOf(transport_state_dfb_name, "transport_state"),
                tt::tt_metal::ProducerOf(scratch_dfb_name, "scratch"),
                tt::tt_metal::ConsumerOf(scratch_dfb_name, "scratch"),
                tt::tt_metal::ProducerOf(state_carry_dfb_name, "state_carry"),
                tt::tt_metal::ConsumerOf(state_carry_dfb_name, "state_carry"),
                tt::tt_metal::ConsumerOf(identity_dfb_name, "identity"),
                tt::tt_metal::ProducerOf(summary_head_output_dfb_name, "summary_head_output"),
                tt::tt_metal::ProducerOf(summary_head_state_dfb_name, "summary_head_state"),
                tt::tt_metal::ConsumerOf(tail_entry_states_dfb_name, "tail_entry_states"),
                tt::tt_metal::ProducerOf(chunk_base_dfb_name, "chunk_base"),
                tt::tt_metal::ProducerOf(final_e_dfb_name, "final_e"),
                tt::tt_metal::ProducerOf(final_b_dfb_name, "final_b"),
            },
        .compile_time_args =
            {{"Ct", Ct},
             {"Kt", Kt},
             {"Vt", Vt},
             {"summary", static_cast<uint32_t>(summary)},
             {"emit_outputs", static_cast<uint32_t>(emit)},
             {"parallel_paths", static_cast<uint32_t>(parallel)},
             {"share_state_storage", static_cast<uint32_t>(attrs.share_state_storage)}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_chunks", "group", "value_block"}},
        .hw_config = std::move(compute_hw),
    };
    (parallel ? writer : compute)
        .dfb_bindings.push_back(tt::tt_metal::ProducerOf(output_intermediate_dfb_name, "output_intermediate"));
    tt::tt_metal::KernelRunArgs reader_run_args{.kernel = reader_kernel_name};
    tt::tt_metal::KernelRunArgs writer_run_args{.kernel = writer_kernel_name};
    tt::tt_metal::KernelRunArgs compute_run_args{.kernel = compute_kernel_name};
    for (uint32_t index = 0; index < distribution.cores.size(); ++index) {
        const auto& core = distribution.cores[index];
        const uint32_t head = distribution.head[index];
        const uint32_t value_block = distribution.value_block[index];
        const uint32_t group = head % attrs.groups_per_head;
        // The reader multicasts on NoC 0, so its segment starts at the lowest coordinate.
        const auto peers = kda_factory_detail::value_block_peers(device, distribution, index);
        tt::tt_metal::AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"head", head},
             {"value_block", value_block},
             {"num_chunks", NC},
             {"peer_x0", peers.x0},
             {"peer_y0", peers.y0},
             {"peer_x1", peers.x1},
             {"peer_y1", peers.y1},
             {"receivers", value_blocks - 1}});
        // The writer multicasts on NoC 1, so its segment starts at the highest coordinate; receivers address the
        // sender.
        const bool sender = value_block == 0;
        const auto partner = parallel ? device.worker_core_from_logical_core(distribution.cores[index ^ 1])
                                      : tt::tt_metal::CoreCoord{0, 0};
        tt::tt_metal::AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"head", head},
             {"value_block", value_block},
             {"num_chunks", NC},
             {"group", group},
             {"peer_x0", sender ? peers.x1 : peers.x0},
             {"peer_y0", sender ? peers.y1 : peers.y0},
             {"peer_x1", sender ? peers.x0 : peers.x1},
             {"peer_y1", sender ? peers.y0 : peers.y1},
             {"receivers", value_blocks - 1},
             {"pair_x", static_cast<uint32_t>(partner.x)},
             {"pair_y", static_cast<uint32_t>(partner.y)}});
        tt::tt_metal::AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values,
            core,
            {{"num_chunks", NC}, {"group", group}, {"value_block", value_block}});
    }

    tt::tt_metal::Group<tt::tt_metal::TensorParameter> tensor_parameters = {
        tt::tt_metal::TensorParameter{.unique_id = v_beta_tensor_name, .spec = v_beta_tensor.tensor_spec()},
        tt::tt_metal::TensorParameter{.unique_id = kd_tensor_name, .spec = kd_tensor.tensor_spec()},
        tt::tt_metal::TensorParameter{
            .unique_id = k_decay_transposed_tensor_name, .spec = k_dec_t_tensor.tensor_spec()},
        tt::tt_metal::TensorParameter{.unique_id = final_decay_tensor_name, .spec = final_decay_tensor.tensor_spec()},
        tt::tt_metal::TensorParameter{.unique_id = t_inv_tensor_name, .spec = t_inv_tensor.tensor_spec()},
        tt::tt_metal::TensorParameter{.unique_id = output_tensor_name, .spec = outputs[0].mesh_tensor().tensor_spec()},
    };
    if (!summary) {
        tensor_parameters.push_back(tt::tt_metal::TensorParameter{
            .unique_id = final_state_tensor_name, .spec = outputs[1].mesh_tensor().tensor_spec()});
    }
    if (emit) {
        for (const auto& [index, name] :
             {std::pair{1u, terms_tensor_name},
              std::pair{2u, final_e_tensor_name},
              std::pair{3u, final_b_tensor_name}}) {
            tensor_parameters.push_back(
                tt::tt_metal::TensorParameter{.unique_id = name, .spec = outputs[index].mesh_tensor().tensor_spec()});
        }
    }
    if (reads_queries) {
        tensor_parameters.push_back(
            tt::tt_metal::TensorParameter{.unique_id = q_decay_tensor_name, .spec = q_decay_tensor.tensor_spec()});
        tensor_parameters.push_back(
            tt::tt_metal::TensorParameter{.unique_id = intra_tensor_name, .spec = intra_tensor.tensor_spec()});
    }
    if (!summary) {
        tensor_parameters.push_back(tt::tt_metal::TensorParameter{
            .unique_id = group_entry_states_tensor_name, .spec = in.group_entry_states->mesh_tensor().tensor_spec()});
        tensor_parameters.push_back(tt::tt_metal::TensorParameter{
            .unique_id = tail_entry_states_tensor_name, .spec = in.tail_entry_states->mesh_tensor().tensor_spec()});
    }

    tt::tt_metal::ProgramSpec spec{
        .name = summary ? "summarize_chunk_recurrence" : "recurrent_chunk_scan",
        .dataflow_buffers = std::move(dfbs),
        .semaphores =
            {
                tt::tt_metal::SemaphoreSpec{.unique_id = ready_semaphore_name, .target_nodes = cores},
                tt::tt_metal::SemaphoreSpec{.unique_id = valid_semaphore_name, .target_nodes = cores},
                tt::tt_metal::SemaphoreSpec{.unique_id = ready_late_semaphore_name, .target_nodes = cores},
                tt::tt_metal::SemaphoreSpec{.unique_id = valid_late_semaphore_name, .target_nodes = cores},
            },
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = {tt::tt_metal::WorkUnitSpec{
            .name = "main",
            .kernels = {reader_kernel_name, writer_kernel_name, compute_kernel_name},
            .target_nodes = cores}},
    };
    if (parallel) {
        spec.semaphores.push_back(tt::tt_metal::SemaphoreSpec{.unique_id = pair_ready, .target_nodes = cores});
        spec.semaphores.push_back(tt::tt_metal::SemaphoreSpec{.unique_id = pair_valid, .target_nodes = cores});
    }
    tt::tt_metal::ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};
    run_args.tensor_args = {
        {v_beta_tensor_name, v_beta_tensor},
        {kd_tensor_name, kd_tensor},
        {k_decay_transposed_tensor_name, k_dec_t_tensor},
        {final_decay_tensor_name, final_decay_tensor},
        {t_inv_tensor_name, t_inv_tensor},
        {output_tensor_name, outputs[0].mesh_tensor()},
    };
    if (!summary) {
        run_args.tensor_args.emplace(final_state_tensor_name, outputs[1].mesh_tensor());
    }
    if (reads_queries) {
        run_args.tensor_args.emplace(q_decay_tensor_name, q_decay_tensor);
        run_args.tensor_args.emplace(intra_tensor_name, intra_tensor);
    }
    if (emit) {
        run_args.tensor_args.emplace(terms_tensor_name, outputs[1].mesh_tensor());
        run_args.tensor_args.emplace(final_e_tensor_name, outputs[2].mesh_tensor());
        run_args.tensor_args.emplace(final_b_tensor_name, outputs[3].mesh_tensor());
    }
    if (!summary) {
        run_args.tensor_args.emplace(group_entry_states_tensor_name, in.group_entry_states->mesh_tensor());
        run_args.tensor_args.emplace(tail_entry_states_tensor_name, in.tail_entry_states->mesh_tensor());
    }

    kda_factory_detail::bind_chronology(spec, run_args, in.actual_start, reader, compute);
    kda_factory_detail::bind_actual_end(spec, run_args, in.actual_end, reader);
    // The writer reads the chronology channel on the same condition as the reader publishes it.
    writer.compile_time_args.insert({"has_actual_end", static_cast<uint32_t>(in.actual_end.has_value())});
    if (summary || in.actual_end.has_value()) {
        const tt::tt_metal::DFBSpecName writer_chronology{"chronology_writer"};
        spec.dataflow_buffers.push_back({
            .unique_id = writer_chronology,
            .entry_size = 32,
            .num_entries = 1,
            .data_format_metadata = tt::DataFormat::UInt32,
        });
        reader.dfb_bindings.push_back(tt::tt_metal::ProducerOf(writer_chronology, "chronology_writer"));
        writer.dfb_bindings.push_back(tt::tt_metal::ConsumerOf(writer_chronology, "chronology_writer"));
    }
    spec.kernels = {std::move(reader), std::move(writer), std::move(compute)};
    return kda_factory_detail::chronology_workload(
        ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)},
        tensor_coords,
        device,
        attrs.sequence_parallel_axis,
        attrs.num_chunks * attrs.groups_per_head * tt::constants::TILE_HEIGHT,
        reader_kernel_name);
}

}  // namespace ttnn::experimental::prim
