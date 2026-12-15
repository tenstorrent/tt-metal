// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Program factory for fused_recurrent_gated_delta_rule.
// Parallelism: one Tensix core per unit, a unit being one V-slice of one (b, hv) head (kernels/
// fused_recurrent_gdn_units.hpp); each core walks the T token axis sequentially, holding its slice of the
// recurrent state S [K, V / NV] on-core. All math is in the compute kernel (the two-pass
// recurrence of kernels/compute/fused_recurrent_gdn_math.hpp), derived from flash-linear-attention
// `naive_recurrent_gated_delta_rule`.
//
// The dataflow-buffer plan (tile dims, which buffers unpack straight into fp32 DEST, the state views) is the shared
// header kernels/fused_recurrent_gdn_cb.hpp; the reader builds the tiny 16x32 / 32x16 token tiles
// from the layer's own tensors (face-row gathers, GQA, bf16 widened), the writer writes the 2 KB o tiles into 4 KB
// output pages. Every runtime argument is common to the cores; a kernel takes its unit from its coordinates.

#include "fused_recurrent_gated_delta_rule_program_factory.hpp"

#include <algorithm>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "kernels/fused_recurrent_gdn_cb.hpp"
#include "kernels/fused_recurrent_gdn_units.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

using namespace tt::tt_metal;
using namespace tt::constants;

namespace ttnn::prim {

namespace cb = gdn_decode_cb;

namespace {

// The tensor parameter names (a named namespace: a unity build shares the unnamed one with other factories).
namespace gdn_tensors {
const TensorParamName Q{"q"};
const TensorParamName K{"k"};
const TensorParamName V{"v"};
const TensorParamName G{"g"};
const TensorParamName BETA{"beta"};
const TensorParamName INITIAL_STATE{"initial_state"};
const TensorParamName BLOCK_IDX{"block_idx"};
const TensorParamName O{"o"};
const TensorParamName STATE{"state"};
}  // namespace gdn_tensors

// The tensor bindings by name, for the cache miss and every cache hit.
decltype(ProgramRunArgs::tensor_args) gdn_tensor_run_args(
    const FusedRecurrentGatedDeltaRuleInputs& in, const std::vector<Tensor>& outputs) {
    using namespace gdn_tensors;
    decltype(ProgramRunArgs::tensor_args) tensor_args = {
        {Q, in.q.mesh_tensor()},
        {K, in.k.mesh_tensor()},
        {V, in.v.mesh_tensor()},
        {G, in.g.mesh_tensor()},
        {BETA, in.beta.mesh_tensor()},
        {O, outputs[0].mesh_tensor()},
        {STATE, outputs[1].mesh_tensor()},
    };
    if (in.initial_state.has_value()) {
        tensor_args.emplace(INITIAL_STATE, in.initial_state->mesh_tensor());
    }
    if (in.initial_state_block_idx.has_value()) {
        tensor_args.emplace(BLOCK_IDX, in.initial_state_block_idx->mesh_tensor());
    }
    return tensor_args;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts FusedRecurrentGatedDeltaRuleProgramFactory::create_program_artifacts(
    const FusedRecurrentGatedDeltaRuleParams& attrs,
    const FusedRecurrentGatedDeltaRuleInputs& in,
    std::vector<Tensor>& outputs) {
    using namespace gdn_tensors;
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const ScratchpadSpecName ZERO32{cb::names[cb::zero32]};
    const ScratchpadSpecName RAW64{cb::names[cb::raw64]};
    const ScratchpadSpecName BLKIDX{cb::names[cb::blkidx]};
    const ScratchpadSpecName OBF16{cb::names[cb::obf16]};
    const std::string kdir = "ttnn/cpp/ttnn/operations/transformer/fused_recurrent_gated_delta_rule/device/kernels/";

    const uint32_t BH = attrs.BH;
    const uint32_t T = attrs.T;
    const uint32_t Kt = attrs.key_dim / TILE_WIDTH;
    const uint32_t Vt = attrs.val_dim / TILE_WIDTH;
    const uint32_t per_token = attrs.output_per_token_state ? 1u : 0u;
    const bool ring = in.initial_state_block_idx.has_value();
    const uint32_t use_blk_idx = ring ? 1u : 0u;
    // The [BH] index vector is one ROW_MAJOR page; the aligned page size keeps the DRAM read aligned.
    const uint32_t blk_page_bytes = ring ? in.initial_state_block_idx->buffer()->aligned_page_size() : 0u;

    // The geometry: N units, one per core; a unit holds Vs of the head's Vt V tile columns.
    const uint32_t NV = attrs.num_slices;
    const uint32_t Vs = Vt / NV;
    const uint32_t kvs = Kt * Vs;  // the state tiles of one unit
    const uint32_t N = BH * NV;
    const uint32_t C = attrs.num_cores;
    const uint32_t has_state = in.initial_state.has_value() ? 1u : 0u;  // else the reader builds a zero state
    const uint32_t in_bf16 = in.q.dtype() == tt::tt_metal::DataType::BFLOAT16 ? 1u : 0u;
    const uint32_t g_bf16 = in.g.dtype() == tt::tt_metal::DataType::BFLOAT16 ? 1u : 0u;
    const uint32_t b_bf16 = in.beta.dtype() == tt::tt_metal::DataType::BFLOAT16 ? 1u : 0u;
    const bool any_bf16 = in_bf16 || g_bf16 || b_bf16;
    const uint32_t o_bf16 = outputs[0].dtype() == tt::tt_metal::DataType::BFLOAT16 ? 1u : 0u;

    auto* device = in.q.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t grid_y = grid.y;
    TT_FATAL(
        C == N && C <= grid.x * grid_y,
        "fused_recurrent_gated_delta_rule: this build runs one unit per core, got {} units on {} cores of {}",
        N,
        C,
        grid.x * grid_y);

    std::set<CoreRange> core_set;
    for (uint32_t c = 0; c < C; c++) {
        // Core c is at (c / grid_y, c % grid_y): the kernels recover c = x * grid_y + y from their coordinates and
        // their units from the shared map.
        const CoreCoord core{c / grid_y, c % grid_y};
        core_set.insert(CoreRange{core, core});
    }
    CoreRangeSet cores{core_set};

    ProgramSpec spec;
    spec.name = "fused_recurrent_gated_delta_rule";
    spec.tensor_parameters = {
        TensorParameter{.unique_id = Q, .spec = in.q.tensor_spec()},
        TensorParameter{.unique_id = K, .spec = in.k.tensor_spec()},
        TensorParameter{.unique_id = V, .spec = in.v.tensor_spec()},
        TensorParameter{.unique_id = G, .spec = in.g.tensor_spec()},
        TensorParameter{.unique_id = BETA, .spec = in.beta.tensor_spec()},
        TensorParameter{.unique_id = O, .spec = outputs[0].tensor_spec()},
        TensorParameter{.unique_id = STATE, .spec = outputs[1].tensor_spec()},
    };
    if (has_state) {
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = INITIAL_STATE, .spec = in.initial_state->tensor_spec()});
    }
    if (ring) {
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = BLOCK_IDX, .spec = in.initial_state_block_idx->tensor_spec()});
    }

    KernelSpec reader{
        .unique_id = READER,
        .source = kdir + "dataflow/reader_fused_recurrent_gated_delta_rule.cpp",
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = Q, .accessor_name = "q"},
                TensorBinding{.tensor_parameter_name = K, .accessor_name = "k"},
                TensorBinding{.tensor_parameter_name = V, .accessor_name = "v"},
                // the log decay; the kernel takes exp(g)
                TensorBinding{.tensor_parameter_name = G, .accessor_name = "g"},
                TensorBinding{.tensor_parameter_name = BETA, .accessor_name = "beta"},
            },
        .compile_time_args =
            {
                {"Kt", Kt},
                {"Vt", Vt},
                {"use_blk_idx", use_blk_idx},
                {"has_state", has_state},
                {"in_bf16", in_bf16},
                {"g_bf16", g_bf16},
                {"b_bf16", b_bf16},
                {"H", attrs.H},
                {"HV", attrs.HV},
                {"G", attrs.HV / attrs.H},
                {"NV", NV},
            },
        .runtime_arg_schema = {.common_runtime_arg_names = {"T", "BH", "grid_y", "N", "C"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    if (has_state) {
        reader.tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = INITIAL_STATE, .accessor_name = "s0"});
    }
    if (ring) {
        reader.tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = BLOCK_IDX, .accessor_name = "blk_idx"});
    }

    KernelSpec writer{
        .unique_id = WRITER,
        .source = kdir + "dataflow/writer_fused_recurrent_gated_delta_rule.cpp",
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = O, .accessor_name = "o"},
                TensorBinding{.tensor_parameter_name = STATE, .accessor_name = "state"},
            },
        .compile_time_args =
            {
                {"Kt", Kt},
                {"Vt", Vt},
                {"per_token", per_token},
                {"ring", use_blk_idx},
                {"o_bf16", o_bf16},
                {"HV", attrs.HV},
                {"NV", NV},
            },
        .runtime_arg_schema = {.common_runtime_arg_names = {"T", "BH", "grid_y", "N", "C"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Honor the caller's fidelity / fp32 DEST / sync settings (the public wrapper defaults to HiFi4, fp32 acc).
    // The SFPU precision is pinned to Precise: the kernel computes exp(g) on the SFPU and the recurrence's bits are a
    // compatibility contract (the identity and digest tests), so the approximate exp is never used.
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), attrs.compute_kernel_config);
    (void)math_approx_mode;
    (void)packer_l1_acc;
    ComputeHardwareConfig compute_hw{
        .fpu_math_fidelity = math_fidelity,
        .sfpu_precision_mode = Precision::Precise,
        .enable_32_bit_dest = fp32_dest_acc_en,
        .double_buffer_dest = !dst_full_sync_en,
    };
    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = kdir + "compute/fused_recurrent_gated_delta_rule.cpp",
        // Legacy compute kernels default to -O3; Metal 2.0 defaults every kernel to -O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .compile_time_args =
            {{"Kt", Kt}, {"Vs", Vs}, {"per_token", per_token}, {"norm", attrs.use_qk_l2norm_in_kernel ? 1u : 0u}},
        .runtime_arg_schema = {.common_runtime_arg_names = {"T", "scale_bits"}},
        .hw_config = ComputeHardwareConfig{},
    };

    // Every dataflow buffer holds n_tiles fp32 tiles of the dims the shared plan assigns, bound at `producer` and
    // `consumer` (the same kernel for a compute-internal buffer). A buffer the plan lists as read only by copy_tile
    // unpacks straight into fp32 DEST (an exact copy; the default route truncates fp32 to tf32 through SrcA); with
    // 32-bit DEST every fp32 buffer the compute consumes names its unpack mode.
    const tt::DataFormat fmt = tt::DataFormat::Float32;
    auto add_dfb = [&](uint32_t idx,
                       uint32_t n_tiles,
                       KernelSpec& producer,
                       KernelSpec& consumer,
                       Group<DFBSpecName> aliases = {}) {
        const auto dims = cb::tile_dims[idx];
        const DFBSpecName name{cb::names[idx]};
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = cb::tile_bytes(dims),
            .num_entries = n_tiles,
            .data_format_metadata = fmt,
            .tile_format_metadata = Tile({dims[0], dims[1]}),
            .advanced_options = {.alias_with = std::move(aliases)},
        });
        producer.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = name, .accessor_name = cb::names[idx], .endpoint_type = DFBEndpointType::PRODUCER});
        consumer.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = name, .accessor_name = cb::names[idx], .endpoint_type = DFBEndpointType::CONSUMER});
        if (&consumer == &compute) {
            compute_hw.unpack_modes.insert(
                {name, cb::unpack_to_dest_fp32[idx] ? UnpackMode::UnpackToDest : UnpackMode::UnpackToSrc});
        }
    };

    // reader -> compute (the per-token tiles hold token_cb_nbuf tokens so the reader runs a token ahead); qk16's utd
    // view is the compute's alone (never popped: it indexes each token's tiles from the base, since qk16 is
    // double-buffered).
    add_dfb(cb::qk16, Kt * cb::token_cb_nbuf, reader, compute, {DFBSpecName{cb::names[cb::qk16_utd]}});
    add_dfb(cb::qk16_utd, Kt * cb::token_cb_nbuf, compute, compute, {DFBSpecName{cb::names[cb::qk16]}});
    add_dfb(cb::kT16, Kt * cb::token_cb_nbuf, reader, compute);
    add_dfb(cb::qcol32, Kt * cb::token_cb_nbuf, reader, compute);
    add_dfb(cb::v16, Vs * cb::token_cb_nbuf, reader, compute);
    add_dfb(cb::gcol32, cb::token_cb_nbuf, reader, compute);
    add_dfb(cb::bcol16, cb::token_cb_nbuf, reader, compute);
    add_dfb(cb::ones32, 1, reader, compute);
    // A state buffer is one allocation under two aliased buffers: `utd` (unpack to DEST, all the flow control) and `mm`
    // (the read-pass matmul's format view, never pushed or popped). The view relies on the buffer holding exactly one
    // state, so the pointers of both address the same tiles every token; see fused_recurrent_gdn_cb.hpp.
    for (const cb::StateCb s : cb::state_cbs) {
        const bool from_reader = s.utd == cb::S;
        add_dfb(s.utd, kvs, from_reader ? reader : compute, compute, {DFBSpecName{cb::names[s.mm]}});
        add_dfb(s.mm, kvs, compute, compute, {DFBSpecName{cb::names[s.utd]}});
    }
    // compute -> compute
    add_dfb(cb::ecol32, 1, compute, compute);
    add_dfb(cb::craw16, 1, compute, compute);
    add_dfb(cb::ebc16, 1, compute, compute);
    add_dfb(cb::ncol16, 1, compute, compute);
    add_dfb(cb::u16, Vs, compute, compute);
    // compute -> writer: o fp32 (the writer rounds it to bf16 for a bf16 output), the state fp32
    add_dfb(cb::out16, Vs * 2, compute, writer);
    add_dfb(cb::state_out, kvs * 2, compute, writer);

    // Kernel-private scratch: zero32, the reader's zero tile; raw64, the reader's landing zone for the 64-byte chunks
    // of bf16 rows, (2Kt + Vs) rows x 2 faces + g + beta; blkidx, the ring's block indices; obf16, the writer's landing
    // for the bf16 rows of one token's o (Vs tiles x 2 face rows x 32 B).
    auto add_scratchpad = [&](const ScratchpadSpecName& name, uint32_t size, KernelSpec& kernel) {
        spec.scratchpads.push_back(ScratchpadSpec{.unique_id = name, .size_per_node = size});
        kernel.scratchpad_bindings.push_back(ScratchpadBinding{.scratchpad_spec_name = name, .accessor_name = *name});
    };
    add_scratchpad(ZERO32, cb::tile_bytes(cb::tile_32x32), reader);
    if (any_bf16) {
        add_scratchpad(RAW64, ((2 * Kt + Vs) * 2 + 2) * 64u, reader);
    }
    if (ring) {
        add_scratchpad(BLKIDX, blk_page_bytes, reader);
    }
    if (o_bf16) {
        add_scratchpad(OBF16, Vs * 2 * 32u, writer);
    }

    compute.hw_config = std::move(compute_hw);

    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(writer));
    spec.kernels.push_back(std::move(compute));
    spec.work_units.push_back(WorkUnitSpec{
        .name = "fused_recurrent_gated_delta_rule",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = cores,
    });

    uint32_t scale_bits = 0;
    static_assert(sizeof(float) == sizeof(uint32_t));
    std::memcpy(&scale_bits, &attrs.scale, sizeof(scale_bits));

    // Common runtime arguments only (one write per kernel at launch, no per-core lists): T, the ring's token-major
    // stride BH (ring mode only), the grid stride the kernels turn their coordinates into their core index with, and
    // the unit map's N and C.
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        KernelRunArgs{
            .kernel = READER,
            .common_runtime_arg_values = {{"T", T}, {"BH", BH}, {"grid_y", grid_y}, {"N", N}, {"C", C}}},
        KernelRunArgs{
            .kernel = WRITER,
            .common_runtime_arg_values = {{"T", T}, {"BH", BH}, {"grid_y", grid_y}, {"N", N}, {"C", C}}},
        KernelRunArgs{.kernel = COMPUTE, .common_runtime_arg_values = {{"T", T}, {"scale_bits", scale_bits}}},
    };
    run_args.tensor_args = gdn_tensor_run_args(in, outputs);

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs FusedRecurrentGatedDeltaRuleProgramFactory::override_runtime_arguments(
    const FusedRecurrentGatedDeltaRuleParams& /*attrs*/,
    const FusedRecurrentGatedDeltaRuleInputs& in,
    std::vector<Tensor>& outputs,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    ProgramRunArgs run_args;
    run_args.tensor_args = gdn_tensor_run_args(in, outputs);
    return run_args;
}

}  // namespace ttnn::prim
