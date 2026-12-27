// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/deepseek_prefill/attn_res_block_mix/device/attn_res_block_mix_program_factory.hpp"

#include <algorithm>
#include <bit>
#include <string>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim::qsr {

using namespace tt;
using namespace tt::constants;
using namespace tt::tt_metal;

namespace {

constexpr auto kKernelDir =
    "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/attn_res_block_mix/device/kernels/";

}  // namespace

ttnn::device_operation::ProgramArtifacts AttnResBlockMixProgramFactory::create_program_artifacts(
    const AttnResBlockMixParams& operation_attributes,
    const AttnResBlockMixInputs& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const DFBSpecName STATS{"stats"};
    const DFBSpecName RR{"rr"};
    const DFBSpecName SCORES{"scores"};
    const DFBSpecName SHIFT{"shift"};
    const DFBSpecName SUMMED{"summed"};
    const DFBSpecName EXPS{"exps"};
    const DFBSpecName VALUES{"values"};
    const DFBSpecName WEIGHTS{"weights"};
    const DFBSpecName MASS{"mass"};
    const DFBSpecName CLOSED_MASK{"closed_mask"};
    const DFBSpecName FACTOR{"factor"};
    const DFBSpecName SHIFT_OUT{"shift_out"};
    const DFBSpecName MASS_OUT{"mass_out"};
    const DFBSpecName PARTIALS_DFB{"partials"};
    const DFBSpecName PARTIALS_ODD{"partials_odd"};
    const ScratchpadSpecName STAGING{"staging"};
    const TensorParamName STATS_TENSOR{"stats"};
    const TensorParamName PARTIALS{"partials"};
    const TensorParamName CLOSED{"closed"};
    const TensorParamName SHIFT_TENSOR{"shift"};
    const TensorParamName MASS_TENSOR{"mass"};

    const auto& stats = tensor_args.stats;
    const auto& first = tensor_args.sealed.front();
    auto* device = stats.device();
    auto& partials = tensor_return_value.at(0);
    auto& shift = tensor_return_value.at(1);
    auto& mass = tensor_return_value.at(2);

    const auto value_format = datatype_to_dataformat_converter(first.dtype());
    const auto value_tile_size = tt::tile_size(value_format);
    const auto stats_format = datatype_to_dataformat_converter(stats.dtype());
    const auto stats_tile_size = tt::tile_size(stats_format);

    const auto& shape = first.padded_shape();
    const uint32_t Ht = shape[2] / TILE_HEIGHT;
    const uint32_t Wt = shape[3] / TILE_WIDTH;
    const uint32_t num_candidates = stats.padded_shape()[1];
    const uint32_t num_partials = stats.padded_shape()[3] / TILE_WIDTH;
    const uint32_t num_sites = operation_attributes.num_sites;
    const uint32_t num_closed_sites = operation_attributes.num_closed_sites;
    const uint32_t num_open_sites = num_sites - num_closed_sites;
    // Each partial is over one tensor-parallel shard of `d`, so together they cover the
    // hidden size the mean square is taken over.
    const float inv_hidden_size = 1.0f / static_cast<float>(num_partials * Wt * TILE_WIDTH);
    // The closed sites' reads. Where there are none the binding aliases the partials, so
    // the kernels bind it either way and nothing is written through it.
    auto& closed = num_closed_sites > 0 ? tensor_return_value.at(3) : partials;

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    // A group of sites is one dest session, one accumulator per site, so the group is as
    // large as dest holds. Every group MACs the same candidate tiles, which stay in L1 until
    // the last group is done with them: the sealed set is read once whatever the group count.
    const uint32_t sites_per_group =
        std::min(num_sites, get_dest_reg_count(operation_attributes.compute_kernel_config));
    const uint32_t num_groups = (num_sites + sites_per_group - 1) / sites_per_group;

    ////////////////////////////////////////////////////////////////////////////
    //                         Core Setup
    ////////////////////////////////////////////////////////////////////////////
    // A work item is a run of tiles along one token row-tile. Splitting rows alone would put
    // a few dozen cores behind every write of the R partials; splitting each row into chunks
    // spreads them over the grid. Each core of a row scores that row itself, a few tiles of
    // arithmetic, rather than wait on another core for it.
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t grid_cores = grid.x * grid.y;
    const uint32_t chunks_per_row = std::clamp(grid_cores / Ht, 1u, Wt);
    const uint32_t num_items = Ht * chunks_per_row;
    const uint32_t num_cores = std::min(num_items, grid_cores);
    const CoreRangeSet all_cores = num_cores_to_corerangeset(num_cores, grid, /*row_wise=*/true);

    ////////////////////////////////////////////////////////////////////////////
    //                         DataflowBuffer Setup
    ////////////////////////////////////////////////////////////////////////////
    // A run's candidate tiles stay resident for every site group, and a group's weights are
    // double-buffered so the next group is built while this one is mixed.
    const uint32_t max_run = (Wt + chunks_per_row - 1) / chunks_per_row;
    const uint32_t value_tiles = max_run * num_candidates;
    const uint32_t weight_tiles = 2 * sites_per_group * num_candidates;
    const uint32_t l1_per_core = num_candidates * num_partials * stats_tile_size      // gathered statistics
                                 + 3 * num_candidates * stats_tile_size               // summed, rsqrt, scores
                                 + 5 * stats_tile_size                                // shift, shift and mass out
                                 + num_candidates * value_tile_size                   // packed exponentials
                                 + value_tiles * value_tile_size                      // the run's candidate tiles
                                 + weight_tiles * value_tile_size                     // per-site weights
                                 + 2 * sites_per_group * value_tile_size              // even groups' partials
                                 + sites_per_group * max_run * value_tile_size        // an odd group's partials
                                 + num_open_sites * stats_tile_size                   // scalar staging
                                 + (num_closed_sites > 0 ? 3 * stats_tile_size : 0);  // normalizing closed sites
    TT_FATAL(
        l1_per_core <= device->l1_size_per_core(),
        "AttnResBlockMix needs {} B of L1 per core for {} sites over {} candidates; the core has {} B",
        l1_per_core,
        num_sites,
        num_candidates,
        device->l1_size_per_core());

    Group<DataflowBufferSpec> dfbs;
    const auto dfb = [&](const DFBSpecName& name, uint32_t entries, uint32_t entry_size, DataFormat format) {
        dfbs.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = entry_size,
            .num_entries = entries,
            .data_format_metadata = format,
        });
    };
    // Scoring, in the statistics tile's own layout: a row is a token, a column a site.
    dfb(STATS, num_candidates * num_partials, stats_tile_size, stats_format);
    dfb(RR, num_candidates, stats_tile_size, stats_format);
    dfb(SCORES, num_candidates, stats_tile_size, stats_format);
    dfb(SHIFT, 1, stats_tile_size, stats_format);
    dfb(SUMMED, num_candidates, stats_tile_size, stats_format);
    dfb(EXPS, num_candidates, value_tile_size, value_format);
    // The mixture: a site's weight is column 0 of its own tile, the column a broadcast MAC
    // reads; the reader builds them from the packed exponentials.
    dfb(VALUES, value_tiles, value_tile_size, value_format);
    dfb(WEIGHTS, weight_tiles, value_tile_size, value_format);  // a group's weights, twice
    dfb(SHIFT_OUT, 2, stats_tile_size, stats_format);
    dfb(MASS_OUT, 2, stats_tile_size, stats_format);
    // The partials go out on both NoCs, even site groups from the writer and odd ones from
    // the reader. The reader drains an odd group only between building weights, so its
    // buffer holds a whole group: compute must be able to finish one without waiting on it.
    dfb(PARTIALS_DFB, 2 * sites_per_group, value_tile_size, value_format);
    dfb(PARTIALS_ODD, sites_per_group * max_run, value_tile_size, value_format);
    if (num_closed_sites > 0) {
        // A closed site's weights are its exponentials over its mass: compute keeps the mass,
        // and turns it into a per-site factor that is 1 / mass in the closed sites' columns
        // and 1 in the rest, through a mask the reader builds once.
        dfb(MASS, 1, stats_tile_size, stats_format);
        dfb(CLOSED_MASK, 1, stats_tile_size, stats_format);
        dfb(FACTOR, 1, stats_tile_size, stats_format);
    }

    ////////////////////////////////////////////////////////////////////////////
    //                         Kernels
    ////////////////////////////////////////////////////////////////////////////
    // Every kernel takes the shape and the split by name. A core finds its items from its own
    // position, so a launch ships no per-core args. The scalars go as fp32 bit patterns, what the
    // SFPU takes.
    const KernelSpec::CompileTimeArgs ct_args = {
        {"num_candidates", num_candidates},
        {"num_partials", num_partials},
        {"Ht", Ht},
        {"Wt", Wt},
        {"num_sites", num_sites},
        {"sites_per_group", sites_per_group},
        {"num_groups", num_groups},
        {"num_closed_sites", num_closed_sites},
        {"inv_hidden_size", std::bit_cast<uint32_t>(inv_hidden_size)},
        {"eps", std::bit_cast<uint32_t>(operation_attributes.eps)},
        {"grid_x", grid.x},
        {"num_cores", num_cores},
        {"num_items", num_items},
        {"chunks_per_row", chunks_per_row},
    };

    // Each candidate is a (snapshot, first page) pair: the snapshot that holds it, by its place in
    // the `sealed` binding sequence, and the offset of its plane there. Both follow from the
    // snapshots' shapes, so they are compile-time.
    std::vector<uint32_t> candidate_snapshot;
    std::vector<uint32_t> candidate_first_page;
    candidate_snapshot.reserve(num_candidates);
    candidate_first_page.reserve(num_candidates);
    Group<TensorParameter> tensor_parameters;
    Group<TensorBinding> reader_tensor_bindings = {
        TensorBinding{.tensor_parameter_name = STATS_TENSOR, .accessor_name = "stats"},
        TensorBinding{.tensor_parameter_name = PARTIALS, .accessor_name = "partials"},
        TensorBinding{.tensor_parameter_name = CLOSED, .accessor_name = "closed"},
    };
    std::vector<std::string> sealed_accessor_names;
    std::vector<TensorParamName> sealed_names;
    sealed_accessor_names.reserve(tensor_args.sealed.size());
    sealed_names.reserve(tensor_args.sealed.size());
    for (uint32_t i = 0; i < tensor_args.sealed.size(); ++i) {
        const auto& snapshot = tensor_args.sealed[i];
        for (uint32_t plane = 0; plane < snapshot.padded_shape()[1]; ++plane) {
            candidate_snapshot.push_back(i);
            candidate_first_page.push_back(plane * Ht * Wt);
        }
        sealed_names.emplace_back("sealed" + std::to_string(i));
        sealed_accessor_names.push_back("sealed" + std::to_string(i));
        tensor_parameters.push_back(
            TensorParameter{.unique_id = sealed_names.back(), .spec = snapshot.mesh_tensor().tensor_spec()});
        reader_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = sealed_names.back(), .accessor_name = sealed_accessor_names.back()});
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = std::filesystem::path(std::string(kKernelDir) + "reader_attn_res_block_mix.cpp"),
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = STATS, .accessor_name = "stats", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = VALUES, .accessor_name = "values", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = WEIGHTS, .accessor_name = "weights", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{.dfb_spec_name = EXPS, .accessor_name = "exps", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = PARTIALS_ODD,
                    .accessor_name = "partials_odd",
                    .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .tensor_bindings = std::move(reader_tensor_bindings),
        .compile_time_args = ct_args,
        .compile_time_array_args =
            {
                {"candidate_snapshot", std::move(candidate_snapshot)},
                {"candidate_first_page", std::move(candidate_first_page)},
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
        .advanced_options =
            {
                .tensor_binding_sequences =
                    {
                        tt::tt_metal::experimental::KernelAdvancedOptions::TensorBindingSequence{
                            .sequence_name = "sealed",
                            .members = std::move(sealed_accessor_names),
                        },
                    },
            },
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = std::filesystem::path(std::string(kKernelDir) + "writer_attn_res_block_mix.cpp"),
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = SHIFT_OUT,
                    .accessor_name = "shift_out",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = MASS_OUT, .accessor_name = "mass_out", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = PARTIALS_DFB,
                    .accessor_name = "partials",
                    .endpoint_type = DFBEndpointType::CONSUMER},
            },
        // Scalar staging, written and read by the writer alone.
        .scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = STAGING, .accessor_name = "staging"}},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = PARTIALS, .accessor_name = "partials"},
                TensorBinding{.tensor_parameter_name = CLOSED, .accessor_name = "closed"},
                TensorBinding{.tensor_parameter_name = SHIFT_TENSOR, .accessor_name = "shift"},
                TensorBinding{.tensor_parameter_name = MASS_TENSOR, .accessor_name = "mass"},
            },
        .compile_time_args = ct_args,
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    Group<DFBBinding> compute_dfb_bindings = {
        DFBBinding{.dfb_spec_name = STATS, .accessor_name = "stats", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = VALUES, .accessor_name = "values", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = WEIGHTS, .accessor_name = "weights", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = EXPS, .accessor_name = "exps", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{
            .dfb_spec_name = SHIFT_OUT, .accessor_name = "shift_out", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = MASS_OUT, .accessor_name = "mass_out", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{
            .dfb_spec_name = PARTIALS_DFB, .accessor_name = "partials", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{
            .dfb_spec_name = PARTIALS_ODD, .accessor_name = "partials_odd", .endpoint_type = DFBEndpointType::PRODUCER},
    };
    // Compute alone writes and reads back its scoring intermediates: each is a self-loop.
    std::vector<std::pair<DFBSpecName, const char*>> self_loops = {
        {RR, "rr"}, {SCORES, "scores"}, {SHIFT, "shift"}, {SUMMED, "summed"}};
    if (num_closed_sites > 0) {
        reader_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = CLOSED_MASK, .accessor_name = "closed_mask", .endpoint_type = DFBEndpointType::PRODUCER});
        compute_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = CLOSED_MASK, .accessor_name = "closed_mask", .endpoint_type = DFBEndpointType::CONSUMER});
        self_loops.emplace_back(MASS, "mass");
        self_loops.emplace_back(FACTOR, "factor");
    }
    for (const auto& [name, accessor] : self_loops) {
        compute_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = name, .accessor_name = accessor, .endpoint_type = DFBEndpointType::PRODUCER});
        compute_dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = name, .accessor_name = accessor, .endpoint_type = DFBEndpointType::CONSUMER});
    }

    ComputeHardwareConfig compute_hw_config{
        .fpu_math_fidelity = math_fidelity,
        .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
        .enable_32_bit_dest = fp32_dest_acc_en,
        .double_buffer_dest = !dst_full_sync_en,
    };
    // Scoring runs on the SFPU: every fp32 buffer it reads is only ever copied into dest, so
    // they unpack straight to it rather than being cut to tf32 on the way through srcA.
    if (fp32_dest_acc_en) {
        for (const auto& name : {STATS, RR, SCORES, SHIFT, SUMMED}) {
            compute_hw_config.unpack_modes.emplace(name, UnpackMode::UnpackToDest);
        }
        if (num_closed_sites > 0) {
            for (const auto& name : {MASS, CLOSED_MASK, FACTOR}) {
                compute_hw_config.unpack_modes.emplace(name, UnpackMode::UnpackToDest);
            }
        }
    }

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = std::filesystem::path(std::string(kKernelDir) + "attn_res_block_mix.cpp"),
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = std::move(compute_dfb_bindings),
        .compile_time_args = ct_args,
        .hw_config = std::move(compute_hw_config),
    };

    tensor_parameters.push_back(TensorParameter{.unique_id = STATS_TENSOR, .spec = stats.mesh_tensor().tensor_spec()});
    tensor_parameters.push_back(TensorParameter{.unique_id = PARTIALS, .spec = partials.mesh_tensor().tensor_spec()});
    tensor_parameters.push_back(TensorParameter{.unique_id = CLOSED, .spec = closed.mesh_tensor().tensor_spec()});
    tensor_parameters.push_back(TensorParameter{.unique_id = SHIFT_TENSOR, .spec = shift.mesh_tensor().tensor_spec()});
    tensor_parameters.push_back(TensorParameter{.unique_id = MASS_TENSOR, .spec = mass.mesh_tensor().tensor_spec()});

    ProgramSpec spec{
        .name = "attn_res_block_mix",
        .kernels = {std::move(reader_spec), std::move(writer_spec), std::move(compute_spec)},
        .dataflow_buffers = std::move(dfbs),
        .scratchpads = {ScratchpadSpec{.unique_id = STAGING, .size_per_node = num_open_sites * stats_tile_size}},
        .tensor_parameters = std::move(tensor_parameters),
        .work_units =
            {
                WorkUnitSpec{
                    .name = "main",
                    .kernels = {READER, WRITER, COMPUTE},
                    .target_nodes = all_cores,
                },
            },
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args.reserve(3);
    run_args.kernel_run_args.push_back(KernelRunArgs{.kernel = READER});
    run_args.kernel_run_args.push_back(KernelRunArgs{.kernel = WRITER});
    run_args.kernel_run_args.push_back(KernelRunArgs{.kernel = COMPUTE});
    for (uint32_t i = 0; i < tensor_args.sealed.size(); ++i) {
        run_args.tensor_args.emplace(sealed_names[i], tensor_args.sealed[i].mesh_tensor());
    }
    run_args.tensor_args.emplace(STATS_TENSOR, stats.mesh_tensor());
    run_args.tensor_args.emplace(PARTIALS, partials.mesh_tensor());
    run_args.tensor_args.emplace(CLOSED, closed.mesh_tensor());
    run_args.tensor_args.emplace(SHIFT_TENSOR, shift.mesh_tensor());
    run_args.tensor_args.emplace(MASS_TENSOR, mass.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::experimental::prim::qsr
