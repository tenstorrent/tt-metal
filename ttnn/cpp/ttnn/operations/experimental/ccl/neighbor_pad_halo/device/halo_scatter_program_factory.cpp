// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "halo_scatter_program_factory.hpp"

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <algorithm>

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

// One writer kernel per core copies a contiguous range of padded-buffer sticks: interior sticks from the unpadded
// activation, border sticks from the compact halo buffer.
ttnn::device_operation::ProgramArtifacts NpHaloScatterProgramFactory::create_program_artifacts(
    const NpHaloScatterParams& op, const NpHaloScatterInputs& tensor_args, Tensor& tensor_return_value) {
    const KernelSpecName WRITER{"writer"};
    const TensorParamName X{"x"};
    const TensorParamName COMPACT{"compact"};
    const TensorParamName DST{"dst"};
    const ScratchpadSpecName STAGING{"staging"};

    const auto& compact = tensor_args.compact_buffer.mesh_tensor();  // [total_sticks, C] (border source)
    const auto& dst = tensor_return_value.mesh_tensor();  // padded output (allocated) or in-place (border_only)
    // border_only: no interior reads; x_src unused (point it at dst, harmless). repack: unpadded interior.
    const auto& x_src = op.border_only ? dst : tensor_args.interior_src.mesh_tensor();

    const auto& xshape = tensor_args.interior_src.logical_shape();
    const uint32_t rank = xshape.size();
    const uint32_t pH = op.np_padding_h;
    const uint32_t pW = op.np_padding_w;
    // border_only: interior_src is padded, so subtract to get interior dims. repack: it's unpadded already.
    const uint32_t Wd = op.border_only ? xshape[rank - 2] - 2 * pW : xshape[rank - 2];
    const uint32_t Hd = op.border_only ? xshape[rank - 3] - 2 * pH : xshape[rank - 3];
    uint32_t outer = 1;  // product of all dims before H (B*T)
    for (uint32_t d = 0; d + 3 < rank; d++) {
        outer *= xshape[d];
    }
    const uint32_t Hp = Hd + 2 * pH;
    const uint32_t Wp = Wd + 2 * pW;

    // Each tensor pads its sticks to its own memory's alignment, so copy only the stick, and space the staging entries
    // by the widest padded stick so that a read from any of the three lands aligned.
    const uint32_t stick_bytes = compact.mesh_buffer().page_size();
    const auto entry_size = static_cast<uint32_t>(std::max(
        {x_src.mesh_buffer().aligned_page_size(),
         compact.mesh_buffer().aligned_page_size(),
         dst.mesh_buffer().aligned_page_size()}));

    // Every padded page is written once: interior (Hd*Wd) from x + border (2 H-sections pH*Wd + 2
    // W-sections Hp*pW) from compact, per frame.
    const uint32_t interior_sticks = outer * Hd * Wd;
    const uint32_t border_sticks = outer * (2 * pH * Wd + 2 * pW * Hp);
    const uint32_t total_sticks = interior_sticks + border_sticks;
    // border_only: process only the border sticks [interior_sticks, total_sticks)
    const uint32_t work_start = op.border_only ? interior_sticks : 0u;
    const uint32_t work_count = total_sticks - work_start;

    // Spread across the full compute grid: each core copies a contiguous global-stick range.
    const CoreCoord grid = tensor_return_value.device()->compute_with_storage_grid_size();
    const uint32_t num_cores = std::min<uint32_t>(grid.x * grid.y, std::max<uint32_t>(work_count, 1u));
    const CoreRangeSet all_cores = num_cores_to_corerangeset(num_cores, grid, /*row_wise=*/true);
    const uint32_t per_core = (work_count + num_cores - 1) / num_cores;  // ceil

    constexpr uint32_t batch = 8;  // sticks per barrier batch (in-flight reads/writes)

    KernelRunArgs writer_run_args{.kernel = WRITER};
    // Contiguous ranges row-wise over [work_start, total_sticks).
    uint32_t assigned = work_start;
    for (const auto& cr : all_cores.ranges()) {
        for (const auto& c : cr) {
            const uint32_t start = assigned;
            const uint32_t count = (start >= total_sticks) ? 0u : std::min(per_core, total_sticks - start);
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values, c, {{"stick_start", start}, {"stick_count", count}});
            assigned += count;
        }
    }

    ProgramSpec spec{
        .name = "halo_scatter",
        .kernels =
            {
                KernelSpec{
                    .unique_id = WRITER,
                    .source = "ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_halo/device/kernels/"
                              "halo_scatter_writer.cpp",
                    .scratchpad_bindings = {ScratchpadBinding{
                        .scratchpad_spec_name = STAGING, .accessor_name = "staging"}},
                    .tensor_bindings =
                        {
                            TensorBinding{.tensor_parameter_name = X, .accessor_name = "x"},
                            TensorBinding{.tensor_parameter_name = COMPACT, .accessor_name = "compact"},
                            TensorBinding{.tensor_parameter_name = DST, .accessor_name = "dst"},
                        },
                    .compile_time_args =
                        {
                            {"stick_bytes", stick_bytes},
                            {"entry_size", entry_size},
                            {"outer", outer},
                            {"Hp", Hp},
                            {"Wp", Wp},
                            {"Hd", Hd},
                            {"Wd", Wd},
                            {"pH", pH},
                            {"pW", pW},
                            {"batch", batch},
                        },
                    .runtime_arg_schema = {.runtime_arg_names = {"stick_start", "stick_count"}},
                    .hw_config = ttnn::create_writer_datamovement_config(),
                },
            },
        .scratchpads = {ScratchpadSpec{.unique_id = STAGING, .size_per_node = batch * entry_size}},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = X, .spec = x_src.tensor_spec()},
                TensorParameter{.unique_id = COMPACT, .spec = compact.tensor_spec()},
                TensorParameter{.unique_id = DST, .spec = dst.tensor_spec()},
            },
        .work_units = {WorkUnitSpec{.name = "halo_scatter", .kernels = {WRITER}, .target_nodes = all_cores}},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(writer_run_args)};
    run_args.tensor_args.emplace(X, x_src);
    run_args.tensor_args.emplace(COMPACT, compact);
    run_args.tensor_args.emplace(DST, dst);

    return {.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim
