// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "halo_scatter_program_factory.hpp"

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <algorithm>

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

// One writer kernel per core copies a contiguous range of padded-buffer sticks: interior sticks from the unpadded
// activation, border sticks from the compact halo buffer.
ProgramDescriptor NpHaloScatterProgramFactory::create_descriptor(
    const NpHaloScatterParams& op, const NpHaloScatterInputs& tensor_args, Tensor& tensor_return_value) {
    ProgramDescriptor desc;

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

    const uint32_t page_size = compact.mesh_buffer().aligned_page_size();
    tt::DataFormat df = datatype_to_dataformat_converter(tensor_args.compact_buffer.dtype());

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

    constexpr uint32_t cb_id = tt::CBIndex::c_0;
    constexpr uint32_t cb_pages = 8;  // sticks per barrier batch (in-flight reads/writes)
    desc.cbs.push_back(CBDescriptor{
        .total_size = cb_pages * page_size,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{.buffer_index = cb_id, .data_format = df, .page_size = page_size}}},
    });

    KernelDescriptor writer;
    writer.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_halo/device/kernels/halo_scatter_writer.cpp";
    writer.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = all_cores;
    writer.compile_time_args = {page_size, outer, Hp, Wp, Hd, Wd, pH, pW, cb_id, cb_pages};
    TensorAccessorArgs(x_src).append_to(writer.compile_time_args);
    TensorAccessorArgs(compact).append_to(writer.compile_time_args);
    TensorAccessorArgs(dst).append_to(writer.compile_time_args);
    writer.config = WriterConfigDescriptor{};

    // Per-core [x_addr, compact_addr, dst_addr, stick_start, stick_count]; contiguous ranges row-wise
    // over [work_start, total_sticks).
    uint32_t assigned = work_start;
    for (const auto& cr : all_cores.ranges()) {
        for (const auto& c : cr) {
            const uint32_t start = assigned;
            const uint32_t count = (start >= total_sticks) ? 0u : std::min(per_core, total_sticks - start);
            KernelDescriptor::RTArgList args;
            args.push_back(x_src);
            args.push_back(compact);
            args.push_back(dst);
            args.push_back(start);
            args.push_back(count);
            writer.emplace_runtime_args(c, args);
            assigned += count;
        }
    }
    desc.kernels.push_back(std::move(writer));
    return desc;
}

}  // namespace ttnn::experimental::prim
