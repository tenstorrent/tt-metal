// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Program factory for gdn_conv_decode. A work unit is one tile column t of [1, B, C] (32 channels of every user):
// the depthwise conv never mixes channels, so a core owns its columns of every window tap and shifts them in place
// with no other core reading them. The units are spread evenly over the compute grid; each core runs its
// contiguous range of columns through reader -> compute -> writer.

#include "gdn_conv_decode_program_factory.hpp"

#include <variant>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/circular_buffer_constants.h>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

using namespace tt::tt_metal;
using namespace tt::constants;

namespace ttnn::prim {

// CB plan, kept in sync with the kernels.
namespace conv_cb {
constexpr uint32_t in = tt::CBIndex::c_0;    // window taps 0 .. K-1, then x: K + 1 tiles per unit
constexpr uint32_t w = tt::CBIndex::c_1;     // weight taps 0 .. K-1: K tiles per unit
constexpr uint32_t next = tt::CBIndex::c_2;  // reader scratch: the shifted window, K tiles
constexpr uint32_t mask = tt::CBIndex::c_3;  // reader scratch: the mask tile
constexpr uint32_t out = tt::CBIndex::c_16;  // silu(conv), one tile per unit
}  // namespace conv_cb

tt::tt_metal::ProgramDescriptor GdnConvDecodeProgramFactory::create_descriptor(
    const GdnConvDecodeParams&, const GdnConvDecodeInputs& in, Tensor& output) {
    const uint32_t C = in.x.logical_shape()[2];
    const uint32_t K = in.window.size();
    const uint32_t num_units = C / TILE_WIDTH;
    const bool has_mask = in.mask.has_value();

    auto* device = in.x.device();
    auto [num_cores, all_cores, core_group_1, core_group_2, units_per_core_1, units_per_core_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), num_units);

    ProgramDescriptor desc;
    const uint32_t tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    auto add_cb = [&](uint32_t idx, uint32_t num_tiles) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = num_tiles * tile_bytes,
            .core_ranges = all_cores,
            .format_descriptors = {CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(idx),
                .data_format = tt::DataFormat::Float16_b,
                .page_size = tile_bytes}}});
    };
    add_cb(conv_cb::in, 2 * (K + 1));
    add_cb(conv_cb::w, 2 * K);
    add_cb(conv_cb::next, K);
    if (has_mask) {
        add_cb(conv_cb::mask, 1);
    }
    add_cb(conv_cb::out, 2);

    const std::string kdir = "ttnn/cpp/ttnn/operations/transformer/gdn_conv_decode/device/kernels/";

    // Every window tap (and every weight tap) shares tap 0's accessor args; only their addresses differ.
    std::vector<uint32_t> reader_ct = {K, has_mask ? 1u : 0u};
    TensorAccessorArgs(*in.x.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.window[0].buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.weights[0].buffer()).append_to(reader_ct);
    if (has_mask) {
        TensorAccessorArgs(*in.mask->buffer()).append_to(reader_ct);
    }

    std::vector<uint32_t> writer_ct;
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);

    KernelDescriptor reader;
    reader.kernel_source = kdir + "dataflow/reader_gdn_conv_decode.cpp";
    reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader.core_ranges = all_cores;
    reader.compile_time_args = std::move(reader_ct);
    reader.config = ReaderConfigDescriptor{};
    reader.runtime_args.reserve(num_cores);

    KernelDescriptor writer;
    writer.kernel_source = kdir + "dataflow/writer_gdn_conv_decode.cpp";
    writer.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = all_cores;
    writer.compile_time_args = std::move(writer_ct);
    writer.config = WriterConfigDescriptor{};
    writer.runtime_args.reserve(num_cores);

    KernelDescriptor compute;
    compute.kernel_source = kdir + "compute/gdn_conv_decode.cpp";
    compute.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute.core_ranges = all_cores;
    compute.compile_time_args = {K};
    compute.config = ComputeConfigDescriptor{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .math_approx_mode = false};
    compute.runtime_args.reserve(num_cores);

    uint32_t start_unit = 0;
    for (const auto& core : corerange_to_cores(all_cores, std::nullopt)) {
        const uint32_t units = core_group_1.contains(core) ? units_per_core_1 : units_per_core_2;
        std::vector<std::variant<uint32_t, Buffer*>> reader_rt = {in.x.buffer(), start_unit, units};
        if (has_mask) {
            reader_rt.emplace_back(in.mask->buffer());
        } else {
            reader_rt.emplace_back(0u);
        }
        for (const auto& tap : in.window) {
            reader_rt.emplace_back(tap.buffer());
        }
        for (const auto& tap : in.weights) {
            reader_rt.emplace_back(tap.buffer());
        }
        reader.emplace_runtime_args(core, reader_rt);
        writer.emplace_runtime_args(core, {output.buffer(), start_unit, units});
        compute.emplace_runtime_args(core, {units});
        start_unit += units;
    }

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::prim
