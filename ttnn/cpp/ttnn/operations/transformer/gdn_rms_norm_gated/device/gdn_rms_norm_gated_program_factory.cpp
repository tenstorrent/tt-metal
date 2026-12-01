// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Program factory for gdn_rms_norm_gated. A work unit is one output tile: head j's V-column tile vt for every user
// (unit u = j * Vt + vt, page u of the [1, B, H * V] output). The RMS norm needs the head's V values together, so
// each unit reads the head's whole o and computes its 1 / rms itself (the Vt units of a head compute the same one):
// no core waits on another, and the gate and the output tile are split over Vt times more cores. The units are
// spread evenly over the compute grid.

#include "gdn_rms_norm_gated_program_factory.hpp"

#include <bit>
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
namespace norm_cb {
constexpr uint32_t x = tt::CBIndex::c_0;      // o of head j, user b in row b: Vt fp32 tiles per unit
constexpr uint32_t z = tt::CBIndex::c_1;      // the unit's z tile, bf16 as read
constexpr uint32_t w = tt::CBIndex::c_2;      // the unit's tile of the norm weight (in every row), fp32
constexpr uint32_t ones = tt::CBIndex::c_3;   // fp32 tile of ones: x^2 @ ones sums each row into every column
constexpr uint32_t xsq = tt::CBIndex::c_4;    // x^2, Vt fp32 tiles (matmul operand)
constexpr uint32_t sz = tt::CBIndex::c_5;     // sigmoid(z) of the unit's tile, fp32 (compute)
constexpr uint32_t out = tt::CBIndex::c_16;   // output tiles
constexpr uint32_t rinv = tt::CBIndex::c_24;  // 1 / rms of each user's row, every column
}  // namespace norm_cb

tt::tt_metal::ProgramDescriptor GdnRmsNormGatedProgramFactory::create_descriptor(
    const GdnRmsNormGatedParams& params, const GdnRmsNormGatedInputs& in, Tensor& output) {
    const auto& os = in.o.logical_shape();
    const uint32_t B = os[0];
    const uint32_t H = os[2];
    const uint32_t Ht = tt::div_up(H, TILE_HEIGHT);
    const uint32_t Vt = os[3] / TILE_WIDTH;
    const uint32_t num_units = H * Vt;

    auto* device = in.o.device();
    auto [num_cores, all_cores, core_group_1, core_group_2, units_per_core_1, units_per_core_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), num_units);

    ProgramDescriptor desc;
    const uint32_t fp32_tile = tt::tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile = tt::tile_size(tt::DataFormat::Float16_b);
    auto add_cb = [&](uint32_t idx, uint32_t num_tiles, tt::DataFormat format, uint32_t tile_bytes) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = num_tiles * tile_bytes,
            .core_ranges = all_cores,
            .format_descriptors = {CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(idx), .data_format = format, .page_size = tile_bytes}}});
    };
    // The reader zeroes cb x once (rows past B stay zero) and relies on this exact double-buffered size.
    add_cb(norm_cb::x, 2 * Vt, tt::DataFormat::Float32, fp32_tile);
    // z stays bf16 (compute unpacks it into sigmoid(z), fp32); the weight comes fp32 in every row. Every tile the
    // output copies into DST is then fp32 unpacked to DST, all under one copy init.
    add_cb(norm_cb::z, 2, tt::DataFormat::Float16_b, bf16_tile);
    add_cb(norm_cb::sz, 1, tt::DataFormat::Float32, fp32_tile);
    add_cb(norm_cb::w, 2, tt::DataFormat::Float32, fp32_tile);
    add_cb(norm_cb::ones, 1, tt::DataFormat::Float32, fp32_tile);
    add_cb(norm_cb::xsq, Vt, tt::DataFormat::Float32, fp32_tile);
    add_cb(norm_cb::out, 2, tt::DataFormat::Float32, fp32_tile);
    add_cb(norm_cb::rinv, 1, tt::DataFormat::Float32, fp32_tile);

    // Tiles the compute kernel copies or broadcasts into DST go there as fp32; the matmul operands (xsq, ones) cannot.
    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (uint32_t idx : {norm_cb::x, norm_cb::sz, norm_cb::w, norm_cb::rinv}) {
        unpack_to_dest_mode[idx] = UnpackToDestMode::UnpackToDestFp32;
    }

    const std::string kdir = "ttnn/cpp/ttnn/operations/transformer/gdn_rms_norm_gated/device/kernels/";

    std::vector<uint32_t> reader_ct = {H, Ht, Vt, B};
    TensorAccessorArgs(*in.o.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.z.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.weight.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {Vt};
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);

    KernelDescriptor reader;
    reader.kernel_source = kdir + "dataflow/reader_gdn_rms_norm_gated.cpp";
    reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader.core_ranges = all_cores;
    reader.compile_time_args = std::move(reader_ct);
    reader.config = ReaderConfigDescriptor{};
    reader.runtime_args.reserve(num_cores);

    KernelDescriptor writer;
    writer.kernel_source = kdir + "dataflow/writer_gdn_rms_norm_gated.cpp";
    writer.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = all_cores;
    writer.compile_time_args = std::move(writer_ct);
    writer.config = WriterConfigDescriptor{};
    writer.runtime_args.reserve(num_cores);

    KernelDescriptor compute;
    compute.kernel_source = kdir + "compute/gdn_rms_norm_gated.cpp";
    compute.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute.core_ranges = all_cores;
    const float inv_v = 1.0f / static_cast<float>(os[3]);
    compute.compile_time_args = {Vt, std::bit_cast<uint32_t>(inv_v), std::bit_cast<uint32_t>(params.eps)};
    compute.config = ComputeConfigDescriptor{
        .math_fidelity = MathFidelity::HiFi4,
        .fp32_dest_acc_en = true,
        .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
        .math_approx_mode = false};
    compute.runtime_args.reserve(num_cores);

    uint32_t start_unit = 0;
    for (const auto& core : corerange_to_cores(all_cores, std::nullopt)) {
        const uint32_t units = core_group_1.contains(core) ? units_per_core_1 : units_per_core_2;
        reader.emplace_runtime_args(core, {in.o.buffer(), in.z.buffer(), in.weight.buffer(), start_unit, units});
        writer.emplace_runtime_args(core, {output.buffer(), start_unit, units});
        compute.emplace_runtime_args(core, {units, start_unit});
        start_unit += units;
    }

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::prim
