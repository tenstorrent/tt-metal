// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Program factory for gdn_decode. The work units (user b, head j, V-column tile vt) are spread evenly over
// the compute grid; each core runs its contiguous range of units through reader -> compute -> writer.

#include "gdn_decode_program_factory.hpp"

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
namespace cb {
constexpr uint32_t q = tt::CBIndex::c_0;
constexpr uint32_t k = tt::CBIndex::c_1;
constexpr uint32_t kc = tt::CBIndex::c_2;
constexpr uint32_t v = tt::CBIndex::c_3;
constexpr uint32_t g = tt::CBIndex::c_4;
constexpr uint32_t beta = tt::CBIndex::c_5;
constexpr uint32_t h = tt::CBIndex::c_6;
constexpr uint32_t h32 = tt::CBIndex::c_7;
constexpr uint32_t qc = tt::CBIndex::c_8;
constexpr uint32_t qkv_tiles = tt::CBIndex::c_9;  // fused_qkv: the reader's bf16 qkv tiles
constexpr uint32_t gates = tt::CBIndex::c_10;     // raw_gates: a, dt_bias, neg_exp_A, b of the head at [0,0]
constexpr uint32_t o = tt::CBIndex::c_16;
constexpr uint32_t h_out = tt::CBIndex::c_17;
constexpr uint32_t mask = tt::CBIndex::c_18;
constexpr uint32_t decay_k = tt::CBIndex::c_21;
constexpr uint32_t decay_q = tt::CBIndex::c_22;
constexpr uint32_t inv_norm = tt::CBIndex::c_23;
constexpr uint32_t kh = tt::CBIndex::c_24;
constexpr uint32_t qh = tt::CBIndex::c_25;
constexpr uint32_t qk = tt::CBIndex::c_26;
constexpr uint32_t decay = tt::CBIndex::c_27;
constexpr uint32_t beta_f = tt::CBIndex::c_28;
constexpr uint32_t bqk = tt::CBIndex::c_29;
constexpr uint32_t bdelta = tt::CBIndex::c_30;
constexpr uint32_t sqnorm = tt::CBIndex::c_31;
}  // namespace cb

tt::tt_metal::ProgramDescriptor GdnDecodeProgramFactory::create_descriptor(
    const GdnDecodeParams& params, const GdnDecodeInputs& in, Tensor& output) {
    // Sizes from the state [B, H, K, V]: with fused_qkv, q, k and v are the [1, B, C] qkv.
    const auto& ss = in.state.logical_shape();
    const uint32_t B = ss[0];
    const uint32_t H = ss[1];
    const uint32_t Ht = tt::div_up(H, TILE_HEIGHT);
    const uint32_t Kt = ss[2] / TILE_WIDTH;
    const uint32_t Vt = ss[3] / TILE_WIDTH;
    const uint32_t num_units = B * H * Vt;
    // fused_qkv: value head j reads key head j / rf; k and v start at tile columns k_col0 and v_col0 of qkv.
    uint32_t rf = 1, k_col0 = 0, v_col0 = 0;
    if (params.fused_qkv) {
        const uint32_t Nk = (in.q.logical_shape()[2] - ss[1] * ss[3]) / (2 * ss[2]);
        rf = H / Nk;
        k_col0 = Nk * Kt;
        v_col0 = 2 * Nk * Kt;
    }

    auto* device = in.q.device();
    auto [num_cores, all_cores, core_group_1, core_group_2, units_per_core_1, units_per_core_2] =
        split_work_to_cores(device->compute_with_storage_grid_size(), num_units);

    ProgramDescriptor desc;
    const uint32_t tile_bytes = tt::tile_size(tt::DataFormat::Float32);
    // indices share one buffer when more than one is given (cb_h and cb_h32 are two views of the state tiles)
    auto add_cb = [&](std::initializer_list<uint32_t> indices, uint32_t num_tiles) {
        CBDescriptor::FormatDescriptors formats;
        for (uint32_t idx : indices) {
            formats.push_back(CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(idx), .data_format = tt::DataFormat::Float32, .page_size = tile_bytes});
        }
        desc.cbs.push_back(CBDescriptor{
            .total_size = num_tiles * tile_bytes, .core_ranges = all_cores, .format_descriptors = std::move(formats)});
    };
    // The reader zeroes q, k, kc, qc and v once and relies on these exact double-buffered sizes.
    add_cb({cb::q}, 2 * Kt);
    add_cb({cb::k}, 2 * Kt);
    add_cb({cb::kc}, 2 * Kt);
    add_cb({cb::qc}, 2 * Kt);
    add_cb({cb::v}, 2);
    add_cb({cb::g}, 2);
    add_cb({cb::beta}, 2);
    add_cb({cb::h, cb::h32}, 2 * Kt);
    add_cb({cb::o}, 2);
    add_cb({cb::h_out}, 2 * Kt);
    const bool has_mask = in.mask.has_value();
    if (has_mask) {
        add_cb({cb::mask}, 1);  // the writer's scratch for user b's mask value
    }
    for (uint32_t idx :
         {cb::kh, cb::qh, cb::qk, cb::decay, cb::beta_f, cb::bqk, cb::bdelta, cb::decay_k, cb::decay_q}) {
        add_cb({idx}, 1);
    }
    add_cb({cb::sqnorm}, 2);    // q . q, k . k
    add_cb({cb::inv_norm}, 3);  // rq, rk, rq * rk
    if (params.raw_gates) {
        add_cb({cb::gates}, 4);
    }
    if (params.fused_qkv) {
        const uint32_t bf16_tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);
        desc.cbs.push_back(CBDescriptor{
            .total_size = Kt * bf16_tile_bytes,
            .core_ranges = all_cores,
            .format_descriptors = {CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb::qkv_tiles),
                .data_format = tt::DataFormat::Float16_b,
                .page_size = bf16_tile_bytes}}});
    }

    // Tiles the compute kernel copies or broadcasts into DST go there as fp32; the matmul operands cannot.
    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (uint32_t idx :
         {cb::v,
          cb::g,
          cb::beta,
          cb::h32,
          cb::kh,
          cb::qh,
          cb::qk,
          cb::decay,
          cb::beta_f,
          cb::bqk,
          cb::sqnorm,
          cb::inv_norm,
          cb::decay_k,
          cb::decay_q,
          cb::gates}) {
        unpack_to_dest_mode[idx] = UnpackToDestMode::UnpackToDestFp32;
    }

    const std::string kdir = "ttnn/cpp/ttnn/operations/transformer/gdn_decode/device/kernels/";
    const std::vector<uint32_t> dims = {H, Ht, Kt, Vt};

    std::vector<uint32_t> reader_ct = dims;
    reader_ct.insert(reader_ct.end(), {params.fused_qkv ? 1u : 0u, rf, k_col0, v_col0, params.raw_gates ? 1u : 0u});
    TensorAccessorArgs(*in.q.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.k.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.v.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.g.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.beta.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.state.buffer()).append_to(reader_ct);
    if (params.raw_gates) {
        TensorAccessorArgs(*in.dt_bias->buffer()).append_to(reader_ct);
        TensorAccessorArgs(*in.neg_exp_A->buffer()).append_to(reader_ct);
    }

    std::vector<uint32_t> writer_ct = dims;
    writer_ct.push_back(has_mask ? 1 : 0);
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*in.state.buffer()).append_to(writer_ct);
    if (has_mask) {
        TensorAccessorArgs(*in.mask->buffer()).append_to(writer_ct);
    }

    KernelDescriptor reader;
    reader.kernel_source = kdir + "dataflow/reader_gdn_decode.cpp";
    reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader.core_ranges = all_cores;
    reader.compile_time_args = std::move(reader_ct);
    reader.config = ReaderConfigDescriptor{};
    reader.runtime_args.reserve(num_cores);

    KernelDescriptor writer;
    writer.kernel_source = kdir + "dataflow/writer_gdn_decode.cpp";
    writer.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = all_cores;
    writer.compile_time_args = std::move(writer_ct);
    writer.config = WriterConfigDescriptor{};
    writer.runtime_args.reserve(num_cores);

    KernelDescriptor compute;
    compute.kernel_source = kdir + "compute/gdn_decode.cpp";
    compute.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute.core_ranges = all_cores;
    compute.compile_time_args = {
        Kt, std::bit_cast<uint32_t>(params.scale), std::bit_cast<uint32_t>(params.eps), Vt, params.raw_gates ? 1u : 0u};
    compute.config = ComputeConfigDescriptor{
        .math_fidelity = MathFidelity::HiFi4,
        .fp32_dest_acc_en = true,
        .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
        .math_approx_mode = false};
    compute.runtime_args.reserve(num_cores);

    auto* q_buf = in.q.buffer();
    auto* k_buf = in.k.buffer();
    auto* v_buf = in.v.buffer();
    auto* g_buf = in.g.buffer();
    auto* beta_buf = in.beta.buffer();
    auto* h_buf = in.state.buffer();
    auto* o_buf = output.buffer();

    uint32_t start_unit = 0;
    for (const auto& core : corerange_to_cores(all_cores, std::nullopt)) {
        const uint32_t units = core_group_1.contains(core) ? units_per_core_1 : units_per_core_2;
        if (params.raw_gates) {
            reader.emplace_runtime_args(
                core,
                {q_buf,
                 k_buf,
                 v_buf,
                 g_buf,
                 beta_buf,
                 h_buf,
                 start_unit,
                 units,
                 in.dt_bias->buffer(),
                 in.neg_exp_A->buffer()});
        } else {
            reader.emplace_runtime_args(core, {q_buf, k_buf, v_buf, g_buf, beta_buf, h_buf, start_unit, units});
        }
        if (has_mask) {
            writer.emplace_runtime_args(core, {o_buf, h_buf, start_unit, units, in.mask->buffer()});
        } else {
            writer.emplace_runtime_args(core, {o_buf, h_buf, start_unit, units});
        }
        // first_vt tells compute where in its head the core's range starts, so it knows when a head begins and ends.
        compute.emplace_runtime_args(core, {units, start_unit % Vt});
        start_unit += units;
    }

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::prim
