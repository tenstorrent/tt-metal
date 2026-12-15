// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ct2_fused_ops_device_operation.hpp"

#include <bit>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::experimental::prim {

namespace {

constexpr uint32_t CT2_FUSED_TILE_BYTES = 2048;

inline void make_cb(
    tt::tt_metal::Program& prog,
    const tt::tt_metal::CoreRangeSet& cores,
    uint32_t cb_id,
    uint32_t num_pages,
    uint32_t page_size = CT2_FUSED_TILE_BYTES,
    tt::DataFormat df = tt::DataFormat::Float16_b) {
    auto cfg = tt::tt_metal::CircularBufferConfig(num_pages * page_size, {{cb_id, df}}).set_page_size(cb_id, page_size);
    tt::tt_metal::CreateCircularBuffer(prog, cores, cfg);
}

}  // namespace

// ============================================================
// 1. Ct2Swiglu
// ============================================================
void Ct2SwigluDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    const auto& g = tensor_args.g_raw;
    const auto& u = tensor_args.u;
    TT_FATAL((g.dtype() == tt::tt_metal::DataType::BFLOAT16 || g.dtype() == tt::tt_metal::DataType::BFLOAT8_B) &&
                 g.dtype() == u.dtype(),
             "ct2_swiglu requires matching BFLOAT16 or BFLOAT8_B inputs");
    TT_FATAL(g.layout() == tt::tt_metal::Layout::TILE && u.layout() == tt::tt_metal::Layout::TILE,
             "ct2_swiglu requires TILE layout");
    TT_FATAL(g.padded_shape() == u.padded_shape(), "ct2_swiglu inputs must have identical shape");
}

Ct2SwigluDeviceOperation::spec_return_value_t Ct2SwigluDeviceOperation::compute_output_specs(
    const operation_attributes_t& op_attrs, const tensor_args_t& tensor_args) {
    auto shape = tensor_args.g_raw.logical_shape();
    if (op_attrs.fused_gu) {
        shape[-1] = shape[-1] / 2;
    }
    const auto out_dt = op_attrs.out_bfp8 ? tt::tt_metal::DataType::BFLOAT8_B : tt::tt_metal::DataType::BFLOAT16;
    return TensorSpec(
        shape,
        tt::tt_metal::TensorLayout(
            out_dt,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            op_attrs.output_mem_config));
}

Ct2SwigluDeviceOperation::tensor_return_value_t Ct2SwigluDeviceOperation::create_output_tensors(
    const operation_attributes_t& op_attrs, const tensor_args_t& tensor_args) {
    if (op_attrs.in_place && !op_attrs.fused_gu) {
        const auto out_dt = op_attrs.out_bfp8 ? tt::tt_metal::DataType::BFLOAT8_B : tt::tt_metal::DataType::BFLOAT16;
        if (tensor_args.g_raw.dtype() == out_dt) {
            return tensor_args.g_raw;
        }
    }
    return create_device_tensor(compute_output_specs(op_attrs, tensor_args), tensor_args.g_raw.device());
}

Ct2SwigluProgramFactory::cached_program_t Ct2SwigluProgramFactory::create(
    const Ct2SwigluParams& op_attrs, const Ct2SwigluInputs& tensor_args, Tensor& output) {
    using namespace tt::tt_metal;
    Program program{};
    const auto& g = tensor_args.g_raw;
    const auto& u = tensor_args.u;
    const uint32_t total_tiles = output.physical_volume() / tt::constants::TILE_HW;
    const uint32_t C_tiles = output.padded_shape()[-1] / 32;
    const bool has_bg = tensor_args.bias_g.has_value();
    const bool has_bu = tensor_args.bias_u.has_value();
    const uint32_t bias_mode = (has_bg && has_bu) ? 2u : (has_bg ? 1u : 0u);
    const bool is_rm_bias = (bias_mode != 0) && (tensor_args.bias_g.value().layout() == Layout::ROW_MAJOR);
    constexpr uint32_t blk = 8u;

    auto* dev = g.device();
    const auto grid = dev->compute_with_storage_grid_size();
    const uint32_t grid_cores = grid.x * grid.y;
    const uint32_t num_l1_banks = dev->allocator()->get_num_banks(BufferType::L1);
    const bool use_l1_bank_aligned =
        (!output.is_sharded() && output.buffer()->buffer_type() == BufferType::L1 &&
         !g.is_sharded() && g.buffer()->buffer_type() == BufferType::L1 &&
         (op_attrs.fused_gu || (!u.is_sharded() && u.buffer()->buffer_type() == BufferType::L1)) &&
         num_l1_banks == grid_cores && total_tiles >= num_l1_banks);

    uint32_t num_cores = 0;
    CoreRangeSet all_cores;
    CoreRangeSet core_group_1, core_group_2;
    uint32_t work_1 = 0, work_2 = 0;
    if (use_l1_bank_aligned) {
        num_cores = grid_cores;
        all_cores = CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    } else {
        std::tie(num_cores, all_cores, core_group_1, core_group_2, work_1, work_2) =
            split_work_to_cores(grid, total_tiles, true);
    }

    const bool in_bfp8 = (g.dtype() == DataType::BFLOAT8_B);
    const auto in_df = in_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t in_tile_bytes = in_bfp8 ? 1088u : CT2_FUSED_TILE_BYTES;
    const auto out_df = op_attrs.out_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t out_tile_bytes = op_attrs.out_bfp8 ? 1088u : CT2_FUSED_TILE_BYTES;

    auto ct2_gcd = [](uint32_t a, uint32_t b) {
        while (b != 0) {
            uint32_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    };
    const uint32_t eff_stride = use_l1_bank_aligned ? num_l1_banks : 1u;
    const uint32_t bias_period = (bias_mode != 0) ? (C_tiles / ct2_gcd(eff_stride, C_tiles)) : 0u;

    const bool direct_l1 =
        use_l1_bank_aligned && !op_attrs.fused_gu && (bias_mode == 0u) &&
        (g.buffer()->aligned_page_size() == in_tile_bytes) &&
        (u.buffer()->aligned_page_size() == in_tile_bytes) &&
        (output.buffer()->aligned_page_size() == out_tile_bytes);

    constexpr uint32_t cb_g = tt::CBIndex::c_0;
    constexpr uint32_t cb_u = tt::CBIndex::c_1;
    constexpr uint32_t cb_bg = tt::CBIndex::c_2;
    constexpr uint32_t cb_bu = tt::CBIndex::c_3;
    constexpr uint32_t cb_u2 = tt::CBIndex::c_4;
    constexpr uint32_t cb_b_rm = tt::CBIndex::c_5;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    const uint32_t cb_pages = direct_l1 ? 1u : (2u * blk);
    make_cb(program, all_cores, cb_g, cb_pages, in_tile_bytes, in_df);
    make_cb(program, all_cores, cb_u, cb_pages, in_tile_bytes, in_df);
    make_cb(program, all_cores, cb_out, cb_pages, out_tile_bytes, out_df);
    if (bias_mode != 0) {
        make_cb(program, all_cores, cb_bg, bias_period);
        if (bias_mode == 2u) {
            make_cb(program, all_cores, cb_bu, bias_period);
            make_cb(program, all_cores, cb_u2, 2 * blk);
        }
        if (is_rm_bias) {
            make_cb(program, all_cores, cb_b_rm, (bias_mode == 2u ? 2u : 1u) * bias_period, 64u, tt::DataFormat::Float16_b);
        }
    }

    const uint32_t fused_mode = op_attrs.fused_gu ? 1u : 0u;
    const uint32_t is_rm_bias_u32 = is_rm_bias ? 1u : 0u;
    const uint32_t in_bfp8_u32 = in_bfp8 ? 1u : 0u;
    const uint32_t out_bfp8_u32 = op_attrs.out_bfp8 ? 1u : 0u;
    const uint32_t direct_l1_u32 = direct_l1 ? 1u : 0u;

    const uint32_t act_mode = op_attrs.mul_only ? 2u : 0u;
    std::vector<uint32_t> compute_ct = {
        cb_g, cb_u, cb_out, blk, act_mode /* 0=swiglu, 1=glu, 2=mul_only */, bias_mode, cb_bg, cb_bu, bias_period, cb_u2,
        out_bfp8_u32, in_bfp8_u32, direct_l1_u32, in_tile_bytes, out_tile_bytes};

    const std::string base = "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_fused_ops/device/kernels/";
    KernelHandle reader_id{};
    KernelHandle writer_id{};
    if (!direct_l1) {
        std::vector<uint32_t> reader_ct = {
            cb_g, cb_u, blk, fused_mode, C_tiles, in_tile_bytes, bias_mode, cb_bg, cb_bu, bias_period, is_rm_bias_u32, cb_b_rm};
        TensorAccessorArgs(*g.buffer()).append_to(reader_ct);
        TensorAccessorArgs(*u.buffer()).append_to(reader_ct);
        if (bias_mode == 2u) {
            TensorAccessorArgs(*tensor_args.bias_g.value().buffer()).append_to(reader_ct);
            TensorAccessorArgs(*tensor_args.bias_u.value().buffer()).append_to(reader_ct);
        } else if (bias_mode == 1u) {
            TensorAccessorArgs(*tensor_args.bias_g.value().buffer()).append_to(reader_ct);
            TensorAccessorArgs(*u.buffer()).append_to(reader_ct);
        } else {
            TensorAccessorArgs(*g.buffer()).append_to(reader_ct);
            TensorAccessorArgs(*u.buffer()).append_to(reader_ct);
        }

        std::vector<uint32_t> writer_ct = {cb_out, blk, out_tile_bytes};
        TensorAccessorArgs(*output.buffer()).append_to(writer_ct);

        reader_id = CreateKernel(program, base + "dataflow/reader_ct2_swiglu.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
        writer_id = CreateKernel(program, base + "dataflow/writer_ct2_swiglu.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    }
    auto compute_id = CreateKernel(
        program,
        base + "compute/compute_ct2_swiglu.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
            .fp32_dest_acc_en = false,
            .math_approx_mode = false,
            .compile_args = compute_ct,
        });

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    const uint32_t g_addr = g.buffer()->address();
    const uint32_t u_addr = u.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    const uint32_t bg_addr = (bias_mode != 0) ? tensor_args.bias_g.value().buffer()->address() : 0u;
    const uint32_t bu_addr = (bias_mode == 2u) ? tensor_args.bias_u.value().buffer()->address() : 0u;
    std::vector<uint32_t> bank_offsets;
    if (direct_l1) {
        bank_offsets.reserve(cores.size());
    }
    uint32_t tile_start = 0;
    for (const auto& core : cores) {
        uint32_t start = tile_start;
        uint32_t count = 0;
        uint32_t stride = 1;
        uint32_t bank_off = 0;
        if (use_l1_bank_aligned) {
            const uint32_t bank_id = dev->allocator()->get_bank_ids_from_logical_core(BufferType::L1, core)[0];
            bank_off = static_cast<uint32_t>(dev->allocator()->get_bank_offset(BufferType::L1, bank_id));
            start = bank_id;
            stride = num_l1_banks;
            count = (bank_id < total_tiles) ? ((total_tiles - 1 - bank_id) / num_l1_banks + 1) : 0;
        } else {
            count = core_group_1.contains(core) ? work_1 : work_2;
            tile_start += count;
        }
        if (direct_l1) {
            bank_offsets.push_back(bank_off);
            SetRuntimeArgs(program, compute_id, core, {count, g_addr + bank_off, u_addr + bank_off, out_addr + bank_off});
        } else {
            SetRuntimeArgs(program, reader_id, core, {g_addr, u_addr, start, count, stride, bg_addr, bu_addr});
            SetRuntimeArgs(program, writer_id, core, {out_addr, start, count, stride});
            SetRuntimeArgs(program, compute_id, core, {count});
        }
    }

    return cached_program_t{
        std::move(program), {reader_id, writer_id, compute_id, std::move(cores), std::move(bank_offsets), direct_l1}};
}

void Ct2SwigluProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const Ct2SwigluParams&,
    const Ct2SwigluInputs& tensor_args,
    Tensor& output) {
    using namespace tt::tt_metal;
    auto& prog = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    const uint32_t g_addr = tensor_args.g_raw.buffer()->address();
    const uint32_t u_addr = tensor_args.u.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    if (sv.direct_l1) {
        auto& c_args = GetRuntimeArgs(prog, sv.compute_kernel_id);
        for (size_t i = 0; i < sv.cores.size(); ++i) {
            const auto& c = sv.cores[i];
            const uint32_t boff = sv.bank_offsets[i];
            c_args[c.x][c.y][1] = g_addr + boff;
            c_args[c.x][c.y][2] = u_addr + boff;
            c_args[c.x][c.y][3] = out_addr + boff;
        }
        return;
    }
    const uint32_t bg_addr = tensor_args.bias_g.has_value() ? tensor_args.bias_g.value().buffer()->address() : 0u;
    const uint32_t bu_addr = tensor_args.bias_u.has_value() ? tensor_args.bias_u.value().buffer()->address() : 0u;
    auto& r_args = GetRuntimeArgs(prog, sv.reader_kernel_id);
    auto& w_args = GetRuntimeArgs(prog, sv.writer_kernel_id);
    for (const auto& c : sv.cores) {
        r_args[c.x][c.y][0] = g_addr;
        r_args[c.x][c.y][1] = u_addr;
        r_args[c.x][c.y][5] = bg_addr;
        r_args[c.x][c.y][6] = bu_addr;
        w_args[c.x][c.y][0] = out_addr;
    }
}

// ============================================================
// 2. Ct2GluMask
// ============================================================
void Ct2GluMaskDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op_attrs, const tensor_args_t& tensor_args) {
    const auto& a = tensor_args.a;
    const auto& b = tensor_args.b_raw;
    const auto& l = tensor_args.lengths;
    TT_FATAL((a.dtype() == tt::tt_metal::DataType::BFLOAT16 || a.dtype() == tt::tt_metal::DataType::BFLOAT8_B) &&
                 a.dtype() == b.dtype(),
             "ct2_glu_mask requires matching BFLOAT16 or BFLOAT8_B inputs");
    TT_FATAL(a.layout() == tt::tt_metal::Layout::TILE && b.layout() == tt::tt_metal::Layout::TILE,
             "ct2_glu_mask requires TILE layout");
    TT_FATAL(a.padded_shape() == b.padded_shape(), "ct2_glu_mask inputs must have identical shape");
    TT_FATAL(l.dtype() == tt::tt_metal::DataType::INT32 && l.layout() == tt::tt_metal::Layout::ROW_MAJOR,
             "ct2_glu_mask lengths must be INT32 ROW_MAJOR");
    TT_FATAL(op_attrs.seq_len % 32 == 0, "ct2_glu_mask seq_len must be multiple of 32");
    TT_FATAL(op_attrs.batch_size <= 16, "ct2_glu_mask batch_size <= 16");
}

Ct2GluMaskDeviceOperation::spec_return_value_t Ct2GluMaskDeviceOperation::compute_output_specs(
    const operation_attributes_t& op_attrs, const tensor_args_t& tensor_args) {
    auto shape = tensor_args.a.logical_shape();
    if (op_attrs.fused_ab) {
        shape[-1] = shape[-1] / 2;
    }
    return TensorSpec(
        shape,
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            op_attrs.output_mem_config));
}

Ct2GluMaskDeviceOperation::tensor_return_value_t Ct2GluMaskDeviceOperation::create_output_tensors(
    const operation_attributes_t& op_attrs, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(op_attrs, tensor_args), tensor_args.a.device());
}

Ct2GluMaskProgramFactory::cached_program_t Ct2GluMaskProgramFactory::create(
    const Ct2GluMaskParams& op_attrs, const Ct2GluMaskInputs& tensor_args, Tensor& output) {
    using namespace tt::tt_metal;
    Program program{};
    const auto& a = tensor_args.a;
    const auto& b_raw = tensor_args.b_raw;
    const auto& lengths = tensor_args.lengths;
    const uint32_t total_tiles = output.physical_volume() / tt::constants::TILE_HW;
    const uint32_t T_tiles = op_attrs.seq_len / 32;
    const uint32_t C_tiles = output.padded_shape()[-1] / 32;
    const uint32_t len_total_elems = lengths.physical_volume();
    constexpr uint32_t blk = 8;

    auto* dev = a.device();
    const auto grid = dev->compute_with_storage_grid_size();
    const uint32_t grid_cores = grid.x * grid.y;
    const uint32_t num_l1_banks = dev->allocator()->get_num_banks(BufferType::L1);
    const bool use_l1_bank_aligned =
        (!output.is_sharded() && output.buffer()->buffer_type() == BufferType::L1 &&
         num_l1_banks == grid_cores && total_tiles >= num_l1_banks);

    uint32_t num_cores = 0;
    CoreRangeSet all_cores;
    CoreRangeSet core_group_1, core_group_2;
    uint32_t work_1 = 0, work_2 = 0;
    if (use_l1_bank_aligned) {
        num_cores = grid_cores;
        all_cores = CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    } else {
        std::tie(num_cores, all_cores, core_group_1, core_group_2, work_1, work_2) =
            split_work_to_cores(grid, total_tiles, true);
    }

    const bool in_bfp8 = (a.dtype() == DataType::BFLOAT8_B);
    const auto in_df = in_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t in_tile_bytes = in_bfp8 ? 1088u : CT2_FUSED_TILE_BYTES;

    constexpr uint32_t cb_b = tt::CBIndex::c_0;  // gets sigmoid
    constexpr uint32_t cb_a = tt::CBIndex::c_1;  // linear factor
    constexpr uint32_t cb_scratch = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    make_cb(program, all_cores, cb_b, 2 * blk, in_tile_bytes, in_df);
    make_cb(program, all_cores, cb_a, 2 * blk, in_tile_bytes, in_df);
    make_cb(program, all_cores, cb_scratch, 2);  // zero tile + lengths
    make_cb(program, all_cores, cb_out, 2 * blk);

    // Note: reader reads b_raw -> cb_0 (sigmoid) and a -> cb_1 (linear); fused_mode=2 reads [a|b] from a!
    const uint32_t fused_mode = op_attrs.fused_ab ? 2u : 0u;
    std::vector<uint32_t> reader_ct = {cb_b, cb_a, blk, fused_mode, C_tiles, in_tile_bytes, 0u, 0u, 0u, 0u, 0u, 0u};
    TensorAccessorArgs(*b_raw.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*a.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*b_raw.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*a.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {
        cb_out, cb_scratch, blk, op_attrs.batch_size, T_tiles, C_tiles, op_attrs.len_offset, len_total_elems};
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*lengths.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {
        cb_b, cb_a, cb_out, blk, 1 /* is_glu = 1 -> sigmoid(b)*a */, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        0u /* direct_l1 */, in_tile_bytes, CT2_FUSED_TILE_BYTES};

    const std::string base = "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_fused_ops/device/kernels/";
    auto reader_id = CreateKernel(program, base + "dataflow/reader_ct2_swiglu.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, base + "dataflow/writer_ct2_glu_mask.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    auto compute_id = CreateKernel(
        program,
        base + "compute/compute_ct2_swiglu.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
            .fp32_dest_acc_en = false,
            .math_approx_mode = false,
            .compile_args = compute_ct,
        });

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    const uint32_t b_addr = b_raw.buffer()->address();
    const uint32_t a_addr = a.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    const uint32_t len_addr = lengths.buffer()->address();
    uint32_t tile_start = 0;
    for (const auto& core : cores) {
        uint32_t start = tile_start;
        uint32_t count = 0;
        uint32_t stride = 1;
        if (use_l1_bank_aligned) {
            const uint32_t bank_id = dev->allocator()->get_bank_ids_from_logical_core(BufferType::L1, core)[0];
            start = bank_id;
            stride = num_l1_banks;
            count = (bank_id < total_tiles) ? ((total_tiles - 1 - bank_id) / num_l1_banks + 1) : 0;
        } else {
            count = core_group_1.contains(core) ? work_1 : work_2;
            tile_start += count;
        }
        SetRuntimeArgs(program, reader_id, core, {b_addr, a_addr, start, count, stride});
        SetRuntimeArgs(program, writer_id, core, {out_addr, len_addr, start, count, stride});
        SetRuntimeArgs(program, compute_id, core, {count});
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, std::move(cores)}};
}

void Ct2GluMaskProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const Ct2GluMaskParams&,
    const Ct2GluMaskInputs& tensor_args,
    Tensor& output) {
    using namespace tt::tt_metal;
    auto& prog = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    const uint32_t b_addr = tensor_args.b_raw.buffer()->address();
    const uint32_t a_addr = tensor_args.a.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    const uint32_t len_addr = tensor_args.lengths.buffer()->address();
    auto& r_args = GetRuntimeArgs(prog, sv.reader_kernel_id);
    auto& w_args = GetRuntimeArgs(prog, sv.writer_kernel_id);
    for (const auto& c : sv.cores) {
        r_args[c.x][c.y][0] = b_addr;
        r_args[c.x][c.y][1] = a_addr;
        w_args[c.x][c.y][0] = out_addr;
        w_args[c.x][c.y][1] = len_addr;
    }
}

// ============================================================
// 3. Ct2AddRmsNorm
// ============================================================
void Ct2AddRmsNormDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    const auto& x = tensor_args.x;
    const auto& d = tensor_args.delta;
    const auto& w = tensor_args.weight;
    TT_FATAL(x.dtype() == tt::tt_metal::DataType::BFLOAT16 &&
                 (d.dtype() == tt::tt_metal::DataType::BFLOAT16 || d.dtype() == tt::tt_metal::DataType::BFLOAT8_B) &&
                 w.dtype() == tt::tt_metal::DataType::BFLOAT16,
             "ct2_add_rms_norm requires BFLOAT16 x/weight and BFLOAT16 or BFLOAT8_B delta");
    TT_FATAL(x.layout() == tt::tt_metal::Layout::TILE && d.layout() == tt::tt_metal::Layout::TILE &&
                 (w.layout() == tt::tt_metal::Layout::TILE || w.layout() == tt::tt_metal::Layout::ROW_MAJOR),
             "ct2_add_rms_norm requires TILE x/delta and TILE or ROW_MAJOR weight");
    TT_FATAL(x.padded_shape() == d.padded_shape(), "ct2_add_rms_norm x and delta shapes must match");
    TT_FATAL(x.padded_shape()[-1] == w.padded_shape()[-1], "ct2_add_rms_norm weight width must match D");
}

Ct2AddRmsNormDeviceOperation::spec_return_value_t Ct2AddRmsNormDeviceOperation::compute_output_specs(
    const operation_attributes_t& op_attrs, const tensor_args_t& tensor_args) {
    const auto out_dt = op_attrs.out_bfp8 ? tt::tt_metal::DataType::BFLOAT8_B : tt::tt_metal::DataType::BFLOAT16;
    return TensorSpec(
        tensor_args.x.logical_shape(),
        tt::tt_metal::TensorLayout(
            out_dt,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            op_attrs.output_mem_config));
}

Ct2AddRmsNormDeviceOperation::tensor_return_value_t Ct2AddRmsNormDeviceOperation::create_output_tensors(
    const operation_attributes_t& op_attrs, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(op_attrs, tensor_args), tensor_args.x.device());
}

Ct2AddRmsNormProgramFactory::cached_program_t Ct2AddRmsNormProgramFactory::create(
    const Ct2AddRmsNormParams& op_attrs, const Ct2AddRmsNormInputs& tensor_args, Tensor& output) {
    using namespace tt::tt_metal;
    Program program{};
    const auto& x = tensor_args.x;
    const auto& delta = tensor_args.delta;
    const auto& weight = tensor_args.weight;
    const uint32_t D = x.logical_shape()[-1];
    const uint32_t Wt = x.padded_shape()[-1] / 32;
    const uint32_t total_tiles = x.physical_volume() / tt::constants::TILE_HW;
    const uint32_t M_tiles = total_tiles / Wt;
    constexpr uint32_t blk = 4;

    const auto grid = x.device()->compute_with_storage_grid_size();
    const uint32_t max_cores = grid.x * grid.y;
    const bool use_split_rem =
        (M_tiles > max_cores) && (M_tiles < 2u * max_cores) && (Wt >= 6u) &&
        ((M_tiles - max_cores) * 3u <= max_cores);
    auto [num_cores, all_cores, core_group_1, core_group_2, work_1, work_2] =
        split_work_to_cores(grid, M_tiles, true);

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_d = tt::CBIndex::c_1;
    constexpr uint32_t cb_w = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
    constexpr uint32_t cb_eps = tt::CBIndex::c_4;
    constexpr uint32_t cb_xbuf = tt::CBIndex::c_5;
    constexpr uint32_t cb_xsig = tt::CBIndex::c_6;
    constexpr uint32_t cb_xack = tt::CBIndex::c_7;
    constexpr uint32_t cb_ss = tt::CBIndex::c_8;
    constexpr uint32_t cb_ex2 = tt::CBIndex::c_9;
    constexpr uint32_t cb_inv = tt::CBIndex::c_10;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_11;
    constexpr uint32_t cb_w_rm = tt::CBIndex::c_12;
    constexpr uint32_t cb_ss_send = tt::CBIndex::c_13;
    constexpr uint32_t cb_ss_peer = tt::CBIndex::c_14;
    constexpr uint32_t cb_hout = tt::CBIndex::c_16;

    const uint32_t is_rm_weight = (weight.layout() == Layout::ROW_MAJOR) ? 1u : 0u;
    const uint32_t d_bfp8 = (delta.dtype() == DataType::BFLOAT8_B) ? 1u : 0u;
    const auto d_df = d_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t d_tile_bytes = d_bfp8 ? 1088u : CT2_FUSED_TILE_BYTES;
    const uint32_t out_bfp8 = op_attrs.out_bfp8 ? 1u : 0u;
    const auto h_df = out_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t h_tile_bytes = out_bfp8 ? 1088u : CT2_FUSED_TILE_BYTES;
    const uint32_t blk_rw = 8;
    const uint32_t num_x_blks = (Wt + blk - 1) / blk;
    make_cb(program, all_cores, cb_x, std::max(Wt, 2 * blk_rw));
    make_cb(program, all_cores, cb_d, std::max(Wt, 2 * blk_rw), d_tile_bytes, d_df);
    make_cb(program, all_cores, cb_w, Wt);
    make_cb(program, all_cores, cb_scaler, 1);
    make_cb(program, all_cores, cb_eps, 1);
    make_cb(program, all_cores, cb_xbuf, Wt);
    make_cb(program, all_cores, cb_xsig, num_x_blks, 64);
    make_cb(program, all_cores, cb_xack, 1, 64);
    make_cb(program, all_cores, cb_ss, use_split_rem ? 2u : 1u);
    make_cb(program, all_cores, cb_ex2, 1);
    make_cb(program, all_cores, cb_inv, 1);
    make_cb(program, all_cores, cb_tmp, (Wt + 1) / 2);
    make_cb(program, all_cores, cb_w_rm, 1, is_rm_weight ? (Wt * 64) : 64);
    make_cb(program, all_cores, cb_hout, 2 * blk_rw, h_tile_bytes, h_df);
    auto* dev = x.device();
    uint32_t sem_id = 0;
    if (use_split_rem) {
        make_cb(program, all_cores, cb_ss_send, 1);
        make_cb(program, all_cores, cb_ss_peer, 2);
        sem_id = CreateSemaphore(program, all_cores, 0);
    }
    const bool use_w_mcast = (is_rm_weight != 0u) && (all_cores.ranges().size() == 1u) && (num_cores > 1u);
    uint32_t w_mcast_sem_id = 0;
    uint32_t mcast_x0 = 0, mcast_y0 = 0, mcast_x1 = 0, mcast_y1 = 0, num_mcast_dests = 0;
    if (use_w_mcast) {
        w_mcast_sem_id = CreateSemaphore(program, all_cores, 0);
        const auto rng = *all_cores.ranges().begin();
        const auto noc_a = dev->worker_core_from_logical_core(rng.start_coord);
        const auto noc_b = dev->worker_core_from_logical_core(rng.end_coord);
        mcast_x0 = std::min(noc_a.x, noc_b.x);
        mcast_y0 = std::min(noc_a.y, noc_b.y);
        mcast_x1 = std::max(noc_a.x, noc_b.x);
        mcast_y1 = std::max(noc_a.y, noc_b.y);
        num_mcast_dests = num_cores - 1u;
    }

    const uint32_t split_flag = use_split_rem ? 1u : 0u;
    const uint32_t w_mcast_flag = use_w_mcast ? 1u : 0u;
    // Exact 50/50 byte split: BRISC (NoC 0) = read x (82KB) + write h_out (44KB) = 125KB;
    // NCRISC (NoC 1) = read delta (44KB) + incremental write x_new (82KB) = 125KB!
    std::vector<uint32_t> reader_ct = {
        cb_x, cb_w, cb_scaler, cb_eps, cb_w_rm, cb_hout, Wt, blk_rw, h_tile_bytes, is_rm_weight, split_flag,
        w_mcast_flag, w_mcast_sem_id, mcast_x0, mcast_y0, mcast_x1, mcast_y1, num_mcast_dests};
    TensorAccessorArgs(*x.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*weight.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*output.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {cb_d, cb_xbuf, cb_xsig, cb_xack, Wt, blk, blk_rw, d_tile_bytes, split_flag, cb_ss_send, cb_ss_peer, sem_id};
    TensorAccessorArgs(*delta.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*x.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {
        cb_x, cb_d, cb_w, cb_scaler, cb_eps, cb_xbuf, cb_xsig, cb_xack, cb_ss, cb_ex2, cb_inv, cb_tmp, cb_hout, Wt, blk, out_bfp8, d_bfp8, split_flag, cb_ss_send, cb_ss_peer};

    const std::string base = "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_fused_ops/device/kernels/";
    auto reader_id = CreateKernel(program, base + "dataflow/reader_ct2_add_rms_norm.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, base + "dataflow/writer_ct2_add_rms_norm.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    auto compute_id = CreateKernel(
        program,
        base + "compute/compute_ct2_add_rms_norm.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct,
        });

    const uint16_t scaler_b16 = std::bit_cast<uint16_t>(bfloat16(1.0f / static_cast<float>(D)));
    const uint32_t scaler_packed = (static_cast<uint32_t>(scaler_b16) << 16) | static_cast<uint32_t>(scaler_b16);
    const uint16_t eps_b16 = std::bit_cast<uint16_t>(bfloat16(op_attrs.eps));
    const uint32_t eps_u32 = static_cast<uint32_t>(eps_b16) << 16;

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    const uint32_t x_addr = x.buffer()->address();
    const uint32_t d_addr = delta.buffer()->address();
    const uint32_t w_addr = weight.buffer()->address();
    const uint32_t hout_addr = output.buffer()->address();
    if (use_split_rem) {
        const uint32_t rem_rows = M_tiles - num_cores;
        const uint32_t q = Wt / 3u;
        const uint32_t rw = Wt % 3u;
        const uint32_t p_cnt[3] = {q + (rw > 0u ? 1u : 0u), q + (rw > 1u ? 1u : 0u), q};
        const uint32_t p_off[3] = {0u, p_cnt[0], p_cnt[0] + p_cnt[1]};
        std::vector<CoreCoord> noc_cores(num_cores);
        for (uint32_t ci = 0; ci < num_cores; ++ci) {
            noc_cores[ci] = dev->worker_core_from_logical_core(cores[ci]);
        }
        for (uint32_t ci = 0; ci < num_cores; ++ci) {
            const auto& core = cores[ci];
            uint32_t split_row = 0, split_tc_start = 0, split_tc_count = 0, split_part = 0;
            uint32_t p0_x = 0, p0_y = 0, s0 = 0, p1_x = 0, p1_y = 0, s1 = 0;
            if (ci < rem_rows * 3u) {
                const uint32_t g = ci / 3u;
                split_part = ci % 3u;
                split_row = num_cores + g;
                split_tc_start = p_off[split_part];
                split_tc_count = p_cnt[split_part];
                const uint32_t c0 = 3u * g;
                const uint32_t c1 = c0 + 1u;
                const uint32_t c2 = c0 + 2u;
                if (split_part == 0u) {
                    p0_x = noc_cores[c1].x; p0_y = noc_cores[c1].y; s0 = 0u;
                    p1_x = noc_cores[c2].x; p1_y = noc_cores[c2].y; s1 = 0u;
                } else if (split_part == 1u) {
                    p0_x = noc_cores[c0].x; p0_y = noc_cores[c0].y; s0 = 0u;
                    p1_x = noc_cores[c2].x; p1_y = noc_cores[c2].y; s1 = 1u;
                } else {
                    p0_x = noc_cores[c0].x; p0_y = noc_cores[c0].y; s0 = 1u;
                    p1_x = noc_cores[c1].x; p1_y = noc_cores[c1].y; s1 = 1u;
                }
            }
            const uint32_t is_c0 = (ci == (num_cores - 1u)) ? 1u : 0u;
            SetRuntimeArgs(program, reader_id, core, {x_addr, w_addr, hout_addr, ci, 1u, scaler_packed, eps_u32, split_row, split_tc_start, split_tc_count, is_c0});
            SetRuntimeArgs(program, writer_id, core, {d_addr, x_addr, ci, 1u, split_row, split_tc_start, split_tc_count, p0_x, p0_y, s0, p1_x, p1_y, s1});
            SetRuntimeArgs(program, compute_id, core, {1u, split_tc_start, split_tc_count, split_part});
        }
    } else {
        uint32_t row_start = 0;
        for (uint32_t ci = 0; ci < num_cores; ++ci) {
            const auto& core = cores[ci];
            const uint32_t count = core_group_1.contains(core) ? work_1 : work_2;
            const uint32_t is_c0 = (ci == (num_cores - 1u)) ? 1u : 0u;
            SetRuntimeArgs(program, reader_id, core, {x_addr, w_addr, hout_addr, row_start, count, scaler_packed, eps_u32, 0u, 0u, 0u, is_c0});
            SetRuntimeArgs(program, writer_id, core, {d_addr, x_addr, row_start, count, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u});
            SetRuntimeArgs(program, compute_id, core, {count, 0u, 0u, 0u});
            row_start += count;
        }
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, std::move(cores)}};
}

void Ct2AddRmsNormProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const Ct2AddRmsNormParams&,
    const Ct2AddRmsNormInputs& tensor_args,
    Tensor& output) {
    using namespace tt::tt_metal;
    auto& prog = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    const uint32_t x_addr = tensor_args.x.buffer()->address();
    const uint32_t d_addr = tensor_args.delta.buffer()->address();
    const uint32_t w_addr = tensor_args.weight.buffer()->address();
    const uint32_t hout_addr = output.buffer()->address();
    auto& r_args = GetRuntimeArgs(prog, sv.reader_kernel_id);
    auto& w_args = GetRuntimeArgs(prog, sv.writer_kernel_id);
    for (const auto& c : sv.cores) {
        r_args[c.x][c.y][0] = x_addr;
        r_args[c.x][c.y][1] = w_addr;
        r_args[c.x][c.y][2] = hout_addr;
        w_args[c.x][c.y][0] = d_addr;
        w_args[c.x][c.y][1] = x_addr;
    }
}

// ============================================================
// 4. Ct2SubDw1
// ============================================================
void Ct2SubDw1DeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    TT_FATAL(t.input.dtype() == tt::tt_metal::DataType::BFLOAT16 && t.input.layout() == tt::tt_metal::Layout::TILE,
             "ct2_sub_dw1 input must be BF16 TILE");
    TT_FATAL(t.lengths.dtype() == tt::tt_metal::DataType::INT32 && t.lengths.layout() == tt::tt_metal::Layout::ROW_MAJOR,
             "ct2_sub_dw1 lengths must be INT32 ROW_MAJOR");
    TT_FATAL(t.input.padded_shape()[-1] == 256, "ct2_sub_dw1 requires C=256");
    TT_FATAL(op_attrs.input_height % 4 == 0, "ct2_sub_dw1 input_height must be multiple of 4");
}

Ct2SubDw1DeviceOperation::spec_return_value_t Ct2SubDw1DeviceOperation::compute_output_specs(
    const operation_attributes_t& op_attrs, const tensor_args_t&) {
    const uint32_t H3 = op_attrs.input_height / 2;
    const uint32_t W3 = 16;
    return TensorSpec(
        ttnn::Shape({1, 1, op_attrs.batch_size * H3, W3 * 256}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            op_attrs.output_mem_config));
}

Ct2SubDw1DeviceOperation::tensor_return_value_t Ct2SubDw1DeviceOperation::create_output_tensors(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(op_attrs, t), t.input.device());
}

Ct2SubDw1ProgramFactory::cached_program_t Ct2SubDw1ProgramFactory::create(
    const Ct2SubDw1Params& op_attrs, const Ct2SubDw1Inputs& t, Tensor& output) {
    using namespace tt::tt_metal;
    Program program{};
    const uint32_t B = op_attrs.batch_size;
    const uint32_t H2 = op_attrs.input_height;
    const uint32_t H3 = H2 / 2;
    const uint32_t pairs_per_batch = H3 / 2;
    const uint32_t total_units = B * pairs_per_batch;

    const auto grid = t.input.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, work_1, work_2] =
        split_work_to_cores(grid, total_units, true);

    constexpr uint32_t cb_w = tt::CBIndex::c_0;
    constexpr uint32_t cb_e = tt::CBIndex::c_1;
    constexpr uint32_t cb_in = tt::CBIndex::c_2;
    constexpr uint32_t cb_r_scratch = tt::CBIndex::c_3;
    constexpr uint32_t cb_w_scratch = tt::CBIndex::c_4;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_5;
    constexpr uint32_t cb_dw_out = tt::CBIndex::c_6;
    constexpr uint32_t cb_pw1_w = tt::CBIndex::c_7;
    constexpr uint32_t cb_pw1_b = tt::CBIndex::c_8;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    make_cb(program, all_cores, cb_w, 80);
    make_cb(program, all_cores, cb_e, 6);
    make_cb(program, all_cores, cb_in, 80);      // double-buffered 5x8=40 tiles
    make_cb(program, all_cores, cb_r_scratch, 1, 256);
    make_cb(program, all_cores, cb_w_scratch, 1, 2304);
    make_cb(program, all_cores, cb_tmp, 72);     // 8x9 tap tiles
    make_cb(program, all_cores, cb_dw_out, 8);   // intermediate dw1 8 tiles
    make_cb(program, all_cores, cb_pw1_w, 64);   // resident 256x256 pw1 weight
    make_cb(program, all_cores, cb_pw1_b, 8);    // resident broadcast pw1 bias
    make_cb(program, all_cores, cb_out, 16);     // double-buffered 8 tiles

    auto* dev = t.input.device();
    const bool use_w_mcast = (all_cores.ranges().size() == 1u) && (num_cores > 1u);
    uint32_t w_mcast_sem_id = 0;
    uint32_t mcast_x0 = 0, mcast_y0 = 0, mcast_x1 = 0, mcast_y1 = 0, num_mcast_dests = 0;
    if (use_w_mcast) {
        w_mcast_sem_id = CreateSemaphore(program, all_cores, 0);
        const auto rng = *all_cores.ranges().begin();
        const auto noc_a = dev->worker_core_from_logical_core(rng.start_coord);
        const auto noc_b = dev->worker_core_from_logical_core(rng.end_coord);
        mcast_x0 = std::min(noc_a.x, noc_b.x);
        mcast_y0 = std::min(noc_a.y, noc_b.y);
        mcast_x1 = std::max(noc_a.x, noc_b.x);
        mcast_y1 = std::max(noc_a.y, noc_b.y);
        num_mcast_dests = num_cores - 1u;
    }

    std::vector<uint32_t> reader_ct = {
        cb_w, cb_e, cb_in, cb_r_scratch, cb_pw1_w, cb_pw1_b, B, H2, pairs_per_batch,
        use_w_mcast ? 1u : 0u, w_mcast_sem_id, mcast_x0, mcast_y0, mcast_x1, mcast_y1, num_mcast_dests};
    TensorAccessorArgs(*t.input.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.lengths.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.w_packed.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.e_sel.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.pw1_w.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.pw1_b.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {cb_out, cb_w_scratch, B, pairs_per_batch, H3};
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*t.lengths.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {cb_w, cb_e, cb_in, cb_tmp, cb_dw_out, cb_pw1_w, cb_pw1_b, cb_out};

    const std::string base = "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_fused_ops/device/kernels/";
    auto reader_id = CreateKernel(program, base + "dataflow/reader_ct2_sub_dw1.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, base + "dataflow/writer_ct2_sub_dw1.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    auto compute_id = CreateKernel(
        program,
        base + "compute/compute_ct2_sub_dw1.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct,
        });

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    const uint32_t x_addr = t.input.buffer()->address();
    const uint32_t len_addr = t.lengths.buffer()->address();
    const uint32_t w_addr = t.w_packed.buffer()->address();
    const uint32_t e_addr = t.e_sel.buffer()->address();
    const uint32_t pw1_w_addr = t.pw1_w.buffer()->address();
    const uint32_t pw1_b_addr = t.pw1_b.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    uint32_t unit_start = 0;
    for (uint32_t ci = 0; ci < num_cores; ++ci) {
        const auto& core = cores[ci];
        const uint32_t count = core_group_1.contains(core) ? work_1 : work_2;
        const uint32_t is_sender = (ci == (num_cores - 1u)) ? 1u : 0u;
        SetRuntimeArgs(program, reader_id, core, {x_addr, len_addr, w_addr, e_addr, pw1_w_addr, pw1_b_addr, unit_start, count, is_sender});
        SetRuntimeArgs(program, writer_id, core, {out_addr, len_addr, unit_start, count});
        SetRuntimeArgs(program, compute_id, core, {count});
        unit_start += count;
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, std::move(cores)}};
}

void Ct2SubDw1ProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const Ct2SubDw1Params&, const Ct2SubDw1Inputs& t, Tensor& output) {
    using namespace tt::tt_metal;
    auto& prog = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    const uint32_t x_addr = t.input.buffer()->address();
    const uint32_t len_addr = t.lengths.buffer()->address();
    const uint32_t w_addr = t.w_packed.buffer()->address();
    const uint32_t e_addr = t.e_sel.buffer()->address();
    const uint32_t pw1_w_addr = t.pw1_w.buffer()->address();
    const uint32_t pw1_b_addr = t.pw1_b.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    auto& r_args = GetRuntimeArgs(prog, sv.reader_kernel_id);
    auto& w_args = GetRuntimeArgs(prog, sv.writer_kernel_id);
    for (const auto& c : sv.cores) {
        r_args[c.x][c.y][0] = x_addr;
        r_args[c.x][c.y][1] = len_addr;
        r_args[c.x][c.y][2] = w_addr;
        r_args[c.x][c.y][3] = e_addr;
        r_args[c.x][c.y][4] = pw1_w_addr;
        r_args[c.x][c.y][5] = pw1_b_addr;
        w_args[c.x][c.y][0] = out_addr;
        w_args[c.x][c.y][1] = len_addr;
    }
}

// ============================================================
// 5. Ct2ScatterKv
// ============================================================
void Ct2ScatterKvDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t&, const tensor_args_t& t) {
    TT_FATAL(t.src.dtype() == t.dst.dtype(), "ct2_scatter_kv src and dst dtypes must match");
    TT_FATAL(t.src.layout() == tt::tt_metal::Layout::TILE && t.dst.layout() == tt::tt_metal::Layout::TILE,
             "ct2_scatter_kv requires TILE layout");
    TT_FATAL(t.slots.dtype() == tt::tt_metal::DataType::INT32 && t.slots.layout() == tt::tt_metal::Layout::ROW_MAJOR,
             "ct2_scatter_kv slots must be INT32 ROW_MAJOR");
    TT_FATAL(t.src.padded_shape()[1] == t.dst.padded_shape()[1] && t.src.padded_shape()[3] == t.dst.padded_shape()[3],
             "ct2_scatter_kv head count and head_dim must match");
}

Ct2ScatterKvDeviceOperation::spec_return_value_t Ct2ScatterKvDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.dst.tensor_spec();
}

Ct2ScatterKvDeviceOperation::tensor_return_value_t Ct2ScatterKvDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.dst;  // strictly in-place, zero allocation!
}

Ct2ScatterKvProgramFactory::cached_program_t Ct2ScatterKvProgramFactory::create(
    const Ct2ScatterKvParams&, const Ct2ScatterKvInputs& t, Tensor& output) {
    using namespace tt::tt_metal;
    Program program{};
    const auto s_shape = t.src.padded_shape();
    const auto d_shape = t.dst.padded_shape();
    const uint32_t B_enc = s_shape[0];
    const uint32_t H = s_shape[1];
    const uint32_t Ts_tiles = s_shape[2] / 32;
    const uint32_t Td_tiles = d_shape[2] / 32;
    const uint32_t D_tiles = s_shape[3] / 32;
    const uint32_t tiles_per_head_src = Ts_tiles * D_tiles;
    const uint32_t tiles_per_seq_src = H * tiles_per_head_src;
    const uint32_t tiles_per_head_dst = Td_tiles * D_tiles;
    const uint32_t tiles_per_seq_dst = H * tiles_per_head_dst;
    const uint32_t total_tiles = B_enc * tiles_per_seq_src;
    const auto df = datatype_to_dataformat_converter(t.src.dtype());
    const uint32_t tile_bytes = t.src.tensor_spec().tile().get_tile_size(df);
    constexpr uint32_t blk = 8;

    const auto grid = t.src.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, work_1, work_2] =
        split_work_to_cores(grid, total_tiles, true);

    constexpr uint32_t cb_buf = tt::CBIndex::c_0;
    constexpr uint32_t cb_r_scratch = tt::CBIndex::c_1;
    constexpr uint32_t cb_w_scratch = tt::CBIndex::c_2;
    make_cb(program, all_cores, cb_buf, 2 * blk, tile_bytes, df);
    make_cb(program, all_cores, cb_r_scratch, 1, 128);
    make_cb(program, all_cores, cb_w_scratch, 1, 128);

    std::vector<uint32_t> reader_ct = {cb_buf, cb_r_scratch, tile_bytes, blk, B_enc, tiles_per_seq_src};
    TensorAccessorArgs(*t.src.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.slots.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {
        cb_buf, cb_w_scratch, tile_bytes, blk, B_enc,
        tiles_per_head_src, tiles_per_seq_src, tiles_per_head_dst, tiles_per_seq_dst};
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*t.slots.buffer()).append_to(writer_ct);

    const std::string base = "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_fused_ops/device/kernels/";
    auto reader_id = CreateKernel(program, base + "dataflow/reader_ct2_scatter_kv.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, base + "dataflow/writer_ct2_scatter_kv.cpp", all_cores, WriterDataMovementConfig(writer_ct));

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    const uint32_t src_addr = t.src.buffer()->address();
    const uint32_t dst_addr = output.buffer()->address();
    const uint32_t slots_addr = t.slots.buffer()->address();
    uint32_t tile_start = 0;
    for (const auto& core : cores) {
        const uint32_t count = core_group_1.contains(core) ? work_1 : work_2;
        SetRuntimeArgs(program, reader_id, core, {src_addr, slots_addr, tile_start, count});
        SetRuntimeArgs(program, writer_id, core, {dst_addr, slots_addr, tile_start, count});
        tile_start += count;
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, std::move(cores)}};
}

void Ct2ScatterKvProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const Ct2ScatterKvParams&, const Ct2ScatterKvInputs& t, Tensor& output) {
    using namespace tt::tt_metal;
    auto& prog = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    const uint32_t src_addr = t.src.buffer()->address();
    const uint32_t dst_addr = output.buffer()->address();
    const uint32_t slots_addr = t.slots.buffer()->address();
    auto& r_args = GetRuntimeArgs(prog, sv.reader_kernel_id);
    auto& w_args = GetRuntimeArgs(prog, sv.writer_kernel_id);
    for (const auto& c : sv.cores) {
        r_args[c.x][c.y][0] = src_addr;
        r_args[c.x][c.y][1] = slots_addr;
        w_args[c.x][c.y][0] = dst_addr;
        w_args[c.x][c.y][1] = slots_addr;
    }
}

// ============================================================
// 6. Ct2QkvNormRope
// ============================================================
void Ct2QkvNormRopeDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    TT_FATAL((t.qkv.dtype() == tt::tt_metal::DataType::BFLOAT16 || t.qkv.dtype() == tt::tt_metal::DataType::BFLOAT8_B) &&
                 t.qkv.layout() == tt::tt_metal::Layout::TILE,
             "ct2_qkv_norm_rope qkv must be BF16 or BFP8_B TILE");
    TT_FATAL(!(t.qkv.dtype() == tt::tt_metal::DataType::BFLOAT8_B && !op_attrs.out_bfp8),
             "ct2_qkv_norm_rope BFP8_B input requires out_bfp8=true");
    TT_FATAL(op_attrs.seq_len % 32 == 0, "ct2_qkv_norm_rope seq_len must be multiple of 32");
    const uint32_t hd = t.qkv.padded_shape()[-1] / (3 * op_attrs.num_heads);
    TT_FATAL(hd % 32 == 0 && hd <= 256, "ct2_qkv_norm_rope head_dim must be multiple of 32 and <= 256");
}

Ct2QkvNormRopeDeviceOperation::spec_return_value_t Ct2QkvNormRopeDeviceOperation::compute_output_specs(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    const uint32_t hd = t.qkv.padded_shape()[-1] / (3 * op_attrs.num_heads);
    const auto out_dt = op_attrs.out_bfp8 ? tt::tt_metal::DataType::BFLOAT8_B : tt::tt_metal::DataType::BFLOAT16;
    TensorSpec spec(
        ttnn::Shape({op_attrs.batch_size, op_attrs.num_heads, op_attrs.seq_len, hd}),
        tt::tt_metal::TensorLayout(
            out_dt,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            op_attrs.output_mem_config));
    return {spec, spec, spec};
}

Ct2QkvNormRopeDeviceOperation::tensor_return_value_t Ct2QkvNormRopeDeviceOperation::create_output_tensors(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    auto [sq, sk, sv] = compute_output_specs(op_attrs, t);
    auto* dev = t.qkv.device();
    return {
        create_device_tensor(sq, dev),
        create_device_tensor(sk, dev),
        create_device_tensor(sv, dev),
    };
}

Ct2QkvNormRopeProgramFactory::cached_program_t Ct2QkvNormRopeProgramFactory::create(
    const Ct2QkvNormRopeParams& op_attrs,
    const Ct2QkvNormRopeInputs& t,
    std::tuple<Tensor, Tensor, Tensor>& outputs) {
    using namespace tt::tt_metal;
    Program program{};
    const uint32_t B = op_attrs.batch_size;
    const uint32_t H = op_attrs.num_heads;
    const uint32_t T_tiles = op_attrs.seq_len / 32;
    const uint32_t hd = t.qkv.padded_shape()[-1] / (3 * H);
    const uint32_t D_tiles = hd / 32;
    const uint32_t total_units = B * H * T_tiles;

    const auto grid = t.qkv.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, work_1, work_2] =
        split_work_to_cores(grid, total_units, true);

    constexpr uint32_t cb_q = tt::CBIndex::c_0;
    constexpr uint32_t cb_k = tt::CBIndex::c_1;
    constexpr uint32_t cb_v = tt::CBIndex::c_2;
    constexpr uint32_t cb_qnw = tt::CBIndex::c_3;
    constexpr uint32_t cb_knw = tt::CBIndex::c_4;
    constexpr uint32_t cb_cos = tt::CBIndex::c_5;
    constexpr uint32_t cb_sin = tt::CBIndex::c_6;
    constexpr uint32_t cb_tmat = tt::CBIndex::c_7;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_8;
    constexpr uint32_t cb_eps = tt::CBIndex::c_9;
    constexpr uint32_t cb_ss = tt::CBIndex::c_10;
    constexpr uint32_t cb_ex2 = tt::CBIndex::c_11;
    constexpr uint32_t cb_inv = tt::CBIndex::c_12;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_13;
    constexpr uint32_t cb_norm = tt::CBIndex::c_14;
    constexpr uint32_t cb_rot = tt::CBIndex::c_15;
    constexpr uint32_t cb_q_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_k_out = tt::CBIndex::c_17;
    constexpr uint32_t cb_v_out = tt::CBIndex::c_18;

    const uint32_t in_bfp8 = (t.qkv.dtype() == DataType::BFLOAT8_B) ? 1u : 0u;
    const uint32_t qkv_tile_bytes = in_bfp8 ? 1088u : CT2_FUSED_TILE_BYTES;
    const auto in_df = in_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t out_bfp8 = op_attrs.out_bfp8 ? 1u : 0u;
    const uint32_t out_tile_bytes = out_bfp8 ? 1088u : CT2_FUSED_TILE_BYTES;
    const auto out_df = out_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t v_passthrough = (in_bfp8 == out_bfp8) ? 1u : 0u;

    const uint32_t max_u = std::max(work_1, work_2);
    const uint32_t BH = B * H;
    const uint32_t max_tr_span = std::min(T_tiles, (max_u > 0 ? (max_u - 1) / BH : 0u) + 2u);
    const uint32_t cs_cb_tiles = max_tr_span * D_tiles;
    const uint32_t max_chunk = std::min<uint32_t>(max_u, 18u);
    make_cb(program, all_cores, cb_q, max_chunk * D_tiles, qkv_tile_bytes, in_df);
    make_cb(program, all_cores, cb_k, max_chunk * D_tiles, qkv_tile_bytes, in_df);
    make_cb(program, all_cores, cb_v, 4 * D_tiles, qkv_tile_bytes, in_df);
    make_cb(program, all_cores, cb_qnw, D_tiles);
    make_cb(program, all_cores, cb_knw, D_tiles);
    make_cb(program, all_cores, cb_cos, cs_cb_tiles);
    make_cb(program, all_cores, cb_sin, cs_cb_tiles);
    make_cb(program, all_cores, cb_tmat, 1);
    make_cb(program, all_cores, cb_scaler, 1);
    make_cb(program, all_cores, cb_eps, 1);
    make_cb(program, all_cores, cb_ss, max_chunk);
    make_cb(program, all_cores, cb_ex2, max_chunk);
    make_cb(program, all_cores, cb_inv, max_chunk);
    make_cb(program, all_cores, cb_tmp, max_chunk * D_tiles);
    make_cb(program, all_cores, cb_norm, max_chunk * D_tiles);
    make_cb(program, all_cores, cb_rot, max_chunk * D_tiles);
    make_cb(program, all_cores, cb_q_out, 4 * D_tiles, out_tile_bytes, out_df);
    make_cb(program, all_cores, cb_k_out, 4 * D_tiles, out_tile_bytes, out_df);
    if (!v_passthrough) {
        make_cb(program, all_cores, cb_v_out, 4 * D_tiles, out_tile_bytes, out_df);
    } else {
        make_cb(program, all_cores, cb_v_out, 1, 64);
    }

    auto& [q_out, k_out, v_out] = outputs;

    std::vector<uint32_t> reader_ct = {
        cb_q, cb_k, cb_v, cb_qnw, cb_knw, cb_cos, cb_sin, cb_tmat, cb_scaler, cb_eps,
        B, H, T_tiles, D_tiles, max_chunk, qkv_tile_bytes, cs_cb_tiles, v_passthrough};
    TensorAccessorArgs(*t.qkv.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.qn_w.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.kn_w.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.cos.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.sin.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.trans_mat.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {
        cb_q_out, cb_k_out, v_passthrough ? cb_v : cb_v_out,
        B, H, T_tiles, D_tiles, max_chunk, out_bfp8, v_passthrough, qkv_tile_bytes};
    TensorAccessorArgs(*q_out.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*k_out.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*v_out.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*t.qkv.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {
        cb_q, cb_k, cb_v, cb_qnw, cb_knw, cb_cos, cb_sin, cb_tmat, cb_scaler, cb_eps,
        cb_ss, cb_ex2, cb_inv, cb_tmp, cb_norm, cb_rot, cb_q_out, cb_k_out, cb_v_out,
        T_tiles, D_tiles, max_chunk, out_bfp8, v_passthrough, in_bfp8, BH, cs_cb_tiles};

    const std::string base = "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_fused_ops/device/kernels/";
    auto reader_id = CreateKernel(program, base + "dataflow/reader_ct2_qkv_norm_rope.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, base + "dataflow/writer_ct2_qkv_norm_rope.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    auto compute_id = CreateKernel(
        program,
        base + "compute/compute_ct2_qkv_norm_rope.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct,
        });

    const uint16_t scaler_b16 = std::bit_cast<uint16_t>(bfloat16(1.0f / static_cast<float>(hd)));
    const uint32_t scaler_packed = (static_cast<uint32_t>(scaler_b16) << 16) | static_cast<uint32_t>(scaler_b16);
    const uint16_t eps_b16 = std::bit_cast<uint16_t>(bfloat16(op_attrs.eps));
    const uint32_t eps_u32 = static_cast<uint32_t>(eps_b16) << 16;

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    const uint32_t qkv_addr = t.qkv.buffer()->address();
    const uint32_t qnw_addr = t.qn_w.buffer()->address();
    const uint32_t knw_addr = t.kn_w.buffer()->address();
    const uint32_t cos_addr = t.cos.buffer()->address();
    const uint32_t sin_addr = t.sin.buffer()->address();
    const uint32_t tmat_addr = t.trans_mat.buffer()->address();
    const uint32_t qo_addr = q_out.buffer()->address();
    const uint32_t ko_addr = k_out.buffer()->address();
    const uint32_t vo_addr = v_out.buffer()->address();
    uint32_t unit_start = 0;
    for (const auto& core : cores) {
        const uint32_t count = core_group_1.contains(core) ? work_1 : work_2;
        SetRuntimeArgs(
            program, reader_id, core,
            {qkv_addr, qnw_addr, knw_addr, cos_addr, sin_addr, tmat_addr, unit_start, count, scaler_packed, eps_u32});
        SetRuntimeArgs(program, writer_id, core, {qo_addr, ko_addr, vo_addr, qkv_addr, unit_start, count});
        SetRuntimeArgs(program, compute_id, core, {unit_start, count});
        unit_start += count;
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, std::move(cores)}};
}

void Ct2QkvNormRopeProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const Ct2QkvNormRopeParams&,
    const Ct2QkvNormRopeInputs& t,
    std::tuple<Tensor, Tensor, Tensor>& outputs) {
    using namespace tt::tt_metal;
    auto& prog = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    auto& [q_out, k_out, v_out] = outputs;
    const uint32_t qkv_addr = t.qkv.buffer()->address();
    const uint32_t qnw_addr = t.qn_w.buffer()->address();
    const uint32_t knw_addr = t.kn_w.buffer()->address();
    const uint32_t cos_addr = t.cos.buffer()->address();
    const uint32_t sin_addr = t.sin.buffer()->address();
    const uint32_t tmat_addr = t.trans_mat.buffer()->address();
    const uint32_t qo_addr = q_out.buffer()->address();
    const uint32_t ko_addr = k_out.buffer()->address();
    const uint32_t vo_addr = v_out.buffer()->address();
    auto& r_args = GetRuntimeArgs(prog, sv.reader_kernel_id);
    auto& w_args = GetRuntimeArgs(prog, sv.writer_kernel_id);
    for (const auto& c : sv.cores) {
        r_args[c.x][c.y][0] = qkv_addr;
        r_args[c.x][c.y][1] = qnw_addr;
        r_args[c.x][c.y][2] = knw_addr;
        r_args[c.x][c.y][3] = cos_addr;
        r_args[c.x][c.y][4] = sin_addr;
        r_args[c.x][c.y][5] = tmat_addr;
        w_args[c.x][c.y][0] = qo_addr;
        w_args[c.x][c.y][1] = ko_addr;
        w_args[c.x][c.y][2] = vo_addr;
        w_args[c.x][c.y][3] = qkv_addr;
    }
}

// ============================================================
// 7. Ct2DecQkv implementation
// ============================================================
void Ct2DecQkvDeviceOperation::validate_on_program_cache_miss(
    const Ct2DecQkvParams& op_attrs, const Ct2DecQkvInputs& t) {
    TT_FATAL(t.qkv.dtype() == DataType::BFLOAT16 && t.qkv.layout() == Layout::TILE, "ct2_dec_qkv: qkv must be BF16 TILE");
    TT_FATAL(op_attrs.output_mem_config.is_sharded(), "ct2_dec_qkv: output_mem_config must be HEIGHT_SHARDED");
    TT_FATAL(op_attrs.batch_size > 0 && op_attrs.batch_size <= 512, "ct2_dec_qkv: batch_size must be in 1..512");
    TT_FATAL(op_attrs.num_heads > 0 && op_attrs.num_heads <= 16, "ct2_dec_qkv: num_heads must be in 1..16");
    TT_FATAL(op_attrs.num_kv_heads <= 16, "ct2_dec_qkv: num_kv_heads must be <= 16");
    const uint32_t total_heads = op_attrs.num_heads + 2 * op_attrs.num_kv_heads;
    const uint32_t W = t.qkv.padded_shape()[-1];
    TT_FATAL(W % total_heads == 0, "ct2_dec_qkv: qkv width mismatch");
    const uint32_t hd = W / total_heads;
    TT_FATAL(hd % 32 == 0 && hd <= 128, "ct2_dec_qkv: hd must be a multiple of 32 and <= 128");
    const bool has_cache = t.self_k_cache.has_value() || t.self_v_cache.has_value() || t.cur_pos.has_value();
    if (has_cache) {
        TT_FATAL(
            t.self_k_cache.has_value() && t.self_v_cache.has_value() && t.cur_pos.has_value(),
            "ct2_dec_qkv: self_k_cache, self_v_cache, and cur_pos must all be provided together");
        TT_FATAL(op_attrs.num_kv_heads > 0 && op_attrs.use_rope, "ct2_dec_qkv: fused cache update requires num_kv_heads > 0 and use_rope=true");
        TT_FATAL(
            t.self_k_cache->dtype() == DataType::BFLOAT8_B && t.self_v_cache->dtype() == DataType::BFLOAT8_B,
            "ct2_dec_qkv: fused cache update requires BFLOAT8_B caches");
        TT_FATAL(
            t.cur_pos->dtype() == DataType::INT32 && t.cur_pos->layout() == Layout::ROW_MAJOR,
            "ct2_dec_qkv: cur_pos must be INT32 ROW_MAJOR");
    }
}

std::vector<TensorSpec> Ct2DecQkvDeviceOperation::compute_output_specs(
    const Ct2DecQkvParams& op_attrs, const Ct2DecQkvInputs& t) {
    const uint32_t total_heads = op_attrs.num_heads + 2 * op_attrs.num_kv_heads;
    const uint32_t hd = t.qkv.padded_shape()[-1] / total_heads;
    TensorLayout layout(DataType::BFLOAT16, PageConfig(Layout::TILE), op_attrs.output_mem_config);
    std::vector<TensorSpec> specs;
    specs.emplace_back(Shape({1, op_attrs.batch_size, op_attrs.num_heads, hd}), layout);
    const bool has_cache = t.self_k_cache.has_value();
    if (op_attrs.num_kv_heads > 0 && !has_cache) {
        specs.emplace_back(Shape({1, op_attrs.batch_size, op_attrs.num_kv_heads, hd}), layout);
        specs.emplace_back(Shape({1, op_attrs.batch_size, op_attrs.num_kv_heads, hd}), layout);
    }
    return specs;
}

std::vector<Tensor> Ct2DecQkvDeviceOperation::create_output_tensors(
    const Ct2DecQkvParams& op_attrs, const Ct2DecQkvInputs& t) {
    auto specs = compute_output_specs(op_attrs, t);
    std::vector<Tensor> outs;
    outs.reserve(specs.size());
    for (const auto& s : specs) {
        outs.push_back(create_device_tensor(s, t.qkv.device()));
    }
    return outs;
}

Ct2DecQkvProgramFactory::cached_program_t Ct2DecQkvProgramFactory::create(
    const Ct2DecQkvParams& op_attrs, const Ct2DecQkvInputs& t, std::vector<Tensor>& outputs) {
    using namespace tt::tt_metal;
    Program program = CreateProgram();

    const uint32_t B = op_attrs.batch_size;
    const uint32_t H = op_attrs.num_heads;
    const uint32_t KV = op_attrs.num_kv_heads;
    const uint32_t HAS_KV = KV > 0 ? 1 : 0;
    const uint32_t USE_ROPE = op_attrs.use_rope ? 1 : 0;
    const uint32_t HAS_CACHE = t.self_k_cache.has_value() ? 1 : 0;
    const uint32_t hd = t.qkv.padded_shape()[-1] / (H + 2 * KV);
    const uint32_t D_tiles = hd / 32;
    const uint32_t U = HAS_KV ? 2 : 1;

    const auto& shard_spec = op_attrs.output_mem_config.shard_spec().value();
    const CoreRangeSet& all_cores = shard_spec.grid;
    const bool row_wise = (shard_spec.orientation == ShardOrientation::ROW_MAJOR);
    const uint32_t num_cores = all_cores.num_cores();
    auto cores = corerange_to_cores(all_cores, num_cores, row_wise);
    TT_FATAL(num_cores > 0 && (B % num_cores) == 0, "ct2_dec_qkv: batch_size must be a multiple of shard grid core count");
    const uint32_t U_batch = B / num_cores;
    TT_FATAL(U_batch >= 1 && U_batch <= 4 && shard_spec.shape[0] == U_batch * 32,
             "ct2_dec_qkv: shard height must equal (batch_size / num_cores) * 32 with U_batch in 1..4");
    const uint32_t dbl = (U_batch > 1) ? 2u : 1u;

    constexpr uint32_t cb_q_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_in = tt::CBIndex::c_1;
    constexpr uint32_t cb_v_out = tt::CBIndex::c_2;
    constexpr uint32_t cb_qnw = tt::CBIndex::c_3;
    constexpr uint32_t cb_knw = tt::CBIndex::c_4;
    constexpr uint32_t cb_cos = tt::CBIndex::c_5;
    constexpr uint32_t cb_sin = tt::CBIndex::c_6;
    constexpr uint32_t cb_tmat = tt::CBIndex::c_7;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_8;
    constexpr uint32_t cb_eps = tt::CBIndex::c_9;
    constexpr uint32_t cb_ss = tt::CBIndex::c_10;
    constexpr uint32_t cb_ex2 = tt::CBIndex::c_11;
    constexpr uint32_t cb_inv = tt::CBIndex::c_12;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_13;
    constexpr uint32_t cb_norm = tt::CBIndex::c_14;
    constexpr uint32_t cb_rot = tt::CBIndex::c_15;
    constexpr uint32_t cb_q_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_k_out = tt::CBIndex::c_17;
    constexpr uint32_t cb_v_bfp8 = tt::CBIndex::c_18;
    constexpr uint32_t cb_pos = tt::CBIndex::c_19;
    constexpr uint32_t cb_cache_buf = tt::CBIndex::c_20;

    make_cb(program, all_cores, cb_q_in, dbl * D_tiles);
    make_cb(program, all_cores, cb_qnw, D_tiles);
    make_cb(program, all_cores, cb_scaler, 1);
    make_cb(program, all_cores, cb_eps, 1);
    make_cb(program, all_cores, cb_ss, U);
    make_cb(program, all_cores, cb_ex2, U);
    make_cb(program, all_cores, cb_inv, U);
    make_cb(program, all_cores, cb_tmp, U * D_tiles);

    auto q_out_cfg = CircularBufferConfig(U_batch * D_tiles * CT2_FUSED_TILE_BYTES, {{cb_q_out, tt::DataFormat::Float16_b}})
                         .set_page_size(cb_q_out, CT2_FUSED_TILE_BYTES)
                         .set_globally_allocated_address(*outputs[0].buffer());
    CBHandle cb_q_out_handle = CreateCircularBuffer(program, all_cores, q_out_cfg);

    std::optional<CBHandle> cb_k_out_handle = std::nullopt;
    std::optional<CBHandle> cb_v_out_handle = std::nullopt;
    if (HAS_KV) {
        make_cb(program, all_cores, cb_k_in, dbl * D_tiles);
        make_cb(program, all_cores, cb_knw, D_tiles);
        if (HAS_CACHE) {
            constexpr uint32_t BFP8_TILE_BYTES = 1088;
            // U_batch-buffered K/V BFP8 CBs + exponent scratch eliminate per-user noc.async_write_barrier()!
            make_cb(program, all_cores, cb_k_out, U_batch * D_tiles, BFP8_TILE_BYTES, tt::DataFormat::Bfp8_b);
            make_cb(program, all_cores, cb_v_out, dbl * D_tiles, CT2_FUSED_TILE_BYTES, tt::DataFormat::Float16_b);
            make_cb(program, all_cores, cb_v_bfp8, U_batch * D_tiles, BFP8_TILE_BYTES, tt::DataFormat::Bfp8_b);
            const uint32_t pos_bytes = ((B * 4u + 63u) & ~63u);
            make_cb(program, all_cores, cb_pos, 1, pos_bytes, tt::DataFormat::Int32);
            make_cb(program, all_cores, cb_cache_buf, 1, U_batch * 2 * KV * D_tiles * 64u, tt::DataFormat::RawUInt8);
        } else {
            auto k_out_cfg = CircularBufferConfig(U_batch * D_tiles * CT2_FUSED_TILE_BYTES, {{cb_k_out, tt::DataFormat::Float16_b}})
                                 .set_page_size(cb_k_out, CT2_FUSED_TILE_BYTES)
                                 .set_globally_allocated_address(*outputs[1].buffer());
            cb_k_out_handle = CreateCircularBuffer(program, all_cores, k_out_cfg);
            auto v_out_cfg = CircularBufferConfig(U_batch * D_tiles * CT2_FUSED_TILE_BYTES, {{cb_v_out, tt::DataFormat::Float16_b}})
                                 .set_page_size(cb_v_out, CT2_FUSED_TILE_BYTES)
                                 .set_globally_allocated_address(*outputs[2].buffer());
            cb_v_out_handle = CreateCircularBuffer(program, all_cores, v_out_cfg);
        }
    }
    if (USE_ROPE) {
        make_cb(program, all_cores, cb_cos, dbl * D_tiles);
        make_cb(program, all_cores, cb_sin, dbl * D_tiles);
        make_cb(program, all_cores, cb_tmat, 1);
        make_cb(program, all_cores, cb_norm, U * D_tiles);
        make_cb(program, all_cores, cb_rot, U * D_tiles);
    }

    std::vector<uint32_t> reader_ct = {
        cb_q_in, cb_k_in, cb_v_out, cb_qnw, cb_knw, cb_cos, cb_sin, cb_tmat, cb_scaler, cb_eps, H, KV, D_tiles, USE_ROPE, U_batch};
    TensorAccessorArgs(*t.qkv.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.qn_w.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.kn_w.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.cos.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.sin.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.trans_mat.buffer()).append_to(reader_ct);

    std::vector<uint32_t> compute_ct = {
        cb_q_in, cb_k_in, cb_qnw, cb_knw, cb_cos, cb_sin, cb_tmat, cb_scaler, cb_eps,
        cb_ss, cb_ex2, cb_inv, cb_tmp, cb_norm, cb_rot, cb_q_out, cb_k_out, D_tiles, HAS_KV, USE_ROPE,
        cb_v_out, cb_v_bfp8, HAS_CACHE, U_batch};

    const std::string base = "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_fused_ops/device/kernels/";
    auto reader_id = CreateKernel(program, base + "dataflow/reader_ct2_dec_qkv.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    CreateKernel(
        program,
        base + "compute/compute_ct2_dec_qkv.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct,
        });

    std::optional<KernelHandle> writer_id = std::nullopt;
    if (HAS_CACHE) {
        const uint32_t T_tiles_cache = t.self_k_cache->padded_shape()[2] / 32;
        const uint32_t pos_bytes = ((B * 4u + 63u) & ~63u);
        std::vector<uint32_t> writer_ct = {
            cb_k_out, cb_v_bfp8, cb_pos, cb_cache_buf, KV, D_tiles, T_tiles_cache, pos_bytes, U_batch};
        TensorAccessorArgs(*t.self_k_cache->buffer()).append_to(writer_ct);
        TensorAccessorArgs(*t.self_v_cache->buffer()).append_to(writer_ct);
        TensorAccessorArgs(*t.cur_pos->buffer()).append_to(writer_ct);
        writer_id = CreateKernel(program, base + "dataflow/writer_ct2_dec_qkv_cache.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    }

    const uint16_t scaler_b16 = std::bit_cast<uint16_t>(bfloat16(1.0f / static_cast<float>(hd)));
    const uint32_t scaler_packed = (static_cast<uint32_t>(scaler_b16) << 16) | static_cast<uint32_t>(scaler_b16);
    const uint16_t eps_b16 = std::bit_cast<uint16_t>(bfloat16(op_attrs.eps));
    const uint32_t eps_u32 = static_cast<uint32_t>(eps_b16) << 16;

    const uint32_t qkv_addr = t.qkv.buffer()->address();
    const uint32_t qnw_addr = t.qn_w.buffer()->address();
    const uint32_t knw_addr = t.kn_w.buffer()->address();
    const uint32_t cos_addr = t.cos.buffer()->address();
    const uint32_t sin_addr = t.sin.buffer()->address();
    const uint32_t tmat_addr = t.trans_mat.buffer()->address();
    const uint32_t kc_addr = HAS_CACHE ? t.self_k_cache->buffer()->address() : 0u;
    const uint32_t vc_addr = HAS_CACHE ? t.self_v_cache->buffer()->address() : 0u;
    const uint32_t pos_addr = HAS_CACHE ? t.cur_pos->buffer()->address() : 0u;
    for (uint32_t ci = 0; ci < num_cores; ++ci) {
        const uint32_t b_start = ci * U_batch;
        SetRuntimeArgs(
            program, reader_id, cores[ci],
            {qkv_addr, qnw_addr, knw_addr, cos_addr, sin_addr, tmat_addr, b_start, scaler_packed, eps_u32});
        if (writer_id.has_value()) {
            SetRuntimeArgs(program, *writer_id, cores[ci], {kc_addr, vc_addr, pos_addr, b_start});
        }
    }

    return cached_program_t{
        std::move(program),
        {reader_id, writer_id, cb_q_out_handle, cb_k_out_handle, cb_v_out_handle, std::move(cores)}};
}

void Ct2DecQkvProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const Ct2DecQkvParams&,
    const Ct2DecQkvInputs& t,
    std::vector<Tensor>& outputs) {
    using namespace tt::tt_metal;
    auto& prog = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    UpdateDynamicCircularBufferAddress(prog, sv.cb_q_out_handle, *outputs[0].buffer());
    if (sv.cb_k_out_handle.has_value()) {
        UpdateDynamicCircularBufferAddress(prog, *sv.cb_k_out_handle, *outputs[1].buffer());
        UpdateDynamicCircularBufferAddress(prog, *sv.cb_v_out_handle, *outputs[2].buffer());
    }
    const uint32_t qkv_addr = t.qkv.buffer()->address();
    const uint32_t qnw_addr = t.qn_w.buffer()->address();
    const uint32_t knw_addr = t.kn_w.buffer()->address();
    const uint32_t cos_addr = t.cos.buffer()->address();
    const uint32_t sin_addr = t.sin.buffer()->address();
    const uint32_t tmat_addr = t.trans_mat.buffer()->address();
    auto& r_args = GetRuntimeArgs(prog, sv.reader_kernel_id);
    for (const auto& c : sv.cores) {
        r_args[c.x][c.y][0] = qkv_addr;
        r_args[c.x][c.y][1] = qnw_addr;
        r_args[c.x][c.y][2] = knw_addr;
        r_args[c.x][c.y][3] = cos_addr;
        r_args[c.x][c.y][4] = sin_addr;
        r_args[c.x][c.y][5] = tmat_addr;
    }
    if (sv.writer_kernel_id.has_value()) {
        const uint32_t kc_addr = t.self_k_cache->buffer()->address();
        const uint32_t vc_addr = t.self_v_cache->buffer()->address();
        const uint32_t pos_addr = t.cur_pos->buffer()->address();
        auto& w_args = GetRuntimeArgs(prog, *sv.writer_kernel_id);
        for (const auto& c : sv.cores) {
            w_args[c.x][c.y][0] = kc_addr;
            w_args[c.x][c.y][1] = vc_addr;
            w_args[c.x][c.y][2] = pos_addr;
        }
    }
}

// ============================================================
// 8. Ct2DecConcat implementation
// ============================================================
void Ct2DecConcatDeviceOperation::validate_on_program_cache_miss(
    const Ct2DecConcatParams& op_attrs, const Ct2DecConcatInputs& t) {
    TT_FATAL(t.attn.dtype() == DataType::BFLOAT16 && t.attn.layout() == Layout::TILE, "ct2_dec_concat: attn must be BF16 TILE");
    TT_FATAL(op_attrs.batch_size > 0, "ct2_dec_concat: batch_size must be > 0");
    TT_FATAL(op_attrs.num_heads > 0 && op_attrs.num_heads <= 16, "ct2_dec_concat: num_heads must be in 1..16");
    TT_FATAL(t.attn.padded_shape()[-1] % 32 == 0, "ct2_dec_concat: head_dim must be a multiple of 32");
}

TensorSpec Ct2DecConcatDeviceOperation::compute_output_specs(
    const Ct2DecConcatParams& op_attrs, const Ct2DecConcatInputs& t) {
    const uint32_t hd = t.attn.padded_shape()[-1];
    return TensorSpec(
        Shape({1, 1, op_attrs.batch_size, op_attrs.num_heads * hd}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), op_attrs.output_mem_config));
}

Tensor Ct2DecConcatDeviceOperation::create_output_tensors(
    const Ct2DecConcatParams& op_attrs, const Ct2DecConcatInputs& t) {
    return create_device_tensor(compute_output_specs(op_attrs, t), t.attn.device());
}

Ct2DecConcatProgramFactory::cached_program_t Ct2DecConcatProgramFactory::create(
    const Ct2DecConcatParams& op_attrs, const Ct2DecConcatInputs& t, Tensor& output) {
    using namespace tt::tt_metal;
    Program program = CreateProgram();

    const uint32_t B_tiles = (op_attrs.batch_size + 31) / 32;
    const uint32_t H = op_attrs.num_heads;
    const uint32_t D_tiles = t.attn.padded_shape()[-1] / 32;
    const uint32_t total_out_tiles = B_tiles * H * D_tiles;

    auto grid = t.attn.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, work_1, work_2] =
        split_work_to_cores(grid, total_out_tiles, true);

    constexpr uint32_t cb_tmp = tt::CBIndex::c_0;
    make_cb(program, all_cores, cb_tmp, 2);

    std::vector<uint32_t> reader_ct = {cb_tmp, H, D_tiles, op_attrs.batch_size};
    TensorAccessorArgs(*t.attn.buffer()).append_to(reader_ct);
    std::vector<uint32_t> writer_ct = {cb_tmp};
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);

    const std::string base = "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_fused_ops/device/kernels/";
    auto reader_id = CreateKernel(program, base + "dataflow/reader_ct2_dec_concat.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, base + "dataflow/writer_ct2_dec_concat.cpp", all_cores, WriterDataMovementConfig(writer_ct));

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    const uint32_t in_addr = t.attn.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    uint32_t tile_start = 0;
    for (const auto& core : cores) {
        const uint32_t count = core_group_1.contains(core) ? work_1 : work_2;
        SetRuntimeArgs(program, reader_id, core, {in_addr, tile_start, count});
        SetRuntimeArgs(program, writer_id, core, {out_addr, tile_start, count});
        tile_start += count;
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, std::move(cores)}};
}

void Ct2DecConcatProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const Ct2DecConcatParams&,
    const Ct2DecConcatInputs& t,
    Tensor& output) {
    using namespace tt::tt_metal;
    auto& prog = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    const uint32_t in_addr = t.attn.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    auto& r_args = GetRuntimeArgs(prog, sv.reader_kernel_id);
    auto& w_args = GetRuntimeArgs(prog, sv.writer_kernel_id);
    for (const auto& c : sv.cores) {
        r_args[c.x][c.y][0] = in_addr;
        w_args[c.x][c.y][0] = out_addr;
    }
}

// ============================================================
// 9. Ct2CrossKvNormScatter
// ============================================================
void Ct2CrossKvNormScatterDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    TT_FATAL(t.kv.dtype() == tt::tt_metal::DataType::BFLOAT16 && t.kv.layout() == tt::tt_metal::Layout::TILE,
             "ct2_cross_kv_norm_scatter kv must be BF16 TILE");
    TT_FATAL(op_attrs.seq_len % 32 == 0, "ct2_cross_kv_norm_scatter seq_len must be multiple of 32");
    TT_FATAL(t.slots.dtype() == tt::tt_metal::DataType::INT32 && t.slots.layout() == tt::tt_metal::Layout::ROW_MAJOR,
             "ct2_cross_kv_norm_scatter slots must be INT32 ROW_MAJOR");
    const uint32_t hd = t.kv.padded_shape()[-1] / (2 * op_attrs.num_heads);
    TT_FATAL(hd % 32 == 0 && hd <= 256, "ct2_cross_kv_norm_scatter head_dim must be multiple of 32 and <= 256");
}

Ct2CrossKvNormScatterDeviceOperation::spec_return_value_t Ct2CrossKvNormScatterDeviceOperation::compute_output_specs(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    const uint32_t hd = t.kv.padded_shape()[-1] / (2 * op_attrs.num_heads);
    TensorSpec spec_k(
        ttnn::Shape({op_attrs.batch_size, op_attrs.num_heads, op_attrs.seq_len, hd}),
        tt::tt_metal::TensorLayout(
            t.cross_k_cache.dtype(),
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            op_attrs.output_mem_config));
    TensorSpec spec_v(
        ttnn::Shape({op_attrs.batch_size, op_attrs.num_heads, op_attrs.seq_len, hd}),
        tt::tt_metal::TensorLayout(
            t.cross_v_cache.dtype(),
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            op_attrs.output_mem_config));
    return {spec_k, spec_v};
}

Ct2CrossKvNormScatterDeviceOperation::tensor_return_value_t Ct2CrossKvNormScatterDeviceOperation::create_output_tensors(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    auto [sk, sv] = compute_output_specs(op_attrs, t);
    auto* dev = t.kv.device();
    return {create_device_tensor(sk, dev), create_device_tensor(sv, dev)};
}

Ct2CrossKvNormScatterProgramFactory::cached_program_t Ct2CrossKvNormScatterProgramFactory::create(
    const Ct2CrossKvNormScatterParams& op_attrs,
    const Ct2CrossKvNormScatterInputs& t,
    std::tuple<Tensor, Tensor>& outputs) {
    using namespace tt::tt_metal;
    Program program{};
    const uint32_t B = op_attrs.batch_size;
    const uint32_t H = op_attrs.num_heads;
    const uint32_t T_tiles = op_attrs.seq_len / 32;
    const uint32_t cache_T_tiles = t.cross_k_cache.padded_shape()[2] / 32;
    const uint32_t hd = t.kv.padded_shape()[-1] / (2 * H);
    const uint32_t D_tiles = hd / 32;
    const uint32_t total_units = B * H * T_tiles;

    const auto grid = t.kv.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, work_1, work_2] =
        split_work_to_cores(grid, total_units, true);

    auto dtype_to_df_bytes = [](DataType dt) -> std::pair<tt::DataFormat, uint32_t> {
        if (dt == DataType::BFLOAT4_B) {
            return {tt::DataFormat::Bfp4_b, 576u};
        }
        if (dt == DataType::BFLOAT8_B) {
            return {tt::DataFormat::Bfp8_b, 1088u};
        }
        return {tt::DataFormat::Float16_b, 2048u};
    };
    const auto [k_df, k_tile_bytes] = dtype_to_df_bytes(t.cross_k_cache.dtype());
    const auto [v_df, v_tile_bytes] = dtype_to_df_bytes(t.cross_v_cache.dtype());

    constexpr uint32_t cb_k_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_v_in = tt::CBIndex::c_1;
    constexpr uint32_t cb_knw = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
    constexpr uint32_t cb_eps = tt::CBIndex::c_4;
    constexpr uint32_t cb_ss = tt::CBIndex::c_5;
    constexpr uint32_t cb_ex2 = tt::CBIndex::c_6;
    constexpr uint32_t cb_inv = tt::CBIndex::c_7;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_8;
    constexpr uint32_t cb_scratch = tt::CBIndex::c_9;
    constexpr uint32_t cb_k_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_v_out = tt::CBIndex::c_17;

    make_cb(program, all_cores, cb_k_in, 2 * D_tiles);
    make_cb(program, all_cores, cb_v_in, 2 * D_tiles);
    make_cb(program, all_cores, cb_knw, D_tiles);
    make_cb(program, all_cores, cb_scaler, 1);
    make_cb(program, all_cores, cb_eps, 1);
    make_cb(program, all_cores, cb_ss, 1);
    make_cb(program, all_cores, cb_ex2, 1);
    make_cb(program, all_cores, cb_inv, 1);
    make_cb(program, all_cores, cb_tmp, D_tiles);
    make_cb(program, all_cores, cb_scratch, 1, 256);
    make_cb(program, all_cores, cb_k_out, 2 * D_tiles, k_tile_bytes, k_df);
    make_cb(program, all_cores, cb_v_out, 2 * D_tiles, v_tile_bytes, v_df);

    auto& [k_out, v_out] = outputs;

    std::vector<uint32_t> reader_ct = {cb_k_in, cb_v_in, cb_knw, cb_scaler, cb_eps, H, T_tiles, D_tiles};
    TensorAccessorArgs(*t.kv.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.k_norm_w.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {
        cb_k_out, cb_v_out, cb_scratch, k_tile_bytes, v_tile_bytes, B, H, T_tiles, cache_T_tiles, D_tiles};
    TensorAccessorArgs(*k_out.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*v_out.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*t.cross_k_cache.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*t.cross_v_cache.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*t.slots.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {
        cb_k_in, cb_v_in, cb_knw, cb_scaler, cb_eps, cb_ss, cb_ex2, cb_inv, cb_tmp, cb_k_out, cb_v_out, D_tiles};

    const std::string base = "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_fused_ops/device/kernels/";
    auto reader_id = CreateKernel(program, base + "dataflow/reader_ct2_cross_kv.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, base + "dataflow/writer_ct2_cross_kv.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    auto compute_id = CreateKernel(
        program,
        base + "compute/compute_ct2_cross_kv.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct,
        });

    const uint16_t scaler_b16 = std::bit_cast<uint16_t>(bfloat16(1.0f / static_cast<float>(hd)));
    const uint32_t scaler_packed = (static_cast<uint32_t>(scaler_b16) << 16) | static_cast<uint32_t>(scaler_b16);
    const uint16_t eps_b16 = std::bit_cast<uint16_t>(bfloat16(op_attrs.eps));
    const uint32_t eps_u32 = static_cast<uint32_t>(eps_b16) << 16;

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    const uint32_t kv_addr = t.kv.buffer()->address();
    const uint32_t knw_addr = t.k_norm_w.buffer()->address();
    const uint32_t ko_addr = k_out.buffer()->address();
    const uint32_t vo_addr = v_out.buffer()->address();
    const uint32_t ckc_addr = t.cross_k_cache.buffer()->address();
    const uint32_t cvc_addr = t.cross_v_cache.buffer()->address();
    const uint32_t slots_addr = t.slots.buffer()->address();

    uint32_t unit_start = 0;
    for (const auto& core : cores) {
        const uint32_t count = core_group_1.contains(core) ? work_1 : work_2;
        SetRuntimeArgs(program, reader_id, core, {kv_addr, knw_addr, unit_start, count, scaler_packed, eps_u32});
        SetRuntimeArgs(program, writer_id, core, {ko_addr, vo_addr, ckc_addr, cvc_addr, slots_addr, unit_start, count});
        SetRuntimeArgs(program, compute_id, core, {count});
        unit_start += count;
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, std::move(cores)}};
}

void Ct2CrossKvNormScatterProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const Ct2CrossKvNormScatterParams&,
    const Ct2CrossKvNormScatterInputs& t,
    std::tuple<Tensor, Tensor>& outputs) {
    using namespace tt::tt_metal;
    auto& prog = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    auto& [k_out, v_out] = outputs;
    const uint32_t kv_addr = t.kv.buffer()->address();
    const uint32_t knw_addr = t.k_norm_w.buffer()->address();
    const uint32_t ko_addr = k_out.buffer()->address();
    const uint32_t vo_addr = v_out.buffer()->address();
    const uint32_t ckc_addr = t.cross_k_cache.buffer()->address();
    const uint32_t cvc_addr = t.cross_v_cache.buffer()->address();
    const uint32_t slots_addr = t.slots.buffer()->address();
    auto& r_args = GetRuntimeArgs(prog, sv.reader_kernel_id);
    auto& w_args = GetRuntimeArgs(prog, sv.writer_kernel_id);
    for (const auto& c : sv.cores) {
        r_args[c.x][c.y][0] = kv_addr;
        r_args[c.x][c.y][1] = knw_addr;
        w_args[c.x][c.y][0] = ko_addr;
        w_args[c.x][c.y][1] = vo_addr;
        w_args[c.x][c.y][2] = ckc_addr;
        w_args[c.x][c.y][3] = cvc_addr;
        w_args[c.x][c.y][4] = slots_addr;
    }
}

// ============================================================
// 10. Ct2ArgmaxFeedback
// ============================================================
void Ct2ArgmaxFeedbackDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    TT_FATAL(t.logits.dtype() == tt::tt_metal::DataType::BFLOAT16 && t.logits.layout() == tt::tt_metal::Layout::TILE,
             "ct2_argmax_feedback logits must be BF16 TILE");
    TT_FATAL(t.toks_out.layout() == tt::tt_metal::Layout::ROW_MAJOR,
             "ct2_argmax_feedback toks_out must be ROW_MAJOR");
    TT_FATAL(op_attrs.batch_size >= 1 && op_attrs.batch_size <= 512,
             "ct2_argmax_feedback batch_size must be in [1, 512]");
}

Ct2ArgmaxFeedbackDeviceOperation::spec_return_value_t Ct2ArgmaxFeedbackDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.toks_out.tensor_spec();
}

Ct2ArgmaxFeedbackDeviceOperation::tensor_return_value_t Ct2ArgmaxFeedbackDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.toks_out;
}

Ct2ArgmaxFeedbackProgramFactory::cached_program_t Ct2ArgmaxFeedbackProgramFactory::create(
    const Ct2ArgmaxFeedbackParams& op_attrs, const Ct2ArgmaxFeedbackInputs& t, Tensor& output) {
    using namespace tt::tt_metal;
    Program program{};
    auto* dev = t.logits.device();
    const auto grid = dev->compute_with_storage_grid_size();
    const uint32_t B = op_attrs.batch_size;
    const uint32_t V_tiles = t.logits.padded_shape()[-1] / 32;

    auto [num_cores, all_cores, cg1, cg2, w1, w2] = split_work_to_cores(grid, B, true);
    TT_FATAL(w1 <= 4 && w2 <= 4, "ct2_argmax_feedback max sequences per core is 4");
    auto cores = corerange_to_cores(all_cores, num_cores, true);
    const auto core0_noc = dev->worker_core_from_logical_core(cores[0]);
    const uint32_t sem_id = CreateSemaphore(program, all_cores, 0);

    constexpr uint32_t cb_ncrisc_buf = tt::CBIndex::c_0;
    constexpr uint32_t cb_brisc_buf = tt::CBIndex::c_1;
    constexpr uint32_t cb_res = tt::CBIndex::c_2;
    constexpr uint32_t cb_gather = tt::CBIndex::c_3;
    constexpr uint32_t cb_pos = tt::CBIndex::c_4;

    make_cb(program, all_cores, cb_ncrisc_buf, 2, 2048);  // 2 x 2048B (16 tiles DRAM or 32 tiles L1)
    make_cb(program, all_cores, cb_brisc_buf, 2, 2048);   // 2 x 2048B (16 tiles DRAM or 32 tiles L1)
    make_cb(program, all_cores, cb_res, 2, 2048);         // NCRISC->BRISC results + row_indices scratch (up to B=512)
    make_cb(program, all_cores, cb_gather, 1, 2048);      // gathered B * 4 B token IDs (up to B=512)
    make_cb(program, all_cores, cb_pos, 3, 2048);         // cur_pos (0..2047) + rope_idx (2048..4095) + enc_pos (4096..6143)

    const uint32_t upd_flag = op_attrs.update_pos ? 1u : 0u;
    const uint32_t ri_flag = op_attrs.use_row_indices ? 1u : 0u;
    const uint32_t is_dram = (t.logits.buffer()->buffer_type() == BufferType::DRAM) ? 1u : 0u;

    std::vector<uint32_t> reader_ct = {cb_ncrisc_buf, cb_res, V_tiles, ri_flag, B, is_dram};
    TensorAccessorArgs(*t.logits.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.row_indices.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {
        cb_brisc_buf, cb_res, cb_gather, cb_pos, V_tiles, B, upd_flag, ri_flag,
        static_cast<uint32_t>(core0_noc.x), static_cast<uint32_t>(core0_noc.y), sem_id, is_dram};
    TensorAccessorArgs(*t.logits.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*t.cur_pos.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*t.rope_idx.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*t.row_indices.buffer()).append_to(writer_ct);

    const std::string base = "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_fused_ops/device/kernels/";
    auto reader_id = CreateKernel(program, base + "dataflow/reader_ct2_argmax.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, base + "dataflow/writer_ct2_argmax.cpp", all_cores, WriterDataMovementConfig(writer_ct));

    const uint32_t logits_addr = t.logits.buffer()->address();
    const uint32_t toks_addr = output.buffer()->address();
    const uint32_t cpos_addr = t.cur_pos.buffer()->address();
    const uint32_t rope_addr = t.rope_idx.buffer()->address();
    const uint32_t ri_addr = t.row_indices.buffer()->address();
    uint32_t b_start = 0;
    for (uint32_t ci = 0; ci < num_cores; ++ci) {
        const auto& c = cores[ci];
        const uint32_t b_count = cg1.contains(c) ? w1 : w2;
        SetRuntimeArgs(program, reader_id, c, {logits_addr, ri_addr, b_start, b_count});
        SetRuntimeArgs(program, writer_id, c, {logits_addr, toks_addr, cpos_addr, rope_addr, ri_addr, b_start, b_count, (ci == 0) ? 1u : 0u, num_cores});
        b_start += b_count;
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, std::move(cores)}};
}

void Ct2ArgmaxFeedbackProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const Ct2ArgmaxFeedbackParams&, const Ct2ArgmaxFeedbackInputs& t, Tensor& output) {
    using namespace tt::tt_metal;
    auto& prog = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    const uint32_t logits_addr = t.logits.buffer()->address();
    const uint32_t toks_addr = output.buffer()->address();
    const uint32_t cpos_addr = t.cur_pos.buffer()->address();
    const uint32_t rope_addr = t.rope_idx.buffer()->address();
    const uint32_t ri_addr = t.row_indices.buffer()->address();
    auto& r_args = GetRuntimeArgs(prog, sv.reader_kernel_id);
    auto& w_args = GetRuntimeArgs(prog, sv.writer_kernel_id);
    for (const auto& c : sv.cores) {
        r_args[c.x][c.y][0] = logits_addr;
        r_args[c.x][c.y][1] = ri_addr;
        w_args[c.x][c.y][0] = logits_addr;
        w_args[c.x][c.y][1] = toks_addr;
        w_args[c.x][c.y][2] = cpos_addr;
        w_args[c.x][c.y][3] = rope_addr;
        w_args[c.x][c.y][4] = ri_addr;
    }
}

// ============================================================
// 11. Ct2EncConcat: dual-RISC pure-dataflow head concatenation [B,H,T,hd] -> [1,1,B*T,H*hd]
// ============================================================
void Ct2EncConcatDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t&, const tensor_args_t& t) {
    const auto& a = t.attn;
    TT_FATAL(a.dtype() == tt::tt_metal::DataType::BFLOAT16 || a.dtype() == tt::tt_metal::DataType::BFLOAT8_B,
             "ct2_enc_concat_heads requires BFLOAT16 or BFLOAT8_B input");
    TT_FATAL(a.layout() == tt::tt_metal::Layout::TILE, "ct2_enc_concat_heads requires TILE layout");
    TT_FATAL(a.padded_shape().rank() == 4, "ct2_enc_concat_heads requires rank-4 [B, H, T, hd] input");
}

Ct2EncConcatDeviceOperation::spec_return_value_t Ct2EncConcatDeviceOperation::compute_output_specs(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    const auto& a = t.attn;
    const auto shape = a.logical_shape();
    return TensorSpec(
        ttnn::Shape({1, 1, shape[0] * shape[2], shape[1] * shape[3]}),
        tt::tt_metal::TensorLayout(
            a.dtype(),
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            op_attrs.output_mem_config));
}

Ct2EncConcatDeviceOperation::tensor_return_value_t Ct2EncConcatDeviceOperation::create_output_tensors(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(op_attrs, t), t.attn.device());
}

Ct2EncConcatProgramFactory::cached_program_t Ct2EncConcatProgramFactory::create(
    const Ct2EncConcatParams&, const Ct2EncConcatInputs& t, Tensor& output) {
    using namespace tt::tt_metal;
    Program program{};
    const auto& a = t.attn;
    const auto shape = a.padded_shape();
    const uint32_t B = shape[0];
    const uint32_t H = shape[1];
    const uint32_t T_tiles = shape[2] / 32;
    const uint32_t D_tiles = shape[3] / 32;
    const uint32_t total_tiles = B * H * T_tiles * D_tiles;
    const auto df = datatype_to_dataformat_converter(a.dtype());
    const uint32_t tile_bytes = a.tensor_spec().tile().get_tile_size(df);
    constexpr uint32_t BLK = 16;

    auto* dev = a.device();
    const auto grid = dev->compute_with_storage_grid_size();
    const uint32_t grid_cores = grid.x * grid.y;
    const uint32_t num_l1_banks = dev->allocator()->get_num_banks(BufferType::L1);
    const bool use_l1_bank_aligned =
        (!output.is_sharded() && output.buffer()->buffer_type() == BufferType::L1 &&
         num_l1_banks == grid_cores && total_tiles >= num_l1_banks);

    uint32_t num_cores = 0;
    CoreRangeSet all_cores;
    CoreRangeSet core_group_1, core_group_2;
    uint32_t work_1 = 0, work_2 = 0;
    if (use_l1_bank_aligned) {
        num_cores = grid_cores;
        all_cores = CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    } else {
        std::tie(num_cores, all_cores, core_group_1, core_group_2, work_1, work_2) =
            split_work_to_cores(grid, total_tiles, true);
    }

    constexpr uint32_t cb_0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_1 = tt::CBIndex::c_1;
    make_cb(program, all_cores, cb_0, BLK, tile_bytes, df);
    make_cb(program, all_cores, cb_1, BLK, tile_bytes, df);

    std::vector<uint32_t> brisc_ct = {cb_0, H, T_tiles, D_tiles, tile_bytes, BLK};
    TensorAccessorArgs(*a.buffer()).append_to(brisc_ct);
    TensorAccessorArgs(*output.buffer()).append_to(brisc_ct);

    std::vector<uint32_t> ncrisc_ct = {cb_1, H, T_tiles, D_tiles, tile_bytes, BLK};
    TensorAccessorArgs(*a.buffer()).append_to(ncrisc_ct);
    TensorAccessorArgs(*output.buffer()).append_to(ncrisc_ct);

    const std::string kpath = "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_fused_ops/device/kernels/dataflow/ct2_enc_concat.cpp";
    auto brisc_id = CreateKernel(program, kpath, all_cores, ReaderDataMovementConfig(brisc_ct));
    auto ncrisc_id = CreateKernel(program, kpath, all_cores, WriterDataMovementConfig(ncrisc_ct));

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    const uint32_t in_addr = a.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    uint32_t tile_start = 0;
    for (const auto& core : cores) {
        uint32_t start = tile_start;
        uint32_t count = 0;
        uint32_t stride = 1;
        if (use_l1_bank_aligned) {
            const uint32_t bank_id = dev->allocator()->get_bank_ids_from_logical_core(BufferType::L1, core)[0];
            start = bank_id;
            stride = num_l1_banks;
            count = (bank_id < total_tiles) ? ((total_tiles - 1 - bank_id) / num_l1_banks + 1) : 0;
        } else {
            count = core_group_1.contains(core) ? work_1 : work_2;
            tile_start += count;
        }
        const uint32_t count_0 = (count + 1) / 2;
        const uint32_t count_1 = count / 2;
        SetRuntimeArgs(program, brisc_id, core, {in_addr, out_addr, start, count_0, 2 * stride});
        SetRuntimeArgs(program, ncrisc_id, core, {in_addr, out_addr, start + stride, count_1, 2 * stride});
    }

    return cached_program_t{std::move(program), {brisc_id, ncrisc_id, std::move(cores)}};
}

void Ct2EncConcatProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const Ct2EncConcatParams&, const Ct2EncConcatInputs& t, Tensor& output) {
    using namespace tt::tt_metal;
    auto& prog = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    const uint32_t in_addr = t.attn.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    auto& b_args = GetRuntimeArgs(prog, sv.brisc_kernel_id);
    auto& n_args = GetRuntimeArgs(prog, sv.ncrisc_kernel_id);
    for (const auto& c : sv.cores) {
        b_args[c.x][c.y][0] = in_addr;
        b_args[c.x][c.y][1] = out_addr;
        n_args[c.x][c.y][0] = in_addr;
        n_args[c.x][c.y][1] = out_addr;
    }
}

// ============================================================
// 12. Ct2BuildEncMasks: dual-RISC pure-dataflow encoder mask builder from sub_lengths_dev
// ============================================================
void Ct2BuildEncMasksDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    TT_FATAL(t.lengths.dtype() == tt::tt_metal::DataType::INT32 && t.lengths.layout() == tt::tt_metal::Layout::ROW_MAJOR,
             "ct2_build_enc_masks lengths must be INT32 ROW_MAJOR");
    TT_FATAL(t.row_mask.dtype() == tt::tt_metal::DataType::BFLOAT16 && t.row_mask.layout() == tt::tt_metal::Layout::TILE,
             "ct2_build_enc_masks row_mask must be BF16 TILE");
    TT_FATAL(t.attn_mask_small.dtype() == tt::tt_metal::DataType::BFLOAT16 &&
                 t.attn_mask_small.layout() == tt::tt_metal::Layout::TILE,
             "ct2_build_enc_masks attn_mask_small must be BF16 TILE");
    TT_FATAL(op_attrs.seq_len % 32 == 0, "ct2_build_enc_masks seq_len must be multiple of 32");
    TT_FATAL(op_attrs.batch_size <= 16, "ct2_build_enc_masks batch_size <= 16");
}

Ct2BuildEncMasksDeviceOperation::spec_return_value_t Ct2BuildEncMasksDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.row_mask.tensor_spec();
}

Ct2BuildEncMasksDeviceOperation::tensor_return_value_t Ct2BuildEncMasksDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.row_mask;  // strictly in-place, zero allocation!
}

Ct2BuildEncMasksProgramFactory::cached_program_t Ct2BuildEncMasksProgramFactory::create(
    const Ct2BuildEncMasksParams& op_attrs, const Ct2BuildEncMasksInputs& t, Tensor&) {
    using namespace tt::tt_metal;
    Program program{};
    const uint32_t T_tiles = op_attrs.seq_len / 32;
    const uint32_t total_tiles = op_attrs.batch_size * T_tiles;
    const uint32_t len_total_elems = t.lengths.physical_volume();
    const uint32_t neg_inf_bf16 = static_cast<uint32_t>(std::bit_cast<uint16_t>(bfloat16(-1e9f)));

    const auto grid = t.row_mask.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, work_1, work_2] =
        split_work_to_cores(grid, total_tiles, true);

    constexpr uint32_t cb_b_len = tt::CBIndex::c_0;
    constexpr uint32_t cb_b_tile = tt::CBIndex::c_1;
    constexpr uint32_t cb_n_len = tt::CBIndex::c_2;
    constexpr uint32_t cb_n_tile = tt::CBIndex::c_3;
    make_cb(program, all_cores, cb_b_len, 1, 128);
    make_cb(program, all_cores, cb_b_tile, 1, CT2_FUSED_TILE_BYTES);
    make_cb(program, all_cores, cb_n_len, 1, 128);
    make_cb(program, all_cores, cb_n_tile, 1, CT2_FUSED_TILE_BYTES);

    std::vector<uint32_t> brisc_ct = {
        cb_b_len, cb_b_tile, 0u /* MODE=row_mask */, T_tiles, op_attrs.len_offset, len_total_elems, neg_inf_bf16};
    TensorAccessorArgs(*t.lengths.buffer()).append_to(brisc_ct);
    TensorAccessorArgs(*t.row_mask.buffer()).append_to(brisc_ct);

    std::vector<uint32_t> ncrisc_ct = {
        cb_n_len, cb_n_tile, 1u /* MODE=attn_mask_small */, T_tiles, op_attrs.len_offset, len_total_elems, neg_inf_bf16};
    TensorAccessorArgs(*t.lengths.buffer()).append_to(ncrisc_ct);
    TensorAccessorArgs(*t.attn_mask_small.buffer()).append_to(ncrisc_ct);

    const std::string kpath = "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_fused_ops/device/kernels/dataflow/ct2_build_enc_masks.cpp";
    auto brisc_id = CreateKernel(program, kpath, all_cores, ReaderDataMovementConfig(brisc_ct));
    auto ncrisc_id = CreateKernel(program, kpath, all_cores, WriterDataMovementConfig(ncrisc_ct));

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    const uint32_t len_addr = t.lengths.buffer()->address();
    const uint32_t rm_addr = t.row_mask.buffer()->address();
    const uint32_t am_addr = t.attn_mask_small.buffer()->address();
    uint32_t tile_start = 0;
    for (const auto& core : cores) {
        const uint32_t count = core_group_1.contains(core) ? work_1 : work_2;
        SetRuntimeArgs(program, brisc_id, core, {len_addr, rm_addr, tile_start, count});
        SetRuntimeArgs(program, ncrisc_id, core, {len_addr, am_addr, tile_start, count});
        tile_start += count;
    }

    return cached_program_t{std::move(program), {brisc_id, ncrisc_id, std::move(cores)}};
}

void Ct2BuildEncMasksProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const Ct2BuildEncMasksParams&, const Ct2BuildEncMasksInputs& t, Tensor&) {
    using namespace tt::tt_metal;
    auto& prog = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    const uint32_t len_addr = t.lengths.buffer()->address();
    const uint32_t rm_addr = t.row_mask.buffer()->address();
    const uint32_t am_addr = t.attn_mask_small.buffer()->address();
    auto& b_args = GetRuntimeArgs(prog, sv.brisc_kernel_id);
    auto& n_args = GetRuntimeArgs(prog, sv.ncrisc_kernel_id);
    for (const auto& c : sv.cores) {
        b_args[c.x][c.y][0] = len_addr;
        b_args[c.x][c.y][1] = rm_addr;
        n_args[c.x][c.y][0] = len_addr;
        n_args[c.x][c.y][1] = am_addr;
    }
}

// ============================================================
// 13. Ct2PfQkv: fused decoder prompt-prefill QKV split + QK-RMSNorm + RoPE + KV cache scatter
// ============================================================
void Ct2PfQkvDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    TT_FATAL(t.qkv.dtype() == tt::tt_metal::DataType::BFLOAT16 && t.qkv.layout() == tt::tt_metal::Layout::TILE,
             "ct2_pf_qkv: qkv must be BF16 TILE");
    TT_FATAL(t.qkv.padded_shape()[2] == op_attrs.batch_size * 32,
             "ct2_pf_qkv: qkv height must be batch_size * 32 (P=32)");
    const uint32_t total_heads = op_attrs.num_heads + 2 * op_attrs.num_kv_heads;
    const uint32_t W = t.qkv.padded_shape()[-1];
    TT_FATAL(W % total_heads == 0, "ct2_pf_qkv: qkv width mismatch");
    const uint32_t hd = W / total_heads;
    TT_FATAL(hd % 32 == 0 && hd <= 128, "ct2_pf_qkv: hd must be multiple of 32 and <= 128");
    TT_FATAL(op_attrs.batch_size <= 16, "ct2_pf_qkv: batch_size must be <= 16");
    const bool any_cache = t.slots.has_value() || t.self_k_cache.has_value() || t.self_v_cache.has_value();
    if (any_cache) {
        TT_FATAL(t.slots.has_value() && t.self_k_cache.has_value() && t.self_v_cache.has_value(),
                 "ct2_pf_qkv: slots, self_k_cache, and self_v_cache must all be provided together");
        TT_FATAL(op_attrs.num_kv_heads > 0, "ct2_pf_qkv: cache scatter requires num_kv_heads > 0");
        TT_FATAL(t.self_k_cache->dtype() == t.self_v_cache->dtype(),
                 "ct2_pf_qkv: self_k_cache and self_v_cache dtypes must match");
    }
}

Ct2PfQkvDeviceOperation::spec_return_value_t Ct2PfQkvDeviceOperation::compute_output_specs(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    const uint32_t total_heads = op_attrs.num_heads + 2 * op_attrs.num_kv_heads;
    const uint32_t hd = t.qkv.padded_shape()[-1] / total_heads;
    const auto layout = tt::tt_metal::TensorLayout(
        tt::tt_metal::DataType::BFLOAT16,
        tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
        op_attrs.output_mem_config);
    std::vector<TensorSpec> specs;
    specs.emplace_back(ttnn::Shape({op_attrs.batch_size, op_attrs.num_heads, 32, hd}), layout);
    if (op_attrs.num_kv_heads > 0) {
        specs.emplace_back(ttnn::Shape({op_attrs.batch_size, op_attrs.num_kv_heads, 32, hd}), layout);
        specs.emplace_back(ttnn::Shape({op_attrs.batch_size, op_attrs.num_kv_heads, 32, hd}), layout);
    }
    return specs;
}

Ct2PfQkvDeviceOperation::tensor_return_value_t Ct2PfQkvDeviceOperation::create_output_tensors(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    auto specs = compute_output_specs(op_attrs, t);
    auto* dev = t.qkv.device();
    std::vector<Tensor> outs;
    outs.reserve(specs.size());
    for (const auto& s : specs) {
        outs.push_back(create_device_tensor(s, dev));
    }
    return outs;
}

Ct2PfQkvProgramFactory::cached_program_t Ct2PfQkvProgramFactory::create(
    const Ct2PfQkvParams& op_attrs, const Ct2PfQkvInputs& t, std::vector<Tensor>& outputs) {
    using namespace tt::tt_metal;
    Program program{};
    const uint32_t B = op_attrs.batch_size;
    const uint32_t H = op_attrs.num_heads;
    const uint32_t KV = op_attrs.num_kv_heads;
    const uint32_t total_heads = H + 2 * KV;
    const uint32_t hd = t.qkv.padded_shape()[-1] / total_heads;
    const uint32_t D_tiles = hd / 32;
    const uint32_t use_rope = op_attrs.use_rope ? 1u : 0u;
    const bool has_cache = t.slots.has_value() && t.self_k_cache.has_value() && t.self_v_cache.has_value();
    const uint32_t has_cache_u32 = has_cache ? 1u : 0u;
    const uint32_t total_units = B * total_heads;

    auto* dev = t.qkv.device();
    const auto grid = dev->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, work_1, work_2] =
        split_work_to_cores(grid, total_units, true);

    const uint32_t cache_T_tiles = has_cache ? (t.self_k_cache->padded_shape()[2] / 32) : 1u;
    const auto cache_df = has_cache ? datatype_to_dataformat_converter(t.self_k_cache->dtype()) : tt::DataFormat::Float16_b;
    const uint32_t cache_tile_bytes =
        has_cache ? t.self_k_cache->tensor_spec().tile().get_tile_size(cache_df) : CT2_FUSED_TILE_BYTES;

    constexpr uint32_t cb_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_nw = tt::CBIndex::c_1;
    constexpr uint32_t cb_cos = tt::CBIndex::c_2;
    constexpr uint32_t cb_sin = tt::CBIndex::c_3;
    constexpr uint32_t cb_tmat = tt::CBIndex::c_4;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_5;
    constexpr uint32_t cb_eps = tt::CBIndex::c_6;
    constexpr uint32_t cb_ss = tt::CBIndex::c_7;
    constexpr uint32_t cb_ex2 = tt::CBIndex::c_8;
    constexpr uint32_t cb_inv = tt::CBIndex::c_9;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_10;
    constexpr uint32_t cb_norm = tt::CBIndex::c_11;
    constexpr uint32_t cb_rot = tt::CBIndex::c_12;
    constexpr uint32_t cb_scratch = tt::CBIndex::c_13;
    constexpr uint32_t cb_out_bf16 = tt::CBIndex::c_16;
    constexpr uint32_t cb_out_cache = tt::CBIndex::c_17;

    make_cb(program, all_cores, cb_in, D_tiles);
    make_cb(program, all_cores, cb_nw, D_tiles);
    make_cb(program, all_cores, cb_cos, use_rope ? D_tiles : 1u);
    make_cb(program, all_cores, cb_sin, use_rope ? D_tiles : 1u);
    make_cb(program, all_cores, cb_tmat, 1);
    make_cb(program, all_cores, cb_scaler, 1);
    make_cb(program, all_cores, cb_eps, 1);
    make_cb(program, all_cores, cb_ss, 1);
    make_cb(program, all_cores, cb_ex2, 1);
    make_cb(program, all_cores, cb_inv, 1);
    make_cb(program, all_cores, cb_tmp, D_tiles);
    make_cb(program, all_cores, cb_norm, use_rope ? D_tiles : 1u);
    make_cb(program, all_cores, cb_rot, use_rope ? D_tiles : 1u);
    make_cb(program, all_cores, cb_scratch, 1, 128);
    make_cb(program, all_cores, cb_out_bf16, D_tiles);
    make_cb(program, all_cores, cb_out_cache, has_cache ? D_tiles : 1u, cache_tile_bytes, cache_df);

    const Tensor& q_out = outputs[0];
    const Tensor& k_out = (KV > 0) ? outputs[1] : q_out;
    const Tensor& v_out = (KV > 0) ? outputs[2] : q_out;
    const Tensor& sk_cache = has_cache ? *t.self_k_cache : q_out;
    const Tensor& sv_cache = has_cache ? *t.self_v_cache : q_out;
    const Tensor& slots_t = has_cache ? *t.slots : q_out;

    std::vector<uint32_t> reader_ct = {
        cb_in, cb_nw, cb_cos, cb_sin, cb_tmat, cb_scaler, cb_eps, B, H, KV, D_tiles, use_rope};
    TensorAccessorArgs(*t.qkv.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.qn_w.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.kn_w.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.cos.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.sin.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.trans_mat.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {
        cb_out_bf16, cb_out_cache, cb_scratch, B, H, KV, D_tiles, has_cache_u32, cache_T_tiles, cache_tile_bytes};
    TensorAccessorArgs(*q_out.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*k_out.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*v_out.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*sk_cache.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*sv_cache.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*slots_t.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {
        cb_in, cb_nw, cb_cos, cb_sin, cb_tmat, cb_scaler, cb_eps,
        cb_ss, cb_ex2, cb_inv, cb_tmp, cb_norm, cb_rot, cb_out_bf16, cb_out_cache,
        B, H, KV, D_tiles, use_rope, has_cache_u32};

    const std::string base = "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_fused_ops/device/kernels/";
    auto reader_id = CreateKernel(program, base + "dataflow/reader_ct2_pf_qkv.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, base + "dataflow/writer_ct2_pf_qkv.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    auto compute_id = CreateKernel(
        program,
        base + "compute/compute_ct2_pf_qkv.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct,
        });

    const uint16_t scaler_b16 = std::bit_cast<uint16_t>(bfloat16(1.0f / static_cast<float>(hd)));
    const uint32_t scaler_packed = (static_cast<uint32_t>(scaler_b16) << 16) | static_cast<uint32_t>(scaler_b16);
    const uint16_t eps_b16 = std::bit_cast<uint16_t>(bfloat16(op_attrs.eps));
    const uint32_t eps_u32 = static_cast<uint32_t>(eps_b16) << 16;

    const uint32_t qkv_addr = t.qkv.buffer()->address();
    const uint32_t qnw_addr = t.qn_w.buffer()->address();
    const uint32_t knw_addr = t.kn_w.buffer()->address();
    const uint32_t cos_addr = t.cos.buffer()->address();
    const uint32_t sin_addr = t.sin.buffer()->address();
    const uint32_t tmat_addr = t.trans_mat.buffer()->address();
    const uint32_t qo_addr = q_out.buffer()->address();
    const uint32_t ko_addr = k_out.buffer()->address();
    const uint32_t vo_addr = v_out.buffer()->address();
    const uint32_t skc_addr = sk_cache.buffer()->address();
    const uint32_t svc_addr = sv_cache.buffer()->address();
    const uint32_t slots_addr = slots_t.buffer()->address();

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    uint32_t unit_start = 0;
    for (const auto& core : cores) {
        const uint32_t unit_count = core_group_1.contains(core) ? work_1 : work_2;
        SetRuntimeArgs(
            program, reader_id, core,
            {qkv_addr, qnw_addr, knw_addr, cos_addr, sin_addr, tmat_addr, unit_start, unit_count, scaler_packed, eps_u32});
        SetRuntimeArgs(
            program, writer_id, core,
            {qo_addr, ko_addr, vo_addr, skc_addr, svc_addr, slots_addr, unit_start, unit_count});
        SetRuntimeArgs(program, compute_id, core, {unit_start, unit_count});
        unit_start += unit_count;
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, std::move(cores)}};
}

void Ct2PfQkvProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const Ct2PfQkvParams& op_attrs,
    const Ct2PfQkvInputs& t,
    std::vector<Tensor>& outputs) {
    using namespace tt::tt_metal;
    auto& prog = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    const bool has_cache = t.slots.has_value() && t.self_k_cache.has_value() && t.self_v_cache.has_value();
    const Tensor& q_out = outputs[0];
    const Tensor& k_out = (op_attrs.num_kv_heads > 0) ? outputs[1] : q_out;
    const Tensor& v_out = (op_attrs.num_kv_heads > 0) ? outputs[2] : q_out;
    const uint32_t qkv_addr = t.qkv.buffer()->address();
    const uint32_t qnw_addr = t.qn_w.buffer()->address();
    const uint32_t knw_addr = t.kn_w.buffer()->address();
    const uint32_t cos_addr = t.cos.buffer()->address();
    const uint32_t sin_addr = t.sin.buffer()->address();
    const uint32_t tmat_addr = t.trans_mat.buffer()->address();
    const uint32_t qo_addr = q_out.buffer()->address();
    const uint32_t ko_addr = k_out.buffer()->address();
    const uint32_t vo_addr = v_out.buffer()->address();
    const uint32_t skc_addr = has_cache ? t.self_k_cache->buffer()->address() : qo_addr;
    const uint32_t svc_addr = has_cache ? t.self_v_cache->buffer()->address() : qo_addr;
    const uint32_t slots_addr = has_cache ? t.slots->buffer()->address() : qo_addr;

    auto& r_args = GetRuntimeArgs(prog, sv.reader_kernel_id);
    auto& w_args = GetRuntimeArgs(prog, sv.writer_kernel_id);
    for (const auto& c : sv.cores) {
        r_args[c.x][c.y][0] = qkv_addr;
        r_args[c.x][c.y][1] = qnw_addr;
        r_args[c.x][c.y][2] = knw_addr;
        r_args[c.x][c.y][3] = cos_addr;
        r_args[c.x][c.y][4] = sin_addr;
        r_args[c.x][c.y][5] = tmat_addr;
        w_args[c.x][c.y][0] = qo_addr;
        w_args[c.x][c.y][1] = ko_addr;
        w_args[c.x][c.y][2] = vo_addr;
        w_args[c.x][c.y][3] = skc_addr;
        w_args[c.x][c.y][4] = svc_addr;
        w_args[c.x][c.y][5] = slots_addr;
    }
}

// ============================================================
// 14. Ct2SdpaDecode: Dual-RISC (NoC 0 K + NoC 1 V) Flash-Decoding SDPA
// ============================================================
void Ct2SdpaDecodeDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    TT_FATAL(t.q.dtype() == tt::tt_metal::DataType::BFLOAT16 && t.q.layout() == tt::tt_metal::Layout::TILE,
             "ct2_sdpa_decode: q must be BF16 TILE");
    TT_FATAL(t.q.memory_config().is_sharded(), "ct2_sdpa_decode: q must be HEIGHT_SHARDED");
    TT_FATAL(t.k_cache.layout() == tt::tt_metal::Layout::TILE && t.v_cache.layout() == tt::tt_metal::Layout::TILE,
             "ct2_sdpa_decode: k_cache and v_cache must be TILE");
    TT_FATAL(t.cur_pos.dtype() == tt::tt_metal::DataType::INT32 && t.cur_pos.layout() == tt::tt_metal::Layout::ROW_MAJOR,
             "ct2_sdpa_decode: cur_pos must be INT32 ROW_MAJOR");
    TT_FATAL(op_attrs.batch_size > 0 && op_attrs.batch_size <= 512, "ct2_sdpa_decode: batch_size must be in 1..512");
    TT_FATAL(op_attrs.num_heads > 0 && op_attrs.num_heads <= 16, "ct2_sdpa_decode: num_heads must be in 1..16");
    TT_FATAL(op_attrs.num_kv_heads > 0 && (op_attrs.num_heads % op_attrs.num_kv_heads) == 0,
             "ct2_sdpa_decode: num_heads must be divisible by num_kv_heads");
    TT_FATAL(
        op_attrs.k_chunk_size == 64 || op_attrs.k_chunk_size == 128 || op_attrs.k_chunk_size == 256,
        "ct2_sdpa_decode: k_chunk_size must be 64, 128, or 256");
    const uint32_t hd = t.q.padded_shape()[-1];
    TT_FATAL(hd == 128, "ct2_sdpa_decode: head_dim must be 128");
    const uint32_t St = t.k_cache.padded_shape()[2] / 32;
    TT_FATAL(St >= 1, "ct2_sdpa_decode: cache St must be >= 1");
}

Ct2SdpaDecodeDeviceOperation::spec_return_value_t Ct2SdpaDecodeDeviceOperation::compute_output_specs(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    const uint32_t hd = t.q.padded_shape()[-1];
    return TensorSpec(
        ttnn::Shape({1, op_attrs.batch_size, op_attrs.num_heads, hd}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            op_attrs.output_mem_config));
}

Ct2SdpaDecodeDeviceOperation::tensor_return_value_t Ct2SdpaDecodeDeviceOperation::create_output_tensors(
    const operation_attributes_t& op_attrs, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(op_attrs, t), t.q.device());
}

Ct2SdpaDecodeProgramFactory::cached_program_t Ct2SdpaDecodeProgramFactory::create(
    const Ct2SdpaDecodeParams& op_attrs, const Ct2SdpaDecodeInputs& t, Tensor& output) {
    using namespace tt::tt_metal;
    Program program{};

    const uint32_t B = op_attrs.batch_size;
    const uint32_t H = op_attrs.num_heads;
    const uint32_t KV = op_attrs.num_kv_heads;
    const uint32_t St = t.k_cache.padded_shape()[2] / 32;
    const uint32_t D_tiles = t.q.padded_shape()[-1] / 32;  // 4
    const uint32_t Sk_chunk_t = op_attrs.k_chunk_size / 32;  // 2 or 4
    const uint32_t scale_fp32 = std::bit_cast<uint32_t>(op_attrs.scale);

    const auto& shard_spec = t.q.memory_config().shard_spec().value();
    const CoreRangeSet& all_cores = shard_spec.grid;
    const bool row_wise = (shard_spec.orientation == ShardOrientation::ROW_MAJOR);
    const uint32_t num_cores = all_cores.num_cores();
    auto cores = corerange_to_cores(all_cores, num_cores, row_wise);
    TT_FATAL(num_cores > 0 && (B % num_cores) == 0, "ct2_sdpa_decode: batch_size must be a multiple of q shard cores");
    const uint32_t U_batch = B / num_cores;
    TT_FATAL(U_batch >= 1 && U_batch <= 4 && shard_spec.shape[0] == U_batch * 32,
             "ct2_sdpa_decode: q shard height must equal (B / num_cores) * 32 with U_batch in 1..4");

    const auto k_df = datatype_to_dataformat_converter(t.k_cache.dtype());
    const uint32_t k_tile_bytes = t.k_cache.tensor_spec().tile().get_tile_size(k_df);
    const auto v_df = datatype_to_dataformat_converter(t.v_cache.dtype());
    const uint32_t v_tile_bytes = t.v_cache.tensor_spec().tile().get_tile_size(v_df);
    const uint32_t pos_bytes = ((B * 4u + 63u) & ~63u);

    constexpr uint32_t cb_q_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_in = tt::CBIndex::c_1;
    constexpr uint32_t cb_v_in = tt::CBIndex::c_2;
    constexpr uint32_t cb_mask_in = tt::CBIndex::c_3;
    constexpr uint32_t cb_v_brisc = tt::CBIndex::c_4;
    constexpr uint32_t cb_id_scale = tt::CBIndex::c_5;
    constexpr uint32_t cb_zero = tt::CBIndex::c_6;
    constexpr uint32_t cb_pos_ncrisc = tt::CBIndex::c_8;
    constexpr uint32_t cb_pos_compute = tt::CBIndex::c_9;
    constexpr uint32_t cb_out_head = tt::CBIndex::c_16;
    constexpr uint32_t cb_user_out = tt::CBIndex::c_17;
    constexpr uint32_t cb_qk_im = tt::CBIndex::c_24;
    constexpr uint32_t cb_out_im = tt::CBIndex::c_25;
    constexpr uint32_t cb_out_acc = tt::CBIndex::c_26;
    constexpr uint32_t cb_max_1 = tt::CBIndex::c_27;
    constexpr uint32_t cb_max_2 = tt::CBIndex::c_28;
    constexpr uint32_t cb_sum_1 = tt::CBIndex::c_29;
    constexpr uint32_t cb_sum_2 = tt::CBIndex::c_30;
    constexpr uint32_t cb_exp_diff = tt::CBIndex::c_31;

    // Exact 50/50 NoC balance when K is smaller than V (cross-attention: K=BFP4 576B, V=BFP8 1088B, KV=8):
    // BRISC (NoC 0) reads K for all 8 heads + V for kv={1, 5} (avoiding kv=0 startup stall!);
    // NCRISC (NoC 1) reads V for kv={0,2,3,4,6,7} + writes out. Deep CBs eliminate cross-head stalls!
    const uint32_t brisc_v_mask = (k_tile_bytes < v_tile_bytes && KV == 8) ? ((1u << 1) | (1u << 5)) : 0u;
    const uint32_t k_bufs = std::max(3u, 16u / Sk_chunk_t);
    const uint32_t v_bufs = std::max(4u, 24u / Sk_chunk_t);
    const uint32_t v_brisc_bufs = std::max(3u, 12u / Sk_chunk_t);

    auto q_in_cfg = CircularBufferConfig(U_batch * D_tiles * CT2_FUSED_TILE_BYTES, {{cb_q_in, tt::DataFormat::Float16_b}})
                        .set_page_size(cb_q_in, CT2_FUSED_TILE_BYTES)
                        .set_globally_allocated_address(*t.q.buffer());
    CBHandle cb_q_in_handle = CreateCircularBuffer(program, all_cores, q_in_cfg);

    make_cb(program, all_cores, cb_k_in, k_bufs * Sk_chunk_t * D_tiles, k_tile_bytes, k_df);
    make_cb(program, all_cores, cb_v_in, v_bufs * Sk_chunk_t * D_tiles, v_tile_bytes, v_df);
    if (brisc_v_mask != 0) {
        make_cb(program, all_cores, cb_v_brisc, v_brisc_bufs * Sk_chunk_t * D_tiles, v_tile_bytes, v_df);
    }
    make_cb(program, all_cores, cb_mask_in, 2);
    make_cb(program, all_cores, cb_id_scale, 1);
    make_cb(program, all_cores, cb_zero, 1);
    make_cb(program, all_cores, cb_pos_ncrisc, 1, pos_bytes, tt::DataFormat::Int32);
    make_cb(program, all_cores, cb_pos_compute, 1, pos_bytes, tt::DataFormat::Int32);
    make_cb(program, all_cores, cb_out_head, KV * D_tiles);
    make_cb(program, all_cores, cb_user_out, D_tiles);
    make_cb(program, all_cores, cb_qk_im, 2 * Sk_chunk_t);
    make_cb(program, all_cores, cb_out_im, D_tiles);
    make_cb(program, all_cores, cb_out_acc, D_tiles);
    make_cb(program, all_cores, cb_max_1, 1);
    make_cb(program, all_cores, cb_max_2, 1);
    make_cb(program, all_cores, cb_sum_1, 1);
    make_cb(program, all_cores, cb_sum_2, 1);
    make_cb(program, all_cores, cb_exp_diff, 1);

    std::vector<uint32_t> reader_ct = {
        cb_q_in, cb_k_in, cb_pos_compute, KV, St, D_tiles, Sk_chunk_t, U_batch, pos_bytes, k_tile_bytes,
        cb_v_brisc, v_tile_bytes, brisc_v_mask, k_bufs, v_brisc_bufs};
    TensorAccessorArgs(*t.k_cache.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.cur_pos.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.v_cache.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {
        cb_v_in, cb_mask_in, cb_id_scale, cb_zero, cb_pos_ncrisc, cb_out_head, cb_user_out,
        H, KV, St, D_tiles, Sk_chunk_t, U_batch, pos_bytes, v_tile_bytes, brisc_v_mask, v_bufs};
    TensorAccessorArgs(*t.v_cache.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*t.cur_pos.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {
        cb_q_in, cb_k_in, cb_v_in, cb_mask_in, cb_id_scale, cb_zero, cb_pos_compute,
        cb_qk_im, cb_out_im, cb_out_acc, cb_max_1, cb_max_2, cb_sum_1, cb_sum_2, cb_exp_diff, cb_out_head,
        KV, D_tiles, Sk_chunk_t, U_batch, scale_fp32, cb_v_brisc, brisc_v_mask};

    const uint32_t sub_gran = std::min(Sk_chunk_t, 4u);
    const uint32_t log2_sub_gran = (sub_gran == 4u) ? 2u : 1u;
    std::map<std::string, std::string> compute_defines = {
        {"EXP_APPROX_MODE", "0"},
        {"DHT_GRANULARITY", "4"},
        {"LOG2_DHT_GRANULARITY", "2"},
        {"SUB_EXP_GRANULARITY", std::to_string(sub_gran)},
        {"LOG2_SUB_EXP_GRANULARITY", std::to_string(log2_sub_gran)},
        {"MUL_BCAST_GRANULARITY", std::to_string(sub_gran)},
        {"LOG2_MUL_BCAST_GRANULARITY", std::to_string(log2_sub_gran)},
        {"STATS_GRANULARITY", std::to_string(sub_gran)},
        {"LOG2_STATS_GRANULARITY", std::to_string(log2_sub_gran)},
    };

    const std::string base = "ttnn/cpp/ttnn/operations/experimental/cnn/ct2_fused_ops/device/kernels/";
    auto reader_id = CreateKernel(program, base + "dataflow/reader_ct2_sdpa_decode.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, base + "dataflow/writer_ct2_sdpa_decode.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    auto compute_id = CreateKernel(
        program,
        base + "compute/compute_ct2_sdpa_decode.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct,
            .defines = compute_defines,
        });

    const uint32_t k_addr = t.k_cache.buffer()->address();
    const uint32_t v_addr = t.v_cache.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    const uint32_t pos_addr = t.cur_pos.buffer()->address();
    for (uint32_t ci = 0; ci < num_cores; ++ci) {
        const uint32_t b_start = ci * U_batch;
        SetRuntimeArgs(program, reader_id, cores[ci], {k_addr, pos_addr, b_start, v_addr});
        SetRuntimeArgs(program, writer_id, cores[ci], {v_addr, out_addr, pos_addr, b_start});
        SetRuntimeArgs(program, compute_id, cores[ci], {b_start});
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, cb_q_in_handle, std::move(cores)}};
}

void Ct2SdpaDecodeProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const Ct2SdpaDecodeParams&,
    const Ct2SdpaDecodeInputs& t,
    Tensor& output) {
    using namespace tt::tt_metal;
    auto& prog = cached_program.program;
    const auto& sv = cached_program.shared_variables;
    UpdateDynamicCircularBufferAddress(prog, sv.cb_q_in_handle, *t.q.buffer());
    const uint32_t k_addr = t.k_cache.buffer()->address();
    const uint32_t v_addr = t.v_cache.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    const uint32_t pos_addr = t.cur_pos.buffer()->address();
    auto& r_args = GetRuntimeArgs(prog, sv.reader_kernel_id);
    auto& w_args = GetRuntimeArgs(prog, sv.writer_kernel_id);
    for (const auto& c : sv.cores) {
        r_args[c.x][c.y][0] = k_addr;
        r_args[c.x][c.y][1] = pos_addr;
        r_args[c.x][c.y][3] = v_addr;
        w_args[c.x][c.y][0] = v_addr;
        w_args[c.x][c.y][1] = out_addr;
        w_args[c.x][c.y][2] = pos_addr;
    }
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor ct2_swiglu(
    const Tensor& g_raw,
    const Tensor& u,
    bool fused_gu,
    bool out_bfp8,
    bool in_place,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<Tensor>& bias_g,
    const std::optional<Tensor>& bias_u,
    bool mul_only) {
    using OperationType = ttnn::experimental::prim::Ct2SwigluDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .fused_gu = fused_gu,
            .out_bfp8 = out_bfp8,
            .in_place = in_place,
            .mul_only = mul_only,
            .output_mem_config = output_mem_config},
        OperationType::tensor_args_t{.g_raw = g_raw, .u = u, .bias_g = bias_g, .bias_u = bias_u});
}

Tensor ct2_glu_mask(
    const Tensor& a,
    const Tensor& b_raw,
    const Tensor& lengths,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t len_offset,
    bool fused_ab,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    using OperationType = ttnn::experimental::prim::Ct2GluMaskDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .batch_size = batch_size,
            .seq_len = seq_len,
            .len_offset = len_offset,
            .fused_ab = fused_ab,
            .output_mem_config = output_mem_config,
        },
        OperationType::tensor_args_t{.a = a, .b_raw = b_raw, .lengths = lengths});
}

Tensor ct2_add_rms_norm(
    const Tensor& x,
    const Tensor& delta,
    const Tensor& weight,
    float eps,
    bool out_bfp8,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    using OperationType = ttnn::experimental::prim::Ct2AddRmsNormDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{.eps = eps, .out_bfp8 = out_bfp8, .output_mem_config = output_mem_config},
        OperationType::tensor_args_t{.x = x, .delta = delta, .weight = weight});
}

Tensor ct2_sub_dw1(
    const Tensor& input,
    const Tensor& lengths,
    const Tensor& w_packed,
    const Tensor& e_sel,
    const Tensor& pw1_w,
    const Tensor& pw1_b,
    uint32_t batch_size,
    uint32_t input_height,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    using OperationType = ttnn::experimental::prim::Ct2SubDw1DeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .batch_size = batch_size,
            .input_height = input_height,
            .output_mem_config = output_mem_config,
        },
        OperationType::tensor_args_t{
            .input = input,
            .lengths = lengths,
            .w_packed = w_packed,
            .e_sel = e_sel,
            .pw1_w = pw1_w,
            .pw1_b = pw1_b,
        });
}

Tensor ct2_scatter_kv(const Tensor& src, const Tensor& dst, const Tensor& slots) {
    using OperationType = ttnn::experimental::prim::Ct2ScatterKvDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{},
        OperationType::tensor_args_t{.src = src, .dst = dst, .slots = slots});
}

std::tuple<Tensor, Tensor, Tensor> ct2_qkv_norm_rope(
    const Tensor& qkv,
    const Tensor& qn_w,
    const Tensor& kn_w,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& trans_mat,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t seq_len,
    float eps,
    bool out_bfp8,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    using OperationType = ttnn::experimental::prim::Ct2QkvNormRopeDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .batch_size = batch_size,
            .num_heads = num_heads,
            .seq_len = seq_len,
            .eps = eps,
            .out_bfp8 = out_bfp8,
            .output_mem_config = output_mem_config,
        },
        OperationType::tensor_args_t{
            .qkv = qkv,
            .qn_w = qn_w,
            .kn_w = kn_w,
            .cos = cos,
            .sin = sin,
            .trans_mat = trans_mat,
        });
}

std::vector<Tensor> ct2_dec_qkv_norm_rope_shard(
    const Tensor& qkv,
    const Tensor& qn_w,
    const Tensor& kn_w,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& trans_mat,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    bool use_rope,
    float eps,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<Tensor>& self_k_cache,
    const std::optional<Tensor>& self_v_cache,
    const std::optional<Tensor>& cur_pos) {
    using OperationType = ttnn::experimental::prim::Ct2DecQkvDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .batch_size = batch_size,
            .num_heads = num_heads,
            .num_kv_heads = num_kv_heads,
            .use_rope = use_rope,
            .eps = eps,
            .output_mem_config = output_mem_config,
        },
        OperationType::tensor_args_t{
            .qkv = qkv,
            .qn_w = qn_w,
            .kn_w = kn_w,
            .cos = cos,
            .sin = sin,
            .trans_mat = trans_mat,
            .self_k_cache = self_k_cache,
            .self_v_cache = self_v_cache,
            .cur_pos = cur_pos,
        });
}

Tensor ct2_dec_concat_heads(
    const Tensor& attn,
    uint32_t batch_size,
    uint32_t num_heads,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    using OperationType = ttnn::experimental::prim::Ct2DecConcatDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .batch_size = batch_size,
            .num_heads = num_heads,
            .output_mem_config = output_mem_config,
        },
        OperationType::tensor_args_t{.attn = attn});
}

std::tuple<Tensor, Tensor> ct2_cross_kv_norm_scatter(
    const Tensor& kv,
    const Tensor& k_norm_w,
    const Tensor& slots,
    const Tensor& cross_k_cache,
    const Tensor& cross_v_cache,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t seq_len,
    float eps,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    using OperationType = ttnn::experimental::prim::Ct2CrossKvNormScatterDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .batch_size = batch_size,
            .num_heads = num_heads,
            .seq_len = seq_len,
            .eps = eps,
            .output_mem_config = output_mem_config,
        },
        OperationType::tensor_args_t{
            .kv = kv,
            .k_norm_w = k_norm_w,
            .slots = slots,
            .cross_k_cache = cross_k_cache,
            .cross_v_cache = cross_v_cache,
        });
}

Tensor ct2_argmax_feedback(
    const Tensor& logits,
    const Tensor& toks_out,
    const Tensor& cur_pos,
    const Tensor& rope_idx,
    const Tensor& row_indices,
    uint32_t batch_size,
    bool update_pos,
    bool use_row_indices) {
    using OperationType = ttnn::experimental::prim::Ct2ArgmaxFeedbackDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .batch_size = batch_size,
            .update_pos = update_pos,
            .use_row_indices = use_row_indices,
        },
        OperationType::tensor_args_t{
            .logits = logits,
            .toks_out = toks_out,
            .cur_pos = cur_pos,
            .rope_idx = rope_idx,
            .row_indices = row_indices,
        });
}

Tensor ct2_enc_concat_heads(
    const Tensor& attn, const tt::tt_metal::MemoryConfig& output_mem_config) {
    using OperationType = ttnn::experimental::prim::Ct2EncConcatDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{.output_mem_config = output_mem_config},
        OperationType::tensor_args_t{.attn = attn});
}

Tensor ct2_build_enc_masks(
    const Tensor& lengths,
    const Tensor& row_mask,
    const Tensor& attn_mask_small,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t len_offset) {
    using OperationType = ttnn::experimental::prim::Ct2BuildEncMasksDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .batch_size = batch_size,
            .seq_len = seq_len,
            .len_offset = len_offset,
        },
        OperationType::tensor_args_t{
            .lengths = lengths,
            .row_mask = row_mask,
            .attn_mask_small = attn_mask_small,
        });
}

std::vector<Tensor> ct2_pf_qkv_norm_rope_scatter(
    const Tensor& qkv,
    const Tensor& qn_w,
    const Tensor& kn_w,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& trans_mat,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    bool use_rope,
    float eps,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<Tensor>& slots,
    const std::optional<Tensor>& self_k_cache,
    const std::optional<Tensor>& self_v_cache) {
    using OperationType = ttnn::experimental::prim::Ct2PfQkvDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .batch_size = batch_size,
            .num_heads = num_heads,
            .num_kv_heads = num_kv_heads,
            .use_rope = use_rope,
            .eps = eps,
            .output_mem_config = output_mem_config,
        },
        OperationType::tensor_args_t{
            .qkv = qkv,
            .qn_w = qn_w,
            .kn_w = kn_w,
            .cos = cos,
            .sin = sin,
            .trans_mat = trans_mat,
            .slots = slots,
            .self_k_cache = self_k_cache,
            .self_v_cache = self_v_cache,
        });
}

Tensor ct2_sdpa_decode(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    const Tensor& cur_pos,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    float scale,
    uint32_t k_chunk_size,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    using OperationType = ttnn::experimental::prim::Ct2SdpaDecodeDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .batch_size = batch_size,
            .num_heads = num_heads,
            .num_kv_heads = num_kv_heads,
            .scale = scale,
            .k_chunk_size = k_chunk_size,
            .output_mem_config = output_mem_config,
        },
        OperationType::tensor_args_t{
            .q = q,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .cur_pos = cur_pos,
        });
}

}  // namespace ttnn::prim
