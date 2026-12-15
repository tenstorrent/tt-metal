// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ct2_ops.hpp"
#include "ct2_ops_device.hpp"

#include <bit>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

namespace ttnn::experimental::prim {
using namespace tt::constants;
using namespace tt::tt_metal;

static std::tuple<KernelHandle, KernelHandle, KernelHandle, KernelHandle, bool> ct2_create_dual_noc_rw(
    Program& program,
    const std::string& reader_path,
    const std::string& writer_path,
    const CoreRangeSet& all_cores,
    const std::vector<uint32_t>& reader_ct,
    const std::vector<uint32_t>& writer_ct) {
    auto r0 = CreateKernel(
        program,
        reader_path,
        all_cores,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::RISCV_1_default,
            .noc_mode = NOC_MODE::DM_DYNAMIC_NOC,
            .compile_args = reader_ct});
    auto w0 = CreateKernel(
        program,
        writer_path,
        all_cores,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .noc_mode = NOC_MODE::DM_DYNAMIC_NOC,
            .compile_args = writer_ct});
    return {r0, w0, r0, w0, false};
}

static std::tuple<KernelHandle, KernelHandle, KernelHandle, KernelHandle, bool> ct2_create_dedicated_rw(
    Program& program,
    const std::string& reader_path,
    const std::string& writer_path,
    const CoreRangeSet& all_cores,
    const std::vector<uint32_t>& reader_ct,
    const std::vector<uint32_t>& writer_ct) {
    auto r0 = CreateKernel(program, reader_path, all_cores, ReaderDataMovementConfig(reader_ct));
    auto w0 = CreateKernel(program, writer_path, all_cores, WriterDataMovementConfig(writer_ct));
    return {r0, w0, r0, w0, false};
}

// =========================================================================
// Op 1: Ct2Conv0Dw0
// =========================================================================
void Ct2Conv0Dw0DeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t&, const tensor_args_t& in) {
    TT_FATAL(in.mel.layout() == Layout::ROW_MAJOR && in.mel.dtype() == DataType::BFLOAT16, "mel must be RM BF16");
    TT_FATAL(in.mel.logical_shape().rank() == 3, "mel must be [B, Hin, Win]");
    TT_FATAL(in.mel.logical_shape()[1] % 4 == 0 && in.mel.logical_shape()[2] == 128, "mel Hin%4==0, Win==128");
    TT_FATAL(in.w0_mat.layout() == Layout::TILE && in.wd0.layout() == Layout::TILE, "weights must be TILE");
    TT_FATAL(in.bd0.layout() == Layout::TILE && in.s_kw.layout() == Layout::TILE, "bd0/s_kw must be TILE");
    TT_FATAL(in.l0_lens.layout() == Layout::ROW_MAJOR && in.l0_lens.dtype() == DataType::INT32, "l0_lens RM INT32");
}

TensorSpec Ct2Conv0Dw0DeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    const auto& s = in.mel.logical_shape();
    uint32_t B = s[0], H1 = s[1] / 4, W1 = s[2] / 4;
    uint32_t C = in.w0_mat.padded_shape()[-1];
    DataType out_dt = attrs.out_bfp8 ? DataType::BFLOAT8_B : DataType::BFLOAT16;
    return TensorSpec(
        ttnn::Shape{1, 1, B * H1 * W1, C},
        TensorLayout(out_dt, PageConfig(Layout::TILE), MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM)));
}

Tensor Ct2Conv0Dw0DeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.mel.device());
}

Ct2Conv0Dw0ProgramFactory::cached_program_t Ct2Conv0Dw0ProgramFactory::create(
    const Ct2Conv0Dw0Params& attrs, const Ct2Conv0Dw0Inputs& in, Tensor& out) {
    Program program{};
    const auto& ms = in.mel.logical_shape();
    uint32_t B = ms[0], Hin = ms[1], Win = ms[2];
    uint32_t H1 = Hin / 4;
    uint32_t C = in.w0_mat.padded_shape()[-1];
    uint32_t Ct = C / TILE_WIDTH;
    uint32_t num_units = B * H1;

    const CoreCoord grid = in.mel.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, cg1, cg2, ug1, ug2] = split_work_to_cores(grid, num_units, /*row_wise=*/true);

    tt::DataFormat bf16_fmt = tt::DataFormat::Float16_b;
    tt::DataFormat out_fmt = datatype_to_dataformat_converter(out.dtype());
    uint32_t bf16_tile = tt::tile_size(bf16_fmt);
    uint32_t out_tile = tt::tile_size(out_fmt);

    auto make_cb = [&](uint32_t id, uint32_t n_pages, uint32_t page_bytes, tt::DataFormat fmt) {
        auto cfg = CircularBufferConfig(n_pages * page_bytes, {{id, fmt}}).set_page_size(id, page_bytes);
        CreateCircularBuffer(program, all_cores, cfg);
    };
    make_cb(0, 12, bf16_tile, bf16_fmt);        // cb_in (6x2)
    make_cb(1, Ct, bf16_tile, bf16_fmt);        // cb_w0 (8 tiles)
    make_cb(2, 9 * Ct, bf16_tile, bf16_fmt);    // cb_wd0 (72 tiles)
    make_cb(3, Ct, bf16_tile, bf16_fmt);        // cb_bd0 (8 tiles)
    make_cb(4, 1, bf16_tile, bf16_fmt);         // cb_S (1 tile: S_down1)
    make_cb(5, 2, bf16_tile, bf16_fmt);         // cb_one (tile 0: all 1.0f for DW0, tile 1: col0 1.0f for PW0)
    make_cb(6, 3 * Ct, bf16_tile, bf16_fmt);    // cb_r0 (24 tiles: kw1, kw2, kw0)
    make_cb(7, 3 * Ct, bf16_tile, bf16_fmt);    // cb_r1 (24 tiles)
    make_cb(8, 3 * Ct, bf16_tile, bf16_fmt);    // cb_r2 (24 tiles)
    make_cb(9, 1, 4096, bf16_fmt);              // cb_scratch (l0_lens + 7 mel rows)
    const uint32_t fuse_pw = (attrs.fuse_pw && in.wp0.has_value() && in.bp0.has_value()) ? 1u : 0u;
    const uint32_t wp_is_bfp8 = (fuse_pw && in.wp0->dtype() == DataType::BFLOAT8_B) ? 1u : 0u;
    const tt::DataFormat wp_fmt = fuse_pw ? datatype_to_dataformat_converter(in.wp0->dtype()) : bf16_fmt;
    const uint32_t wp_tile = tt::tile_size(wp_fmt);
    const tt::DataFormat bp_fmt = fuse_pw ? datatype_to_dataformat_converter(in.bp0->dtype()) : bf16_fmt;
    const uint32_t bp_tile = tt::tile_size(bp_fmt);
    const uint32_t bp_matches_wp = (fuse_pw && bp_fmt == wp_fmt) ? 1u : 0u;
    if (fuse_pw) {
        make_cb(10, 2 * Ct, bf16_tile, bf16_fmt);   // cb_dw0 (16 tiles BF16 for 2-unit batching)
        make_cb(11, Ct * Ct, wp_tile, wp_fmt);      // cb_wp0 (64 tiles BFP8/BF16)
        make_cb(12, Ct, bp_tile, bp_fmt);           // cb_bp0 (8 tiles BFP8/BF16)
    }
    make_cb(13, 3 * Ct, bf16_tile, bf16_fmt);   // cb_r3 (24 tiles for 2-unit batching)
    make_cb(14, 3 * Ct, bf16_tile, bf16_fmt);   // cb_r4 (24 tiles for 2-unit batching)
    make_cb(16, 3 * Ct, out_tile, out_fmt);     // cb_out (3x8 tiles)

    std::vector<uint32_t> reader_ct = {B, Hin, Win, H1, Ct, fuse_pw, wp_tile, bp_tile};
    TensorAccessorArgs(*in.mel.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.w0_mat.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.wd0.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.bd0.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.s_kw.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.l0_lens.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*(fuse_pw ? in.wp0->buffer() : in.w0_mat.buffer())).append_to(reader_ct);
    TensorAccessorArgs(*(fuse_pw ? in.bp0->buffer() : in.bd0.buffer())).append_to(reader_ct);

    std::vector<uint32_t> compute_ct = {H1, Ct, attrs.out_bfp8 ? 1u : 0u, fuse_pw, wp_is_bfp8, bp_matches_wp};

    std::vector<uint32_t> writer_ct = {Ct};
    TensorAccessorArgs(*out.buffer()).append_to(writer_ct);

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto [reader_id, writer_id, reader_id_odd, writer_id_odd, has_odd] = ct2_create_dual_noc_rw(
        program, kdir + "reader_conv0_dw0.cpp", kdir + "writer_tiles_units.cpp", all_cores, reader_ct, writer_ct);
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_conv0_dw0.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::LoFi,
            .fp32_dest_acc_en = false,
            .math_approx_mode = false,
            .compile_args = compute_ct});

    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t u = 0;
    for (const auto& core : cores) {
        uint32_t cnt = cg1.contains(core) ? ug1 : ug2;
        bool is_odd = has_odd && ((core.y & 1u) != 0u);
        SetRuntimeArgs(
            program,
            is_odd ? reader_id_odd : reader_id,
            core,
            {in.mel.buffer()->address(),
             in.w0_mat.buffer()->address(),
             in.wd0.buffer()->address(),
             in.bd0.buffer()->address(),
             in.s_kw.buffer()->address(),
             in.l0_lens.buffer()->address(),
             u,
             cnt,
             fuse_pw ? in.wp0->buffer()->address() : 0u,
             fuse_pw ? in.bp0->buffer()->address() : 0u});
        SetRuntimeArgs(program, compute_id, core, {u, cnt});
        SetRuntimeArgs(program, is_odd ? writer_id_odd : writer_id, core, {out.buffer()->address(), u, cnt});
        u += cnt;
    }

    return cached_program_t{
        std::move(program), {reader_id, writer_id, reader_id_odd, writer_id_odd, has_odd, compute_id, num_cores, cg1, cg2, ug1, ug2}};
}

void Ct2Conv0Dw0ProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2Conv0Dw0Params&, const Ct2Conv0Dw0Inputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.mel.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t a_mel = in.mel.buffer()->address();
    uint32_t a_w0 = in.w0_mat.buffer()->address();
    uint32_t a_wd0 = in.wd0.buffer()->address();
    uint32_t a_bd0 = in.bd0.buffer()->address();
    uint32_t a_s = in.s_kw.buffer()->address();
    uint32_t a_l0 = in.l0_lens.buffer()->address();
    uint32_t a_wp0 = in.wp0.has_value() ? in.wp0->buffer()->address() : 0u;
    uint32_t a_bp0 = in.bp0.has_value() ? in.bp0->buffer()->address() : 0u;
    uint32_t a_out = out.buffer()->address();
    for (const auto& core : cores) {
        bool is_odd = sv.has_odd && ((core.y & 1u) != 0u);
        auto& ra = GetRuntimeArgs(program, is_odd ? sv.reader_id_odd : sv.reader_id, core);
        ra[0] = a_mel;
        ra[1] = a_w0;
        ra[2] = a_wd0;
        ra[3] = a_bd0;
        ra[4] = a_s;
        ra[5] = a_l0;
        ra[8] = a_wp0;
        ra[9] = a_bp0;
        auto& wa = GetRuntimeArgs(program, is_odd ? sv.writer_id_odd : sv.writer_id, core);
        wa[0] = a_out;
    }
}

// =========================================================================
// Op 2: Ct2SubDw1
// =========================================================================
void Ct2SubDw1DeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.y_in.layout() == Layout::TILE && in.s_kw1.layout() == Layout::TILE, "y_in/s_kw1 must be TILE");
    TT_FATAL(in.y_in.dtype() == in.s_kw1.dtype(), "y_in and s_kw1 must share dtype (e.g. both BFP8)");
    TT_FATAL(in.wd1.dtype() == DataType::BFLOAT16 && in.bd1.dtype() == DataType::BFLOAT16, "wd1/bd1 must be BF16");
    TT_FATAL(in.l1_lens.layout() == Layout::ROW_MAJOR && in.l1_lens.dtype() == DataType::INT32, "l1_lens RM INT32");
    TT_FATAL(attrs.H1 % 4 == 0, "H1 must be divisible by 4");
}

TensorSpec Ct2SubDw1DeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    uint32_t P = attrs.H1 / 4;
    uint32_t C = in.y_in.padded_shape()[-1];
    DataType out_dt = attrs.out_bfp8 ? DataType::BFLOAT8_B : DataType::BFLOAT16;
    return TensorSpec(
        ttnn::Shape{1, 1, attrs.B * P * 32, C},
        TensorLayout(out_dt, PageConfig(Layout::TILE), MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM)));
}

Tensor Ct2SubDw1DeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.y_in.device());
}

Ct2SubDw1ProgramFactory::cached_program_t Ct2SubDw1ProgramFactory::create(
    const Ct2SubDw1Params& attrs, const Ct2SubDw1Inputs& in, Tensor& out) {
    Program program{};
    uint32_t B = attrs.B, H1 = attrs.H1, P = H1 / 4;
    uint32_t C = in.y_in.padded_shape()[-1];
    uint32_t Ct = C / TILE_WIDTH;
    uint32_t num_units = B * P;

    const CoreCoord grid = in.y_in.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, cg1, cg2, ug1, ug2] = split_work_to_cores(grid, num_units, true);

    tt::DataFormat in_fmt = datatype_to_dataformat_converter(in.y_in.dtype());
    tt::DataFormat bf16_fmt = tt::DataFormat::Float16_b;
    tt::DataFormat out_fmt = datatype_to_dataformat_converter(out.dtype());
    uint32_t in_tile = tt::tile_size(in_fmt);
    uint32_t bf16_tile = tt::tile_size(bf16_fmt);
    uint32_t out_tile = tt::tile_size(out_fmt);

    auto make_cb = [&](uint32_t id, uint32_t n_pages, uint32_t page_bytes, tt::DataFormat fmt) {
        auto cfg = CircularBufferConfig(n_pages * page_bytes, {{id, fmt}}).set_page_size(id, page_bytes);
        CreateCircularBuffer(program, all_cores, cfg);
    };
    make_cb(0, 2 * 5 * Ct, in_tile, in_fmt);     // cb_in (2 x 40 tiles double-buf)
    make_cb(1, 6, in_tile, in_fmt);              // cb_S (6 tiles, same fmt as y_in)
    make_cb(2, 9 * Ct, bf16_tile, bf16_fmt);     // cb_wd1 (72 tiles)
    make_cb(3, Ct, bf16_tile, bf16_fmt);         // cb_bd1 (8 tiles)
    make_cb(4, 9 * Ct, bf16_tile, bf16_fmt);     // cb_taps (72 tiles)
    make_cb(5, 1, 2048, bf16_fmt);               // cb_scratch (l1_lens)
    const uint32_t fuse_pw = (attrs.fuse_pw && in.wp1.has_value() && in.bp1.has_value()) ? 1u : 0u;
    const tt::DataFormat wp_fmt = fuse_pw ? datatype_to_dataformat_converter(in.wp1->dtype()) : bf16_fmt;
    const uint32_t wp_tile = tt::tile_size(wp_fmt);
    if (fuse_pw) {
        make_cb(6, Ct, bf16_tile, bf16_fmt);     // cb_dw1 (8 tiles BF16)
        make_cb(7, Ct * Ct, wp_tile, wp_fmt);    // cb_wp1 (64 tiles BFP8/BF16)
        make_cb(8, Ct, bf16_tile, bf16_fmt);     // cb_bp1 (8 tiles BF16)
    }
    make_cb(16, 2 * Ct, out_tile, out_fmt);      // cb_out (2 x 8 tiles)

    std::vector<uint32_t> reader_ct = {B, H1, P, Ct, in_tile, fuse_pw, wp_tile};
    TensorAccessorArgs(*in.y_in.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.s_kw1.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.wd1.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.bd1.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.l1_lens.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*(fuse_pw ? in.wp1->buffer() : in.wd1.buffer())).append_to(reader_ct);
    TensorAccessorArgs(*(fuse_pw ? in.bp1->buffer() : in.bd1.buffer())).append_to(reader_ct);

    std::vector<uint32_t> compute_ct = {Ct, fuse_pw};
    std::vector<uint32_t> writer_ct = {Ct};
    TensorAccessorArgs(*out.buffer()).append_to(writer_ct);

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto [reader_id, writer_id, reader_id_odd, writer_id_odd, has_odd] = ct2_create_dual_noc_rw(
        program, kdir + "reader_sub_dw1.cpp", kdir + "writer_tiles_units.cpp", all_cores, reader_ct, writer_ct);
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_sub_dw1.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::LoFi,
            .fp32_dest_acc_en = false,
            .math_approx_mode = false,
            .compile_args = compute_ct});

    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t u = 0;
    for (const auto& core : cores) {
        uint32_t cnt = cg1.contains(core) ? ug1 : ug2;
        bool is_odd = has_odd && ((core.y & 1u) != 0u);
        SetRuntimeArgs(
            program,
            is_odd ? reader_id_odd : reader_id,
            core,
            {in.y_in.buffer()->address(),
             in.s_kw1.buffer()->address(),
             in.wd1.buffer()->address(),
             in.bd1.buffer()->address(),
             in.l1_lens.buffer()->address(),
             u,
             cnt,
             fuse_pw ? in.wp1->buffer()->address() : 0u,
             fuse_pw ? in.bp1->buffer()->address() : 0u});
        SetRuntimeArgs(program, compute_id, core, {cnt});
        SetRuntimeArgs(program, is_odd ? writer_id_odd : writer_id, core, {out.buffer()->address(), u, cnt});
        u += cnt;
    }

    return cached_program_t{
        std::move(program), {reader_id, writer_id, reader_id_odd, writer_id_odd, has_odd, compute_id, num_cores, cg1, cg2, ug1, ug2}};
}

void Ct2SubDw1ProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2SubDw1Params&, const Ct2SubDw1Inputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.y_in.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t a_y = in.y_in.buffer()->address();
    uint32_t a_s = in.s_kw1.buffer()->address();
    uint32_t a_wd = in.wd1.buffer()->address();
    uint32_t a_bd = in.bd1.buffer()->address();
    uint32_t a_l1 = in.l1_lens.buffer()->address();
    uint32_t a_wp1 = in.wp1.has_value() ? in.wp1->buffer()->address() : 0u;
    uint32_t a_bp1 = in.bp1.has_value() ? in.bp1->buffer()->address() : 0u;
    uint32_t a_out = out.buffer()->address();
    for (const auto& core : cores) {
        bool is_odd = sv.has_odd && ((core.y & 1u) != 0u);
        auto& ra = GetRuntimeArgs(program, is_odd ? sv.reader_id_odd : sv.reader_id, core);
        ra[0] = a_y;
        ra[1] = a_s;
        ra[2] = a_wd;
        ra[3] = a_bd;
        ra[4] = a_l1;
        ra[7] = a_wp1;
        ra[8] = a_bp1;
        auto& wa = GetRuntimeArgs(program, is_odd ? sv.writer_id_odd : sv.writer_id, core);
        wa[0] = a_out;
    }
}

// =========================================================================
// Op 3: Ct2DwConv1dK9Silu
// =========================================================================
void Ct2DwConv1dK9SiluDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.x_in.layout() == Layout::TILE && in.x_in.dtype() == DataType::BFLOAT16, "x_in must be TILE BF16");
    TT_FATAL(in.w_dw.layout() == Layout::TILE && in.b_dw.layout() == Layout::TILE, "w_dw/b_dw must be TILE");
    TT_FATAL(in.p_shift.layout() == Layout::TILE && in.t_valids.dtype() == DataType::INT32, "p_shift/t_valids");
    TT_FATAL(attrs.Tp % TILE_HEIGHT == 0, "Tp must be multiple of 32");
}

TensorSpec Ct2DwConv1dK9SiluDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    DataType out_dt = attrs.out_bfp8 ? DataType::BFLOAT8_B : DataType::BFLOAT16;
    return TensorSpec(
        in.x_in.logical_shape(),
        TensorLayout(out_dt, PageConfig(Layout::TILE), in.x_in.memory_config()));
}

Tensor Ct2DwConv1dK9SiluDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.x_in.device());
}

Ct2DwConv1dK9SiluProgramFactory::cached_program_t Ct2DwConv1dK9SiluProgramFactory::create(
    const Ct2DwConv1dK9SiluParams& attrs, const Ct2DwConv1dK9SiluInputs& in, Tensor& out) {
    Program program{};
    uint32_t B = attrs.B, Tp = attrs.Tp, Ht = Tp / TILE_HEIGHT;
    uint32_t d = in.x_in.padded_shape()[-1];
    uint32_t Ct = d / TILE_WIDTH;
    uint32_t n_halves = (Ht > 7u) ? 2u : 1u;
    uint32_t ht_half = (n_halves == 2u) ? ((Ht + 1u) / 2u) : Ht;
    uint32_t ht_in = (n_halves == 2u) ? (ht_half + 1u) : Ht;
    uint32_t blk_max = (ht_half < 7u) ? ht_half : 7u;
    uint32_t num_units = B * Ct * n_halves;

    const CoreCoord grid = in.x_in.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, cg1, cg2, ug1, ug2] = split_work_to_cores(grid, num_units, true);

    tt::DataFormat bf16_fmt = tt::DataFormat::Float16_b;
    tt::DataFormat out_fmt = datatype_to_dataformat_converter(out.dtype());
    uint32_t bf16_tile = tt::tile_size(bf16_fmt);
    uint32_t out_tile = tt::tile_size(out_fmt);

    auto make_cb = [&](uint32_t id, uint32_t n_pages, uint32_t page_bytes, tt::DataFormat fmt) {
        auto cfg = CircularBufferConfig(n_pages * page_bytes, {{id, fmt}}).set_page_size(id, page_bytes);
        CreateCircularBuffer(program, all_cores, cfg);
    };
    make_cb(0, 2 * ht_in, bf16_tile, bf16_fmt);      // cb_col (2 x 8 tiles)
    make_cb(1, 18, bf16_tile, bf16_fmt);             // cb_w (2 x 9 tiles)
    make_cb(2, 2, bf16_tile, bf16_fmt);              // cb_b (2 x 1 tile)
    make_cb(3, 16, bf16_tile, bf16_fmt);             // cb_P (16 resident shift tiles)
    make_cb(4, blk_max * 8, bf16_tile, bf16_fmt);    // cb_sh (7*8 = 56 shifted tiles)
    make_cb(5, 1, 1024, bf16_fmt);                   // cb_scratch (t_valids)
    make_cb(16, 2 * blk_max, out_tile, out_fmt);     // cb_out (double-buf 2x7 tiles)

    std::vector<uint32_t> reader_ct = {B, Ht, Ct, ht_half, ht_in};
    TensorAccessorArgs(*in.x_in.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.w_dw.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.b_dw.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.p_shift.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.t_valids.buffer()).append_to(reader_ct);

    std::vector<uint32_t> compute_ct = {Ht, ht_half, ht_in, attrs.out_bfp8 ? 1u : 0u, Ct};
    std::vector<uint32_t> writer_ct = {Ht, Ct, ht_half};
    TensorAccessorArgs(*out.buffer()).append_to(writer_ct);

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto [reader_id, writer_id, reader_id_odd, writer_id_odd, has_odd] = ct2_create_dual_noc_rw(
        program, kdir + "reader_dw_conv1d_k9.cpp", kdir + "writer_dw_conv1d_k9.cpp", all_cores, reader_ct, writer_ct);
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_dw_conv1d_k9.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::LoFi,
            .fp32_dest_acc_en = false,
            .math_approx_mode = false,
            .compile_args = compute_ct});

    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t u = 0;
    for (const auto& core : cores) {
        uint32_t cnt = cg1.contains(core) ? ug1 : ug2;
        bool is_odd = has_odd && ((core.y & 1u) != 0u);
        SetRuntimeArgs(
            program,
            is_odd ? reader_id_odd : reader_id,
            core,
            {in.x_in.buffer()->address(),
             in.w_dw.buffer()->address(),
             in.b_dw.buffer()->address(),
             in.p_shift.buffer()->address(),
             in.t_valids.buffer()->address(),
             u,
             cnt});
        SetRuntimeArgs(program, compute_id, core, {u, cnt});
        SetRuntimeArgs(program, is_odd ? writer_id_odd : writer_id, core, {out.buffer()->address(), u, cnt});
        u += cnt;
    }

    return cached_program_t{
        std::move(program), {reader_id, writer_id, reader_id_odd, writer_id_odd, has_odd, compute_id, num_cores, cg1, cg2, ug1, ug2}};
}

void Ct2DwConv1dK9SiluProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2DwConv1dK9SiluParams&, const Ct2DwConv1dK9SiluInputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.x_in.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t a_x = in.x_in.buffer()->address();
    uint32_t a_w = in.w_dw.buffer()->address();
    uint32_t a_b = in.b_dw.buffer()->address();
    uint32_t a_p = in.p_shift.buffer()->address();
    uint32_t a_tv = in.t_valids.buffer()->address();
    uint32_t a_out = out.buffer()->address();
    for (const auto& core : cores) {
        bool is_odd = sv.has_odd && ((core.y & 1u) != 0u);
        auto& ra = GetRuntimeArgs(program, is_odd ? sv.reader_id_odd : sv.reader_id, core);
        ra[0] = a_x;
        ra[1] = a_w;
        ra[2] = a_b;
        ra[3] = a_p;
        ra[4] = a_tv;
        auto& wa = GetRuntimeArgs(program, is_odd ? sv.writer_id_odd : sv.writer_id, core);
        wa[0] = a_out;
    }
}

// =========================================================================
// Op 4: Ct2DecQkvRope
// =========================================================================
static inline uint32_t float_to_bf16_pair(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    uint32_t rounding = 0x7fffu + ((u >> 16) & 1u);
    uint16_t b = static_cast<uint16_t>((u + rounding) >> 16);
    return (static_cast<uint32_t>(b) << 16) | static_cast<uint32_t>(b);
}

static inline MemoryConfig make_dec_head_sharded_mc(const CoreCoord& grid, uint32_t B_dec) {
    const uint32_t max_cores = grid.x * grid.y;
    const uint32_t num_cores = (B_dec <= max_cores) ? B_dec : max_cores;
    const uint32_t seqs_per_core = (B_dec + num_cores - 1u) / num_cores;
    auto cores = num_cores_to_corerangeset(num_cores, grid, true);
    return MemoryConfig(
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec(cores, {seqs_per_core * 32u, 128u}, ShardOrientation::ROW_MAJOR));
}

void Ct2DecQkvRopeDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.qkv.layout() == Layout::TILE && in.qkv.dtype() == DataType::BFLOAT16, "qkv TILE BF16");
    TT_FATAL(
        (in.sqn.layout() == Layout::TILE && in.skn.layout() == Layout::TILE) ||
        (in.sqn.layout() == Layout::ROW_MAJOR && in.skn.layout() == Layout::ROW_MAJOR),
        "sqn/skn must both be TILE (weights) or both be ROW_MAJOR (precomputed cos_q/sin_q)");
    TT_FATAL(in.cos_tbl.layout() == Layout::ROW_MAJOR && in.sin_tbl.layout() == Layout::ROW_MAJOR, "cos/sin RM");
    TT_FATAL(in.tm_one.layout() == Layout::TILE, "tm_one TILE");
    TT_FATAL(in.pos_dev.layout() == Layout::ROW_MAJOR && in.pos_dev.dtype() == DataType::INT32, "pos_dev RM INT32");
    TT_FATAL(attrs.B_dec > 0 && attrs.H <= 16 && attrs.KV <= 16, "invalid B_dec/H/KV");
}

Ct2DecQkvRopeDeviceOperation::spec_return_value_t Ct2DecQkvRopeDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    auto mc = make_dec_head_sharded_mc(in.qkv.device()->compute_with_storage_grid_size(), attrs.B_dec);
    TensorSpec spec_q(
        Shape({1, attrs.B_dec, attrs.H, 128}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mc));
    TensorSpec spec_kv(
        Shape({1, attrs.B_dec, attrs.KV, 128}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mc));
    return {spec_q, spec_kv, spec_kv};
}

Ct2DecQkvRopeDeviceOperation::tensor_return_value_t Ct2DecQkvRopeDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    auto [sq, sk, sv] = compute_output_specs(attrs, in);
    auto* dev = in.qkv.device();
    return {
        create_device_tensor(sq, dev),
        create_device_tensor(sk, dev),
        create_device_tensor(sv, dev)};
}

Ct2DecQkvRopeProgramFactory::cached_program_t Ct2DecQkvRopeProgramFactory::create(
    const Ct2DecQkvRopeParams& attrs,
    const Ct2DecQkvRopeInputs& in,
    std::tuple<Tensor, Tensor, Tensor>& outputs) {
    Program program = CreateProgram();
    const CoreCoord grid = in.qkv.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(attrs.B_dec, grid, true);
    const uint32_t tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    const tt::DataFormat df = tt::DataFormat::Float16_b;

    auto make_cb = [&](uint32_t idx, uint32_t n_tiles) {
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(n_tiles * tile_bytes, {{idx, df}}).set_page_size(idx, tile_bytes));
    };
    make_cb(tt::CBIndex::c_0, 4);   // cb_q_in
    make_cb(tt::CBIndex::c_1, 4);   // cb_k_in
    make_cb(tt::CBIndex::c_2, 4);   // cb_qn
    make_cb(tt::CBIndex::c_3, 4);   // cb_kn
    make_cb(tt::CBIndex::c_4, 4);   // cb_cos
    make_cb(tt::CBIndex::c_5, 4);   // cb_sin
    make_cb(tt::CBIndex::c_6, 1);   // cb_tm
    make_cb(tt::CBIndex::c_7, 1);   // cb_scaler
    make_cb(tt::CBIndex::c_8, 1);   // cb_eps
    make_cb(tt::CBIndex::c_9, 1);   // cb_scratch
    make_cb(tt::CBIndex::c_24, 1);  // cb_x2sum
    make_cb(tt::CBIndex::c_25, 1);  // cb_mean
    make_cb(tt::CBIndex::c_26, 1);  // cb_inv_rms
    make_cb(tt::CBIndex::c_27, 4);  // cb_tmp
    make_cb(tt::CBIndex::c_28, 4);  // cb_norm
    make_cb(tt::CBIndex::c_29, 4);  // cb_rot
    make_cb(tt::CBIndex::c_30, 4);  // cb_cos_im
    make_cb(tt::CBIndex::c_31, 4);  // cb_sin_im

    auto cb_out_q = CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(4 * tile_bytes, {{tt::CBIndex::c_16, df}})
            .set_page_size(tt::CBIndex::c_16, tile_bytes)
            .set_globally_allocated_address(*std::get<0>(outputs).buffer()));
    auto cb_out_k = CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(4 * tile_bytes, {{tt::CBIndex::c_17, df}})
            .set_page_size(tt::CBIndex::c_17, tile_bytes)
            .set_globally_allocated_address(*std::get<1>(outputs).buffer()));
    auto cb_out_v = CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(4 * tile_bytes, {{tt::CBIndex::c_18, df}})
            .set_page_size(tt::CBIndex::c_18, tile_bytes)
            .set_globally_allocated_address(*std::get<2>(outputs).buffer()));

    const uint32_t wt_qkv = (attrs.H + 2 * attrs.KV) * 4;
    const uint32_t pos_page_bytes = in.pos_dev.buffer()->page_size();
    const uint32_t cos_page_bytes = in.cos_tbl.buffer()->page_size();
    const uint32_t eps_pair = float_to_bf16_pair(attrs.eps);
    const uint32_t scaler_pair = float_to_bf16_pair(1.0f / 128.0f);

    std::vector<uint32_t> reader_ct = {attrs.H, attrs.KV, wt_qkv, pos_page_bytes, cos_page_bytes, eps_pair, scaler_pair};
    TensorAccessorArgs(in.qkv.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.sqn.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.skn.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.cos_tbl.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.sin_tbl.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.tm_one.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.pos_dev.buffer()).append_to(reader_ct);

    std::vector<uint32_t> compute_ct = {1u};  // DO_ROPE = 1

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto reader_id = CreateKernel(program, kdir + "reader_dec_qkv_rope.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_dec_qkv_rope.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct});

    auto cores = corerange_to_cores(all_cores, attrs.B_dec, true);
    for (uint32_t b = 0; b < attrs.B_dec; ++b) {
        SetRuntimeArgs(
            program,
            reader_id,
            cores[b],
            {in.qkv.buffer()->address(),
             in.sqn.buffer()->address(),
             in.skn.buffer()->address(),
             in.cos_tbl.buffer()->address(),
             in.sin_tbl.buffer()->address(),
             in.tm_one.buffer()->address(),
             in.pos_dev.buffer()->address(),
             b});
    }

    return cached_program_t{std::move(program), {reader_id, compute_id, cb_out_q, cb_out_k, cb_out_v, attrs.B_dec}};
}

void Ct2DecQkvRopeProgramFactory::override_runtime_arguments(
    cached_program_t& cached,
    const Ct2DecQkvRopeParams&,
    const Ct2DecQkvRopeInputs& in,
    std::tuple<Tensor, Tensor, Tensor>& outputs) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.qkv.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.B_dec, grid, true);
    auto cores = corerange_to_cores(all_cores, sv.B_dec, true);
    uint32_t a0 = in.qkv.buffer()->address();
    uint32_t a1 = in.sqn.buffer()->address();
    uint32_t a2 = in.skn.buffer()->address();
    uint32_t a3 = in.cos_tbl.buffer()->address();
    uint32_t a4 = in.sin_tbl.buffer()->address();
    uint32_t a5 = in.tm_one.buffer()->address();
    uint32_t a6 = in.pos_dev.buffer()->address();
    for (uint32_t b = 0; b < sv.B_dec; ++b) {
        auto& ra = GetRuntimeArgs(program, sv.reader_id, cores[b]);
        ra[0] = a0;
        ra[1] = a1;
        ra[2] = a2;
        ra[3] = a3;
        ra[4] = a4;
        ra[5] = a5;
        ra[6] = a6;
    }
    UpdateDynamicCircularBufferAddress(program, sv.cb_out_q, *std::get<0>(outputs).buffer());
    UpdateDynamicCircularBufferAddress(program, sv.cb_out_k, *std::get<1>(outputs).buffer());
    UpdateDynamicCircularBufferAddress(program, sv.cb_out_v, *std::get<2>(outputs).buffer());
}

// =========================================================================
// Op 5: Ct2DecQNorm
// =========================================================================
void Ct2DecQNormDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.cq.layout() == Layout::TILE && in.cq.dtype() == DataType::BFLOAT16, "cq TILE BF16");
    TT_FATAL(in.cqn.layout() == Layout::TILE, "cqn TILE");
    TT_FATAL(attrs.B_dec > 0 && attrs.H <= 16, "invalid B_dec/H");
}

TensorSpec Ct2DecQNormDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    auto mc = make_dec_head_sharded_mc(in.cq.device()->compute_with_storage_grid_size(), attrs.B_dec);
    return TensorSpec(
        Shape({1, attrs.B_dec, attrs.H, 128}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mc));
}

Tensor Ct2DecQNormDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.cq.device());
}

Ct2DecQNormProgramFactory::cached_program_t Ct2DecQNormProgramFactory::create(
    const Ct2DecQNormParams& attrs, const Ct2DecQNormInputs& in, Tensor& out) {
    Program program = CreateProgram();
    const CoreCoord grid = in.cq.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(attrs.B_dec, grid, true);
    const uint32_t tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    const tt::DataFormat df = tt::DataFormat::Float16_b;

    auto make_cb = [&](uint32_t idx, uint32_t n_tiles) {
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(n_tiles * tile_bytes, {{idx, df}}).set_page_size(idx, tile_bytes));
    };
    make_cb(tt::CBIndex::c_0, 4);   // cb_q_in
    make_cb(tt::CBIndex::c_2, 4);   // cb_qn
    make_cb(tt::CBIndex::c_7, 1);   // cb_scaler
    make_cb(tt::CBIndex::c_8, 1);   // cb_eps
    make_cb(tt::CBIndex::c_24, 1);  // cb_x2sum
    make_cb(tt::CBIndex::c_25, 1);  // cb_mean
    make_cb(tt::CBIndex::c_26, 1);  // cb_inv_rms
    make_cb(tt::CBIndex::c_27, 4);  // cb_tmp

    auto cb_out_q = CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(4 * tile_bytes, {{tt::CBIndex::c_16, df}})
            .set_page_size(tt::CBIndex::c_16, tile_bytes)
            .set_globally_allocated_address(*out.buffer()));

    const uint32_t wt_q = attrs.H * 4;
    const uint32_t eps_pair = float_to_bf16_pair(attrs.eps);
    const uint32_t scaler_pair = float_to_bf16_pair(1.0f / 128.0f);

    std::vector<uint32_t> reader_ct = {attrs.H, wt_q, eps_pair, scaler_pair};
    TensorAccessorArgs(in.cq.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.cqn.buffer()).append_to(reader_ct);

    std::vector<uint32_t> compute_ct = {0u};  // DO_ROPE = 0

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto reader_id = CreateKernel(program, kdir + "reader_dec_q_norm.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_dec_qkv_rope.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct});

    auto cores = corerange_to_cores(all_cores, attrs.B_dec, true);
    for (uint32_t b = 0; b < attrs.B_dec; ++b) {
        SetRuntimeArgs(program, reader_id, cores[b], {in.cq.buffer()->address(), in.cqn.buffer()->address(), b});
    }

    return cached_program_t{std::move(program), {reader_id, compute_id, cb_out_q, attrs.B_dec}};
}

void Ct2DecQNormProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2DecQNormParams&, const Ct2DecQNormInputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.cq.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.B_dec, grid, true);
    auto cores = corerange_to_cores(all_cores, sv.B_dec, true);
    uint32_t a0 = in.cq.buffer()->address();
    uint32_t a1 = in.cqn.buffer()->address();
    for (uint32_t b = 0; b < sv.B_dec; ++b) {
        auto& ra = GetRuntimeArgs(program, sv.reader_id, cores[b]);
        ra[0] = a0;
        ra[1] = a1;
    }
    UpdateDynamicCircularBufferAddress(program, sv.cb_out_q, *out.buffer());
}

// =========================================================================
// Op 6: Ct2DecConcatHeads
// =========================================================================
void Ct2DecConcatHeadsDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.o_in.layout() == Layout::TILE && in.o_in.dtype() == DataType::BFLOAT16, "o_in TILE BF16");
    TT_FATAL(attrs.B_dec > 0 && attrs.H <= 16, "invalid B_dec/H");
}

TensorSpec Ct2DecConcatHeadsDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t&) {
    uint32_t b_pad = ((attrs.B_dec + 31) / 32) * 32;
    return TensorSpec(
        Shape({1, 1, b_pad, attrs.H * 128}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig(BufferType::L1)));
}

Tensor Ct2DecConcatHeadsDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.o_in.device());
}

Ct2DecConcatHeadsProgramFactory::cached_program_t Ct2DecConcatHeadsProgramFactory::create(
    const Ct2DecConcatHeadsParams& attrs, const Ct2DecConcatHeadsInputs& in, Tensor& out) {
    Program program = CreateProgram();
    const CoreCoord grid = in.o_in.device()->compute_with_storage_grid_size();
    const uint32_t b_pad = ((attrs.B_dec + 31) / 32) * 32;
    const uint32_t wt_out = attrs.H * 4;
    const uint32_t total_tiles = (b_pad / 32) * wt_out;
    auto [num_cores, all_cores, cg1, cg2, ug1, ug2] = split_work_to_cores(grid, total_tiles, true);

    const uint32_t tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(2 * tile_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_0, tile_bytes));

    std::vector<uint32_t> ct = {attrs.B_dec, wt_out};
    TensorAccessorArgs(in.o_in.buffer()).append_to(ct);
    TensorAccessorArgs(out.buffer()).append_to(ct);

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto reader_id = CreateKernel(program, kdir + "dec_concat_heads.cpp", all_cores, ReaderDataMovementConfig(ct));

    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t u = 0;
    for (const auto& core : cores) {
        uint32_t cnt = cg1.contains(core) ? ug1 : ug2;
        SetRuntimeArgs(program, reader_id, core, {in.o_in.buffer()->address(), out.buffer()->address(), u, cnt});
        u += cnt;
    }

    return cached_program_t{std::move(program), {reader_id, num_cores}};
}

void Ct2DecConcatHeadsProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2DecConcatHeadsParams&, const Ct2DecConcatHeadsInputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.o_in.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t a_in = in.o_in.buffer()->address();
    uint32_t a_out = out.buffer()->address();
    for (const auto& core : cores) {
        auto& ra = GetRuntimeArgs(program, sv.reader_id, core);
        ra[0] = a_in;
        ra[1] = a_out;
    }
}

// =========================================================================
// Op 7: Ct2ActMul
// =========================================================================
void Ct2ActMulDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.a.layout() == Layout::TILE && in.b.layout() == Layout::TILE, "a/b TILE");
    TT_FATAL(in.a.dtype() == in.b.dtype(), "a/b dtype mismatch");
    TT_FATAL(in.a.dtype() == DataType::BFLOAT16 || in.a.dtype() == DataType::BFLOAT8_B, "a/b BF16 or BFP8");
    TT_FATAL(in.a.padded_shape() == in.b.padded_shape(), "a/b shape mismatch");
    TT_FATAL(attrs.mode <= 9, "mode must be 0..9");
    if (attrs.mode >= 4) {
        TT_FATAL((in.a.padded_shape()[-1] / TILE_WIDTH) % 2 == 0, "split mode requires even width in tiles");
    }
}

TensorSpec Ct2ActMulDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    auto out_shape = in.a.logical_shape();
    if (attrs.mode >= 4) {
        out_shape[-1] = out_shape[-1] / 2;
    }
    const DataType out_dt = (attrs.mode == 9) ? DataType::BFLOAT16 : in.a.dtype();
    return TensorSpec(
        out_shape,
        TensorLayout(out_dt, PageConfig(Layout::TILE), MemoryConfig(BufferType::L1)));
}

Tensor Ct2ActMulDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.a.device());
}

Ct2ActMulProgramFactory::cached_program_t Ct2ActMulProgramFactory::create(
    const Ct2ActMulParams& attrs, const Ct2ActMulInputs& in, Tensor& out) {
    Program program = CreateProgram();
    const CoreCoord grid = in.a.device()->compute_with_storage_grid_size();
    const uint32_t split_mode = (attrs.mode >= 4) ? 1u : 0u;
    const uint32_t wt_half = out.padded_shape()[-1] / TILE_WIDTH;
    const uint32_t total_tiles = out.physical_volume() / TILE_HW;
    auto [num_cores, all_cores, cg1, cg2, ug1, ug2] = split_work_to_cores(grid, total_tiles, true);

    const tt::DataFormat df = (in.a.dtype() == DataType::BFLOAT8_B) ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const tt::DataFormat out_df = (out.dtype() == DataType::BFLOAT8_B) ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t tile_bytes = tt::tile_size(df);
    const uint32_t out_tile_bytes = tt::tile_size(out_df);
    auto make_cb = [&](uint32_t idx, uint32_t n_tiles, tt::DataFormat c_df, uint32_t c_bytes) {
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(n_tiles * c_bytes, {{idx, c_df}}).set_page_size(idx, c_bytes));
    };
    make_cb(tt::CBIndex::c_0, 16, df, tile_bytes);
    make_cb(tt::CBIndex::c_1, 16, df, tile_bytes);
    make_cb(tt::CBIndex::c_16, 16, out_df, out_tile_bytes);

    std::vector<uint32_t> reader_ct = {tile_bytes, split_mode, wt_half};
    TensorAccessorArgs(in.a.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {out_tile_bytes, tile_bytes, split_mode, wt_half};
    TensorAccessorArgs(out.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.b.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {attrs.mode};

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto [reader_id, writer_id, reader_id_odd, writer_id_odd, has_odd] = ct2_create_dedicated_rw(
        program, kdir + "reader_act_mul.cpp", kdir + "writer_act_mul.cpp", all_cores, reader_ct, writer_ct);
    const bool use_hifi2 = (attrs.mode == 2 || attrs.mode == 4 || attrs.mode == 7);
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_act_mul.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = use_hifi2 ? MathFidelity::HiFi2 : MathFidelity::LoFi,
            .fp32_dest_acc_en = false,
            .math_approx_mode = (attrs.mode >= 2 && attrs.mode != 6),
            .compile_args = compute_ct});

    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t u = 0;
    for (const auto& core : cores) {
        uint32_t cnt = cg1.contains(core) ? ug1 : ug2;
        bool is_odd = has_odd && ((core.y & 1u) != 0u);
        SetRuntimeArgs(program, is_odd ? reader_id_odd : reader_id, core, {in.a.buffer()->address(), u, cnt});
        SetRuntimeArgs(program, compute_id, core, {cnt});
        SetRuntimeArgs(program, is_odd ? writer_id_odd : writer_id, core, {out.buffer()->address(), in.b.buffer()->address(), u, cnt});
        u += cnt;
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, reader_id_odd, writer_id_odd, has_odd, compute_id, num_cores}};
}

void Ct2ActMulProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2ActMulParams&, const Ct2ActMulInputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.a.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t a_a = in.a.buffer()->address();
    uint32_t a_b = in.b.buffer()->address();
    uint32_t a_out = out.buffer()->address();
    for (const auto& core : cores) {
        bool is_odd = sv.has_odd && ((core.y & 1u) != 0u);
        auto& ra = GetRuntimeArgs(program, is_odd ? sv.reader_id_odd : sv.reader_id, core);
        ra[0] = a_a;
        auto& wa = GetRuntimeArgs(program, is_odd ? sv.writer_id_odd : sv.writer_id, core);
        wa[0] = a_out;
        wa[1] = a_b;
    }
}

// =========================================================================
// Op 8: Ct2TileArgmax
// =========================================================================
void Ct2TileArgmaxDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.logits.layout() == Layout::TILE && in.logits.dtype() == DataType::BFLOAT16, "logits TILE BF16");
    TT_FATAL(attrs.B_dec > 0 && attrs.V > 0, "invalid B_dec/V");
    if (attrs.update_state) {
        TT_FATAL(in.pos_dev.has_value() && in.cpos_dev.has_value(), "update_state requires pos_dev and cpos_dev");
        TT_FATAL(in.logits.is_sharded(), "update_state requires sharded logits");
    }
}

TensorSpec Ct2TileArgmaxDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t&) {
    uint32_t b_pad = ((attrs.B_dec + 31) / 32) * 32;
    return TensorSpec(
        Shape({1, b_pad}),
        TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig(BufferType::L1)));
}

Tensor Ct2TileArgmaxDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.logits.device());
}

Ct2TileArgmaxProgramFactory::cached_program_t Ct2TileArgmaxProgramFactory::create(
    const Ct2TileArgmaxParams& attrs, const Ct2TileArgmaxInputs& in, Tensor& out) {
    Program program = CreateProgram();
    const CoreCoord grid = in.logits.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(attrs.B_dec, grid, true);
    const uint32_t b_pad = ((attrs.B_dec + 31) / 32) * 32;
    const uint32_t wt = in.logits.padded_shape()[-1] / TILE_WIDTH;
    const uint32_t out_page_bytes = out.buffer()->page_size();
    const uint32_t tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);

    auto make_cb = [&](uint32_t idx) {
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(tile_bytes, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tile_bytes));
    };
    make_cb(tt::CBIndex::c_0);  // BRISC ping-pong + staging
    make_cb(tt::CBIndex::c_1);  // NCRISC -> BRISC handoff
    make_cb(tt::CBIndex::c_2);  // NCRISC ping-pong

    std::vector<uint32_t> reader_ct = {attrs.V, wt};
    TensorAccessorArgs(in.logits.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {attrs.B_dec, b_pad, attrs.V, wt, out_page_bytes};
    TensorAccessorArgs(in.logits.buffer()).append_to(writer_ct);
    TensorAccessorArgs(out.buffer()).append_to(writer_ct);

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto reader_id = CreateKernel(program, kdir + "tile_argmax_hi.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, kdir + "tile_argmax.cpp", all_cores, WriterDataMovementConfig(writer_ct));

    auto cores = corerange_to_cores(all_cores, attrs.B_dec, true);
    for (uint32_t b = 0; b < attrs.B_dec; ++b) {
        SetRuntimeArgs(program, reader_id, cores[b], {in.logits.buffer()->address(), b});
        SetRuntimeArgs(program, writer_id, cores[b], {in.logits.buffer()->address(), out.buffer()->address(), b});
    }
    return cached_program_t{std::move(program), {reader_id, writer_id, attrs.B_dec}};
}

void Ct2TileArgmaxProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2TileArgmaxParams&, const Ct2TileArgmaxInputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.logits.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.B_dec, grid, true);
    auto cores = corerange_to_cores(all_cores, sv.B_dec, true);
    uint32_t a_in = in.logits.buffer()->address();
    uint32_t a_out = out.buffer()->address();
    for (uint32_t b = 0; b < sv.B_dec; ++b) {
        auto& ra = GetRuntimeArgs(program, sv.reader_id, cores[b]);
        ra[0] = a_in;
        auto& wa = GetRuntimeArgs(program, sv.writer_id, cores[b]);
        wa[0] = a_in;
        wa[1] = a_out;
    }
}

Ct2TileArgmaxShardedProgramFactory::cached_program_t Ct2TileArgmaxShardedProgramFactory::create(
    const Ct2TileArgmaxParams& attrs, const Ct2TileArgmaxInputs& in, Tensor& out) {
    Program program = CreateProgram();
    auto* device = in.logits.device();
    const auto& shard_spec = in.logits.shard_spec().value();
    const CoreRangeSet& all_cores = shard_spec.grid;
    const bool row_major = (shard_spec.orientation == ShardOrientation::ROW_MAJOR);
    auto cores = corerange_to_cores(all_cores, std::nullopt, row_major);
    const uint32_t num_cores = static_cast<uint32_t>(cores.size());
    const uint32_t shard_wt = shard_spec.shape[1] / TILE_WIDTH;
    const uint32_t wt_valid = (attrs.V + TILE_WIDTH - 1) / TILE_WIDTH;
    const uint32_t b_pad = ((attrs.B_dec + 31) / 32) * 32;
    const uint32_t out_page_bytes = out.buffer()->page_size();

    // Split [0..B_dec) into 10 16-byte-aligned chunks across 5 CPUs (BRISC, NCRISC, TRISC0, TRISC1, TRISC2)
    // and 10 parallel reducer cores[0..9]!
    const uint32_t q = (((attrs.B_dec + 9u) / 10u) + 3u) & ~3u;
    uint32_t bs[10], be[10];
    for (uint32_t k = 0; k < 10u; ++k) {
        bs[k] = std::min(attrs.B_dec, k * q);
        be[k] = (k == 9u) ? attrs.B_dec : std::min(attrs.B_dec, (k + 1u) * q);
    }

    const uint32_t sem_id = CreateSemaphore(program, all_cores, 0);

    const uint32_t local_bytes = 4096u;
    const uint32_t reduce_bytes = num_cores * 512u;
    const uint32_t t0_bytes = 2u * 512u;
    const uint32_t t12_bytes = 4u * 512u;
    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(local_bytes, {{tt::CBIndex::c_0, tt::DataFormat::UInt32}})
            .set_page_size(tt::CBIndex::c_0, local_bytes));
    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(reduce_bytes, {{tt::CBIndex::c_1, tt::DataFormat::UInt32}})
            .set_page_size(tt::CBIndex::c_1, reduce_bytes));
    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(local_bytes, {{tt::CBIndex::c_2, tt::DataFormat::UInt32}})
            .set_page_size(tt::CBIndex::c_2, local_bytes));
    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(t0_bytes, {{tt::CBIndex::c_3, tt::DataFormat::UInt32}})
            .set_page_size(tt::CBIndex::c_3, t0_bytes));
    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(t12_bytes, {{tt::CBIndex::c_4, tt::DataFormat::UInt32}})
            .set_page_size(tt::CBIndex::c_4, t12_bytes));

    std::vector<uint32_t> packed_coords(num_cores);
    for (uint32_t c = 0; c < num_cores; ++c) {
        CoreCoord pc = device->worker_core_from_logical_core(cores[c]);
        packed_coords[c] = (static_cast<uint32_t>(pc.x) << 8) | (static_cast<uint32_t>(pc.y) & 0xffu);
    }
    uint32_t rcid[10];
    CoreCoord rp[10];
    for (uint32_t k = 0; k < 10u; ++k) {
        rcid[k] = std::min(k, num_cores - 1u);
        rp[k] = device->worker_core_from_logical_core(cores[rcid[k]]);
    }

    const uint32_t update_state = attrs.update_state ? 1u : 0u;
    const uint32_t pos_page_bytes = attrs.update_state ? in.pos_dev->buffer()->page_size() : 0u;

    // BRISC (IS_HI=0): scans chunks 0,1 + relays TRISC0 chunks 4,5 -> reducers 0,1,4,5
    std::vector<uint32_t> writer_ct = {
        0u, attrs.B_dec, b_pad, attrs.V, shard_wt, num_cores, out_page_bytes, sem_id,
        static_cast<uint32_t>(rp[0].x), static_cast<uint32_t>(rp[0].y),
        static_cast<uint32_t>(rp[1].x), static_cast<uint32_t>(rp[1].y),
        static_cast<uint32_t>(rp[4].x), static_cast<uint32_t>(rp[4].y),
        static_cast<uint32_t>(rp[5].x), static_cast<uint32_t>(rp[5].y),
        static_cast<uint32_t>(rp[0].x), static_cast<uint32_t>(rp[0].y),
        static_cast<uint32_t>(rp[0].x), static_cast<uint32_t>(rp[0].y),
        rcid[0], rcid[1], rcid[4], rcid[5], 0xffffffffu, 0xffffffffu,
        bs[0], be[0], bs[1], be[1], bs[4], be[4], bs[5], be[5], 0u, 0u, 0u, 0u,
        update_state, attrs.eos_id, attrs.max_pos, pos_page_bytes};
    TensorAccessorArgs(out.buffer()).append_to(writer_ct);
    if (attrs.update_state) {
        TensorAccessorArgs(in.pos_dev->buffer()).append_to(writer_ct);
        TensorAccessorArgs(in.cpos_dev->buffer()).append_to(writer_ct);
    }

    // NCRISC (IS_HI=1): scans chunks 2,3 + relays TRISC1/2 chunks 6,7,8,9 -> reducers 2,3,6,7,8,9
    std::vector<uint32_t> reader_ct = {
        1u, attrs.B_dec, b_pad, attrs.V, shard_wt, num_cores, out_page_bytes, sem_id,
        static_cast<uint32_t>(rp[2].x), static_cast<uint32_t>(rp[2].y),
        static_cast<uint32_t>(rp[3].x), static_cast<uint32_t>(rp[3].y),
        static_cast<uint32_t>(rp[6].x), static_cast<uint32_t>(rp[6].y),
        static_cast<uint32_t>(rp[7].x), static_cast<uint32_t>(rp[7].y),
        static_cast<uint32_t>(rp[8].x), static_cast<uint32_t>(rp[8].y),
        static_cast<uint32_t>(rp[9].x), static_cast<uint32_t>(rp[9].y),
        rcid[2], rcid[3], rcid[6], rcid[7], rcid[8], rcid[9],
        bs[2], be[2], bs[3], be[3], bs[6], be[6], bs[7], be[7], bs[8], be[8], bs[9], be[9],
        update_state, attrs.eos_id, attrs.max_pos, pos_page_bytes};
    TensorAccessorArgs(out.buffer()).append_to(reader_ct);
    if (attrs.update_state) {
        TensorAccessorArgs(in.pos_dev->buffer()).append_to(reader_ct);
        TensorAccessorArgs(in.cpos_dev->buffer()).append_to(reader_ct);
    }

    std::vector<uint32_t> compute_ct = {
        attrs.V, shard_wt,
        bs[4], be[4], bs[5], be[5], bs[6], be[6], bs[7], be[7], bs[8], be[8], bs[9], be[9]};

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto reader_id =
        CreateKernel(program, kdir + "tile_argmax_sharded.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id =
        CreateKernel(program, kdir + "tile_argmax_sharded.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    auto compute_id =
        CreateKernel(program, kdir + "tile_argmax_trisc.cpp", all_cores, ComputeConfig{.compile_args = compute_ct});

    const uint32_t a_in = in.logits.buffer()->address();
    const uint32_t a_out = out.buffer()->address();
    const uint32_t a_pos = attrs.update_state ? in.pos_dev->buffer()->address() : 0u;
    const uint32_t a_cpos = attrs.update_state ? in.cpos_dev->buffer()->address() : 0u;
    for (uint32_t c = 0; c < num_cores; ++c) {
        uint32_t tc_start = c * shard_wt;
        uint32_t valid_wt = (tc_start < wt_valid) ? std::min(shard_wt, wt_valid - tc_start) : 0u;
        std::vector<uint32_t> w_rta = {a_in, a_out, c, valid_wt, a_pos, a_cpos};
        std::vector<uint32_t> r_rta = {a_in, a_out, c, valid_wt, a_pos, a_cpos};
        if (c == 0u || c == 1u || c == 4u || c == 5u) {
            w_rta.insert(w_rta.end(), packed_coords.begin(), packed_coords.end());
        }
        if (c == 2u || c == 3u || (c >= 6u && c <= 9u)) {
            r_rta.insert(r_rta.end(), packed_coords.begin(), packed_coords.end());
        }
        SetRuntimeArgs(program, reader_id, cores[c], r_rta);
        SetRuntimeArgs(program, writer_id, cores[c], w_rta);
        SetRuntimeArgs(program, compute_id, cores[c], {a_in, c, valid_wt});
    }
    return cached_program_t{std::move(program), {reader_id, writer_id, compute_id, std::move(cores)}};
}

void Ct2TileArgmaxShardedProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2TileArgmaxParams& attrs, const Ct2TileArgmaxInputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const uint32_t a_in = in.logits.buffer()->address();
    const uint32_t a_out = out.buffer()->address();
    const uint32_t a_pos = attrs.update_state ? in.pos_dev->buffer()->address() : 0u;
    const uint32_t a_cpos = attrs.update_state ? in.cpos_dev->buffer()->address() : 0u;
    for (const auto& core : sv.cores) {
        auto& ra = GetRuntimeArgs(program, sv.reader_id, core);
        ra[0] = a_in;
        ra[1] = a_out;
        ra[4] = a_pos;
        ra[5] = a_cpos;
        auto& wa = GetRuntimeArgs(program, sv.writer_id, core);
        wa[0] = a_in;
        wa[1] = a_out;
        wa[4] = a_pos;
        wa[5] = a_cpos;
        auto& ca = GetRuntimeArgs(program, sv.compute_id, core);
        ca[0] = a_in;
    }
}

// =========================================================================
// Op 9: Ct2AddRmsNorm
// =========================================================================
void Ct2AddRmsNormDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t&, const tensor_args_t& in) {
    TT_FATAL(in.x.layout() == Layout::TILE && in.res.layout() == Layout::TILE, "x/res TILE");
    TT_FATAL(in.w.layout() == Layout::TILE || in.w.layout() == Layout::ROW_MAJOR, "w TILE or RM");
    TT_FATAL(
        in.x.dtype() == DataType::BFLOAT16 &&
            (in.res.dtype() == DataType::BFLOAT16 || in.res.dtype() == DataType::BFLOAT8_B),
        "x BF16, res BF16 or BFP8");
    TT_FATAL(in.x.padded_shape() == in.res.padded_shape(), "x/res shape mismatch");
}

TensorSpec Ct2AddRmsNormDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return TensorSpec(
        in.x.logical_shape(),
        TensorLayout(
            attrs.out_bfp8 ? DataType::BFLOAT8_B : DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig(BufferType::L1)));
}

Tensor Ct2AddRmsNormDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.x.device());
}

Ct2AddRmsNormProgramFactory::cached_program_t Ct2AddRmsNormProgramFactory::create(
    const Ct2AddRmsNormParams& attrs, const Ct2AddRmsNormInputs& in, Tensor& out) {
    Program program = CreateProgram();
    const CoreCoord grid = in.x.device()->compute_with_storage_grid_size();
    const uint32_t wt = in.x.padded_shape()[-1] / TILE_WIDTH;
    const uint32_t ht = (in.x.physical_volume() / TILE_HW) / wt;
    auto [num_cores, all_cores, cg1, cg2, ug1, ug2] = split_work_to_cores(grid, ht, true);

    const uint32_t tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    const tt::DataFormat df = tt::DataFormat::Float16_b;
    const uint32_t res_bfp8 = (in.res.dtype() == DataType::BFLOAT8_B) ? 1u : 0u;
    const tt::DataFormat res_df = res_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t res_tile_bytes = tt::tile_size(res_df);
    const tt::DataFormat h_df = attrs.out_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t h_tile_bytes = tt::tile_size(h_df);
    const uint32_t w_is_rm = (in.w.layout() == Layout::ROW_MAJOR) ? 1u : 0u;
    const uint32_t w_page_bytes = w_is_rm ? in.w.buffer()->page_size() : tile_bytes;
    auto make_cb = [&](uint32_t idx, uint32_t n_tiles) {
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(n_tiles * tile_bytes, {{idx, df}}).set_page_size(idx, tile_bytes));
    };
    make_cb(tt::CBIndex::c_0, wt);
    CreateCircularBuffer(
        program, all_cores, CircularBufferConfig(wt * res_tile_bytes, {{tt::CBIndex::c_1, res_df}}).set_page_size(tt::CBIndex::c_1, res_tile_bytes));
    make_cb(tt::CBIndex::c_2, wt);
    make_cb(tt::CBIndex::c_3, 1);
    if (w_is_rm != 0u) {
        const uint32_t w_rm_aligned = ((w_page_bytes + 63u) / 64u) * 64u;
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(w_rm_aligned, {{tt::CBIndex::c_4, tt::DataFormat::UInt32}}).set_page_size(tt::CBIndex::c_4, w_rm_aligned));
    }
    make_cb(tt::CBIndex::c_16, 1);
    CreateCircularBuffer(
        program, all_cores, CircularBufferConfig(2u * wt * h_tile_bytes, {{tt::CBIndex::c_17, h_df}}).set_page_size(tt::CBIndex::c_17, h_tile_bytes));
    make_cb(tt::CBIndex::c_24, wt);
    make_cb(tt::CBIndex::c_25, 1);
    make_cb(tt::CBIndex::c_27, 1);
    make_cb(tt::CBIndex::c_28, wt);

    const uint32_t one_pair = 0x3f803f80u;
    uint32_t inv_d_bits = 0, eps_bits = 0;
    float inv_d_f = 1.0f / static_cast<float>(wt * TILE_WIDTH);
    float eps_f = attrs.eps;
    std::memcpy(&inv_d_bits, &inv_d_f, sizeof(uint32_t));
    std::memcpy(&eps_bits, &eps_f, sizeof(uint32_t));

    std::vector<uint32_t> reader_ct = {wt, one_pair, w_is_rm, w_page_bytes};
    TensorAccessorArgs(in.x.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.w.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {wt, h_tile_bytes, res_tile_bytes};
    TensorAccessorArgs(in.x.buffer()).append_to(writer_ct);
    TensorAccessorArgs(out.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.res.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {wt, inv_d_bits, eps_bits, attrs.out_bfp8 ? 1u : 0u, res_bfp8};

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto [reader_id, writer_id, reader_id_odd, writer_id_odd, has_odd] = ct2_create_dedicated_rw(
        program, kdir + "reader_add_rmsnorm.cpp", kdir + "writer_add_rmsnorm.cpp", all_cores, reader_ct, writer_ct);
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_add_rmsnorm.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct});

    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t u = 0;
    for (const auto& core : cores) {
        uint32_t cnt = cg1.contains(core) ? ug1 : ug2;
        bool is_odd = has_odd && ((core.y & 1u) != 0u);
        SetRuntimeArgs(
            program, is_odd ? reader_id_odd : reader_id, core, {in.x.buffer()->address(), in.w.buffer()->address(), u, cnt});
        SetRuntimeArgs(program, compute_id, core, {cnt});
        SetRuntimeArgs(
            program, is_odd ? writer_id_odd : writer_id, core, {in.x.buffer()->address(), out.buffer()->address(), in.res.buffer()->address(), u, cnt});
        u += cnt;
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, reader_id_odd, writer_id_odd, has_odd, compute_id, num_cores}};
}

void Ct2AddRmsNormProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2AddRmsNormParams&, const Ct2AddRmsNormInputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.x.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t ax = in.x.buffer()->address();
    uint32_t ar = in.res.buffer()->address();
    uint32_t aw = in.w.buffer()->address();
    uint32_t ao = out.buffer()->address();
    for (const auto& core : cores) {
        bool is_odd = sv.has_odd && ((core.y & 1u) != 0u);
        auto& ra = GetRuntimeArgs(program, is_odd ? sv.reader_id_odd : sv.reader_id, core);
        ra[0] = ax;
        ra[1] = aw;
        auto& wa = GetRuntimeArgs(program, is_odd ? sv.writer_id_odd : sv.writer_id, core);
        wa[0] = ax;
        wa[1] = ao;
        wa[2] = ar;
    }
}

// =========================================================================
// Op 10: Ct2EncQkvRope
// =========================================================================
void Ct2EncQkvRopeDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(
        in.qkv.layout() == Layout::TILE &&
            (in.qkv.dtype() == DataType::BFLOAT16 || in.qkv.dtype() == DataType::BFLOAT8_B),
        "qkv TILE BF16 or BFP8");
    TT_FATAL(attrs.Tp % TILE_HEIGHT == 0 && attrs.B > 0 && attrs.H > 0, "invalid B/Tp/H");
}

Ct2EncQkvRopeDeviceOperation::spec_return_value_t Ct2EncQkvRopeDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t&) {
    TensorSpec spec(
        Shape({attrs.B, attrs.H, attrs.Tp, 96}),
        TensorLayout(
            attrs.out_bfp8 ? DataType::BFLOAT8_B : DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig(BufferType::L1)));
    if (attrs.skip_v) {
        TensorSpec dummy_v(
            Shape({1, 1, 32, 32}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig(BufferType::DRAM)));
        return {spec, spec, dummy_v};
    }
    return {spec, spec, spec};
}

Ct2EncQkvRopeDeviceOperation::tensor_return_value_t Ct2EncQkvRopeDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    auto [sq, sk, sv] = compute_output_specs(attrs, in);
    auto* dev = in.qkv.device();
    return {create_device_tensor(sq, dev), create_device_tensor(sk, dev), create_device_tensor(sv, dev)};
}

Ct2EncQkvRopeProgramFactory::cached_program_t Ct2EncQkvRopeProgramFactory::create(
    const Ct2EncQkvRopeParams& attrs,
    const Ct2EncQkvRopeInputs& in,
    std::tuple<Tensor, Tensor, Tensor>& outputs) {
    Program program = CreateProgram();
    const CoreCoord grid = in.qkv.device()->compute_with_storage_grid_size();
    const uint32_t tt = attrs.Tp / TILE_HEIGHT;
    const uint32_t total_units = attrs.B * attrs.H * tt;
    auto [num_cores, all_cores, cg1, cg2, ug1, ug2] = split_work_to_cores(grid, total_units, true);

    const uint32_t tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    const tt::DataFormat df = tt::DataFormat::Float16_b;
    const tt::DataFormat qkv_df = tt::tt_metal::datatype_to_dataformat_converter(in.qkv.dtype());
    const uint32_t qkv_tile_bytes = tt::tile_size(qkv_df);
    const uint32_t qkv_is_bfp8 = (in.qkv.dtype() == DataType::BFLOAT8_B) ? 1u : 0u;
    const tt::DataFormat out_df = attrs.out_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t out_tile_bytes = tt::tile_size(out_df);
    auto make_cb = [&](uint32_t idx, uint32_t n_tiles) {
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(n_tiles * tile_bytes, {{idx, df}}).set_page_size(idx, tile_bytes));
    };
    auto make_qkv_cb = [&](uint32_t idx, uint32_t n_tiles) {
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(n_tiles * qkv_tile_bytes, {{idx, qkv_df}}).set_page_size(idx, qkv_tile_bytes));
    };
    auto make_out_cb = [&](uint32_t idx, uint32_t n_tiles) {
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(n_tiles * out_tile_bytes, {{idx, out_df}}).set_page_size(idx, out_tile_bytes));
    };
    const uint32_t bh = attrs.B * attrs.H;
    const uint32_t max_n_tt = std::min(tt, (ug1 / bh) + 2);
    const uint32_t precomputed_cs = (in.qn.padded_shape()[-2] >= attrs.Tp) ? 1u : 0u;
    make_qkv_cb(tt::CBIndex::c_0, 12);
    make_qkv_cb(tt::CBIndex::c_1, 12);
    if (precomputed_cs == 0u) {
        make_cb(tt::CBIndex::c_2, 6);
        make_cb(tt::CBIndex::c_3, 6);
        make_cb(tt::CBIndex::c_4, max_n_tt * 3);
        make_cb(tt::CBIndex::c_5, max_n_tt * 3);
    }
    make_cb(tt::CBIndex::c_6, 1);
    make_cb(tt::CBIndex::c_7, 1);
    if (attrs.out_bfp8 && !attrs.skip_v) {
        make_qkv_cb(tt::CBIndex::c_8, 6);
    }
    make_out_cb(tt::CBIndex::c_16, 12);
    make_out_cb(tt::CBIndex::c_17, 12);
    if (!attrs.skip_v) {
        make_out_cb(tt::CBIndex::c_18, 6);
    }
    make_cb(tt::CBIndex::c_24, 4);
    make_cb(tt::CBIndex::c_25, max_n_tt * 3);
    make_cb(tt::CBIndex::c_26, 4);
    make_cb(tt::CBIndex::c_27, 12);
    make_cb(tt::CBIndex::c_28, max_n_tt * 3);
    make_cb(tt::CBIndex::c_29, 12);
    make_cb(tt::CBIndex::c_30, max_n_tt * 3);
    make_cb(tt::CBIndex::c_31, max_n_tt * 3);

    const uint32_t wt_qkv = 3 * attrs.H * 3;
    const uint32_t one_pair = 0x3f803f80u;
    uint32_t inv_hd_bits = 0, eps_bits = 0;
    float inv_hd_f = 1.0f / 96.0f;
    float eps_f = attrs.eps;
    std::memcpy(&inv_hd_bits, &inv_hd_f, sizeof(uint32_t));
    std::memcpy(&eps_bits, &eps_f, sizeof(uint32_t));

    std::vector<uint32_t> reader_ct = {
        attrs.H, tt, bh, wt_qkv, one_pair, attrs.out_bfp8 ? 1u : 0u, attrs.skip_v ? 1u : 0u, qkv_tile_bytes, precomputed_cs};
    TensorAccessorArgs(in.qkv.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.qn.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.kn.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.cos.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.sin.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.tm_one.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {tt, bh, out_tile_bytes, attrs.skip_v ? 1u : 0u};
    TensorAccessorArgs(std::get<0>(outputs).buffer()).append_to(writer_ct);
    TensorAccessorArgs(std::get<1>(outputs).buffer()).append_to(writer_ct);
    TensorAccessorArgs(std::get<2>(outputs).buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {bh, inv_hd_bits, eps_bits, attrs.out_bfp8 ? 1u : 0u, attrs.skip_v ? 1u : 0u, qkv_is_bfp8, precomputed_cs};

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto [reader_id, writer_id, reader_id_odd, writer_id_odd, has_odd] = ct2_create_dedicated_rw(
        program, kdir + "reader_enc_qkv_rope.cpp", kdir + "writer_enc_qkv_rope.cpp", all_cores, reader_ct, writer_ct);
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_enc_qkv_rope.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct});

    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t u = 0;
    for (const auto& core : cores) {
        uint32_t cnt = cg1.contains(core) ? ug1 : ug2;
        bool is_odd = has_odd && ((core.y & 1u) != 0u);
        SetRuntimeArgs(
            program,
            is_odd ? reader_id_odd : reader_id,
            core,
            {in.qkv.buffer()->address(),
             in.qn.buffer()->address(),
             in.kn.buffer()->address(),
             in.cos.buffer()->address(),
             in.sin.buffer()->address(),
             in.tm_one.buffer()->address(),
             u,
             cnt});
        SetRuntimeArgs(program, compute_id, core, {u, cnt});
        SetRuntimeArgs(
            program,
            is_odd ? writer_id_odd : writer_id,
            core,
            {std::get<0>(outputs).buffer()->address(),
             std::get<1>(outputs).buffer()->address(),
             std::get<2>(outputs).buffer()->address(),
             u,
             cnt});
        u += cnt;
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, reader_id_odd, writer_id_odd, has_odd, compute_id, num_cores}};
}

void Ct2EncQkvRopeProgramFactory::override_runtime_arguments(
    cached_program_t& cached,
    const Ct2EncQkvRopeParams&,
    const Ct2EncQkvRopeInputs& in,
    std::tuple<Tensor, Tensor, Tensor>& outputs) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.qkv.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t a0 = in.qkv.buffer()->address();
    uint32_t a1 = in.qn.buffer()->address();
    uint32_t a2 = in.kn.buffer()->address();
    uint32_t a3 = in.cos.buffer()->address();
    uint32_t a4 = in.sin.buffer()->address();
    uint32_t a5 = in.tm_one.buffer()->address();
    uint32_t o0 = std::get<0>(outputs).buffer()->address();
    uint32_t o1 = std::get<1>(outputs).buffer()->address();
    uint32_t o2 = std::get<2>(outputs).buffer()->address();
    for (const auto& core : cores) {
        bool is_odd = sv.has_odd && ((core.y & 1u) != 0u);
        auto& ra = GetRuntimeArgs(program, is_odd ? sv.reader_id_odd : sv.reader_id, core);
        ra[0] = a0;
        ra[1] = a1;
        ra[2] = a2;
        ra[3] = a3;
        ra[4] = a4;
        ra[5] = a5;
        auto& wa = GetRuntimeArgs(program, is_odd ? sv.writer_id_odd : sv.writer_id, core);
        wa[0] = o0;
        wa[1] = o1;
        wa[2] = o2;
    }
}

// =========================================================================
// Op 11: Ct2EncCrossKvFill
// =========================================================================
void Ct2EncCrossKvFillDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.ck.layout() == Layout::TILE && in.cv.layout() == Layout::TILE, "ck/cv TILE");
    TT_FATAL(
        (in.cross_k_cache.dtype() == DataType::BFLOAT8_B || in.cross_k_cache.dtype() == DataType::BFLOAT4_B) &&
        (in.cross_v_cache.dtype() == DataType::BFLOAT8_B || in.cross_v_cache.dtype() == DataType::BFLOAT4_B),
        "cache BFP8 or BFP4");
    TT_FATAL(attrs.Tp % 32 == 0 && attrs.B > 0 && attrs.H > 0, "invalid B/Tp/H");
}

Ct2EncCrossKvFillDeviceOperation::spec_return_value_t Ct2EncCrossKvFillDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t&) {
    if (attrs.skip_4d) {
        TensorSpec dummy(
            Shape({1, 1, 32, 32}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig(BufferType::L1)));
        return {dummy, dummy};
    }
    TensorSpec spec(
        Shape({attrs.B, attrs.H, attrs.Tp, 128}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig(BufferType::DRAM)));
    return {spec, spec};
}

Ct2EncCrossKvFillDeviceOperation::tensor_return_value_t Ct2EncCrossKvFillDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    auto [sk, sv] = compute_output_specs(attrs, in);
    auto* dev = in.ck.device();
    return {create_device_tensor(sk, dev), create_device_tensor(sv, dev)};
}

Ct2EncCrossKvFillProgramFactory::cached_program_t Ct2EncCrossKvFillProgramFactory::create(
    const Ct2EncCrossKvFillParams& attrs,
    const Ct2EncCrossKvFillInputs& in,
    std::tuple<Tensor, Tensor>& outputs) {
    Program program = CreateProgram();
    const CoreCoord grid = in.ck.device()->compute_with_storage_grid_size();
    const uint32_t tt = attrs.Tp / TILE_HEIGHT;
    const uint32_t total_units = attrs.B * attrs.H * tt;
    auto [num_cores, all_cores, cg1, cg2, ug1, ug2] = split_work_to_cores(grid, total_units, true);

    const uint32_t bf16_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    const bool in_bfp8 = (in.ck.dtype() == DataType::BFLOAT8_B);
    const tt::DataFormat in_df = in_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t in_tile_bytes = tt::tile_size(in_df);
    const tt::DataFormat k_df =
        (in.cross_k_cache.dtype() == DataType::BFLOAT4_B) ? tt::DataFormat::Bfp4_b : tt::DataFormat::Bfp8_b;
    const tt::DataFormat v_df =
        (in.cross_v_cache.dtype() == DataType::BFLOAT4_B) ? tt::DataFormat::Bfp4_b : tt::DataFormat::Bfp8_b;
    const uint32_t k_cache_bytes = tt::tile_size(k_df);
    const uint32_t v_cache_bytes = tt::tile_size(v_df);
    auto make_cb = [&](uint32_t idx, uint32_t n_tiles, tt::DataFormat df, uint32_t psize) {
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(n_tiles * psize, {{idx, df}}).set_page_size(idx, psize));
    };
    make_cb(tt::CBIndex::c_0, 8, in_df, in_tile_bytes);
    make_cb(tt::CBIndex::c_1, 8, in_df, in_tile_bytes);
    make_cb(tt::CBIndex::c_2, 4, tt::DataFormat::Float16_b, bf16_bytes);
    make_cb(tt::CBIndex::c_3, 1, tt::DataFormat::Float16_b, bf16_bytes);
    make_cb(tt::CBIndex::c_5, 1, tt::DataFormat::Float16_b, bf16_bytes);
    if (!attrs.skip_4d) {
        make_cb(tt::CBIndex::c_16, 8, tt::DataFormat::Float16_b, bf16_bytes);
        make_cb(tt::CBIndex::c_17, 8, tt::DataFormat::Float16_b, bf16_bytes);
    }
    make_cb(tt::CBIndex::c_18, 8, k_df, k_cache_bytes);
    make_cb(tt::CBIndex::c_19, 8, v_df, v_cache_bytes);
    make_cb(tt::CBIndex::c_24, 1, tt::DataFormat::Float16_b, bf16_bytes);
    make_cb(tt::CBIndex::c_26, 1, tt::DataFormat::Float16_b, bf16_bytes);
    make_cb(tt::CBIndex::c_27, 4, tt::DataFormat::Float16_b, bf16_bytes);

    const bool fused_ckv = (in.ck.padded_shape()[-1] == 2 * attrs.H * 128);
    const uint32_t wt_kv = fused_ckv ? (2 * attrs.H * 4) : (attrs.H * 4);
    const uint32_t cv_col_off = fused_ckv ? (attrs.H * 4) : 0u;
    uint32_t eps_bits = 0;
    float eps_f = attrs.eps;
    std::memcpy(&eps_bits, &eps_f, sizeof(uint32_t));
    const uint32_t scaler_pair = float_to_bf16_pair(1.0f / 128.0f);
    const uint32_t pt_page_bytes = in.cross_pt.buffer()->page_size();
    const uint32_t skip_4d_u32 = attrs.skip_4d ? 1u : 0u;

    std::vector<uint32_t> reader_ct = {attrs.H, tt, wt_kv, scaler_pair, cv_col_off, in_tile_bytes};
    TensorAccessorArgs(in.ck.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.cv.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.ckn.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {attrs.B, attrs.H, tt, pt_page_bytes, k_cache_bytes, v_cache_bytes, skip_4d_u32};
    TensorAccessorArgs(std::get<0>(outputs).buffer()).append_to(writer_ct);
    TensorAccessorArgs(std::get<1>(outputs).buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.cross_k_cache.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.cross_v_cache.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.cross_pt.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {skip_4d_u32, eps_bits, in_bfp8 ? 1u : 0u};

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto reader_id = CreateKernel(program, kdir + "reader_cross_kv_fill.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, kdir + "writer_cross_kv_fill.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_cross_kv_fill.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct});

    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t u = 0;
    for (const auto& core : cores) {
        uint32_t cnt = cg1.contains(core) ? ug1 : ug2;
        SetRuntimeArgs(
            program, reader_id, core, {in.ck.buffer()->address(), in.cv.buffer()->address(), in.ckn.buffer()->address(), u, cnt});
        SetRuntimeArgs(program, compute_id, core, {cnt});
        SetRuntimeArgs(
            program,
            writer_id,
            core,
            {std::get<0>(outputs).buffer()->address(),
             std::get<1>(outputs).buffer()->address(),
             in.cross_k_cache.buffer()->address(),
             in.cross_v_cache.buffer()->address(),
             in.cross_pt.buffer()->address(),
             u,
             cnt});
        u += cnt;
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, compute_id, num_cores}};
}

void Ct2EncCrossKvFillProgramFactory::override_runtime_arguments(
    cached_program_t& cached,
    const Ct2EncCrossKvFillParams&,
    const Ct2EncCrossKvFillInputs& in,
    std::tuple<Tensor, Tensor>& outputs) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.ck.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t ack = in.ck.buffer()->address();
    uint32_t acv = in.cv.buffer()->address();
    uint32_t ackn = in.ckn.buffer()->address();
    uint32_t ok4 = std::get<0>(outputs).buffer()->address();
    uint32_t ov4 = std::get<1>(outputs).buffer()->address();
    uint32_t akc = in.cross_k_cache.buffer()->address();
    uint32_t avc = in.cross_v_cache.buffer()->address();
    uint32_t apt = in.cross_pt.buffer()->address();
    for (const auto& core : cores) {
        auto& ra = GetRuntimeArgs(program, sv.reader_id, core);
        ra[0] = ack;
        ra[1] = acv;
        ra[2] = ackn;
        auto& wa = GetRuntimeArgs(program, sv.writer_id, core);
        wa[0] = ok4;
        wa[1] = ov4;
        wa[2] = akc;
        wa[3] = avc;
        wa[4] = apt;
    }
}

// =========================================================================
// Op 12: Ct2BatchedPagedFillBfp8
// =========================================================================
void Ct2BatchedPagedFillBfp8DeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.pk.layout() == Layout::TILE && in.pv.layout() == Layout::TILE, "pk/pv TILE");
    TT_FATAL(in.self_k_cache.dtype() == DataType::BFLOAT8_B && in.self_v_cache.dtype() == DataType::BFLOAT8_B, "cache BFP8");
    TT_FATAL(attrs.B > 0 && attrs.KV > 0, "invalid B/KV");
}

TensorSpec Ct2BatchedPagedFillBfp8DeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& in) {
    return in.self_k_cache.tensor_spec();
}

Tensor Ct2BatchedPagedFillBfp8DeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& in) {
    return in.self_k_cache;
}

Ct2BatchedPagedFillBfp8ProgramFactory::cached_program_t Ct2BatchedPagedFillBfp8ProgramFactory::create(
    const Ct2BatchedPagedFillBfp8Params& attrs, const Ct2BatchedPagedFillBfp8Inputs& in, Tensor&) {
    Program program = CreateProgram();
    const CoreCoord grid = in.pk.device()->compute_with_storage_grid_size();
    const uint32_t num_cores = attrs.B * attrs.KV;
    auto all_cores = num_cores_to_corerangeset(num_cores, grid, true);

    const uint32_t bf16_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    const uint32_t bfp8_bytes = tt::tile_size(tt::DataFormat::Bfp8_b);
    auto make_cb = [&](uint32_t idx, uint32_t n_tiles, tt::DataFormat df, uint32_t psize) {
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(n_tiles * psize, {{idx, df}}).set_page_size(idx, psize));
    };
    make_cb(tt::CBIndex::c_0, 4, tt::DataFormat::Float16_b, bf16_bytes);
    make_cb(tt::CBIndex::c_1, 4, tt::DataFormat::Float16_b, bf16_bytes);
    make_cb(tt::CBIndex::c_2, 1, tt::DataFormat::Float16_b, bf16_bytes);
    make_cb(tt::CBIndex::c_16, 4, tt::DataFormat::Bfp8_b, bfp8_bytes);
    make_cb(tt::CBIndex::c_17, 4, tt::DataFormat::Bfp8_b, bfp8_bytes);

    std::vector<uint32_t> reader_ct;
    TensorAccessorArgs(in.pk.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.pv.buffer()).append_to(reader_ct);

    const uint32_t pt_page_bytes = in.self_pt.buffer()->page_size();
    std::vector<uint32_t> writer_ct = {attrs.KV, pt_page_bytes};
    TensorAccessorArgs(in.self_k_cache.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.self_v_cache.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.self_pt.buffer()).append_to(writer_ct);

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto reader_id = CreateKernel(program, kdir + "reader_paged_fill_bfp8.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, kdir + "writer_paged_fill_bfp8.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_paged_fill_bfp8.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi2,
            .fp32_dest_acc_en = false,
            .math_approx_mode = false});

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    for (uint32_t u = 0; u < num_cores; ++u) {
        uint32_t b = u / attrs.KV;
        uint32_t h = u % attrs.KV;
        SetRuntimeArgs(program, reader_id, cores[u], {in.pk.buffer()->address(), in.pv.buffer()->address(), u});
        SetRuntimeArgs(
            program,
            writer_id,
            cores[u],
            {in.self_k_cache.buffer()->address(), in.self_v_cache.buffer()->address(), in.self_pt.buffer()->address(), b, h});
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, compute_id, num_cores}};
}

void Ct2BatchedPagedFillBfp8ProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2BatchedPagedFillBfp8Params&, const Ct2BatchedPagedFillBfp8Inputs& in, Tensor&) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.pk.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, sv.num_cores, true);
    uint32_t apk = in.pk.buffer()->address();
    uint32_t apv = in.pv.buffer()->address();
    uint32_t akc = in.self_k_cache.buffer()->address();
    uint32_t avc = in.self_v_cache.buffer()->address();
    uint32_t apt = in.self_pt.buffer()->address();
    for (uint32_t u = 0; u < sv.num_cores; ++u) {
        auto& ra = GetRuntimeArgs(program, sv.reader_id, cores[u]);
        ra[0] = apk;
        ra[1] = apv;
        auto& wa = GetRuntimeArgs(program, sv.writer_id, cores[u]);
        wa[0] = akc;
        wa[1] = avc;
        wa[2] = apt;
    }
}

// =========================================================================
// Op 13: Ct2DecQkvCache
// =========================================================================
void Ct2DecQkvCacheDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.qkv.layout() == Layout::TILE && in.qkv.dtype() == DataType::BFLOAT16, "qkv TILE BF16");
    TT_FATAL(
        (in.sqn.layout() == Layout::TILE && in.skn.layout() == Layout::TILE) ||
        (in.sqn.layout() == Layout::ROW_MAJOR && in.skn.layout() == Layout::ROW_MAJOR),
        "sqn/skn must both be TILE (weights) or both be ROW_MAJOR (precomputed cos_q/sin_q)");
    TT_FATAL(in.cos_tbl.layout() == Layout::ROW_MAJOR && in.sin_tbl.layout() == Layout::ROW_MAJOR, "cos/sin RM");
    TT_FATAL(in.tm_one.layout() == Layout::TILE, "tm_one TILE");
    TT_FATAL(in.pos_dev.layout() == Layout::ROW_MAJOR && in.pos_dev.dtype() == DataType::INT32, "pos_dev RM INT32");
    const bool k_ok = (in.self_k_cache.dtype() == DataType::BFLOAT8_B || in.self_k_cache.dtype() == DataType::BFLOAT4_B);
    const bool v_ok = (in.self_v_cache.dtype() == DataType::BFLOAT8_B || in.self_v_cache.dtype() == DataType::BFLOAT4_B);
    TT_FATAL(
        k_ok && v_ok && in.self_k_cache.dtype() == in.self_v_cache.dtype(),
        "self_k/v cache must both be BFP8 or both be BFP4");
    TT_FATAL(in.self_pt.layout() == Layout::ROW_MAJOR && in.self_pt.dtype() == DataType::INT32, "self_pt RM INT32");
    const CoreCoord grid = in.qkv.device()->compute_with_storage_grid_size();
    const uint32_t max_cores = grid.x * grid.y;
    TT_FATAL(attrs.B_dec > 0 && attrs.H <= 16 && attrs.KV <= 16, "invalid B_dec/H/KV");
    TT_FATAL(attrs.B_dec <= max_cores || (attrs.B_dec % max_cores) == 0u,
             "B_dec > max_cores must be a multiple of max_cores");
}

TensorSpec Ct2DecQkvCacheDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    auto mc = make_dec_head_sharded_mc(in.qkv.device()->compute_with_storage_grid_size(), attrs.B_dec);
    return TensorSpec(
        Shape({1, attrs.B_dec, attrs.H, 128}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mc));
}

Tensor Ct2DecQkvCacheDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.qkv.device());
}

Ct2DecQkvCacheProgramFactory::cached_program_t Ct2DecQkvCacheProgramFactory::create(
    const Ct2DecQkvCacheParams& attrs, const Ct2DecQkvCacheInputs& in, Tensor& out) {
    Program program = CreateProgram();
    const CoreCoord grid = in.qkv.device()->compute_with_storage_grid_size();
    const uint32_t max_cores = grid.x * grid.y;
    const uint32_t num_cores = (attrs.B_dec <= max_cores) ? attrs.B_dec : max_cores;
    const uint32_t seqs_per_core = attrs.B_dec / num_cores;
    auto all_cores = num_cores_to_corerangeset(num_cores, grid, true);
    const uint32_t bf16_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    const bool is_bfp4 = (in.self_k_cache.dtype() == DataType::BFLOAT4_B);
    const tt::DataFormat cache_df = is_bfp4 ? tt::DataFormat::Bfp4_b : tt::DataFormat::Bfp8_b;
    const uint32_t cache_bytes = tt::tile_size(cache_df);

    const uint32_t wt_qkv = (attrs.H + 2 * attrs.KV) * 4;
    const uint32_t pos_page_bytes = in.pos_dev.buffer()->page_size();
    const uint32_t cos_page_bytes = in.cos_tbl.buffer()->page_size();
    const uint32_t pt_page_bytes = in.self_pt.buffer()->page_size();
    const uint32_t pos_aligned = ((pos_page_bytes + 63u) / 64u) * 64u;
    const uint32_t pt_aligned = ((pt_page_bytes + 63u) / 64u) * 64u;
    const uint32_t precomputed_cs = (in.sqn.layout() == Layout::ROW_MAJOR) ? 1u : 0u;
    const uint32_t cs_mul = precomputed_cs ? 4u : 2u;
    const uint32_t rscratch_bytes = std::max<uint32_t>(std::max<uint32_t>(bf16_bytes, pos_aligned), seqs_per_core * cs_mul * cos_page_bytes);
    const uint32_t wscratch_bytes = std::max<uint32_t>(bf16_bytes, pos_aligned + seqs_per_core * pt_aligned);
    const uint32_t db_tiles = (seqs_per_core > 1u) ? 8u : 4u;

    auto make_cb = [&](uint32_t idx, uint32_t n_tiles, tt::DataFormat df, uint32_t psize) {
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(n_tiles * psize, {{idx, df}}).set_page_size(idx, psize));
    };
    make_cb(tt::CBIndex::c_0, db_tiles, tt::DataFormat::Float16_b, bf16_bytes); // cb_q_in
    make_cb(tt::CBIndex::c_1, db_tiles, tt::DataFormat::Float16_b, bf16_bytes); // cb_k_in
    make_cb(tt::CBIndex::c_2, precomputed_cs ? db_tiles : 4u, tt::DataFormat::Float16_b, bf16_bytes); // cb_qn / cb_cos_k
    make_cb(tt::CBIndex::c_3, precomputed_cs ? db_tiles : 4u, tt::DataFormat::Float16_b, bf16_bytes); // cb_kn / cb_sin_k
    make_cb(tt::CBIndex::c_4, db_tiles, tt::DataFormat::Float16_b, bf16_bytes); // cb_cos / cb_cos_q
    make_cb(tt::CBIndex::c_5, db_tiles, tt::DataFormat::Float16_b, bf16_bytes); // cb_sin / cb_sin_q
    make_cb(tt::CBIndex::c_6, 1, tt::DataFormat::Float16_b, bf16_bytes);        // cb_tm
    make_cb(tt::CBIndex::c_7, 1, tt::DataFormat::Float16_b, bf16_bytes);        // cb_scaler
    make_cb(tt::CBIndex::c_8, db_tiles, tt::DataFormat::Float16_b, bf16_bytes); // cb_v_in
    make_cb(tt::CBIndex::c_9, 1, tt::DataFormat::UInt32, rscratch_bytes);       // cb_scratch (NCRISC)
    make_cb(tt::CBIndex::c_10, 1, tt::DataFormat::UInt32, wscratch_bytes);      // cb_wscratch (BRISC)
    make_cb(tt::CBIndex::c_11, 1, tt::DataFormat::UInt32, 64u);                 // cb_alive (NCRISC -> TRISC)
    make_cb(tt::CBIndex::c_17, db_tiles, cache_df, cache_bytes);                   // cb_k_bfp8/4
    make_cb(tt::CBIndex::c_18, db_tiles, cache_df, cache_bytes);                   // cb_v_bfp8/4
    make_cb(tt::CBIndex::c_19, attrs.KV * 4, tt::DataFormat::Bfp8_b, 1088u);       // cb_sv_buf (exp + bfp4 man stage)
    make_cb(tt::CBIndex::c_20, attrs.KV * 4, tt::DataFormat::Bfp8_b, 1088u);       // cb_sk_buf (exp + bfp4 man stage)
    make_cb(tt::CBIndex::c_24, 2, tt::DataFormat::Float16_b, bf16_bytes);       // cb_x2sum [K, Q]
    make_cb(tt::CBIndex::c_26, 2, tt::DataFormat::Float16_b, bf16_bytes);       // cb_inv_rms [K, Q]
    make_cb(tt::CBIndex::c_27, 8, tt::DataFormat::Float16_b, bf16_bytes);       // cb_tmp [K(0..3), Q(4..7)]
    if (!precomputed_cs) {
        make_cb(tt::CBIndex::c_28, 8, tt::DataFormat::Float16_b, bf16_bytes);   // cb_norm [K(0..3), Q(4..7)]
    }
    make_cb(tt::CBIndex::c_29, 8, tt::DataFormat::Float16_b, bf16_bytes);       // cb_rot [K(0..3), Q(4..7)]

    auto cb_out_q = CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(seqs_per_core * 4 * bf16_bytes, {{tt::CBIndex::c_16, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_16, bf16_bytes)
            .set_globally_allocated_address(*out.buffer()));

    const uint32_t one_pair = 0x3f803f80u;
    uint32_t inv_hd_bits = 0, eps_bits = 0;
    float inv_hd_f = 1.0f / 128.0f;
    float eps_f = attrs.eps;
    std::memcpy(&inv_hd_bits, &inv_hd_f, sizeof(uint32_t));
    std::memcpy(&eps_bits, &eps_f, sizeof(uint32_t));

    std::vector<uint32_t> reader_ct = {
        attrs.H, attrs.KV, wt_qkv, pos_page_bytes, cos_page_bytes, one_pair, seqs_per_core, precomputed_cs, num_cores};
    TensorAccessorArgs(in.qkv.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.sqn.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.skn.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.cos_tbl.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.sin_tbl.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.tm_one.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.pos_dev.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {
        attrs.KV, pos_page_bytes, pt_page_bytes, seqs_per_core, is_bfp4 ? 1u : 0u, cache_bytes, num_cores};
    TensorAccessorArgs(in.self_k_cache.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.self_v_cache.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.self_pt.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.pos_dev.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {inv_hd_bits, eps_bits, seqs_per_core, precomputed_cs};

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto [reader_id, writer_id, _r1, _w1, _ho] = ct2_create_dual_noc_rw(
        program, kdir + "reader_dec_qkv_cache.cpp", kdir + "writer_dec_qkv_cache.cpp", all_cores, reader_ct, writer_ct);
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_dec_qkv_cache.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct});

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    for (uint32_t c = 0; c < num_cores; ++c) {
        SetRuntimeArgs(
            program,
            reader_id,
            cores[c],
            {in.qkv.buffer()->address(),
             in.sqn.buffer()->address(),
             in.skn.buffer()->address(),
             in.cos_tbl.buffer()->address(),
             in.sin_tbl.buffer()->address(),
             in.tm_one.buffer()->address(),
             in.pos_dev.buffer()->address(),
             c});
        SetRuntimeArgs(
            program,
            writer_id,
            cores[c],
            {in.self_k_cache.buffer()->address(),
             in.self_v_cache.buffer()->address(),
             in.self_pt.buffer()->address(),
             in.pos_dev.buffer()->address(),
             c});
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, compute_id, cb_out_q, num_cores}};
}

void Ct2DecQkvCacheProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2DecQkvCacheParams&, const Ct2DecQkvCacheInputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.qkv.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, sv.num_cores, true);
    uint32_t a0 = in.qkv.buffer()->address();
    uint32_t a1 = in.sqn.buffer()->address();
    uint32_t a2 = in.skn.buffer()->address();
    uint32_t a3 = in.cos_tbl.buffer()->address();
    uint32_t a4 = in.sin_tbl.buffer()->address();
    uint32_t a5 = in.tm_one.buffer()->address();
    uint32_t a6 = in.pos_dev.buffer()->address();
    uint32_t akc = in.self_k_cache.buffer()->address();
    uint32_t avc = in.self_v_cache.buffer()->address();
    uint32_t apt = in.self_pt.buffer()->address();
    for (uint32_t c = 0; c < sv.num_cores; ++c) {
        auto& ra = GetRuntimeArgs(program, sv.reader_id, cores[c]);
        ra[0] = a0;
        ra[1] = a1;
        ra[2] = a2;
        ra[3] = a3;
        ra[4] = a4;
        ra[5] = a5;
        ra[6] = a6;
        auto& wa = GetRuntimeArgs(program, sv.writer_id, cores[c]);
        wa[0] = akc;
        wa[1] = avc;
        wa[2] = apt;
        wa[3] = a6;
    }
    UpdateDynamicCircularBufferAddress(program, sv.cb_out_q, *out.buffer());
}

}  // namespace ttnn::experimental::prim

namespace ttnn::operations::experimental::transformer {

Tensor ct2_conv0_dw0(
    const Tensor& mel,
    const Tensor& w0_mat,
    const Tensor& wd0,
    const Tensor& bd0,
    const Tensor& s_kw,
    const Tensor& l0_lens,
    bool out_bfp8,
    std::optional<Tensor> wp0,
    std::optional<Tensor> bp0) {
    using Op = ttnn::experimental::prim::Ct2Conv0Dw0DeviceOperation;
    bool fuse_pw = wp0.has_value() && bp0.has_value();
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.out_bfp8 = out_bfp8, .fuse_pw = fuse_pw},
        Op::tensor_args_t{
            .mel = mel,
            .w0_mat = w0_mat,
            .wd0 = wd0,
            .bd0 = bd0,
            .s_kw = s_kw,
            .l0_lens = l0_lens,
            .wp0 = std::move(wp0),
            .bp0 = std::move(bp0)});
}

Tensor ct2_sub_dw1(
    const Tensor& y_in,
    const Tensor& wd1,
    const Tensor& bd1,
    const Tensor& s_kw1,
    const Tensor& l1_lens,
    uint32_t B,
    uint32_t H1,
    bool out_bfp8,
    std::optional<Tensor> wp1,
    std::optional<Tensor> bp1) {
    using Op = ttnn::experimental::prim::Ct2SubDw1DeviceOperation;
    bool fuse_pw = wp1.has_value() && bp1.has_value();
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.B = B, .H1 = H1, .out_bfp8 = out_bfp8, .fuse_pw = fuse_pw},
        Op::tensor_args_t{
            .y_in = y_in,
            .wd1 = wd1,
            .bd1 = bd1,
            .s_kw1 = s_kw1,
            .l1_lens = l1_lens,
            .wp1 = std::move(wp1),
            .bp1 = std::move(bp1)});
}

Tensor ct2_dw_conv1d_k9_silu(
    const Tensor& x_in,
    const Tensor& w_dw,
    const Tensor& b_dw,
    const Tensor& p_shift,
    const Tensor& t_valids,
    uint32_t B,
    uint32_t Tp,
    bool out_bfp8) {
    using Op = ttnn::experimental::prim::Ct2DwConv1dK9SiluDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.B = B, .Tp = Tp, .out_bfp8 = out_bfp8},
        Op::tensor_args_t{.x_in = x_in, .w_dw = w_dw, .b_dw = b_dw, .p_shift = p_shift, .t_valids = t_valids});
}

std::tuple<Tensor, Tensor, Tensor> ct2_dec_qkv_qknorm_rope_shard(
    const Tensor& qkv,
    const Tensor& sqn,
    const Tensor& skn,
    const Tensor& cos_tbl,
    const Tensor& sin_tbl,
    const Tensor& tm_one,
    const Tensor& pos_dev,
    float eps,
    uint32_t B_dec,
    uint32_t H,
    uint32_t KV) {
    using Op = ttnn::experimental::prim::Ct2DecQkvRopeDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.eps = eps, .B_dec = B_dec, .H = H, .KV = KV},
        Op::tensor_args_t{
            .qkv = qkv,
            .sqn = sqn,
            .skn = skn,
            .cos_tbl = cos_tbl,
            .sin_tbl = sin_tbl,
            .tm_one = tm_one,
            .pos_dev = pos_dev});
}

Tensor ct2_dec_q_qnorm_shard(
    const Tensor& cq,
    const Tensor& cqn,
    float eps,
    uint32_t B_dec,
    uint32_t H) {
    using Op = ttnn::experimental::prim::Ct2DecQNormDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.eps = eps, .B_dec = B_dec, .H = H},
        Op::tensor_args_t{.cq = cq, .cqn = cqn});
}

Tensor ct2_dec_concat_heads(const Tensor& o_in, uint32_t B_dec, uint32_t H) {
    using Op = ttnn::experimental::prim::Ct2DecConcatHeadsDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.B_dec = B_dec, .H = H},
        Op::tensor_args_t{.o_in = o_in});
}

Tensor ct2_act_mul(const Tensor& a, const Tensor& b, uint32_t mode) {
    using Op = ttnn::experimental::prim::Ct2ActMulDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.mode = mode},
        Op::tensor_args_t{.a = a, .b = b});
}

Tensor ct2_tile_argmax(
    const Tensor& logits,
    uint32_t B_dec,
    uint32_t V,
    std::optional<Tensor> pos_dev,
    std::optional<Tensor> cpos_dev,
    uint32_t eos_id,
    uint32_t max_pos) {
    using Op = ttnn::experimental::prim::Ct2TileArgmaxDeviceOperation;
    const bool update_state = pos_dev.has_value() && cpos_dev.has_value();
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .B_dec = B_dec,
            .V = V,
            .eos_id = eos_id,
            .max_pos = max_pos,
            .update_state = update_state},
        Op::tensor_args_t{.logits = logits, .pos_dev = std::move(pos_dev), .cpos_dev = std::move(cpos_dev)});
}

Tensor ct2_add_rmsnorm(const Tensor& x, const Tensor& res, const Tensor& w, float eps, bool out_bfp8) {
    using Op = ttnn::experimental::prim::Ct2AddRmsNormDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.eps = eps, .out_bfp8 = out_bfp8},
        Op::tensor_args_t{.x = x, .res = res, .w = w});
}

std::tuple<Tensor, Tensor, Tensor> ct2_enc_qkv_qknorm_rope(
    const Tensor& qkv,
    const Tensor& qn,
    const Tensor& kn,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& tm_one,
    float eps,
    uint32_t B,
    uint32_t Tp,
    uint32_t H,
    bool out_bfp8,
    bool skip_v) {
    using Op = ttnn::experimental::prim::Ct2EncQkvRopeDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.eps = eps, .B = B, .Tp = Tp, .H = H, .out_bfp8 = out_bfp8, .skip_v = skip_v},
        Op::tensor_args_t{.qkv = qkv, .qn = qn, .kn = kn, .cos = cos, .sin = sin, .tm_one = tm_one});
}

std::tuple<Tensor, Tensor> ct2_enc_cross_kv_norm_fill(
    const Tensor& ck,
    const Tensor& cv,
    const Tensor& ckn,
    const Tensor& cross_k_cache,
    const Tensor& cross_v_cache,
    const Tensor& cross_pt,
    float eps,
    uint32_t B,
    uint32_t Tp,
    uint32_t H,
    bool skip_4d) {
    using Op = ttnn::experimental::prim::Ct2EncCrossKvFillDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.eps = eps, .B = B, .Tp = Tp, .H = H, .skip_4d = skip_4d},
        Op::tensor_args_t{
            .ck = ck,
            .cv = cv,
            .ckn = ckn,
            .cross_k_cache = cross_k_cache,
            .cross_v_cache = cross_v_cache,
            .cross_pt = cross_pt});
}

Tensor ct2_batched_paged_fill_bfp8(
    const Tensor& pk,
    const Tensor& pv,
    const Tensor& self_k_cache,
    const Tensor& self_v_cache,
    const Tensor& self_pt,
    uint32_t B,
    uint32_t KV) {
    using Op = ttnn::experimental::prim::Ct2BatchedPagedFillBfp8DeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.B = B, .KV = KV},
        Op::tensor_args_t{
            .pk = pk, .pv = pv, .self_k_cache = self_k_cache, .self_v_cache = self_v_cache, .self_pt = self_pt});
}

Tensor ct2_dec_qkv_rope_cache_update(
    const Tensor& qkv,
    const Tensor& sqn,
    const Tensor& skn,
    const Tensor& cos_tbl,
    const Tensor& sin_tbl,
    const Tensor& tm_one,
    const Tensor& pos_dev,
    const Tensor& self_k_cache,
    const Tensor& self_v_cache,
    const Tensor& self_pt,
    float eps,
    uint32_t B_dec,
    uint32_t H,
    uint32_t KV) {
    using Op = ttnn::experimental::prim::Ct2DecQkvCacheDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.eps = eps, .B_dec = B_dec, .H = H, .KV = KV},
        Op::tensor_args_t{
            .qkv = qkv,
            .sqn = sqn,
            .skn = skn,
            .cos_tbl = cos_tbl,
            .sin_tbl = sin_tbl,
            .tm_one = tm_one,
            .pos_dev = pos_dev,
            .self_k_cache = self_k_cache,
            .self_v_cache = self_v_cache,
            .self_pt = self_pt});
}

}  // namespace ttnn::operations::experimental::transformer

namespace ttnn::experimental::prim {

// =========================================================================
// Op 14: Ct2SubReshapeMask
// =========================================================================
void Ct2SubReshapeMaskDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.y_pw.layout() == Layout::TILE && in.y_pw.dtype() == DataType::BFLOAT16, "y_pw TILE BF16");
    TT_FATAL(in.tv_lens.layout() == Layout::ROW_MAJOR && in.tv_lens.dtype() == DataType::INT32, "tv_lens RM INT32");
    TT_FATAL(attrs.Tp % 32 == 0 && attrs.B > 0, "Tp multiple of 32 and B > 0");
    TT_FATAL(in.y_pw.logical_shape()[-1] == 256, "y_pw width must be 256");
    TT_FATAL(in.y_pw.logical_shape()[-2] == attrs.B * attrs.Tp * 16, "y_pw height must be B*Tp*16");
}

TensorSpec Ct2SubReshapeMaskDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t&) {
    return TensorSpec(
        Shape({1, 1, attrs.B * attrs.Tp, 4096}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig(BufferType::L1)));
}

Tensor Ct2SubReshapeMaskDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.y_pw.device());
}

Ct2SubReshapeMaskProgramFactory::cached_program_t Ct2SubReshapeMaskProgramFactory::create(
    const Ct2SubReshapeMaskParams& attrs, const Ct2SubReshapeMaskInputs& in, Tensor& out) {
    Program program = CreateProgram();
    const CoreCoord grid = in.y_pw.device()->compute_with_storage_grid_size();
    const uint32_t t_tiles = attrs.Tp / 32;
    const uint32_t total_units = (attrs.B * t_tiles) * 8;  // (B*Tp/32) * (256/32)
    auto [num_cores, all_cores, cg1, cg2, ug1, ug2] = split_work_to_cores(grid, total_units, true);

    const tt::DataFormat df = tt::DataFormat::Float16_b;
    const uint32_t tile_bytes = tt::tile_size(df);
    const uint32_t tv_bytes = in.tv_lens.buffer()->page_size();

    CreateCircularBuffer(
        program, all_cores, CircularBufferConfig(32 * tile_bytes, {{tt::CBIndex::c_0, df}}).set_page_size(tt::CBIndex::c_0, tile_bytes));
    CreateCircularBuffer(
        program, all_cores, CircularBufferConfig(tv_bytes, {{tt::CBIndex::c_1, tt::DataFormat::Int32}}).set_page_size(tt::CBIndex::c_1, tv_bytes));
    CreateCircularBuffer(
        program, all_cores, CircularBufferConfig(tile_bytes, {{tt::CBIndex::c_2, df}}).set_page_size(tt::CBIndex::c_2, tile_bytes));
    CreateCircularBuffer(
        program, all_cores, CircularBufferConfig(tile_bytes, {{tt::CBIndex::c_3, df}}).set_page_size(tt::CBIndex::c_3, tile_bytes));

    std::vector<uint32_t> reader_ct = {t_tiles, tv_bytes};
    TensorAccessorArgs(in.y_pw.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.tv_lens.buffer()).append_to(reader_ct);
    TensorAccessorArgs(out.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {t_tiles};
    TensorAccessorArgs(out.buffer()).append_to(writer_ct);

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto reader_id = CreateKernel(program, kdir + "reader_sub_reshape.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, kdir + "writer_sub_reshape.cpp", all_cores, WriterDataMovementConfig(writer_ct));

    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t u = 0;
    for (const auto& core : cores) {
        uint32_t cnt = cg1.contains(core) ? ug1 : ug2;
        SetRuntimeArgs(program, reader_id, core, {in.y_pw.buffer()->address(), in.tv_lens.buffer()->address(), out.buffer()->address(), u, cnt});
        SetRuntimeArgs(program, writer_id, core, {out.buffer()->address(), u, cnt});
        u += cnt;
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, num_cores}};
}

void Ct2SubReshapeMaskProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2SubReshapeMaskParams&, const Ct2SubReshapeMaskInputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.y_pw.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t a_in = in.y_pw.buffer()->address();
    uint32_t a_tv = in.tv_lens.buffer()->address();
    uint32_t a_out = out.buffer()->address();
    for (const auto& core : cores) {
        auto& ra = GetRuntimeArgs(program, sv.reader_id, core);
        ra[0] = a_in;
        ra[1] = a_tv;
        ra[2] = a_out;
        auto& wa = GetRuntimeArgs(program, sv.writer_id, core);
        wa[0] = a_out;
    }
}

// =========================================================================
// Op 15: Ct2DecCrossSdpa (dual-NOC single-shot cross-attention + fused head concat)
// =========================================================================
void Ct2DecCrossSdpaDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.cq_sh.layout() == Layout::TILE && in.cq_sh.dtype() == DataType::BFLOAT16, "cq_sh must be TILE BF16");
    if (attrs.fuse_qnorm) {
        TT_FATAL(in.cqn_scaled.has_value() && in.cqn_scaled->layout() == Layout::TILE, "cqn_scaled must be TILE");
    } else {
        TT_FATAL(in.cq_sh.is_sharded(), "cq_sh must be sharded when fuse_qnorm=false");
    }
    TT_FATAL(in.cross_k.layout() == Layout::TILE && in.cross_v.layout() == Layout::TILE, "cross_k/v must be TILE");
    TT_FATAL(in.cross_pt.layout() == Layout::ROW_MAJOR && in.cross_pt.dtype() == DataType::INT32, "cross_pt RM INT32");
    TT_FATAL(in.cpos_dev.layout() == Layout::ROW_MAJOR && in.cpos_dev.dtype() == DataType::INT32, "cpos_dev RM INT32");
    const CoreCoord grid = in.cq_sh.device()->compute_with_storage_grid_size();
    const uint32_t max_cores = grid.x * grid.y;
    TT_FATAL(attrs.B_dec > 0 && attrs.H > 0 && attrs.H <= 16 && attrs.KV > 0 && (attrs.H % attrs.KV) == 0,
             "invalid B_dec/H/KV");
    TT_FATAL(attrs.B_dec <= max_cores || (attrs.B_dec % max_cores) == 0u,
             "B_dec > max_cores must be a multiple of max_cores");
    TT_FATAL(in.cross_pt.logical_shape()[-1] <= 8, "ct2_dec_cross_sdpa supports max 8 blocks (512 tokens)");
}

TensorSpec Ct2DecCrossSdpaDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t&) {
    const uint32_t b_pad = ((attrs.B_dec + 31u) / 32u) * 32u;
    return TensorSpec(
        Shape({1, 1, b_pad, attrs.H * 128u}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig(BufferType::L1)));
}

Tensor Ct2DecCrossSdpaDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.cq_sh.device());
}

Ct2DecCrossSdpaProgramFactory::cached_program_t Ct2DecCrossSdpaProgramFactory::create(
    const Ct2DecCrossSdpaParams& attrs, const Ct2DecCrossSdpaInputs& in, Tensor& out) {
    Program program = CreateProgram();
    const CoreCoord grid = in.cq_sh.device()->compute_with_storage_grid_size();
    const uint32_t max_cores = grid.x * grid.y;
    const uint32_t num_cores = (attrs.B_dec <= max_cores) ? attrs.B_dec : max_cores;
    const uint32_t seqs_per_core = attrs.B_dec / num_cores;
    auto all_cores = num_cores_to_corerangeset(num_cores, grid, true);

    const tt::DataFormat bf16_df = tt::DataFormat::Float16_b;
    const tt::DataFormat k_df = tt::tt_metal::datatype_to_dataformat_converter(in.cross_k.dtype());
    const tt::DataFormat v_df = tt::tt_metal::datatype_to_dataformat_converter(in.cross_v.dtype());
    const uint32_t bf16_bytes = tt::tile_size(bf16_df);
    const uint32_t k_tile_bytes = tt::tile_size(k_df);
    const uint32_t v_tile_bytes = tt::tile_size(v_df);

    const uint32_t pos_page_bytes = in.cpos_dev.buffer()->page_size();
    const uint32_t pt_page_bytes = in.cross_pt.buffer()->page_size();
    const uint32_t pos_aligned = ((pos_page_bytes + 63u) / 64u) * 64u;
    const uint32_t pt_aligned = ((pt_page_bytes + 63u) / 64u) * 64u;
    const uint32_t pt_cb_bytes = seqs_per_core * pt_aligned;
    const uint32_t wscratch_bytes = pos_aligned + pt_cb_bytes;
    const uint32_t b_pad = ((attrs.B_dec + 31u) / 32u) * 32u;

    auto make_cb = [&](uint32_t idx, uint32_t n_pages, tt::DataFormat df, uint32_t psize) {
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(n_pages * psize, {{idx, df}}).set_page_size(idx, psize));
    };

    tt::tt_metal::CBHandle cb_q_in = 0;
    if (attrs.fuse_qnorm) {
        make_cb(tt::CBIndex::c_0, 4, bf16_df, bf16_bytes);                 // cb_q_in (filled by NCRISC from cq_lin)
        make_cb(tt::CBIndex::c_8, 4, bf16_df, bf16_bytes);                 // cb_qn (cqn_scaled)
    } else {
        cb_q_in = CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(seqs_per_core * 4 * bf16_bytes, {{tt::CBIndex::c_0, bf16_df}})
                .set_page_size(tt::CBIndex::c_0, bf16_bytes)
                .set_globally_allocated_address(*in.cq_sh.buffer()));
    }

    make_cb(tt::CBIndex::c_1, 64, k_df, k_tile_bytes);                     // cb_k (8 blocks of 8 tiles)
    make_cb(tt::CBIndex::c_2, 64, v_df, v_tile_bytes);                     // cb_v (8 blocks of 8 tiles)
    make_cb(tt::CBIndex::c_3, 1, tt::DataFormat::UInt32, pos_aligned);     // cb_cur_pos
    make_cb(tt::CBIndex::c_4, 1, bf16_df, bf16_bytes);                     // cb_mask
    make_cb(tt::CBIndex::c_5, 1, bf16_df, bf16_bytes);                     // cb_scaler
    make_cb(tt::CBIndex::c_6, 1, tt::DataFormat::UInt32, pt_cb_bytes);     // cb_pt
    make_cb(tt::CBIndex::c_7, 1, tt::DataFormat::UInt32, wscratch_bytes);  // cb_wscratch
    make_cb(tt::CBIndex::c_16, attrs.KV * 4, bf16_df, bf16_bytes);         // cb_out_h
    make_cb(tt::CBIndex::c_24, 4, bf16_df, bf16_bytes);                    // cb_q_scaled
    make_cb(tt::CBIndex::c_25, 16, bf16_df, bf16_bytes);                   // cb_s
    make_cb(tt::CBIndex::c_26, 16, bf16_df, bf16_bytes);                   // cb_p
    make_cb(tt::CBIndex::c_27, 1, bf16_df, bf16_bytes);                    // cb_max
    make_cb(tt::CBIndex::c_28, 1, bf16_df, bf16_bytes);                    // cb_inv_sum
    make_cb(tt::CBIndex::c_29, 4, bf16_df, bf16_bytes);                    // cb_o_raw
    make_cb(tt::CBIndex::c_30, 1, bf16_df, bf16_bytes);                    // cb_tmp1

    const uint32_t one_pair = 0x3f803f80u;
    const uint32_t fuse_qnorm_u32 = attrs.fuse_qnorm ? 1u : 0u;
    uint32_t scale_bits = 0, inv_hd_bits = 0, eps_bits = 0;
    float scale_f = attrs.scale;
    float inv_hd_f = 1.0f / 128.0f;
    float eps_f = attrs.eps;
    std::memcpy(&scale_bits, &scale_f, sizeof(uint32_t));
    std::memcpy(&inv_hd_bits, &inv_hd_f, sizeof(uint32_t));
    std::memcpy(&eps_bits, &eps_f, sizeof(uint32_t));

    std::vector<uint32_t> reader_ct = {
        attrs.KV, pos_page_bytes, pt_page_bytes, k_tile_bytes, v_tile_bytes, one_pair, fuse_qnorm_u32, attrs.H, seqs_per_core, num_cores};
    TensorAccessorArgs(in.cross_k.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.cross_v.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.cross_pt.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.cpos_dev.buffer()).append_to(reader_ct);
    if (attrs.fuse_qnorm) {
        TensorAccessorArgs(in.cq_sh.buffer()).append_to(reader_ct);
        TensorAccessorArgs(in.cqn_scaled->buffer()).append_to(reader_ct);
    }

    std::vector<uint32_t> writer_ct = {
        attrs.B_dec, b_pad, attrs.H, attrs.KV, pos_page_bytes, pt_page_bytes, k_tile_bytes, v_tile_bytes, seqs_per_core};
    TensorAccessorArgs(in.cross_k.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.cross_v.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.cross_pt.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.cpos_dev.buffer()).append_to(writer_ct);
    TensorAccessorArgs(out.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {attrs.KV, scale_bits, fuse_qnorm_u32, inv_hd_bits, eps_bits, seqs_per_core, num_cores};

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto reader_id = CreateKernel(program, kdir + "reader_dec_cross_sdpa.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, kdir + "writer_dec_cross_sdpa.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_dec_cross_sdpa.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = attrs.lofi ? MathFidelity::LoFi : MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct});

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    const uint32_t ak = in.cross_k.buffer()->address();
    const uint32_t av = in.cross_v.buffer()->address();
    const uint32_t apt = in.cross_pt.buffer()->address();
    const uint32_t apos = in.cpos_dev.buffer()->address();
    const uint32_t aout = out.buffer()->address();
    const uint32_t aq = attrs.fuse_qnorm ? in.cq_sh.buffer()->address() : 0u;
    const uint32_t aqn = attrs.fuse_qnorm ? in.cqn_scaled->buffer()->address() : 0u;
    for (uint32_t c = 0; c < num_cores; ++c) {
        if (attrs.fuse_qnorm) {
            SetRuntimeArgs(program, reader_id, cores[c], {ak, av, apt, apos, c, aq, aqn});
        } else {
            SetRuntimeArgs(program, reader_id, cores[c], {ak, av, apt, apos, c});
        }
        SetRuntimeArgs(program, writer_id, cores[c], {ak, av, apt, apos, aout, c});
        SetRuntimeArgs(program, compute_id, cores[c], {c});
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, compute_id, cb_q_in, num_cores, attrs.fuse_qnorm}};
}

void Ct2DecCrossSdpaProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2DecCrossSdpaParams&, const Ct2DecCrossSdpaInputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.cq_sh.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, sv.num_cores, true);
    const uint32_t ak = in.cross_k.buffer()->address();
    const uint32_t av = in.cross_v.buffer()->address();
    const uint32_t apt = in.cross_pt.buffer()->address();
    const uint32_t apos = in.cpos_dev.buffer()->address();
    const uint32_t aout = out.buffer()->address();
    const uint32_t aq = sv.fuse_qnorm ? in.cq_sh.buffer()->address() : 0u;
    const uint32_t aqn = sv.fuse_qnorm ? in.cqn_scaled->buffer()->address() : 0u;
    for (uint32_t c = 0; c < sv.num_cores; ++c) {
        auto& ra = GetRuntimeArgs(program, sv.reader_id, cores[c]);
        ra[0] = ak;
        ra[1] = av;
        ra[2] = apt;
        ra[3] = apos;
        if (sv.fuse_qnorm) {
            ra[5] = aq;
            ra[6] = aqn;
        }
        auto& wa = GetRuntimeArgs(program, sv.writer_id, cores[c]);
        wa[0] = ak;
        wa[1] = av;
        wa[2] = apt;
        wa[3] = apos;
        wa[4] = aout;
    }
    if (!sv.fuse_qnorm) {
        UpdateDynamicCircularBufferAddress(program, sv.cb_q_in, *in.cq_sh.buffer());
    }
}

// =========================================================================
// Op 16: Ct2EncSdpaConcat (110-core single-shot encoder SDPA + fused head concat)
// =========================================================================
void Ct2EncSdpaConcatDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.q.layout() == Layout::TILE && in.k.layout() == Layout::TILE && in.qkv_or_v.layout() == Layout::TILE,
             "q/k/v must be TILE");
    TT_FATAL(in.tv_lens.layout() == Layout::ROW_MAJOR && in.tv_lens.dtype() == DataType::INT32, "tv_lens RM INT32");
    TT_FATAL(attrs.B > 0 && attrs.B <= 16 && attrs.H > 0 && attrs.Tp > 0 && (attrs.Tp % TILE_HEIGHT) == 0,
             "invalid B/H/Tp");
}

TensorSpec Ct2EncSdpaConcatDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t&) {
    return TensorSpec(
        Shape({1, 1, attrs.B * attrs.Tp, attrs.H * 96u}),
        TensorLayout(
            attrs.out_bfp8 ? DataType::BFLOAT8_B : DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig(BufferType::L1)));
}

Tensor Ct2EncSdpaConcatDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.q.device());
}

Ct2EncSdpaConcatProgramFactory::cached_program_t Ct2EncSdpaConcatProgramFactory::create(
    const Ct2EncSdpaConcatParams& attrs, const Ct2EncSdpaConcatInputs& in, Tensor& out) {
    Program program = CreateProgram();
    const CoreCoord grid = in.q.device()->compute_with_storage_grid_size();
    const uint32_t tt = attrs.Tp / TILE_HEIGHT;
    const uint32_t total_units = attrs.B * attrs.H * tt;
    auto [num_cores, all_cores, cg1, cg2, ug1, ug2] = split_work_to_cores(grid, total_units, true);

    const tt::DataFormat bf16_df = tt::DataFormat::Float16_b;
    const tt::DataFormat q_df = tt::tt_metal::datatype_to_dataformat_converter(in.q.dtype());
    const tt::DataFormat k_df = tt::tt_metal::datatype_to_dataformat_converter(in.k.dtype());
    const tt::DataFormat v_df = tt::tt_metal::datatype_to_dataformat_converter(in.qkv_or_v.dtype());
    const tt::DataFormat out_df = attrs.out_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t bf16_bytes = tt::tile_size(bf16_df);
    const uint32_t q_tile_bytes = tt::tile_size(q_df);
    const uint32_t k_tile_bytes = tt::tile_size(k_df);
    const uint32_t v_tile_bytes = tt::tile_size(v_df);
    const uint32_t out_tile_bytes = tt::tile_size(out_df);
    const uint32_t tv_page_bytes = in.tv_lens.buffer()->page_size();
    const uint32_t tv_aligned = ((tv_page_bytes + 63u) / 64u) * 64u;
    const uint32_t kv_tiles = tt * 3u;

    auto make_cb = [&](uint32_t idx, uint32_t n_pages, tt::DataFormat df, uint32_t psize) {
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(n_pages * psize, {{idx, df}}).set_page_size(idx, psize));
    };

    constexpr uint32_t Q_BLK = 4u;
    const bool p_bfp8 = false;
    const tt::DataFormat p_df = p_bfp8 ? tt::DataFormat::Bfp8_b : bf16_df;
    const uint32_t p_tile_bytes = tt::tile_size(p_df);
    make_cb(tt::CBIndex::c_0, 2 * Q_BLK * 3, q_df, q_tile_bytes);         // cb_q (double-buffered)
    make_cb(tt::CBIndex::c_1, kv_tiles, k_df, k_tile_bytes);              // cb_k (NCRISC on NOC1)
    make_cb(tt::CBIndex::c_2, kv_tiles, v_df, v_tile_bytes);              // cb_v (BRISC on NOC0!)
    make_cb(tt::CBIndex::c_3, 1, tt::DataFormat::UInt32, tv_aligned);     // cb_tv
    make_cb(tt::CBIndex::c_4, 1, bf16_df, bf16_bytes);                    // cb_mask
    make_cb(tt::CBIndex::c_5, 1, bf16_df, bf16_bytes);                    // cb_scaler
    make_cb(tt::CBIndex::c_6, 1, tt::DataFormat::UInt32, tv_aligned);     // cb_wscratch
    make_cb(tt::CBIndex::c_7, 1, out_df, out_tile_bytes);                 // cb_zero
    make_cb(tt::CBIndex::c_16, 2 * Q_BLK * 3, out_df, out_tile_bytes);    // cb_out (double-buffered)
    make_cb(tt::CBIndex::c_24, Q_BLK * tt, bf16_df, bf16_bytes);          // cb_s
    make_cb(tt::CBIndex::c_25, Q_BLK * tt, p_df, p_tile_bytes);           // cb_p (BFP8!)
    make_cb(tt::CBIndex::c_26, Q_BLK, bf16_df, bf16_bytes);               // cb_max
    make_cb(tt::CBIndex::c_27, Q_BLK, bf16_df, bf16_bytes);               // cb_inv_sum
    make_cb(tt::CBIndex::c_28, Q_BLK * 3, bf16_df, bf16_bytes);           // cb_o_raw
    make_cb(tt::CBIndex::c_29, Q_BLK, bf16_df, bf16_bytes);               // cb_tmp1

    const uint32_t one_pair = 0x3f803f80u;
    std::vector<uint32_t> reader_ct = {
        attrs.B, attrs.H, tt, q_tile_bytes, k_tile_bytes, tv_page_bytes, one_pair, Q_BLK};
    TensorAccessorArgs(in.q.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.k.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.tv_lens.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {
        attrs.B, attrs.H, tt, v_tile_bytes, out_tile_bytes, tv_page_bytes, attrs.v_from_qkv ? 1u : 0u, Q_BLK};
    TensorAccessorArgs(in.qkv_or_v.buffer()).append_to(writer_ct);
    TensorAccessorArgs(out.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.tv_lens.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {
        attrs.B, attrs.H, tt, attrs.out_bfp8 ? 1u : 0u, attrs.fp32_acc ? 1u : 0u, Q_BLK, p_bfp8 ? 1u : 0u};

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto reader_id = CreateKernel(program, kdir + "reader_enc_sdpa.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, kdir + "writer_enc_sdpa.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_enc_sdpa.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::LoFi,
            .fp32_dest_acc_en = attrs.fp32_acc,
            .math_approx_mode = false,
            .compile_args = compute_ct});

    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    const uint32_t aq = in.q.buffer()->address();
    const uint32_t ak = in.k.buffer()->address();
    const uint32_t av = in.qkv_or_v.buffer()->address();
    const uint32_t atv = in.tv_lens.buffer()->address();
    const uint32_t aout = out.buffer()->address();
    uint32_t u = 0;
    for (const auto& core : cores) {
        const uint32_t cnt = cg1.contains(core) ? ug1 : ug2;
        SetRuntimeArgs(program, reader_id, core, {aq, ak, atv, u, cnt});
        SetRuntimeArgs(program, writer_id, core, {av, aout, atv, u, cnt});
        SetRuntimeArgs(program, compute_id, core, {u, cnt});
        u += cnt;
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, compute_id, num_cores}};
}

void Ct2EncSdpaConcatProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2EncSdpaConcatParams&, const Ct2EncSdpaConcatInputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.q.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    const uint32_t aq = in.q.buffer()->address();
    const uint32_t ak = in.k.buffer()->address();
    const uint32_t av = in.qkv_or_v.buffer()->address();
    const uint32_t atv = in.tv_lens.buffer()->address();
    const uint32_t aout = out.buffer()->address();
    for (const auto& core : cores) {
        auto& ra = GetRuntimeArgs(program, sv.reader_id, core);
        ra[0] = aq;
        ra[1] = ak;
        ra[2] = atv;
        auto& wa = GetRuntimeArgs(program, sv.writer_id, core);
        wa[0] = av;
        wa[1] = aout;
        wa[2] = atv;
    }
}

// =========================================================================
// Op 17: Ct2P6CrossSdpa (B*H-core fused prompt cross-attention from paged BFP4/BFP8 KV)
// =========================================================================
void Ct2P6CrossSdpaDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    const CoreCoord grid = in.pcq.device()->compute_with_storage_grid_size();
    const uint32_t max_cores = grid.x * grid.y;
    TT_FATAL(in.pcq.layout() == Layout::TILE && in.cqn_scaled.layout() == Layout::TILE, "pcq/cqn TILE");
    TT_FATAL(in.tv_lens.layout() == Layout::ROW_MAJOR && in.tv_lens.dtype() == DataType::INT32, "tv_lens RM INT32");
    TT_FATAL(attrs.B > 0 && attrs.H > 0 && (attrs.B * attrs.H) <= max_cores && attrs.S_p > 0 && attrs.S_p <= 16u,
             "invalid B/H/S_p for ct2_p6_cross_sdpa");
    TT_FATAL(in.cross_pt.logical_shape()[-1] <= 8, "ct2_p6_cross_sdpa supports max 8 blocks (512 tokens)");
}

TensorSpec Ct2P6CrossSdpaDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t&) {
    return TensorSpec(
        Shape({1, 1, attrs.B * TILE_HEIGHT, attrs.H * 128u}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig(BufferType::L1)));
}

Tensor Ct2P6CrossSdpaDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.pcq.device());
}

Ct2P6CrossSdpaProgramFactory::cached_program_t Ct2P6CrossSdpaProgramFactory::create(
    const Ct2P6CrossSdpaParams& attrs, const Ct2P6CrossSdpaInputs& in, Tensor& out) {
    Program program = CreateProgram();
    const CoreCoord grid = in.pcq.device()->compute_with_storage_grid_size();
    const uint32_t num_cores = attrs.B * attrs.H;
    auto all_cores = num_cores_to_corerangeset(num_cores, grid, true);

    const tt::DataFormat bf16_df = tt::DataFormat::Float16_b;
    const tt::DataFormat k_df = tt::tt_metal::datatype_to_dataformat_converter(in.cross_k.dtype());
    const tt::DataFormat v_df = tt::tt_metal::datatype_to_dataformat_converter(in.cross_v.dtype());
    const uint32_t bf16_bytes = tt::tile_size(bf16_df);
    const uint32_t k_tile_bytes = tt::tile_size(k_df);
    const uint32_t v_tile_bytes = tt::tile_size(v_df);

    const uint32_t tv_page_bytes = in.tv_lens.buffer()->page_size();
    const uint32_t pt_page_bytes = in.cross_pt.buffer()->page_size();
    const uint32_t tv_aligned = ((tv_page_bytes + 63u) / 64u) * 64u;
    const uint32_t pt_aligned = ((pt_page_bytes + 63u) / 64u) * 64u;
    const uint32_t wscratch_bytes = tv_aligned + pt_aligned;

    auto make_cb = [&](uint32_t idx, uint32_t n_pages, tt::DataFormat df, uint32_t psize) {
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(n_pages * psize, {{idx, df}}).set_page_size(idx, psize));
    };

    make_cb(tt::CBIndex::c_0, 4, bf16_df, bf16_bytes);                     // cb_q_in
    make_cb(tt::CBIndex::c_1, 64, k_df, k_tile_bytes);                     // cb_k
    make_cb(tt::CBIndex::c_2, 64, v_df, v_tile_bytes);                     // cb_v
    make_cb(tt::CBIndex::c_3, 1, tt::DataFormat::UInt32, tv_aligned);      // cb_cur_pos
    make_cb(tt::CBIndex::c_4, 1, bf16_df, bf16_bytes);                     // cb_mask
    make_cb(tt::CBIndex::c_5, 1, bf16_df, bf16_bytes);                     // cb_scaler
    make_cb(tt::CBIndex::c_6, 1, tt::DataFormat::UInt32, pt_aligned);      // cb_pt
    make_cb(tt::CBIndex::c_7, 1, tt::DataFormat::UInt32, wscratch_bytes);  // cb_wscratch
    make_cb(tt::CBIndex::c_8, 4, bf16_df, bf16_bytes);                     // cb_qn (cqn_scaled)
    make_cb(tt::CBIndex::c_16, 4, bf16_df, bf16_bytes);                    // cb_out_h
    make_cb(tt::CBIndex::c_24, 4, bf16_df, bf16_bytes);                    // cb_q_scaled
    make_cb(tt::CBIndex::c_25, 16, bf16_df, bf16_bytes);                   // cb_s
    make_cb(tt::CBIndex::c_26, 16, bf16_df, bf16_bytes);                   // cb_p
    make_cb(tt::CBIndex::c_27, 1, bf16_df, bf16_bytes);                    // cb_max
    make_cb(tt::CBIndex::c_28, 1, bf16_df, bf16_bytes);                    // cb_inv_sum
    make_cb(tt::CBIndex::c_29, 4, bf16_df, bf16_bytes);                    // cb_o_raw
    make_cb(tt::CBIndex::c_30, 1, bf16_df, bf16_bytes);                    // cb_tmp1

    const uint32_t one_pair = 0x3f803f80u;
    uint32_t scale_bits = 0, inv_hd_bits = 0, eps_bits = 0;
    float scale_f = 0.08838834764831845f;
    float inv_hd_f = 1.0f / 128.0f;
    float eps_f = attrs.eps;
    std::memcpy(&scale_bits, &scale_f, sizeof(uint32_t));
    std::memcpy(&inv_hd_bits, &inv_hd_f, sizeof(uint32_t));
    std::memcpy(&eps_bits, &eps_f, sizeof(uint32_t));

    std::vector<uint32_t> reader_ct = {attrs.H, tv_page_bytes, pt_page_bytes, k_tile_bytes, v_tile_bytes, one_pair};
    TensorAccessorArgs(in.cross_k.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.cross_v.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.cross_pt.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.tv_lens.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.pcq.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.cqn_scaled.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {attrs.H, attrs.S_p, tv_page_bytes, pt_page_bytes, k_tile_bytes, v_tile_bytes};
    TensorAccessorArgs(in.cross_k.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.cross_v.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.cross_pt.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.tv_lens.buffer()).append_to(writer_ct);
    TensorAccessorArgs(out.buffer()).append_to(writer_ct);

    // Reuses compute_dec_cross_sdpa.cpp verbatim with KV=1, FUSE_QNORM=1, SEQS_PER_CORE=1, NUM_CORES=1, core_id=0!
    std::vector<uint32_t> compute_ct = {1u, scale_bits, 1u, inv_hd_bits, eps_bits, 1u, 1u};

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto reader_id = CreateKernel(program, kdir + "reader_p6_cross_sdpa.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, kdir + "writer_p6_cross_sdpa.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_dec_cross_sdpa.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = attrs.lofi ? MathFidelity::LoFi : MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct});

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    const uint32_t ak = in.cross_k.buffer()->address();
    const uint32_t av = in.cross_v.buffer()->address();
    const uint32_t apt = in.cross_pt.buffer()->address();
    const uint32_t atv = in.tv_lens.buffer()->address();
    const uint32_t aq = in.pcq.buffer()->address();
    const uint32_t aqn = in.cqn_scaled.buffer()->address();
    const uint32_t aout = out.buffer()->address();
    for (uint32_t c = 0; c < num_cores; ++c) {
        SetRuntimeArgs(program, reader_id, cores[c], {ak, av, apt, atv, aq, aqn, c});
        SetRuntimeArgs(program, writer_id, cores[c], {ak, av, apt, atv, aout, c});
        SetRuntimeArgs(program, compute_id, cores[c], {0u});
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, compute_id, num_cores}};
}

void Ct2P6CrossSdpaProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2P6CrossSdpaParams&, const Ct2P6CrossSdpaInputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.pcq.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, sv.num_cores, true);
    const uint32_t ak = in.cross_k.buffer()->address();
    const uint32_t av = in.cross_v.buffer()->address();
    const uint32_t apt = in.cross_pt.buffer()->address();
    const uint32_t atv = in.tv_lens.buffer()->address();
    const uint32_t aq = in.pcq.buffer()->address();
    const uint32_t aqn = in.cqn_scaled.buffer()->address();
    const uint32_t aout = out.buffer()->address();
    for (uint32_t c = 0; c < sv.num_cores; ++c) {
        auto& ra = GetRuntimeArgs(program, sv.reader_id, cores[c]);
        ra[0] = ak;
        ra[1] = av;
        ra[2] = apt;
        ra[3] = atv;
        ra[4] = aq;
        ra[5] = aqn;
        auto& wa = GetRuntimeArgs(program, sv.writer_id, cores[c]);
        wa[0] = ak;
        wa[1] = av;
        wa[2] = apt;
        wa[3] = atv;
        wa[4] = aout;
    }
}

// =========================================================================
// Op 18: Ct2P6SelfSdpaFill (B*KV-core fused prompt self-attention + BFP8 self-KV fill)
// =========================================================================
void Ct2P6SelfSdpaFillDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    const CoreCoord grid = in.pqkv.device()->compute_with_storage_grid_size();
    const uint32_t max_cores = grid.x * grid.y;
    TT_FATAL(in.pqkv.layout() == Layout::TILE && in.sqn.layout() == Layout::TILE && in.skn.layout() == Layout::TILE,
             "pqkv/sqn/skn TILE");
    const bool p6_k_ok = (in.self_k_cache.dtype() == DataType::BFLOAT8_B || in.self_k_cache.dtype() == DataType::BFLOAT4_B);
    const bool p6_v_ok = (in.self_v_cache.dtype() == DataType::BFLOAT8_B || in.self_v_cache.dtype() == DataType::BFLOAT4_B);
    TT_FATAL(p6_k_ok && p6_v_ok && in.self_k_cache.dtype() == in.self_v_cache.dtype(),
             "self_k/v cache must both be BFP8 or both be BFP4");
    TT_FATAL(attrs.B > 0 && attrs.KV > 0 && (attrs.H % attrs.KV) == 0 && (attrs.B * attrs.KV) <= max_cores &&
                 attrs.S_p > 0 && attrs.S_p <= 16u,
             "invalid B/H/KV/S_p for ct2_p6_self_sdpa_fill");
}

TensorSpec Ct2P6SelfSdpaFillDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t&) {
    return TensorSpec(
        Shape({1, 1, attrs.B * TILE_HEIGHT, attrs.H * 128u}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig(BufferType::L1)));
}

Tensor Ct2P6SelfSdpaFillDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.pqkv.device());
}

Ct2P6SelfSdpaFillProgramFactory::cached_program_t Ct2P6SelfSdpaFillProgramFactory::create(
    const Ct2P6SelfSdpaFillParams& attrs, const Ct2P6SelfSdpaFillInputs& in, Tensor& out) {
    Program program = CreateProgram();
    const CoreCoord grid = in.pqkv.device()->compute_with_storage_grid_size();
    const uint32_t num_cores = attrs.B * attrs.KV;
    const uint32_t G = attrs.H / attrs.KV;
    auto all_cores = num_cores_to_corerangeset(num_cores, grid, true);

    const tt::DataFormat bf16_df = tt::DataFormat::Float16_b;
    const bool p6_bfp4 = (in.self_k_cache.dtype() == DataType::BFLOAT4_B);
    const tt::DataFormat cache_df = p6_bfp4 ? tt::DataFormat::Bfp4_b : tt::DataFormat::Bfp8_b;
    const uint32_t bf16_bytes = tt::tile_size(bf16_df);
    const uint32_t cache_bytes = tt::tile_size(cache_df);
    const uint32_t pt_page_bytes = in.self_pt.buffer()->page_size();
    const uint32_t pt_aligned = ((pt_page_bytes + 63u) / 64u) * 64u;

    auto make_cb = [&](uint32_t idx, uint32_t n_pages, tt::DataFormat df, uint32_t psize) {
        CreateCircularBuffer(
            program, all_cores, CircularBufferConfig(n_pages * psize, {{idx, df}}).set_page_size(idx, psize));
    };

    make_cb(tt::CBIndex::c_0, 4, bf16_df, bf16_bytes);                   // cb_k_in
    make_cb(tt::CBIndex::c_1, 4, bf16_df, bf16_bytes);                   // cb_v_in
    make_cb(tt::CBIndex::c_2, 4, bf16_df, bf16_bytes);                   // cb_sqn
    make_cb(tt::CBIndex::c_3, 4, bf16_df, bf16_bytes);                   // cb_skn
    make_cb(tt::CBIndex::c_4, 4, bf16_df, bf16_bytes);                   // cb_cos
    make_cb(tt::CBIndex::c_5, 4, bf16_df, bf16_bytes);                   // cb_sin
    make_cb(tt::CBIndex::c_6, 1, bf16_df, bf16_bytes);                   // cb_tm
    make_cb(tt::CBIndex::c_7, G * 4, bf16_df, bf16_bytes);               // cb_q_in
    make_cb(tt::CBIndex::c_8, 1, bf16_df, bf16_bytes);                   // cb_scaler
    make_cb(tt::CBIndex::c_9, 1, bf16_df, bf16_bytes);                   // cb_mask
    make_cb(tt::CBIndex::c_10, 1, tt::DataFormat::UInt32, pt_aligned);   // cb_pt
    make_cb(tt::CBIndex::c_16, 4, cache_df, cache_bytes);                // cb_k_bfp8/4
    make_cb(tt::CBIndex::c_17, 4, cache_df, cache_bytes);                // cb_v_bfp8/4
    make_cb(tt::CBIndex::c_18, G * 4, bf16_df, bf16_bytes);              // cb_out
    make_cb(tt::CBIndex::c_24, 4, bf16_df, bf16_bytes);                  // cb_k_bf16
    make_cb(tt::CBIndex::c_25, 4, bf16_df, bf16_bytes);                  // cb_q_rot
    make_cb(tt::CBIndex::c_26, 1, bf16_df, bf16_bytes);                  // cb_tmp1
    make_cb(tt::CBIndex::c_27, 1, bf16_df, bf16_bytes);                  // cb_inv_rms
    make_cb(tt::CBIndex::c_28, 4, bf16_df, bf16_bytes);                  // cb_tmp
    make_cb(tt::CBIndex::c_29, 4, bf16_df, bf16_bytes);                  // cb_norm
    make_cb(tt::CBIndex::c_30, 4, bf16_df, bf16_bytes);                  // cb_rot
    make_cb(tt::CBIndex::c_31, 1, bf16_df, bf16_bytes);                  // cb_s

    const uint32_t one_pair = 0x3f803f80u;
    uint32_t scale_bits = 0, inv_hd_bits = 0, eps_bits = 0;
    float scale_f = attrs.scale;
    float inv_hd_f = 1.0f / 128.0f;
    float eps_f = attrs.eps;
    std::memcpy(&scale_bits, &scale_f, sizeof(uint32_t));
    std::memcpy(&inv_hd_bits, &inv_hd_f, sizeof(uint32_t));
    std::memcpy(&eps_bits, &eps_f, sizeof(uint32_t));

    std::vector<uint32_t> reader_ct = {attrs.H, attrs.KV, one_pair};
    TensorAccessorArgs(in.pqkv.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.sqn.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.skn.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.p_cos.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.p_sin.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.p_tm.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = {attrs.H, attrs.KV, attrs.S_p, pt_page_bytes, cache_bytes};
    TensorAccessorArgs(in.self_k_cache.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.self_v_cache.buffer()).append_to(writer_ct);
    TensorAccessorArgs(in.self_pt.buffer()).append_to(writer_ct);
    TensorAccessorArgs(out.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct = {G, scale_bits, inv_hd_bits, eps_bits};

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto reader_id = CreateKernel(program, kdir + "reader_p6_self_sdpa.cpp", all_cores, ReaderDataMovementConfig(reader_ct));
    auto writer_id = CreateKernel(program, kdir + "writer_p6_self_sdpa.cpp", all_cores, WriterDataMovementConfig(writer_ct));
    auto compute_id = CreateKernel(
        program,
        kdir + "compute_p6_self_sdpa.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi2,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = compute_ct});

    auto cores = corerange_to_cores(all_cores, num_cores, true);
    const uint32_t aqkv = in.pqkv.buffer()->address();
    const uint32_t asqn = in.sqn.buffer()->address();
    const uint32_t askn = in.skn.buffer()->address();
    const uint32_t acos = in.p_cos.buffer()->address();
    const uint32_t asin = in.p_sin.buffer()->address();
    const uint32_t atm = in.p_tm.buffer()->address();
    const uint32_t akc = in.self_k_cache.buffer()->address();
    const uint32_t avc = in.self_v_cache.buffer()->address();
    const uint32_t apt = in.self_pt.buffer()->address();
    const uint32_t aout = out.buffer()->address();
    for (uint32_t c = 0; c < num_cores; ++c) {
        SetRuntimeArgs(program, reader_id, cores[c], {aqkv, asqn, askn, acos, asin, atm, c});
        SetRuntimeArgs(program, writer_id, cores[c], {akc, avc, apt, aout, c});
    }

    return cached_program_t{std::move(program), {reader_id, writer_id, compute_id, num_cores}};
}

void Ct2P6SelfSdpaFillProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2P6SelfSdpaFillParams&, const Ct2P6SelfSdpaFillInputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.pqkv.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, sv.num_cores, true);
    const uint32_t aqkv = in.pqkv.buffer()->address();
    const uint32_t asqn = in.sqn.buffer()->address();
    const uint32_t askn = in.skn.buffer()->address();
    const uint32_t acos = in.p_cos.buffer()->address();
    const uint32_t asin = in.p_sin.buffer()->address();
    const uint32_t atm = in.p_tm.buffer()->address();
    const uint32_t akc = in.self_k_cache.buffer()->address();
    const uint32_t avc = in.self_v_cache.buffer()->address();
    const uint32_t apt = in.self_pt.buffer()->address();
    const uint32_t aout = out.buffer()->address();
    for (uint32_t c = 0; c < sv.num_cores; ++c) {
        auto& ra = GetRuntimeArgs(program, sv.reader_id, cores[c]);
        ra[0] = aqkv;
        ra[1] = asqn;
        ra[2] = askn;
        ra[3] = acos;
        ra[4] = asin;
        ra[5] = atm;
        auto& wa = GetRuntimeArgs(program, sv.writer_id, cores[c]);
        wa[0] = akc;
        wa[1] = avc;
        wa[2] = apt;
        wa[3] = aout;
    }
}

}  // namespace ttnn::experimental::prim

namespace ttnn::operations::experimental::transformer {

Tensor ct2_sub_reshape_mask(const Tensor& y_pw, const Tensor& tv_lens, uint32_t B, uint32_t Tp) {
    using Op = ttnn::experimental::prim::Ct2SubReshapeMaskDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.B = B, .Tp = Tp},
        Op::tensor_args_t{.y_pw = y_pw, .tv_lens = tv_lens});
}

Tensor ct2_dec_cross_sdpa(
    const Tensor& cq_sh,
    const Tensor& cross_k,
    const Tensor& cross_v,
    const Tensor& cross_pt,
    const Tensor& cpos_dev,
    float scale,
    uint32_t B_dec,
    uint32_t H,
    uint32_t KV,
    bool lofi,
    std::optional<Tensor> cqn_scaled,
    float eps) {
    using Op = ttnn::experimental::prim::Ct2DecCrossSdpaDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .scale = scale,
            .B_dec = B_dec,
            .H = H,
            .KV = KV,
            .lofi = lofi,
            .fuse_qnorm = cqn_scaled.has_value(),
            .eps = eps},
        Op::tensor_args_t{
            .cq_sh = cq_sh,
            .cross_k = cross_k,
            .cross_v = cross_v,
            .cross_pt = cross_pt,
            .cpos_dev = cpos_dev,
            .cqn_scaled = std::move(cqn_scaled)});
}

Tensor ct2_enc_sdpa_concat(
    const Tensor& q,
    const Tensor& k,
    const Tensor& qkv_or_v,
    const Tensor& tv_lens,
    uint32_t B,
    uint32_t Tp,
    uint32_t H,
    bool v_from_qkv,
    bool out_bfp8,
    bool fp32_acc) {
    using Op = ttnn::experimental::prim::Ct2EncSdpaConcatDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .B = B,
            .Tp = Tp,
            .H = H,
            .v_from_qkv = v_from_qkv,
            .out_bfp8 = out_bfp8,
            .fp32_acc = fp32_acc},
        Op::tensor_args_t{
            .q = q,
            .k = k,
            .qkv_or_v = qkv_or_v,
            .tv_lens = tv_lens});
}

Tensor ct2_p6_cross_sdpa(
    const Tensor& pcq,
    const Tensor& cqn_scaled,
    const Tensor& cross_k,
    const Tensor& cross_v,
    const Tensor& cross_pt,
    const Tensor& tv_lens,
    float eps,
    uint32_t B,
    uint32_t H,
    uint32_t S_p,
    bool lofi) {
    using Op = ttnn::experimental::prim::Ct2P6CrossSdpaDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.eps = eps, .B = B, .H = H, .S_p = S_p, .lofi = lofi},
        Op::tensor_args_t{
            .pcq = pcq,
            .cqn_scaled = cqn_scaled,
            .cross_k = cross_k,
            .cross_v = cross_v,
            .cross_pt = cross_pt,
            .tv_lens = tv_lens});
}

Tensor ct2_p6_self_sdpa_fill(
    const Tensor& pqkv,
    const Tensor& sqn,
    const Tensor& skn,
    const Tensor& p_cos,
    const Tensor& p_sin,
    const Tensor& p_tm,
    const Tensor& self_k_cache,
    const Tensor& self_v_cache,
    const Tensor& self_pt,
    float eps,
    float scale,
    uint32_t B,
    uint32_t H,
    uint32_t KV,
    uint32_t S_p) {
    using Op = ttnn::experimental::prim::Ct2P6SelfSdpaFillDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.eps = eps, .scale = scale, .B = B, .H = H, .KV = KV, .S_p = S_p},
        Op::tensor_args_t{
            .pqkv = pqkv,
            .sqn = sqn,
            .skn = skn,
            .p_cos = p_cos,
            .p_sin = p_sin,
            .p_tm = p_tm,
            .self_k_cache = self_k_cache,
            .self_v_cache = self_v_cache,
            .self_pt = self_pt});
}

// =========================================================================
// Op 19: Ct2GatherTileRow (32-core fast L1 TILE row gather for p6 prompt tail)
// =========================================================================
}  // namespace ttnn::operations::experimental::transformer

namespace ttnn::experimental::prim {

void Ct2GatherTileRowDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.x.layout() == Layout::TILE && in.x.dtype() == DataType::BFLOAT16, "x TILE BF16");
    TT_FATAL(attrs.B > 0 && attrs.B <= 32 && attrs.row_idx < 32, "B in [1,32] and row_idx < 32");
}

TensorSpec Ct2GatherTileRowDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& in) {
    const uint32_t D = in.x.padded_shape()[-1];
    return TensorSpec(
        Shape({1, 1, 32, D}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig(BufferType::L1)));
}

Tensor Ct2GatherTileRowDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.x.device());
}

Ct2GatherTileRowProgramFactory::cached_program_t Ct2GatherTileRowProgramFactory::create(
    const Ct2GatherTileRowParams& attrs, const Ct2GatherTileRowInputs& in, Tensor& out) {
    Program program = CreateProgram();
    const CoreCoord grid = in.x.device()->compute_with_storage_grid_size();
    const uint32_t wt = in.x.padded_shape()[-1] / TILE_WIDTH;
    auto [num_cores, all_cores, cg1, cg2, ug1, ug2] = split_work_to_cores(grid, wt, true);

    const uint32_t tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    CreateCircularBuffer(
        program,
        all_cores,
        CircularBufferConfig(tile_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_0, tile_bytes));

    std::vector<uint32_t> writer_ct = {attrs.B, wt, attrs.row_idx};
    TensorAccessorArgs(in.x.buffer()).append_to(writer_ct);
    TensorAccessorArgs(out.buffer()).append_to(writer_ct);

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/transformer/ct2_ops/kernels/";
    auto writer_id = CreateKernel(program, kdir + "gather_tile_row.cpp", all_cores, WriterDataMovementConfig(writer_ct));

    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    uint32_t c = 0;
    for (const auto& core : cores) {
        const uint32_t cnt = cg1.contains(core) ? ug1 : ug2;
        SetRuntimeArgs(program, writer_id, core, {in.x.buffer()->address(), out.buffer()->address(), c, cnt});
        c += cnt;
    }
    return cached_program_t{std::move(program), {writer_id, num_cores}};
}

void Ct2GatherTileRowProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const Ct2GatherTileRowParams&, const Ct2GatherTileRowInputs& in, Tensor& out) {
    auto& sv = cached.shared_variables;
    auto& program = cached.program;
    const CoreCoord grid = in.x.device()->compute_with_storage_grid_size();
    auto all_cores = num_cores_to_corerangeset(sv.num_cores, grid, true);
    auto cores = corerange_to_cores(all_cores, std::nullopt, true);
    const uint32_t ax = in.x.buffer()->address();
    const uint32_t ao = out.buffer()->address();
    for (const auto& core : cores) {
        auto& wa = GetRuntimeArgs(program, sv.writer_id, core);
        wa[0] = ax;
        wa[1] = ao;
    }
}

}  // namespace ttnn::experimental::prim

namespace ttnn::operations::experimental::transformer {

Tensor ct2_gather_tile_row(const Tensor& x, uint32_t B, uint32_t row_idx) {
    using Op = ttnn::experimental::prim::Ct2GatherTileRowDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.B = B, .row_idx = row_idx},
        Op::tensor_args_t{.x = x});
}

}  // namespace ttnn::operations::experimental::transformer
