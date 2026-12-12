// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// LLK 2.0 (regen run wan22_t2v_qb2-20261211-2106): the traced variants of
// bmm_large_block_zm_fused_bias_activation_metal2.cpp (the Wan DiT's Float32 linears with a fused row bias, the text
// encoder's batched bf16 attention matmuls) have a 2.0 twin,
// tt_metal/tt-llk/llk2/kernels/bmm_large_block_zm_fused_bias_activation_metal2.cpp, driven by the same DFBs, defines
// and named args. Metal 2.0 lowering adds compile-time args, so a factory cannot recompute the kernels.json id: it
// recognises each traced variant by its whole compute spec (source, defines, named args, fidelity, Dest mode, formats)
// and passes the id as a literal. Anything else keeps the 1.0 kernel (the detection hook then prints LLK2_SWITCH_MISS).

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <tt-metalium/experimental/llk2_switch.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/data_formats/data_format.hpp>

namespace ttnn::prim::llk2_bmm {

inline constexpr const char* kKernel =
    "tt_metal/tt-llk/llk2/kernels/bmm_large_block_zm_fused_bias_activation_metal2.cpp";

struct Variant {
    const char* id;
    tt::tt_metal::MathFidelity fidelity;
    bool fp32_dest;
    tt::DataFormat format;  // every operand's
    std::map<std::string, std::string> defines;
    std::map<std::string, uint32_t> args;
};

inline const std::vector<Variant>& variants() {
    static const std::vector<Variant> v{
        {"matmul_bmm_large_block_zm_fused_bias_activation_metal2_3bfb4bd3",
         tt::tt_metal::MathFidelity::HiFi4,
         true,
         tt::DataFormat::Float32,
         {{"FP32_DEST_ACC_EN", "1"}, {"FUSE_BIAS", "1"}, {"MM_PARTIALS_RELOAD_ALIAS", "1"}, {"PACKER_L1_ACC", "1"}},
         {{"batch", 1},
          {"bias_ntiles", 9},
          {"get_batch_from_reader", 0},
          {"in0_block_num_tiles", 1},
          {"in0_block_w", 1},
          {"in0_num_subblocks", 1},
          {"in0_subblock_num_tiles", 1},
          {"in1_block_num_tiles", 9},
          {"in1_block_w", 9},
          {"in1_num_subblocks", 3},
          {"num_blocks_h_dim", 1},
          {"num_blocks_inner_dim", 80},
          {"num_blocks_w_dim", 1},
          {"out_block_num_tiles", 9},
          {"out_subblock_h", 1},
          {"out_subblock_num_tiles", 3},
          {"out_subblock_w", 3},
          {"row_broadcast_bias", 1},
          {"untilize_out", 0}}},
        {"matmul_bmm_large_block_zm_fused_bias_activation_metal2_73ad9215",
         tt::tt_metal::MathFidelity::HiFi4,
         true,
         tt::DataFormat::Float32,
         {{"FP32_DEST_ACC_EN", "1"}, {"FUSE_BIAS", "1"}, {"MM_PARTIALS_RELOAD_ALIAS", "1"}},
         {{"batch", 1},
          {"bias_ntiles", 2},
          {"get_batch_from_reader", 0},
          {"in0_block_num_tiles", 8},
          {"in0_block_w", 8},
          {"in0_num_subblocks", 1},
          {"in0_subblock_num_tiles", 8},
          {"in1_block_num_tiles", 16},
          {"in1_block_w", 2},
          {"in1_num_subblocks", 1},
          {"num_blocks_h_dim", 1},
          {"num_blocks_inner_dim", 1},
          {"num_blocks_w_dim", 1},
          {"out_block_num_tiles", 2},
          {"out_subblock_h", 1},
          {"out_subblock_num_tiles", 2},
          {"out_subblock_w", 2},
          {"row_broadcast_bias", 1},
          {"untilize_out", 0}}},
        {"matmul_bmm_large_block_zm_fused_bias_activation_metal2_c023b136",
         tt::tt_metal::MathFidelity::HiFi4,
         true,
         tt::DataFormat::Float32,
         {{"FP32_DEST_ACC_EN", "1"}, {"FUSE_BIAS", "1"}, {"MM_PARTIALS_RELOAD_ALIAS", "1"}, {"PACKER_L1_ACC", "1"}},
         {{"batch", 1},
          {"bias_ntiles", 1},
          {"get_batch_from_reader", 0},
          {"in0_block_num_tiles", 16},
          {"in0_block_w", 16},
          {"in0_num_subblocks", 1},
          {"in0_subblock_num_tiles", 16},
          {"in1_block_num_tiles", 16},
          {"in1_block_w", 1},
          {"in1_num_subblocks", 1},
          {"num_blocks_h_dim", 1},
          {"num_blocks_inner_dim", 10},
          {"num_blocks_w_dim", 1},
          {"out_block_num_tiles", 1},
          {"out_subblock_h", 1},
          {"out_subblock_num_tiles", 1},
          {"out_subblock_w", 1},
          {"row_broadcast_bias", 1},
          {"untilize_out", 0}}},
        {"matmul_bmm_large_block_zm_fused_bias_activation_metal2_ac1d5ada",
         tt::tt_metal::MathFidelity::HiFi2,
         false,
         tt::DataFormat::Float16_b,
         {{"PACKER_L1_ACC", "1"}},
         {{"batch", 1},
          {"get_batch_from_reader", 0},
          {"in0_block_num_tiles", 16},
          {"in0_block_w", 1},
          {"in0_num_subblocks", 4},
          {"in0_subblock_num_tiles", 4},
          {"in1_block_num_tiles", 2},
          {"in1_block_w", 2},
          {"in1_num_subblocks", 1},
          {"num_blocks_h_dim", 1},
          {"num_blocks_inner_dim", 16},
          {"num_blocks_w_dim", 1},
          {"out_block_num_tiles", 32},
          {"out_subblock_h", 4},
          {"out_subblock_num_tiles", 8},
          {"out_subblock_w", 2},
          {"untilize_out", 0}}},
        {"matmul_bmm_large_block_zm_fused_bias_activation_metal2_5c494407",
         tt::tt_metal::MathFidelity::HiFi2,
         false,
         tt::DataFormat::Float16_b,
         {{"PACKER_L1_ACC", "1"}},
         {{"batch", 32},
          {"bias_ntiles", 2},
          {"get_batch_from_reader", 0},
          {"in0_block_num_tiles", 2},
          {"in0_block_w", 1},
          {"in0_num_subblocks", 1},
          {"in0_subblock_num_tiles", 2},
          {"in1_block_num_tiles", 2},
          {"in1_block_w", 2},
          {"in1_num_subblocks", 1},
          {"num_blocks_h_dim", 1},
          {"num_blocks_inner_dim", 2},
          {"num_blocks_w_dim", 1},
          {"out_block_num_tiles", 4},
          {"out_subblock_h", 2},
          {"out_subblock_num_tiles", 4},
          {"out_subblock_w", 2},
          {"untilize_out", 0}}},
    };
    return v;
}

// The kernels.json id of the traced variant this bmm compute spec is, or nullptr. formats: the operands' data
// formats (in0, in1, out, partials and, with a bias, bias); every one must be the variant's.
inline const char* variant_id(
    tt::ARCH arch, const tt::tt_metal::KernelSpec& compute, const std::vector<tt::DataFormat>& formats) {
    const std::string_view source = "matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation_metal2.cpp";
    const auto* file = std::get_if<std::filesystem::path>(&compute.source);
    const auto* hw = std::get_if<tt::tt_metal::ComputeHardwareConfig>(&compute.hw_config);
    if (arch != tt::ARCH::BLACKHOLE || file == nullptr || hw == nullptr || !hw->double_buffer_dest) {
        return nullptr;
    }
    const std::string path = file->generic_string();
    if (path.size() < source.size() || path.compare(path.size() - source.size(), source.size(), source) != 0) {
        return nullptr;
    }
    std::map<std::string, std::string> defines;
    for (const auto& [k, val] : compute.compiler_options.defines) {
        defines.emplace(k, val);
    }
    std::map<std::string, uint32_t> args;
    for (const auto& [k, val] : compute.compile_time_args) {
        args.emplace(k, val.to_uint32());
    }
    for (const auto& v : variants()) {
        if (v.fidelity != hw->fpu_math_fidelity || v.fp32_dest != hw->enable_32_bit_dest || v.defines != defines ||
            v.args != args) {
            continue;
        }
        // A mismatch on any field moves on to the next row (rows may share every other field).
        bool formats_match = true;
        for (const auto f : formats) {
            formats_match = formats_match && f == v.format;
        }
        if (!formats_match) {
            continue;
        }
        return v.id;
    }
    return nullptr;
}

// With the switch on, a traced variant compiles the 2.0 twin instead: same DFBs, args, defines and data movement; the
// 2.0 kernel also reads its Dest mode and fidelity from two defines.
inline void select(
    tt::ARCH arch,
    tt::tt_metal::KernelSpec& compute,
    const tt::tt_metal::experimental::llk2::Switch& llk2,
    const std::vector<tt::DataFormat>& formats) {
    if (!llk2.on) {
        return;
    }
    const char* id = variant_id(arch, compute, formats);
    if (id == nullptr || !llk2.use_llk2(id)) {
        return;
    }
    const auto& hw = std::get<tt::tt_metal::ComputeHardwareConfig>(compute.hw_config);
    compute.source = std::filesystem::path(kKernel);
    compute.compiler_options.defines.emplace("LLK2_DEST_FP32", hw.enable_32_bit_dest ? "1" : "0");
    compute.compiler_options.defines.emplace(
        "LLK2_MATH_FIDELITY", std::to_string(static_cast<int>(hw.fpu_math_fidelity)));
}

}  // namespace ttnn::prim::llk2_bmm
