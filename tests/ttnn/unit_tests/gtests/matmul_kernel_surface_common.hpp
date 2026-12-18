// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/matmul/device/config/model/matmul_candidates.hpp"
#include "ttnn/operations/matmul/device/config/model/matmul_model_hook.hpp"
#include "ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_2d_program_factory.hpp"
#include "ttnn/operations/matmul/device/matmul_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_spec.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::matmul::model::surface {

using TtDataType = tt::tt_metal::DataType;
using tt::tt_metal::ComputeHardwareConfig;
using tt::tt_metal::DataMovementHardwareConfig;
using tt::tt_metal::KernelSpec;
using tt::tt_metal::Layout;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::ProgramSpec;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;
using unary::UnaryOpType;
using unary::UnaryWithParam;
using json = nlohmann::json;

inline constexpr std::uint32_t kTile = 32;
inline constexpr std::uint32_t kBudget = 1461120 - 16 * 1024;

enum class In0Place { kInterleaved, kBlockSharded, kHeightSharded };
enum class In1Place { kInterleaved, kL1WidthSharded, kDramWidthSharded, kDramHeightSharded };

struct Shape2 {
    const char* name;
    ttnn::Shape a, b;
    TtDataType a_dtype = TtDataType::BFLOAT16, b_dtype = TtDataType::BFLOAT16;
    MemoryConfig a_mem = ttnn::DRAM_MEMORY_CONFIG;
    bool transpose_a = false, transpose_b = false;
    In0Place in0 = In0Place::kInterleaved;
    In1Place in1 = In1Place::kInterleaved;
};

struct Knobs {
    bool bias = false;
    TtDataType bias_dtype = TtDataType::BFLOAT16;
    std::optional<UnaryOpType> activation;
    std::optional<float> activation_param;
    bool transpose_mcast = false;
    TtDataType out_dtype = TtDataType::BFLOAT16;
    MemoryConfig out_mem = ttnn::DRAM_MEMORY_CONFIG;
    MathFidelity fidelity = MathFidelity::HiFi2;
    bool fp32_acc = false;
    bool packer_l1_acc = true;
    bool untilize_out = false;
};

inline model::DataType model_dtype(TtDataType t) {
    switch (t) {
        case TtDataType::BFLOAT8_B: return model::DataType::kBfloat8B;
        case TtDataType::BFLOAT4_B: return model::DataType::kBfloat4B;
        case TtDataType::FLOAT32: return model::DataType::kFloat32;
        default: return model::DataType::kBfloat16;
    }
}

inline Fidelity model_fidelity(MathFidelity f) {
    switch (f) {
        case MathFidelity::LoFi: return Fidelity::kLoFi;
        case MathFidelity::HiFi2: return Fidelity::kHiFi2;
        case MathFidelity::HiFi3: return Fidelity::kHiFi3;
        default: return Fidelity::kHiFi4;
    }
}

inline std::uint32_t div_up_tile(std::uint32_t x, std::uint32_t tile) { return (x + tile - 1) / tile; }

inline MatmulDesc desc_of(const Shape2& s, const Knobs& k) {
    MatmulDesc p;
    p.rank_a = static_cast<std::uint32_t>(s.a.rank());
    p.rank_b = static_cast<std::uint32_t>(s.b.rank());
    p.batch_a = static_cast<std::uint32_t>(s.a.volume() / (static_cast<std::uint64_t>(s.a[-2]) * s.a[-1]));
    p.batch_b = static_cast<std::uint32_t>(s.b.volume() / (static_cast<std::uint64_t>(s.b[-2]) * s.b[-1]));
    p.Mt = div_up_tile(s.transpose_a ? s.a[-1] : s.a[-2], kTile);
    p.Kt = div_up_tile(s.transpose_a ? s.a[-2] : s.a[-1], kTile);
    p.Nt = div_up_tile(s.transpose_b ? s.b[-2] : s.b[-1], kTile);
    p.in0 = model_dtype(s.a_dtype);
    p.in1 = model_dtype(s.b_dtype);
    p.out = model_dtype(k.out_dtype);
    p.transpose_a = s.transpose_a;
    p.fidelity = model_fidelity(k.fidelity);
    p.fp32_dest_acc = k.fp32_acc;
    p.packer_l1_acc = k.packer_l1_acc;
    p.a.in_l1 = s.a_mem.buffer_type() == tt::tt_metal::BufferType::L1;
    p.out_place.in_l1 = k.out_mem.buffer_type() == tt::tt_metal::BufferType::L1;
    p.out_place.sharded = k.out_mem.is_sharded();
    return p;
}

inline std::vector<Shape2> shapes() {
    using S = ttnn::Shape;
    std::vector<Shape2> v;
    v.push_back({"prefill", S(ttnn::Array4D{1, 1, 1024, 4096}), S(ttnn::Array4D{1, 1, 4096, 2048})});
    v.push_back(
        {"prefill bfp8 B",
         S(ttnn::Array4D{1, 1, 1024, 2048}),
         S(ttnn::Array4D{1, 1, 2048, 4096}),
         TtDataType::BFLOAT16,
         TtDataType::BFLOAT8_B});
    v.push_back({"square small", S(ttnn::Array4D{1, 1, 256, 256}), S(ttnn::Array4D{1, 1, 256, 256})});
    v.push_back({"batched", S(ttnn::Array4D{1, 4, 256, 512}), S(ttnn::Array4D{1, 1, 512, 1024})});
    v.push_back({"A in L1", S(ttnn::Array4D{1, 1, 512, 512}), S(ttnn::Array4D{1, 1, 512, 1024})});
    v.back().a_mem = ttnn::L1_MEMORY_CONFIG;
    v.push_back({"transposed A", S(ttnn::Array4D{1, 1, 1024, 512}), S(ttnn::Array4D{1, 1, 1024, 1024})});
    v.back().transpose_a = true;
    v.push_back({"transposed B", S(ttnn::Array4D{1, 1, 512, 1024}), S(ttnn::Array4D{1, 1, 2048, 1024})});
    v.back().transpose_b = true;
    v.push_back(
        {"fp32 inputs",
         S(ttnn::Array4D{1, 1, 256, 512}),
         S(ttnn::Array4D{1, 1, 512, 512}),
         TtDataType::FLOAT32,
         TtDataType::FLOAT32});
    v.push_back({"unaligned", S(ttnn::Array4D{1, 1, 250, 1000}), S(ttnn::Array4D{1, 1, 1000, 500})});
    v.push_back({"batch-broadcast B", S(ttnn::Array4D{2, 1, 256, 512}), S(ttnn::Array4D{1, 4, 512, 512})});
    v.push_back({"in0 block-sharded", S(ttnn::Array4D{1, 1, 1024, 1024}), S(ttnn::Array4D{1, 1, 1024, 1024})});
    v.back().in0 = In0Place::kBlockSharded;
    v.push_back({"in0 height-sharded", S(ttnn::Array4D{1, 1, 1024, 256}), S(ttnn::Array4D{1, 1, 256, 1024})});
    v.back().in0 = In0Place::kHeightSharded;
    v.push_back({"in1 L1 width-sharded", S(ttnn::Array4D{1, 1, 256, 256}), S(ttnn::Array4D{1, 1, 256, 1024})});
    v.back().in1 = In1Place::kL1WidthSharded;
    v.push_back({"in0 height + in1 L1 width", S(ttnn::Array4D{1, 1, 512, 256}), S(ttnn::Array4D{1, 1, 256, 1024})});
    v.back().in0 = In0Place::kHeightSharded;
    v.back().in1 = In1Place::kL1WidthSharded;
    v.push_back({"in1 DRAM width-sharded", S(ttnn::Array4D{1, 1, 512, 1024}), S(ttnn::Array4D{1, 1, 1024, 2048})});
    v.back().in1 = In1Place::kDramWidthSharded;
    v.push_back({"in1 DRAM height-sharded", S(ttnn::Array4D{1, 8, 256, 512}), S(ttnn::Array4D{1, 8, 512, 512})});
    v.back().in1 = In1Place::kDramHeightSharded;
    v.push_back(
        {"in1 DRAM width-sharded bfp8",
         S(ttnn::Array4D{1, 1, 256, 2048}),
         S(ttnn::Array4D{1, 1, 2048, 4096}),
         TtDataType::BFLOAT16,
         TtDataType::BFLOAT8_B});
    v.back().in1 = In1Place::kDramWidthSharded;
    v.push_back({"pad M/N tails", S(ttnn::Array4D{1, 1, 416, 256}), S(ttnn::Array4D{1, 1, 256, 416})});
    v.push_back({"pad unaligned tails", S(ttnn::Array4D{1, 1, 400, 250}), S(ttnn::Array4D{1, 1, 250, 400})});
    v.push_back({"pad batched tails", S(ttnn::Array4D{1, 2, 416, 256}), S(ttnn::Array4D{1, 1, 256, 416})});
    v.push_back({"in0 block-sharded short", S(ttnn::Array4D{1, 1, 256, 1024}), S(ttnn::Array4D{1, 1, 1024, 1024})});
    v.back().in0 = In0Place::kBlockSharded;
    return v;
}

inline std::size_t shape_index(const char* name) {
    const auto v = shapes();
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (std::string_view(v[i].name) == name) {
            return i;
        }
    }
    throw std::runtime_error(std::string("no shape ") + name);
}

struct HandCase {
    std::size_t shape_idx, knob_idx;
    MatmulMultiCoreReuseMultiCastProgramConfig config;
};

inline MatmulMultiCoreReuseMultiCastProgramConfig blocking(
    std::size_t grid,
    std::uint32_t in0_block_w,
    std::uint32_t per_core_M,
    std::uint32_t out_block_h,
    std::uint32_t out_subblock_h,
    std::uint32_t per_core_N,
    std::uint32_t out_block_w,
    std::uint32_t out_subblock_w,
    bool fuse_batch = true) {
    MatmulMultiCoreReuseMultiCastProgramConfig c;
    c.compute_with_storage_grid_size = {grid, grid};
    c.in0_block_w = in0_block_w;
    c.per_core_M = per_core_M;
    c.out_block_h = out_block_h;
    c.out_subblock_h = out_subblock_h;
    c.per_core_N = per_core_N;
    c.out_block_w = out_block_w;
    c.out_subblock_w = out_subblock_w;
    c.fuse_batch = fuse_batch;
    return c;
}

// Configs the candidate model never proposes. The pad shapes have Mt = Nt = 13 per batch, so each
// blocking leaves a short last core, block or subblock in M and N, and the unaligned shape adds a
// partial last K tile. The short block-sharded shape sends several K blocks from one-row shards.
inline std::vector<HandCase> hand_cases() {
    const std::vector<MatmulMultiCoreReuseMultiCastProgramConfig> per_batch = {
        blocking(5, 2, 4, 2, 1, 4, 2, 2),
        blocking(5, 2, 4, 4, 2, 4, 4, 1),
        blocking(5, 4, 3, 3, 3, 6, 3, 1),
        blocking(5, 1, 6, 3, 1, 3, 3, 3),
    };
    const std::vector<std::size_t> knobs = {0, 1, 5};
    std::vector<HandCase> v;
    for (const char* name : {"pad M/N tails", "pad unaligned tails"}) {
        for (const auto& c : per_batch) {
            for (std::size_t k : knobs) {
                v.push_back({shape_index(name), k, c});
            }
        }
    }
    const std::size_t batched = shape_index("pad batched tails");
    for (std::size_t k : knobs) {
        v.push_back({batched, k, blocking(8, 2, 4, 2, 1, 4, 2, 2)});
        v.push_back({batched, k, blocking(5, 2, 4, 4, 2, 4, 4, 1, false)});
        v.push_back({shape_index("in0 block-sharded short"), k, blocking(8, 2, 1, 1, 1, 4, 4, 4)});
    }
    return v;
}

inline std::vector<Knobs> knob_variants() {
    std::vector<Knobs> v;
    v.push_back({});
    v.push_back({.bias = true});
    v.push_back({.activation = UnaryOpType::RELU});
    v.push_back({.activation = UnaryOpType::GELU});
    v.push_back({.bias = true, .activation = UnaryOpType::SILU});
    v.push_back({.transpose_mcast = true});
    v.push_back({.out_dtype = TtDataType::BFLOAT8_B});
    v.push_back({.out_dtype = TtDataType::FLOAT32, .fp32_acc = true});
    v.push_back({.out_mem = ttnn::L1_MEMORY_CONFIG});
    v.push_back({.fidelity = MathFidelity::HiFi4, .fp32_acc = true});
    v.push_back({.fidelity = MathFidelity::LoFi, .packer_l1_acc = false});
    v.push_back({.untilize_out = true});
    v.push_back({.bias = true, .out_dtype = TtDataType::FLOAT32, .fp32_acc = true});
    v.push_back({.bias = true, .bias_dtype = TtDataType::FLOAT32, .out_dtype = TtDataType::FLOAT32, .fp32_acc = true});
    v.push_back({.activation = UnaryOpType::GELU, .activation_param = 1.0f});
    v.push_back({.out_mem = ttnn::L1_BLOCK_SHARDED_MEMORY_CONFIG});
    v.push_back({.bias = true, .transpose_mcast = true, .out_mem = ttnn::L1_BLOCK_SHARDED_MEMORY_CONFIG});
    return v;
}

inline std::vector<Candidate> sample_2d(const std::vector<Candidate>& all, std::size_t n) {
    std::vector<const Candidate*> of;
    for (const auto& c : all) {
        if (c.family == Family::k2D) {
            of.push_back(&c);
        }
    }
    std::vector<Candidate> out;
    const std::size_t step = of.size() <= n ? 1 : of.size() / n;
    for (std::size_t i = 0; i < of.size() && i / step < n; i += step) {
        out.push_back(*of[i]);
    }
    return out;
}

inline MemoryConfig sharded(
    tt::tt_metal::TensorMemoryLayout layout,
    tt::tt_metal::BufferType buffer,
    tt::tt_metal::CoreCoord end,
    std::uint32_t h_tiles,
    std::uint32_t w_tiles,
    tt::tt_metal::ShardOrientation orientation = tt::tt_metal::ShardOrientation::ROW_MAJOR) {
    return MemoryConfig(
        layout,
        buffer,
        tt::tt_metal::ShardSpec(
            tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, end)),
            {h_tiles * kTile, w_tiles * kTile},
            orientation));
}

struct Placement {
    MemoryConfig a_mem, b_mem;
};

inline Placement place(
    const Shape2& s, const MatmulDesc& p, MatmulMultiCoreReuseMultiCastProgramConfig& c, std::uint32_t banks) {
    using tt::tt_metal::BufferType;
    using tt::tt_metal::TensorMemoryLayout;
    Placement out{s.a_mem, ttnn::DRAM_MEMORY_CONFIG};
    const std::uint32_t Mt = c.fuse_batch ? p.batch_a * p.Mt : p.Mt;
    const std::uint32_t nby = div_up_tile(Mt, c.per_core_M);
    const std::uint32_t nbx = div_up_tile(p.Nt, c.per_core_N);
    switch (s.in0) {
        case In0Place::kInterleaved: break;
        case In0Place::kBlockSharded: {
            const std::uint32_t shard_w = p.Kt / nbx;
            if (shard_w > 0 && shard_w % c.in0_block_w != 0) {
                c.in0_block_w = shard_w;
            }
            out.a_mem =
                c.transpose_mcast
                    ? sharded(
                          TensorMemoryLayout::BLOCK_SHARDED,
                          BufferType::L1,
                          {nby - 1, nbx - 1},
                          c.per_core_M,
                          shard_w,
                          tt::tt_metal::ShardOrientation::COL_MAJOR)
                    : sharded(
                          TensorMemoryLayout::BLOCK_SHARDED, BufferType::L1, {nbx - 1, nby - 1}, c.per_core_M, shard_w);
            break;
        }
        case In0Place::kHeightSharded:
            c.in0_block_w = p.Kt;
            out.a_mem = sharded(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, {0, nby - 1}, c.per_core_M, p.Kt);
            break;
    }
    switch (s.in1) {
        case In1Place::kInterleaved: break;
        case In1Place::kL1WidthSharded:
            c.in0_block_w = p.Kt;
            c.out_block_h = c.per_core_M;
            c.out_block_w = c.per_core_N;
            out.b_mem = sharded(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, {nbx - 1, 0}, p.Kt, c.per_core_N);
            break;
        case In1Place::kDramWidthSharded:
            out.b_mem = sharded(
                TensorMemoryLayout::WIDTH_SHARDED, BufferType::DRAM, {banks - 1, 0}, p.Kt, div_up_tile(p.Nt, banks));
            break;
        case In1Place::kDramHeightSharded:
            c.fuse_batch = false;
            out.b_mem = sharded(
                TensorMemoryLayout::HEIGHT_SHARDED,
                BufferType::DRAM,
                {banks - 1, 0},
                p.Kt * div_up_tile(p.batch_b, banks),
                p.Nt);
            break;
    }
    return out;
}

inline json knobs_json(const Shape2& s, const Knobs& k, const Candidate& c) {
    const auto& b = c.blocking;
    return {
        {"shape", s.name},
        {"bias", k.bias},
        {"bias_dtype", static_cast<int>(k.bias_dtype)},
        {"activation", k.activation ? static_cast<int>(*k.activation) : -1},
        {"activation_param", k.activation_param.value_or(0.0f)},
        {"out_sharded", k.out_mem.is_sharded()},
        {"transpose_mcast", k.transpose_mcast},
        {"out_dtype", static_cast<int>(k.out_dtype)},
        {"out_l1", k.out_mem.buffer_type() == tt::tt_metal::BufferType::L1},
        {"fidelity", static_cast<int>(k.fidelity)},
        {"fp32_acc", k.fp32_acc},
        {"packer_l1_acc", k.packer_l1_acc},
        {"untilize_out", k.untilize_out},
        {"grid", {c.grid_x, c.grid_y}},
        {"blocking",
         {b.per_core_M, b.per_core_N, b.in0_block_w, b.out_block_h, b.out_block_w, b.out_subblock_h, b.out_subblock_w}},
        {"fuse_batch", c.fuse_batch},
        {"in0_place", static_cast<int>(s.in0)},
        {"in1_place", static_cast<int>(s.in1)}};
}

inline std::size_t node_count(const tt::tt_metal::Nodes& nodes) {
    return std::visit(
        [](const auto& n) -> std::size_t {
            using T = std::decay_t<decltype(n)>;
            if constexpr (std::is_same_v<T, tt::tt_metal::NodeCoord>) {
                return 1;
            } else if constexpr (std::is_same_v<T, tt::tt_metal::NodeRange>) {
                return n.size();
            } else {
                return n.num_cores();
            }
        },
        nodes);
}

inline json kernel_json(const ProgramSpec& spec, const KernelSpec& k) {
    json j;
    j["kernel"] = *k.unique_id;
    j["source"] = std::holds_alternative<std::filesystem::path>(k.source)
                      ? std::get<std::filesystem::path>(k.source).string()
                      : std::string("<inline>");
    j["num_threads"] = k.num_threads;
    j["opt_level"] = static_cast<int>(k.compiler_options.opt_level);
    json defines = json::object();
    for (const auto& [name, value] : k.compiler_options.defines) {
        defines[name] = value;
    }
    j["defines"] = defines;
    json cta = json::object();
    for (const auto& [name, value] : k.compile_time_args) {
        cta[name] = value.to_uint32();
    }
    j["ct_args"] = cta;
    json ctaa = json::object();
    for (const auto& [name, value] : k.compile_time_array_args) {
        json arr = json::array();
        for (std::size_t i = 0; i < value.size(); ++i) {
            arr.push_back(value[i].to_uint32());
        }
        ctaa[name] = arr;
    }
    j["ct_array_args"] = ctaa;
    json dfbs = json::array();
    for (const auto& binding : k.dfb_bindings) {
        json d = {
            {"accessor", binding.accessor_name},
            {"dfb", *binding.dfb_spec_name},
            {"endpoint", binding.endpoint_type == tt::tt_metal::DFBEndpointType::PRODUCER ? "producer" : "consumer"},
            {"access", static_cast<int>(binding.access_pattern)},
            {"block_size", binding.block_size}};
        for (const auto& buffer : spec.dataflow_buffers) {
            if (buffer.unique_id == binding.dfb_spec_name) {
                d["entry_size"] = buffer.entry_size;
                d["num_entries"] = buffer.num_entries;
                d["format"] = buffer.data_format_metadata ? static_cast<int>(*buffer.data_format_metadata) : -1;
                d["borrowed"] = buffer.borrowed_from.has_value();
            }
        }
        dfbs.push_back(d);
    }
    j["dfbs"] = dfbs;
    json tensors = json::array();
    for (const auto& t : k.tensor_bindings) {
        tensors.push_back({{"accessor", t.accessor_name}, {"param", *t.tensor_parameter_name}});
    }
    j["tensors"] = tensors;
    json semaphores = json::array();
    for (const auto& s : k.semaphore_bindings) {
        semaphores.push_back(s.accessor_name);
    }
    j["semaphores"] = semaphores;
    j["rt_args"] = k.runtime_arg_schema.runtime_arg_names;
    j["common_rt_args"] = k.runtime_arg_schema.common_runtime_arg_names;
    if (k.is_compute_kernel()) {
        const auto& hw = std::get<ComputeHardwareConfig>(k.hw_config);
        json unpack = json::object();
        for (const auto& [dfb, mode] : hw.unpack_modes) {
            unpack[*dfb] = static_cast<int>(mode);
        }
        j["hw"] = {
            {"type", "compute"},
            {"fidelity", static_cast<int>(hw.fpu_math_fidelity)},
            {"sfpu_precision", static_cast<int>(hw.sfpu_precision_mode)},
            {"fp32_dest", hw.enable_32_bit_dest},
            {"double_buffer_dest", hw.double_buffer_dest},
            {"unpack_modes", unpack}};
    } else {
        const auto& hw = std::get<DataMovementHardwareConfig>(k.hw_config);
        j["hw"] = {{"type", "dm"}};
        if (hw.config_1xx) {
            j["hw"]["processor"] = static_cast<int>(hw.config_1xx->processor);
            j["hw"]["noc"] = static_cast<int>(hw.config_1xx->noc);
            j["hw"]["noc_mode"] = static_cast<int>(hw.config_1xx->noc_mode);
        }
    }
    std::size_t nodes = 0;
    for (const auto& wu : spec.work_units) {
        for (const auto& name : wu.kernels) {
            if (name == k.unique_id) {
                nodes += node_count(wu.target_nodes);
            }
        }
    }
    j["nodes"] = nodes;
    return j;
}

inline MatmulDesc enumeration_desc(const Shape2& s, const Knobs& k) {
    MatmulDesc p = desc_of(s, k);
    p.out_place.sharded = false;
    if (p.batch_b > 1 && p.batch_a != p.batch_b) {
        p.batch_a = p.batch_b =
            static_cast<std::uint32_t>(s.a.volume() / (static_cast<std::uint64_t>(s.a[-2]) * s.a[-1]) * p.batch_b);
    }
    return p;
}

inline json config_json(const MatmulMultiCoreReuseMultiCastProgramConfig& c) {
    return {
        {"grid", {c.compute_with_storage_grid_size.x, c.compute_with_storage_grid_size.y}},
        {"in0_block_w", c.in0_block_w},
        {"out_subblock_h", c.out_subblock_h},
        {"out_subblock_w", c.out_subblock_w},
        {"out_block_h", c.out_block_h},
        {"out_block_w", c.out_block_w},
        {"per_core_M", c.per_core_M},
        {"per_core_N", c.per_core_N},
        {"fuse_batch", c.fuse_batch}};
}

inline MatmulMultiCoreReuseMultiCastProgramConfig config_from_json(const json& j) {
    MatmulMultiCoreReuseMultiCastProgramConfig c;
    c.compute_with_storage_grid_size = {j["grid"][0].get<std::size_t>(), j["grid"][1].get<std::size_t>()};
    c.in0_block_w = j["in0_block_w"];
    c.out_subblock_h = j["out_subblock_h"];
    c.out_subblock_w = j["out_subblock_w"];
    c.out_block_h = j["out_block_h"];
    c.out_block_w = j["out_block_w"];
    c.per_core_M = j["per_core_M"];
    c.per_core_N = j["per_core_N"];
    c.fuse_batch = j["fuse_batch"];
    return c;
}

struct Case {
    Tensor a, b;
    std::optional<Tensor> bias;
    ttnn::prim::MatmulParams params;

    ttnn::prim::MatmulInputs inputs() const {
        return {
            .input_tensors = {a, b},
            .optional_input_tensors = {bias ? std::optional<const Tensor>(*bias) : std::nullopt},
            .optional_output_tensors = {std::nullopt}};
    }
};

inline Case make_case(
    tt::tt_metal::distributed::MeshDevice* device,
    const Shape2& s,
    const Knobs& k,
    const MatmulDesc& p,
    MatmulMultiCoreReuseMultiCastProgramConfig config) {
    using tt::tt_metal::Layout;
    using tt::tt_metal::PageConfig;
    using tt::tt_metal::TensorLayout;
    using tt::tt_metal::TensorSpec;
    config.transpose_mcast = k.transpose_mcast;
    if (desc_of(s, k).batch_a != p.batch_a) {
        config.fuse_batch = false;
    }
    const Placement pl = place(s, p, config, static_cast<std::uint32_t>(device->num_dram_channels()));
    if (k.activation) {
        config.fused_activation =
            k.activation_param ? UnaryWithParam(*k.activation, *k.activation_param) : UnaryWithParam(*k.activation);
    }
    const std::uint32_t n = s.transpose_b ? s.b[-2] : s.b[-1];
    std::optional<Tensor> bias;
    if (k.bias) {
        bias = ttnn::create_device_tensor(
            TensorSpec(
                ttnn::Shape(ttnn::Array4D{1, 1, 1, n}),
                TensorLayout(k.bias_dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
            device);
    }
    return Case{
        .a = ttnn::create_device_tensor(
            TensorSpec(s.a, TensorLayout(s.a_dtype, PageConfig(Layout::TILE), pl.a_mem)), device),
        .b = ttnn::create_device_tensor(
            TensorSpec(s.b, TensorLayout(s.b_dtype, PageConfig(Layout::TILE), pl.b_mem)), device),
        .bias = bias,
        .params = ttnn::prim::MatmulParams{
            .program_config = config,
            .output_mem_config = k.out_mem,
            .output_dtype = k.out_dtype,
            .compute_kernel_config = ttnn::init_device_compute_kernel_config(
                tt::ARCH::BLACKHOLE, std::nullopt, k.fidelity, true, k.fp32_acc, k.packer_l1_acc),
            .untilize_out = k.untilize_out,
            .transpose_a = s.transpose_a,
            .transpose_b = s.transpose_b}};
}

}  // namespace ttnn::operations::matmul::model::surface
