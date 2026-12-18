// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "matmul_kernel_surface_common.hpp"
#include "ttnn/tensor/host_buffer/functions.hpp"
#include "ttnn_test_fixtures.hpp"

namespace ttnn::operations::matmul::model {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using namespace surface;
namespace m2 = tt::tt_metal;

constexpr const char* kKernelDir = "tests/ttnn/unit_tests/gtests/matmul_isolation/kernels/";
constexpr std::uint32_t kTileElems = kTile * kTile;

TtDataType dtype_of(tt::DataFormat f) {
    switch (f) {
        case tt::DataFormat::Bfp8_b: return TtDataType::BFLOAT8_B;
        case tt::DataFormat::Bfp4_b: return TtDataType::BFLOAT4_B;
        case tt::DataFormat::Float32: return TtDataType::FLOAT32;
        default: return TtDataType::BFLOAT16;
    }
}

struct Stream {
    Tensor tensor;
    std::vector<float> host;
    std::uint32_t tiles;

    float at(std::uint32_t tile, std::uint32_t r, std::uint32_t c) const {
        return host[(r * tiles * kTile) + (tile * kTile) + c];
    }
};

TensorSpec stream_spec(std::uint32_t tiles, TtDataType dtype) {
    return TensorSpec(
        ttnn::Shape(ttnn::Array4D{1, 1, kTile, tiles * kTile}),
        TensorLayout(dtype, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

Stream random_stream(
    m2::distributed::MeshDevice* device, std::uint32_t tiles, TtDataType dtype, std::mt19937& rng, float scale = 1.0f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> values(static_cast<std::size_t>(tiles) * kTileElems);
    for (auto& v : values) {
        v = dist(rng);
    }
    auto tensor = Tensor::from_vector(values, stream_spec(tiles, dtype), device);
    auto host = tensor.to_vector<float>();
    return Stream{std::move(tensor), std::move(host), tiles};
}

float activate(float x, const Knobs& k) {
    if (!k.activation) {
        return x;
    }
    switch (*k.activation) {
        case UnaryOpType::RELU: return std::max(x, 0.0f);
        case UnaryOpType::GELU: return 0.5f * x * (1.0f + std::erf(x / std::sqrt(2.0f)));
        case UnaryOpType::SILU: return x / (1.0f + std::exp(-x));
        default: return x;
    }
}

double pcc(const std::vector<double>& a, const std::vector<double>& b) {
    double ma = 0, mb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ma += a[i];
        mb += b[i];
    }
    ma /= a.size();
    mb /= b.size();
    double num = 0, da = 0, db = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        num += (a[i] - ma) * (b[i] - mb);
        da += (a[i] - ma) * (a[i] - ma);
        db += (b[i] - mb) * (b[i] - mb);
    }
    return num / std::sqrt(da * db);
}

class MatmulKernelIsolation : public TTNNFixtureWithDevice {};

TEST_F(MatmulKernelIsolation, ComputeKernelPerClass) {
    const char* cases_path = std::getenv("TT_MATMUL_ISOLATE_CASES");
    if (cases_path == nullptr) {
        GTEST_SKIP() << "set TT_MATMUL_ISOLATE_CASES to a representatives .jsonl";
    }
    const long only = std::getenv("TT_MATMUL_ISOLATE_INDEX") ? std::stol(std::getenv("TT_MATMUL_ISOLATE_INDEX")) : -1;
    std::ifstream in(cases_path);
    ASSERT_TRUE(in.good()) << cases_path;
    const auto shape_list = shapes();
    const auto knob_list = knob_variants();

    std::string text;
    for (long index = 0; std::getline(in, text); ++index) {
        if (only >= 0 && index != only) {
            continue;
        }
        const json rec = json::parse(text);
        const auto& s = shape_list.at(rec["shape_idx"].get<std::size_t>());
        const auto& k = knob_list.at(rec["knob_idx"].get<std::size_t>());
        SCOPED_TRACE(rec.dump());

        const auto mc = make_case(device_, s, k, enumeration_desc(s, k), config_from_json(rec["candidate"]));
        const auto attributes = ttnn::prim::create_matmul_attributes(mc.a, mc.b, mc.params, {std::nullopt});
        const auto inputs = mc.inputs();
        ttnn::prim::MatmulDeviceOperation::validate_on_program_cache_miss(attributes, inputs);
        auto outputs = ttnn::prim::MatmulDeviceOperation::create_output_tensors(attributes, inputs);
        const auto artifacts = ttnn::prim::MatmulMultiCoreReuseMcast2DProgramFactory::create_program_artifacts(
            attributes, inputs, outputs);

        const auto compute_it =
            std::find_if(artifacts.spec.kernels.begin(), artifacts.spec.kernels.end(), [](const auto& kk) {
                return kk.is_compute_kernel();
            });
        ASSERT_NE(compute_it, artifacts.spec.kernels.end());
        m2::KernelSpec compute = *compute_it;
        if (const char* source = std::getenv("TT_MATMUL_ISOLATE_COMPUTE_SOURCE")) {
            compute.source = std::filesystem::path(source);
        }
        const auto ct = [&](const char* name) { return compute.compile_time_args.find(name)->second.to_uint32(); };
        const bool fused_bias = compute.compiler_options.defines.contains("FUSE_BIAS");
        const bool in0_transpose = compute.compiler_options.defines.contains("IN0_TRANSPOSE_TILE");
        const bool in1_transpose = compute.compiler_options.defines.contains("IN1_TRANSPOSE_TILE");

        std::set<std::string> keep;
        const auto dfb_of = [&](const std::string& accessor) {
            for (const auto& b : compute.dfb_bindings) {
                if (b.accessor_name == accessor) {
                    return b.dfb_spec_name;
                }
            }
            throw std::runtime_error("compute has no binding " + accessor);
        };
        for (const auto& b : compute.dfb_bindings) {
            keep.insert(*b.dfb_spec_name);
        }
        for (bool grew = true; grew;) {
            grew = false;
            for (const auto& d : artifacts.spec.dataflow_buffers) {
                if (keep.contains(*d.unique_id)) {
                    for (const auto& a : d.advanced_options.alias_with) {
                        grew |= keep.insert(*a).second;
                    }
                }
            }
        }
        m2::Group<m2::DataflowBufferSpec> dfbs;
        std::map<std::string, m2::DataflowBufferSpec> by_name;
        for (auto d : artifacts.spec.dataflow_buffers) {
            if (keep.contains(*d.unique_id)) {
                d.borrowed_from.reset();
                by_name[*d.unique_id] = d;
                dfbs.push_back(d);
            }
        }

        const std::uint32_t batch = ct("batch"), nbh = ct("num_blocks_h_dim"), nbw = ct("num_blocks_w_dim"),
                            nbk = ct("num_blocks_inner_dim");
        const std::uint32_t in0_block_w = ct("in0_block_w"), in1_block_w = ct("in1_block_w");
        const std::uint32_t in0_block_tiles = ct("in0_block_num_tiles"), in1_block_tiles = ct("in1_block_num_tiles");
        const std::uint32_t out_block_tiles = ct("out_block_num_tiles"), out_chunk = ct("out_subblock_num_tiles");
        const std::uint32_t osh = ct("out_subblock_h"), osw = ct("out_subblock_w");
        const std::uint32_t in0_nsb = ct("in0_num_subblocks"), in1_nsb = ct("in1_num_subblocks");
        const std::uint32_t num_out_blocks = batch * nbh * nbw;
        const std::uint32_t bias_tiles = fused_bias ? ct("bias_ntiles") : 0;
        const std::uint32_t bias_blocks = nbw > 1 ? num_out_blocks : 1;

        const auto in0_dfb = dfb_of("in0"), in1_dfb = dfb_of("in1"), out_dfb = dfb_of("out");
        std::mt19937 rng(1234 + index);
        const auto in0 = random_stream(
            device_, num_out_blocks * nbk * in0_block_tiles, dtype_of(*by_name[*in0_dfb].data_format_metadata), rng);
        const auto in1 = random_stream(
            device_, num_out_blocks * nbk * in1_block_tiles, dtype_of(*by_name[*in1_dfb].data_format_metadata), rng);
        std::optional<Stream> bias;
        std::optional<m2::DFBSpecName> bias_dfb;
        if (fused_bias) {
            bias_dfb = dfb_of("bias");
            // Bias must stand out from the K-long dot product's rounding, or a dropped bias passes.
            bias = random_stream(
                device_,
                bias_blocks * bias_tiles,
                dtype_of(*by_name[**bias_dfb].data_format_metadata),
                rng,
                std::sqrt(static_cast<float>(nbk * in0_block_w * kTile)));
        }
        const TtDataType out_dtype = dtype_of(*by_name[*out_dfb].data_format_metadata);
        const auto out = ttnn::create_device_tensor(stream_spec(num_out_blocks * out_block_tiles, out_dtype), device_);

        const auto dm = [](m2::DataMovementProcessor p, m2::NOC n) {
            return m2::DataMovementHardwareConfig{
                .config_1xx = m2::DataMovementHardwareConfig::DataMovement1XXConfig{.processor = p, .noc = n}};
        };
        const m2::TensorParamName IN0_S{"in0_stream"}, IN1_S{"in1_stream"}, OUT_S{"out_stream"}, BIAS_S{"bias_stream"};
        m2::KernelSpec feed_in0{
            .unique_id = m2::KernelSpecName{"feed_in0"},
            .source = std::string(kKernelDir) + "feed_stream.cpp",
            .num_threads = 1,
            .dfb_bindings = {m2::ProducerOf(in0_dfb, "dst")},
            .tensor_bindings = {{IN0_S, "src"}},
            .compile_time_args = {{"num_blocks", num_out_blocks * nbk}, {"block_tiles", in0_block_tiles}},
            .hw_config = dm(m2::DataMovementProcessor::RISCV_0, m2::NOC::RISCV_0_default),
        };
        m2::KernelSpec feed_in1{
            .unique_id = m2::KernelSpecName{"feed_in1_drain_out"},
            .source = std::string(kKernelDir) + "feed_in1_drain_out.cpp",
            .num_threads = 1,
            .dfb_bindings = {m2::ProducerOf(in1_dfb, "in1"), m2::ConsumerOf(out_dfb, "out")},
            .tensor_bindings = {{IN1_S, "in1_src"}, {OUT_S, "out_dst"}},
            .compile_time_args =
                {{"batch", batch},
                 {"num_blocks_h", nbh},
                 {"num_blocks_w", nbw},
                 {"num_blocks_k", nbk},
                 {"in1_block_tiles", in1_block_tiles},
                 {"out_block_tiles", out_block_tiles},
                 {"out_chunk_tiles", out_chunk}},
            .hw_config = dm(m2::DataMovementProcessor::RISCV_1, m2::NOC::RISCV_1_default),
        };
        m2::Group<m2::TensorParameter> params{
            {.unique_id = IN0_S, .spec = in0.tensor.tensor_spec()},
            {.unique_id = IN1_S, .spec = in1.tensor.tensor_spec()},
            {.unique_id = OUT_S, .spec = out.tensor_spec()}};
        if (fused_bias) {
            feed_in1.compiler_options.defines["HAS_BIAS"] = "1";
            feed_in1.dfb_bindings.push_back(m2::ProducerOf(*bias_dfb, "bias"));
            feed_in1.tensor_bindings.push_back({BIAS_S, "bias_src"});
            feed_in1.compile_time_args["bias_tiles"] = bias_tiles;
            params.push_back({.unique_id = BIAS_S, .spec = bias->tensor.tensor_spec()});
        }

        const m2::NodeCoord node{0, 0};
        m2::ProgramSpec spec{
            .name = "matmul_compute_isolated",
            .kernels = {compute, feed_in0, feed_in1},
            .dataflow_buffers = dfbs,
            .tensor_parameters = params,
            .work_units =
                {{.name = "iso",
                  .kernels = {compute.unique_id, feed_in0.unique_id, feed_in1.unique_id},
                  .target_nodes = node}},
        };
        m2::ProgramRunArgs run;
        run.tensor_args = {
            {IN0_S, in0.tensor.mesh_tensor()}, {IN1_S, in1.tensor.mesh_tensor()}, {OUT_S, out.mesh_tensor()}};
        if (fused_bias) {
            run.tensor_args.insert({BIAS_S, bias->tensor.mesh_tensor()});
        }
        m2::distributed::MeshWorkload workload(*device_, spec);
        for (auto& [range, program] : workload.get_programs()) {
            program.set_program_run_args(run);
        }
        m2::distributed::EnqueueMeshWorkload(device_->mesh_command_queue(0), workload, true);
        const auto got = out.to_vector<float>();

        const std::uint32_t out_tiles = num_out_blocks * out_block_tiles;
        const std::uint32_t out_block_w = in1_block_w;
        std::vector<std::vector<float>> pre(out_tiles, std::vector<float>(kTileElems, 0.0f));
        for (std::uint32_t blk = 0; blk < num_out_blocks; ++blk) {
            for (std::uint32_t h = 0; h < out_block_tiles / out_block_w; ++h) {
                for (std::uint32_t w = 0; w < out_block_w; ++w) {
                    auto& acc = pre[(blk * out_block_tiles) + (h * out_block_w) + w];
                    for (std::uint32_t kb = 0; kb < nbk; ++kb) {
                        const std::uint32_t a_base = ((blk * nbk) + kb) * in0_block_tiles;
                        const std::uint32_t b_base = ((blk * nbk) + kb) * in1_block_tiles;
                        for (std::uint32_t kk = 0; kk < in0_block_w; ++kk) {
                            const std::uint32_t at = a_base + (h * in0_block_w) + kk;
                            const std::uint32_t bt = b_base + (kk * in1_block_w) + w;
                            for (std::uint32_t r = 0; r < kTile; ++r) {
                                for (std::uint32_t x = 0; x < kTile; ++x) {
                                    const float av = in0_transpose ? in0.at(at, x, r) : in0.at(at, r, x);
                                    for (std::uint32_t c = 0; c < kTile; ++c) {
                                        const float bv = in1_transpose ? in1.at(bt, c, x) : in1.at(bt, x, c);
                                        acc[(r * kTile) + c] += av * bv;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        enum Variant { kTrue, kNoBias, kNoActivation, kRowMajorOrder, kVariants };
        const std::array<const char*, kVariants> names{"true", "no_bias", "no_activation", "row_major_order"};
        std::array<double, kVariants> err2{}, diff2{};
        std::vector<double> golden, result;
        for (std::uint32_t blk = 0; blk < num_out_blocks; ++blk) {
            std::uint32_t out_tile = blk * out_block_tiles;
            for (std::uint32_t sh = 0; sh < in0_nsb; ++sh) {
                for (std::uint32_t sw = 0; sw < in1_nsb; ++sw) {
                    for (std::uint32_t i = 0; i < osh; ++i) {
                        for (std::uint32_t j = 0; j < osw; ++j, ++out_tile) {
                            const std::uint32_t h = (sh * osh) + i, w = (sw * osw) + j;
                            const std::uint32_t local = out_tile - (blk * out_block_tiles);
                            const auto& tile = pre[(blk * out_block_tiles) + (h * out_block_w) + w];
                            const auto& row_major_tile = pre[out_tile];
                            const std::uint32_t row_major_w = local % out_block_w;
                            const auto bias_at = [&](std::uint32_t ww, std::uint32_t c) {
                                return bias ? bias->at(((nbw > 1 ? blk : 0) * bias_tiles) + ww, 0, c) : 0.0f;
                            };
                            for (std::uint32_t r = 0; r < kTile; ++r) {
                                for (std::uint32_t c = 0; c < kTile; ++c) {
                                    const float mm = tile[(r * kTile) + c];
                                    const std::array<double, kVariants> g{
                                        activate(mm + bias_at(w, c), k),
                                        activate(mm, k),
                                        mm + bias_at(w, c),
                                        activate(row_major_tile[(r * kTile) + c] + bias_at(row_major_w, c), k)};
                                    const double got_v = got[(r * out_tiles * kTile) + (out_tile * kTile) + c];
                                    for (int v = 0; v < kVariants; ++v) {
                                        err2[v] += (got_v - g[v]) * (got_v - g[v]);
                                        diff2[v] += (g[v] - g[kTrue]) * (g[v] - g[kTrue]);
                                    }
                                    golden.push_back(g[kTrue]);
                                    result.push_back(got_v);
                                }
                            }
                        }
                    }
                }
            }
        }
        json report = {
            {"index", index},
            {"class", rec.value("class", -1)},
            {"pcc", pcc(golden, result)},
            {"out_tiles", out_tiles},
            {"rms_err", std::sqrt(err2[kTrue] / golden.size())}};
        for (int v = kNoBias; v < kVariants; ++v) {
            if (diff2[v] == 0) {
                continue;
            }
            const double ratio = std::sqrt(err2[v] / err2[kTrue]);
            report["discrimination"][names[v]] = ratio;
            EXPECT_GT(ratio, 2.0) << "result is not clearly closer to the true golden than to " << names[v];
        }
        std::cout << "ISOLATION_RESULT " << report.dump() << std::endl;
        EXPECT_GT(report["pcc"].get<double>(), 0.99);
    }
}

constexpr std::uint32_t kFnvOffset = 2166136261u;
constexpr std::uint32_t kFnvPrime = 16777619u;
constexpr std::uint32_t kWordBytes = 4;
constexpr std::uint32_t kPageWordAlign = 16;

std::uint32_t fnv(const std::byte* bytes, std::uint32_t words) {
    std::uint32_t h = kFnvOffset;
    for (std::uint32_t i = 0; i < words; ++i) {
        std::uint32_t w;
        std::memcpy(&w, bytes + (static_cast<std::size_t>(i) * kWordBytes), kWordBytes);
        h = (h ^ w) * kFnvPrime;
    }
    return h;
}

std::vector<std::uint32_t> batch_dims(const ttnn::Shape& s) {
    std::vector<std::uint32_t> d;
    for (std::size_t i = 0; i + 2 < s.rank(); ++i) {
        d.push_back(s[i]);
    }
    return d;
}

std::uint32_t broadcast_index(std::uint32_t b, std::vector<std::uint32_t> a, std::vector<std::uint32_t> o) {
    while (a.size() < o.size()) {
        a.insert(a.begin(), 1);
    }
    std::uint32_t idx = 0, stride = 1;
    for (std::size_t i = o.size(); i-- > 0;) {
        const std::uint32_t oi = b % o[i];
        b /= o[i];
        idx += (a[i] == 1 ? 0 : oi) * stride;
        stride *= a[i];
    }
    return idx;
}

bool is_in1(const m2::KernelSpecName& n) { return (*n).rfind("in1_", 0) == 0; }

TEST_F(MatmulKernelIsolation, In0ReaderPerConfig) {
    const char* cases_path = std::getenv("TT_MATMUL_ISOLATE_CASES");
    if (cases_path == nullptr) {
        GTEST_SKIP() << "set TT_MATMUL_ISOLATE_CASES to a .jsonl of configs";
    }
    const long only = std::getenv("TT_MATMUL_ISOLATE_INDEX") ? std::stol(std::getenv("TT_MATMUL_ISOLATE_INDEX")) : -1;
    std::ifstream in(cases_path);
    ASSERT_TRUE(in.good()) << cases_path;
    const auto shape_list = shapes();
    const auto knob_list = knob_variants();

    std::string text;
    for (long index = 0; std::getline(in, text); ++index) {
        if (only >= 0 && index != only) {
            continue;
        }
        const json rec = json::parse(text);
        const auto& s = shape_list.at(rec["shape_idx"].get<std::size_t>());
        const auto& k = knob_list.at(rec["knob_idx"].get<std::size_t>());
        SCOPED_TRACE(rec.dump());

        auto mc = make_case(device_, s, k, enumeration_desc(s, k), config_from_json(rec["candidate"]));
        std::mt19937 rng(4321 + index);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> a_values(mc.a.logical_shape().volume());
        for (auto& v : a_values) {
            v = dist(rng);
        }
        const auto a_host = Tensor::from_vector(a_values, mc.a.tensor_spec());
        mc.a = a_host.to_device(device_, mc.a.memory_config());
        const auto a_buffer = tt::tt_metal::host_buffer::get_host_buffer(a_host);
        const auto a_bytes = a_buffer.view_bytes();

        const auto attributes = ttnn::prim::create_matmul_attributes(mc.a, mc.b, mc.params, {std::nullopt});
        const auto inputs = mc.inputs();
        ttnn::prim::MatmulDeviceOperation::validate_on_program_cache_miss(attributes, inputs);
        auto outputs = ttnn::prim::MatmulDeviceOperation::create_output_tensors(attributes, inputs);
        const auto artifacts = ttnn::prim::MatmulMultiCoreReuseMcast2DProgramFactory::create_program_artifacts(
            attributes, inputs, outputs);
        const auto cfg = std::get<MatmulMultiCoreReuseMultiCastProgramConfig>(*mc.params.program_config);

        const auto compute_it =
            std::find_if(artifacts.spec.kernels.begin(), artifacts.spec.kernels.end(), [](const auto& kk) {
                return kk.is_compute_kernel();
            });
        ASSERT_NE(compute_it, artifacts.spec.kernels.end());
        const auto ct = [&](const char* name) { return compute_it->compile_time_args.find(name)->second.to_uint32(); };
        const std::uint32_t batch = ct("batch"), nbh = ct("num_blocks_h_dim"), nbw = ct("num_blocks_w_dim"),
                            nbk = ct("num_blocks_inner_dim");
        const std::uint32_t in0_block_w = ct("in0_block_w"), in0_block_tiles = ct("in0_block_num_tiles");
        const std::uint32_t out_block_h = in0_block_tiles / in0_block_w;
        const std::uint32_t blocks_per_node = batch * nbh * nbw * nbk;
        std::optional<m2::DFBSpecName> in0_dfb;
        for (const auto& b : compute_it->dfb_bindings) {
            if (b.accessor_name == "in0") {
                in0_dfb = b.dfb_spec_name;
            }
        }
        ASSERT_TRUE(in0_dfb.has_value());

        const auto is_replaced = [](const m2::KernelSpec& kk) {
            return kk.is_compute_kernel() || is_in1(kk.unique_id);
        };
        const auto tap_name = [](const m2::KernelSpecName& n) { return m2::KernelSpecName{"tap_" + *n}; };

        std::map<m2::NodeCoord, std::uint32_t> out_start;
        std::map<std::string, std::vector<m2::NodeCoord>> tap_nodes;
        for (const auto& kra : artifacts.run_params.kernel_run_args) {
            if (!is_in1(kra.kernel)) {
                continue;
            }
            for (const auto& [node, value] : kra.runtime_arg_values.find("out_tensor_start_tile_id")->second) {
                out_start[node] = value.to_uint32();
                tap_nodes[*kra.kernel].push_back(node);
            }
        }
        std::map<m2::NodeCoord, std::uint32_t> base_block;
        for (const auto& [node, start] : out_start) {
            base_block[node] = static_cast<std::uint32_t>(base_block.size()) * blocks_per_node;
        }
        const std::uint32_t total_blocks = static_cast<std::uint32_t>(out_start.size()) * blocks_per_node;
        const std::uint32_t page_words = div_up_tile(in0_block_tiles, kPageWordAlign) * kPageWordAlign;
        const auto capture = ttnn::create_device_tensor(
            TensorSpec(
                ttnn::Shape(ttnn::Array4D{1, 1, total_blocks, page_words}),
                TensorLayout(TtDataType::UINT32, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG)),
            device_);

        const std::uint32_t a_tiles = mc.a.padded_shape().volume() / kTileElems;
        const std::uint32_t tile_bytes = static_cast<std::uint32_t>(a_bytes.size()) / a_tiles;
        const m2::TensorParamName CAPTURE{"tap_capture"};
        const m2::ScratchpadSpecName HASHES{"tap_hashes"};

        m2::ProgramSpec spec = artifacts.spec;
        spec.name = "matmul_in0_reader_isolated";
        spec.kernels.clear();
        for (const auto& kk : artifacts.spec.kernels) {
            if (!is_replaced(kk)) {
                spec.kernels.push_back(kk);
            } else if (!kk.is_compute_kernel()) {
                spec.kernels.push_back(m2::KernelSpec{
                    .unique_id = tap_name(kk.unique_id),
                    .source = std::string(kKernelDir) + "tap_hash.cpp",
                    .num_threads = 1,
                    .dfb_bindings = {m2::ConsumerOf(*in0_dfb, "src")},
                    .scratchpad_bindings = {{HASHES, "hashes"}},
                    .tensor_bindings = {{CAPTURE, "dst"}},
                    .compile_time_args =
                        {{"num_blocks", blocks_per_node},
                         {"block_tiles", in0_block_tiles},
                         {"tile_words", tile_bytes / kWordBytes},
                         {"page_bytes", page_words * kWordBytes}},
                    .runtime_arg_schema = {.runtime_arg_names = {"base_page"}},
                    .hw_config = kk.hw_config,
                });
            }
        }
        if (const char* source = std::getenv("TT_MATMUL_ISOLATE_IN0_SENDER_SOURCE")) {
            for (auto& kk : spec.kernels) {
                if (*kk.unique_id == "in0_sender") {
                    kk.source = std::filesystem::path(source);
                }
            }
        }
        std::set<std::string> dfb_keep, tensor_keep{*CAPTURE}, scratch_keep{*HASHES};
        for (const auto& kk : spec.kernels) {
            for (const auto& b : kk.dfb_bindings) {
                dfb_keep.insert(*b.dfb_spec_name);
            }
            for (const auto& t : kk.tensor_bindings) {
                tensor_keep.insert(*t.tensor_parameter_name);
            }
            for (const auto& sp : kk.scratchpad_bindings) {
                scratch_keep.insert(*sp.scratchpad_spec_name);
            }
        }
        for (bool grew = true; grew;) {
            grew = false;
            for (const auto& d : artifacts.spec.dataflow_buffers) {
                if (dfb_keep.contains(*d.unique_id)) {
                    for (const auto& a : d.advanced_options.alias_with) {
                        grew |= dfb_keep.insert(*a).second;
                    }
                }
            }
        }
        spec.dataflow_buffers.clear();
        for (const auto& d : artifacts.spec.dataflow_buffers) {
            if (dfb_keep.contains(*d.unique_id)) {
                spec.dataflow_buffers.push_back(d);
                if (d.borrowed_from) {
                    tensor_keep.insert(**d.borrowed_from);
                }
            }
        }
        spec.tensor_parameters.clear();
        for (const auto& t : artifacts.spec.tensor_parameters) {
            if (tensor_keep.contains(*t.unique_id)) {
                spec.tensor_parameters.push_back(t);
            }
        }
        spec.tensor_parameters.push_back({.unique_id = CAPTURE, .spec = capture.tensor_spec()});
        spec.scratchpads.clear();
        for (const auto& sp : artifacts.spec.scratchpads) {
            if (scratch_keep.contains(*sp.unique_id)) {
                spec.scratchpads.push_back(sp);
            }
        }
        spec.scratchpads.push_back({.unique_id = HASHES, .size_per_node = page_words * kWordBytes});
        for (auto& wu : spec.work_units) {
            m2::Group<m2::KernelSpecName> names;
            for (const auto& n : wu.kernels) {
                if (*n == "compute") {
                    continue;
                }
                names.push_back(is_in1(n) ? tap_name(n) : n);
            }
            wu.kernels = names;
        }

        m2::ProgramRunArgs run;
        for (const auto& kra : artifacts.run_params.kernel_run_args) {
            if (!is_in1(kra.kernel) && *kra.kernel != "compute") {
                run.kernel_run_args.push_back(kra);
            }
        }
        for (const auto& [name, nodes] : tap_nodes) {
            m2::ProgramRunArgs::KernelRunArgs kra{.kernel = tap_name(m2::KernelSpecName{name})};
            for (const auto& node : nodes) {
                kra.runtime_arg_values["base_page"][node] = base_block[node];
            }
            run.kernel_run_args.push_back(kra);
        }
        for (const auto& [name, arg] : artifacts.run_params.tensor_args) {
            if (tensor_keep.contains(*name)) {
                run.tensor_args.insert({name, arg});
            }
        }
        run.tensor_args.insert({CAPTURE, capture.mesh_tensor()});

        m2::distributed::MeshWorkload workload(*device_, spec);
        for (auto& [range, program] : workload.get_programs()) {
            program.set_program_run_args(run);
        }
        m2::distributed::EnqueueMeshWorkload(device_->mesh_command_queue(0), workload, true);
        const auto got = capture.to_vector<std::uint32_t>();

        std::map<std::uint32_t, std::uint32_t> page_of_hash;
        std::vector<std::uint32_t> a_hash(a_tiles);
        for (std::uint32_t t = 0; t < a_tiles; ++t) {
            a_hash[t] = fnv(a_bytes.data() + (static_cast<std::size_t>(t) * tile_bytes), tile_bytes / kWordBytes);
            page_of_hash[a_hash[t]] = t;
        }
        const auto a_shape = mc.a.padded_shape();
        const auto out_shape = outputs.at(0).padded_shape();
        const std::uint32_t a_cols = a_shape[-1] / kTile, a_rows = a_shape[-2] / kTile;
        const std::uint32_t a_batches = a_tiles / (a_cols * a_rows);
        const std::uint32_t nt = out_shape[-1] / kTile;
        const bool fused = batch == 1 && a_batches > 1;
        const std::uint32_t mt_eff = s.transpose_a ? a_cols : (fused ? a_batches * a_rows : a_rows);
        const auto out_batches = batch_dims(out_shape);

        std::uint32_t checked = 0, skipped = 0, bad = 0;
        json mismatches = json::array();
        for (const auto& [node, start] : out_start) {
            const std::uint32_t in0_idx = start / (cfg.per_core_M * nt);
            std::uint32_t blk = base_block[node];
            for (std::uint32_t b = 0; b < batch; ++b) {
                const std::uint32_t ab = fused ? 0 : broadcast_index(b, batch_dims(a_shape), out_batches);
                for (std::uint32_t bh = 0; bh < nbh; ++bh) {
                    for (std::uint32_t bw = 0; bw < nbw; ++bw) {
                        for (std::uint32_t kb = 0; kb < nbk; ++kb, ++blk) {
                            for (std::uint32_t h = 0; h < out_block_h; ++h) {
                                for (std::uint32_t w = 0; w < in0_block_w; ++w) {
                                    const std::uint32_t slot = (h * in0_block_w) + w;
                                    const std::uint32_t mt = (in0_idx * cfg.per_core_M) + (bh * out_block_h) + h;
                                    const std::uint32_t kt = (kb * in0_block_w) + w;
                                    if (mt >= mt_eff) {
                                        ++skipped;
                                        continue;
                                    }
                                    const std::uint32_t page = s.transpose_a ? (((ab * a_rows) + kt) * a_cols) + mt
                                                                             : (((ab * mt_eff) + mt) * a_cols) + kt;
                                    const std::uint32_t h_got = got[(blk * page_words) + slot];
                                    ++checked;
                                    if (h_got != a_hash[page]) {
                                        ++bad;
                                        if (mismatches.size() < 8) {
                                            const auto f = page_of_hash.find(h_got);
                                            mismatches.push_back(
                                                {{"node", {node.x, node.y}},
                                                 {"b", b},
                                                 {"bh", bh},
                                                 {"bw", bw},
                                                 {"k", kb},
                                                 {"h", h},
                                                 {"w", w},
                                                 {"want_page", page},
                                                 {"got_page", f == page_of_hash.end() ? -1L : long{f->second}}});
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        const json report = {
            {"index", index},
            {"shape_idx", rec["shape_idx"]},
            {"knob_idx", rec["knob_idx"]},
            {"nodes", out_start.size()},
            {"checked", checked},
            {"dont_care", skipped},
            {"bad", bad},
            {"mismatches", mismatches}};
        std::cout << "IN0_READER_RESULT " << report.dump() << std::endl;
        EXPECT_EQ(bad, 0u);
        EXPECT_GT(checked, 0u);
    }
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace ttnn::operations::matmul::model
