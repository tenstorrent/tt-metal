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
#include <filesystem>
#include <fstream>
#include <functional>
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
constexpr float kGarbagePad = 3.5f;
constexpr float kOutputFill = -7.0f;
const m2::TensorParamName CAPTURE{"tap_capture"};
const m2::TensorParamName PALETTE{"tap_palette"};
const m2::ScratchpadSpecName HASHES{"tap_hashes"};

std::uint32_t fnv(const std::byte* bytes, std::uint32_t words) {
    std::uint32_t h = kFnvOffset;
    for (std::uint32_t i = 0; i < words; ++i) {
        std::uint32_t w;
        std::memcpy(&w, bytes + (static_cast<std::size_t>(i) * kWordBytes), kWordBytes);
        h = (h ^ w) * kFnvPrime;
    }
    return h;
}

struct PageHashes {
    std::vector<std::uint32_t> of_page;
    std::map<std::uint32_t, std::uint32_t> page_of;
    std::uint32_t tile_bytes = 0;

    explicit PageHashes(const Tensor& host) {
        const auto buffer = tt::tt_metal::host_buffer::get_host_buffer(host);
        const auto bytes = buffer.view_bytes();
        const auto tiles = static_cast<std::uint32_t>(host.padded_shape().volume() / kTileElems);
        tile_bytes = static_cast<std::uint32_t>(bytes.size()) / tiles;
        for (std::uint32_t t = 0; t < tiles; ++t) {
            of_page.push_back(fnv(bytes.data() + (static_cast<std::size_t>(t) * tile_bytes), tile_bytes / kWordBytes));
            page_of[of_page.back()] = t;
        }
    }

    long find(std::uint32_t h) const {
        const auto it = page_of.find(h);
        return it == page_of.end() ? -1L : long{it->second};
    }
};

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

std::vector<float> uniform(std::size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) {
        x = dist(rng);
    }
    return v;
}

Tensor on_device(const std::vector<float>& values, const Tensor& like, m2::distributed::MeshDevice* device, float pad) {
    return Tensor::from_vector(values, like.tensor_spec(), nullptr, std::nullopt, pad)
        .to_device(device, like.memory_config());
}

Tensor capture_tensor(std::uint32_t pages, std::uint32_t page_words, m2::distributed::MeshDevice* device) {
    return ttnn::create_device_tensor(
        TensorSpec(
            ttnn::Shape(ttnn::Array4D{1, 1, pages, page_words}),
            TensorLayout(TtDataType::UINT32, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG)),
        device);
}

std::uint32_t page_words_for(std::uint32_t tiles) { return div_up_tile(tiles, kPageWordAlign) * kPageWordAlign; }

std::vector<m2::NodeCoord> expand(const m2::Nodes& nodes) {
    std::vector<m2::NodeCoord> out;
    const auto add = [&](const tt::tt_metal::CoreRange& r) {
        for (auto y = r.start_coord.y; y <= r.end_coord.y; ++y) {
            for (auto x = r.start_coord.x; x <= r.end_coord.x; ++x) {
                out.push_back({x, y});
            }
        }
    };
    if (const auto* n = std::get_if<m2::NodeCoord>(&nodes)) {
        out.push_back(*n);
    } else if (const auto* r = std::get_if<m2::NodeRange>(&nodes)) {
        add(*r);
    } else {
        for (const auto& range : std::get<m2::NodeRangeSet>(nodes).ranges()) {
            add(range);
        }
    }
    return out;
}

enum class Role { kKeep, kDrop, kReplace };
using NodeArgs = std::map<m2::NodeCoord, std::vector<std::pair<std::string, std::uint32_t>>>;

struct Isolated {
    m2::ProgramSpec spec;
    m2::ProgramRunArgs run;
};

// The factory's program with some kernels dropped and others replaced by a stand-in on the same
// nodes and RISC; resources no remaining kernel binds are pruned.
Isolated isolate(
    const ttnn::device_operation::ProgramArtifacts& art,
    const std::function<Role(const m2::KernelSpec&)>& role,
    const std::function<m2::KernelSpec(const m2::KernelSpec&)>& stand_in,
    const NodeArgs& stand_in_args,
    const std::vector<std::pair<m2::TensorParamName, const Tensor*>>& extra_tensors,
    const std::map<std::string, const Tensor*>& overrides) {
    const auto tap_name = [](const std::string& n) { return m2::KernelSpecName{"tap_" + n}; };
    std::map<std::string, Role> roles;
    Isolated iso{.spec = art.spec};
    iso.spec.kernels.clear();
    for (const auto& k : art.spec.kernels) {
        roles[*k.unique_id] = role(k);
        if (roles[*k.unique_id] == Role::kKeep) {
            iso.spec.kernels.push_back(k);
        } else if (roles[*k.unique_id] == Role::kReplace) {
            auto t = stand_in(k);
            t.unique_id = tap_name(*k.unique_id);
            t.hw_config = k.hw_config;
            iso.spec.kernels.push_back(t);
        }
    }
    std::map<std::string, std::vector<m2::NodeCoord>> replaced_nodes;
    for (auto& wu : iso.spec.work_units) {
        m2::Group<m2::KernelSpecName> names;
        for (const auto& n : wu.kernels) {
            const Role r = roles.at(*n);
            if (r == Role::kKeep) {
                names.push_back(n);
            } else if (r == Role::kReplace) {
                names.push_back(tap_name(*n));
                for (const auto& node : expand(wu.target_nodes)) {
                    replaced_nodes[*n].push_back(node);
                }
            }
        }
        wu.kernels = names;
    }
    std::erase_if(iso.spec.work_units, [](const auto& wu) { return wu.kernels.empty(); });

    std::set<std::string> dfb_keep, tensor_keep, scratch_keep;
    for (const auto& [name, t] : extra_tensors) {
        tensor_keep.insert(*name);
    }
    for (const auto& k : iso.spec.kernels) {
        for (const auto& b : k.dfb_bindings) {
            dfb_keep.insert(*b.dfb_spec_name);
        }
        for (const auto& t : k.tensor_bindings) {
            tensor_keep.insert(*t.tensor_parameter_name);
        }
        for (const auto& sp : k.scratchpad_bindings) {
            scratch_keep.insert(*sp.scratchpad_spec_name);
        }
    }
    iso.spec.dataflow_buffers.clear();
    for (auto d : art.spec.dataflow_buffers) {
        if (dfb_keep.contains(*d.unique_id)) {
            std::erase_if(d.advanced_options.alias_with, [&](const auto& a) { return !dfb_keep.contains(*a); });
            iso.spec.dataflow_buffers.push_back(d);
            if (d.borrowed_from) {
                tensor_keep.insert(**d.borrowed_from);
            }
        }
    }
    iso.spec.tensor_parameters.clear();
    for (const auto& t : art.spec.tensor_parameters) {
        if (tensor_keep.contains(*t.unique_id)) {
            iso.spec.tensor_parameters.push_back(t);
        }
    }
    for (const auto& [name, t] : extra_tensors) {
        iso.spec.tensor_parameters.push_back({.unique_id = name, .spec = t->tensor_spec()});
    }
    iso.spec.scratchpads.clear();
    for (const auto& sp : art.spec.scratchpads) {
        if (scratch_keep.contains(*sp.unique_id)) {
            iso.spec.scratchpads.push_back(sp);
        }
    }

    for (const auto& kra : art.run_params.kernel_run_args) {
        if (roles.at(*kra.kernel) == Role::kKeep) {
            iso.run.kernel_run_args.push_back(kra);
        }
    }
    for (const auto& [name, nodes] : replaced_nodes) {
        m2::ProgramRunArgs::KernelRunArgs kra{.kernel = tap_name(name)};
        for (const auto& node : nodes) {
            for (const auto& [arg, value] : stand_in_args.at(node)) {
                kra.runtime_arg_values[arg][node] = value;
            }
        }
        iso.run.kernel_run_args.push_back(kra);
    }
    for (const auto& [name, arg] : art.run_params.tensor_args) {
        if (!tensor_keep.contains(*name)) {
            continue;
        }
        const auto o = overrides.find(*name);
        if (o == overrides.end()) {
            iso.run.tensor_args.insert({name, arg});
        } else {
            iso.run.tensor_args.insert({name, o->second->mesh_tensor()});
        }
    }
    for (const auto& [name, t] : extra_tensors) {
        iso.run.tensor_args.insert({name, t->mesh_tensor()});
    }
    return iso;
}

void launch(m2::distributed::MeshDevice* device, const Isolated& iso) {
    m2::distributed::MeshWorkload workload(*device, iso.spec);
    for (auto& [range, program] : workload.get_programs()) {
        program.set_program_run_args(iso.run);
    }
    m2::distributed::EnqueueMeshWorkload(device->mesh_command_queue(0), workload, true);
}

void override_source(m2::ProgramSpec& spec, const char* env, const char* kernel) {
    if (const char* source = std::getenv(env)) {
        for (auto& k : spec.kernels) {
            if (*k.unique_id == kernel) {
                k.source = std::filesystem::path(source);
            }
        }
    }
}

bool is_in0(const m2::KernelSpecName& n) { return (*n).rfind("in0_", 0) == 0; }
bool is_in1(const m2::KernelSpecName& n) { return (*n).rfind("in1_", 0) == 0; }

struct Built {
    std::vector<Tensor> outputs;
    ttnn::device_operation::ProgramArtifacts artifacts;
};

Built build(const Case& mc) {
    const auto attributes = ttnn::prim::create_matmul_attributes(mc.a, mc.b, mc.params, {std::nullopt});
    const auto inputs = mc.inputs();
    ttnn::prim::MatmulDeviceOperation::validate_on_program_cache_miss(attributes, inputs);
    Built b{.outputs = ttnn::prim::MatmulDeviceOperation::create_output_tensors(attributes, inputs)};
    b.artifacts =
        ttnn::prim::MatmulMultiCoreReuseMcast2DProgramFactory::create_program_artifacts(attributes, inputs, b.outputs);
    return b;
}

struct Blocks {
    std::uint32_t batch, nbh, nbw, nbk;
    std::uint32_t in0_block_w, in0_block_tiles, in1_block_w, in1_block_tiles;
    std::uint32_t out_block_h, osh, osw, in0_nsb, in1_nsb, bias_tiles;
    std::map<std::string, m2::DFBSpecName> dfb;

    explicit Blocks(const m2::KernelSpec& compute) {
        const auto ct = [&](const char* name) { return compute.compile_time_args.find(name)->second.to_uint32(); };
        batch = ct("batch");
        nbh = ct("num_blocks_h_dim");
        nbw = ct("num_blocks_w_dim");
        nbk = ct("num_blocks_inner_dim");
        in0_block_w = ct("in0_block_w");
        in0_block_tiles = ct("in0_block_num_tiles");
        in1_block_w = ct("in1_block_w");
        in1_block_tiles = ct("in1_block_num_tiles");
        out_block_h = in0_block_tiles / in0_block_w;
        osh = ct("out_subblock_h");
        osw = ct("out_subblock_w");
        in0_nsb = ct("in0_num_subblocks");
        in1_nsb = ct("in1_num_subblocks");
        bias_tiles = compute.compiler_options.defines.contains("FUSE_BIAS") ? ct("bias_ntiles") : 0;
        for (const auto& b : compute.dfb_bindings) {
            dfb.emplace(b.accessor_name, b.dfb_spec_name);
        }
    }
};

const m2::KernelSpec& compute_of(const m2::ProgramSpec& spec) {
    return *std::find_if(spec.kernels.begin(), spec.kernels.end(), [](const auto& k) { return k.is_compute_kernel(); });
}

// Output position of each worker, read from the writer's start tile.
struct Position {
    std::uint32_t in0_idx, in1_idx;
};

std::map<m2::NodeCoord, Position> positions(
    const ttnn::device_operation::ProgramArtifacts& art,
    std::uint32_t per_core_M,
    std::uint32_t per_core_N,
    std::uint32_t nt) {
    std::map<m2::NodeCoord, Position> out;
    for (const auto& kra : art.run_params.kernel_run_args) {
        if (!is_in1(kra.kernel)) {
            continue;
        }
        for (const auto& [node, value] : kra.runtime_arg_values.find("out_tensor_start_tile_id")->second) {
            const std::uint32_t start = value.to_uint32();
            out[node] = {start / (per_core_M * nt), (start % (per_core_M * nt)) / per_core_N};
        }
    }
    return out;
}

template <typename F>
void for_each_case(F&& run) {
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
        SCOPED_TRACE(rec.dump());
        run(index,
            rec,
            shape_list.at(rec["shape_idx"].get<std::size_t>()),
            knob_list.at(rec["knob_idx"].get<std::size_t>()));
    }
}

// What the in0 reader must leave in its buffer: K padding zeroed, M padding passed through.
std::vector<float> reader_view(
    const std::vector<float>& logical, const ttnn::Shape& ls, const ttnn::Shape& ps, bool transpose_a, float pad) {
    const std::uint32_t lh = ls[-2], lw = ls[-1], ph = ps[-2], pw = ps[-1];
    const std::uint64_t batches = ps.volume() / (static_cast<std::uint64_t>(ph) * pw);
    std::vector<float> out(ps.volume());
    for (std::uint64_t b = 0; b < batches; ++b) {
        for (std::uint32_t r = 0; r < ph; ++r) {
            for (std::uint32_t c = 0; c < pw; ++c) {
                const bool k_pad = transpose_a ? r >= lh : c >= lw;
                const bool m_pad = transpose_a ? c >= lw : r >= lh;
                float v = 0.0f;
                if (!k_pad) {
                    v = m_pad ? pad : logical[(((b * lh) + r) * lw) + c];
                }
                out[(((b * ph) + r) * pw) + c] = v;
            }
        }
    }
    return out;
}

struct Tally {
    std::uint32_t checked = 0, dont_care = 0, bad = 0;
    json mismatches = json::array();

    void check(bool ok, const json& where) {
        ++checked;
        if (!ok) {
            ++bad;
            if (mismatches.size() < 8) {
                mismatches.push_back(where);
            }
        }
    }

    json report(const char* what) const {
        return {{what, {{"checked", checked}, {"dont_care", dont_care}, {"bad", bad}, {"mismatches", mismatches}}}};
    }
};

TEST_F(MatmulKernelIsolation, In0ReaderPerConfig) {
    for_each_case([&](long index, const json& rec, const Shape2& s, const Knobs& k) {
        auto mc = make_case(device_, s, k, enumeration_desc(s, k), config_from_json(rec["candidate"]));
        std::mt19937 rng(4321 + index);
        const auto a_values = uniform(mc.a.logical_shape().volume(), rng);
        const bool garbage_pad = mc.a.dtype() == TtDataType::BFLOAT16 || mc.a.dtype() == TtDataType::FLOAT32;
        const float pad = garbage_pad ? kGarbagePad : 0.0f;
        mc.a = on_device(a_values, mc.a, device_, pad);
        const PageHashes a_hash(Tensor::from_vector(
            reader_view(a_values, mc.a.logical_shape(), mc.a.padded_shape(), s.transpose_a, pad),
            TensorSpec(mc.a.padded_shape(), mc.a.tensor_spec().tensor_layout())));

        const Built built = build(mc);
        const auto cfg = std::get<MatmulMultiCoreReuseMultiCastProgramConfig>(*mc.params.program_config);
        const Blocks bl(compute_of(built.artifacts.spec));
        const std::uint32_t nt = built.outputs.at(0).padded_shape()[-1] / kTile;
        const auto pos = positions(built.artifacts, cfg.per_core_M, cfg.per_core_N, nt);
        const std::uint32_t blocks_per_node = bl.batch * bl.nbh * bl.nbw * bl.nbk;
        NodeArgs args;
        std::map<m2::NodeCoord, std::uint32_t> base;
        for (const auto& [node, p] : pos) {
            base[node] = static_cast<std::uint32_t>(base.size()) * blocks_per_node;
            args[node] = {{"base_page", base[node]}};
        }
        const std::uint32_t page_words = page_words_for(bl.in0_block_tiles);
        const auto capture =
            capture_tensor(static_cast<std::uint32_t>(pos.size()) * blocks_per_node, page_words, device_);

        auto iso = isolate(
            built.artifacts,
            [](const m2::KernelSpec& kk) {
                return kk.is_compute_kernel() ? Role::kDrop : is_in1(kk.unique_id) ? Role::kReplace : Role::kKeep;
            },
            [&](const m2::KernelSpec&) {
                return m2::KernelSpec{
                    .source = std::string(kKernelDir) + "tap_hash.cpp",
                    .num_threads = 1,
                    .dfb_bindings = {m2::ConsumerOf(bl.dfb.at("in0"), "src")},
                    .scratchpad_bindings = {{HASHES, "hashes"}},
                    .tensor_bindings = {{CAPTURE, "dst"}},
                    .compile_time_args =
                        {{"num_blocks", blocks_per_node},
                         {"block_tiles", bl.in0_block_tiles},
                         {"tile_words", a_hash.tile_bytes / kWordBytes},
                         {"page_bytes", page_words * kWordBytes}},
                    .runtime_arg_schema = {.runtime_arg_names = {"base_page"}},
                };
            },
            args,
            {{CAPTURE, &capture}},
            {});
        iso.spec.scratchpads.push_back({.unique_id = HASHES, .size_per_node = page_words * kWordBytes});
        override_source(iso.spec, "TT_MATMUL_ISOLATE_IN0_SENDER_SOURCE", "in0_sender");
        launch(device_, iso);
        const auto got = capture.to_vector<std::uint32_t>();

        const auto a_shape = mc.a.padded_shape();
        const std::uint32_t a_cols = a_shape[-1] / kTile, a_rows = a_shape[-2] / kTile;
        const std::uint32_t a_batches = static_cast<std::uint32_t>(a_hash.of_page.size()) / (a_cols * a_rows);
        const bool fused = bl.batch == 1 && a_batches > 1;
        const std::uint32_t mt_eff = s.transpose_a ? a_cols : (fused ? a_batches * a_rows : a_rows);
        const auto out_batches = batch_dims(built.outputs.at(0).padded_shape());

        Tally tally;
        for (const auto& [node, p] : pos) {
            std::uint32_t blk = base[node];
            for (std::uint32_t b = 0; b < bl.batch; ++b) {
                const std::uint32_t ab = fused ? 0 : broadcast_index(b, batch_dims(a_shape), out_batches);
                for (std::uint32_t bh = 0; bh < bl.nbh; ++bh) {
                    for (std::uint32_t bw = 0; bw < bl.nbw; ++bw) {
                        for (std::uint32_t kb = 0; kb < bl.nbk; ++kb, ++blk) {
                            for (std::uint32_t h = 0; h < bl.out_block_h; ++h) {
                                for (std::uint32_t w = 0; w < bl.in0_block_w; ++w) {
                                    const std::uint32_t mt = (p.in0_idx * cfg.per_core_M) + (bh * bl.out_block_h) + h;
                                    const std::uint32_t kt = (kb * bl.in0_block_w) + w;
                                    if (mt >= mt_eff) {
                                        ++tally.dont_care;
                                        continue;
                                    }
                                    const std::uint32_t page = s.transpose_a ? (((ab * a_rows) + kt) * a_cols) + mt
                                                                             : (((ab * mt_eff) + mt) * a_cols) + kt;
                                    const std::uint32_t h_got = got[(blk * page_words) + (h * bl.in0_block_w) + w];
                                    tally.check(
                                        h_got == a_hash.of_page[page],
                                        {{"node", {node.x, node.y}},
                                         {"b", b},
                                         {"bh", bh},
                                         {"bw", bw},
                                         {"k", kb},
                                         {"h", h},
                                         {"w", w},
                                         {"want_page", page},
                                         {"got_page", a_hash.find(h_got)}});
                                }
                            }
                        }
                    }
                }
            }
        }
        json report = tally.report("in0");
        report["index"] = index;
        report["nodes"] = pos.size();
        std::cout << "IN0_READER_RESULT " << report.dump() << std::endl;
        EXPECT_EQ(tally.bad, 0u);
        EXPECT_GT(tally.checked, 0u);
    });
}

// Keeps the real in1 sender/receiver writers. A stand-in on the in0 RISC hashes the in1 and bias
// blocks they deliver and feeds them output subblocks copied from a palette of random tiles, in
// compute's order; the host checks every output page holds the palette tile meant for it.
TEST_F(MatmulKernelIsolation, In1ReaderWriterPerConfig) {
    for_each_case([&](long index, const json& rec, const Shape2& s, const Knobs& k) {
        auto mc = make_case(device_, s, k, enumeration_desc(s, k), config_from_json(rec["candidate"]));
        std::mt19937 rng(8765 + index);
        mc.b = on_device(uniform(mc.b.logical_shape().volume(), rng), mc.b, device_, 0.0f);
        const PageHashes b_hash(mc.b.cpu());
        std::optional<PageHashes> bias_hash;
        if (mc.bias) {
            mc.bias = on_device(uniform(mc.bias->logical_shape().volume(), rng), *mc.bias, device_, 0.0f);
            bias_hash.emplace(mc.bias->cpu());
        }

        const Built built = build(mc);
        const auto cfg = std::get<MatmulMultiCoreReuseMultiCastProgramConfig>(*mc.params.program_config);
        const Blocks bl(compute_of(built.artifacts.spec));
        const auto& out_like = built.outputs.at(0);
        const auto out_logical = out_like.logical_shape();
        const std::uint32_t m_rows = out_logical[-2], n_cols = out_logical[-1];
        const std::uint32_t mt_per = div_up_tile(m_rows, kTile), nt = div_up_tile(n_cols, kTile);
        const auto pos = positions(built.artifacts, cfg.per_core_M, cfg.per_core_N, nt);

        const bool has_bias = bl.bias_tiles > 0;
        const std::uint32_t bias_events = !has_bias ? 0 : (bl.nbw > 1 ? bl.batch * bl.nbh * bl.nbw : 1);
        const std::uint32_t events_per_node = (bl.batch * bl.nbh * bl.nbw * bl.nbk) + bias_events;
        const std::uint32_t out_per_node = bl.batch * bl.nbh * bl.nbw * bl.out_block_h * bl.in1_block_w;
        const std::uint32_t page_words = page_words_for(std::max(bl.in1_block_tiles, bl.bias_tiles));
        const auto capture =
            capture_tensor(static_cast<std::uint32_t>(pos.size()) * events_per_node, page_words, device_);

        const std::uint32_t palette_tiles = static_cast<std::uint32_t>(pos.size()) * out_per_node;
        const auto palette_dtype = dtype_of(*std::find_if(
                                                 built.artifacts.spec.dataflow_buffers.begin(),
                                                 built.artifacts.spec.dataflow_buffers.end(),
                                                 [&](const auto& d) { return d.unique_id == bl.dfb.at("out"); })
                                                 ->data_format_metadata);
        const auto palette_dev = Tensor::from_vector(
            uniform(static_cast<std::size_t>(palette_tiles) * kTileElems, rng),
            stream_spec(palette_tiles, palette_dtype),
            device_);
        const auto palette = palette_dev.to_vector<float>();
        const std::uint32_t palette_tile_bytes = PageHashes(palette_dev.cpu()).tile_bytes;
        const auto out_dev =
            on_device(std::vector<float>(out_logical.volume(), kOutputFill), out_like, device_, kOutputFill);

        NodeArgs args;
        std::map<m2::NodeCoord, std::uint32_t> base_event, base_tile;
        for (const auto& [node, p] : pos) {
            base_event[node] = static_cast<std::uint32_t>(base_event.size()) * events_per_node;
            base_tile[node] = static_cast<std::uint32_t>(base_tile.size()) * out_per_node;
            args[node] = {{"base_page", base_event[node]}, {"base_palette", base_tile[node]}};
        }
        auto iso = isolate(
            built.artifacts,
            [](const m2::KernelSpec& kk) {
                if (kk.is_compute_kernel() || *kk.unique_id == "in0_mcast_no_work") {
                    return Role::kDrop;
                }
                return is_in0(kk.unique_id) ? Role::kReplace : Role::kKeep;
            },
            [&](const m2::KernelSpec&) {
                m2::KernelSpec t{
                    .source = std::string(kKernelDir) + "tap_in1_out.cpp",
                    .num_threads = 1,
                    .dfb_bindings = {m2::ConsumerOf(bl.dfb.at("in1"), "in1"), m2::ProducerOf(bl.dfb.at("out"), "out")},
                    .scratchpad_bindings = {{HASHES, "hashes"}},
                    .tensor_bindings = {{CAPTURE, "capture"}, {PALETTE, "palette"}},
                    .compile_time_args =
                        {{"batch", bl.batch},
                         {"num_blocks_h", bl.nbh},
                         {"num_blocks_w", bl.nbw},
                         {"num_blocks_k", bl.nbk},
                         {"in1_block_tiles", bl.in1_block_tiles},
                         {"in1_tile_words", b_hash.tile_bytes / kWordBytes},
                         {"out_subblock_tiles", bl.osh * bl.osw},
                         {"num_subblocks", bl.in0_nsb * bl.in1_nsb},
                         {"out_tile_bytes", palette_tile_bytes},
                         {"page_bytes", page_words * kWordBytes}},
                    .runtime_arg_schema = {.runtime_arg_names = {"base_page", "base_palette"}},
                };
                if (has_bias) {
                    t.compiler_options.defines["HAS_BIAS"] = "1";
                    t.dfb_bindings.push_back(m2::ConsumerOf(bl.dfb.at("bias"), "bias"));
                    t.compile_time_args["bias_tiles"] = bl.bias_tiles;
                    t.compile_time_args["bias_tile_words"] = bias_hash->tile_bytes / kWordBytes;
                }
                return t;
            },
            args,
            {{CAPTURE, &capture}, {PALETTE, &palette_dev}},
            {{"output", &out_dev}});
        iso.spec.scratchpads.push_back({.unique_id = HASHES, .size_per_node = page_words * kWordBytes});
        override_source(iso.spec, "TT_MATMUL_ISOLATE_IN1_SENDER_SOURCE", "in1_sender_writer");
        override_source(iso.spec, "TT_MATMUL_ISOLATE_IN1_RECEIVER_SOURCE", "in1_receiver_writer");
        launch(device_, iso);
        const auto events = capture.to_vector<std::uint32_t>();
        const auto out = out_dev.to_vector<float>();

        const auto b_shape = mc.b.padded_shape();
        const std::uint32_t b_rows = b_shape[-2] / kTile, b_cols = b_shape[-1] / kTile;
        const auto out_batches = batch_dims(out_like.padded_shape());
        const std::uint32_t out_batch_count = static_cast<std::uint32_t>(out_logical.volume() / (m_rows * n_cols));
        const bool fused = bl.batch == 1 && out_batch_count > 1;
        std::map<std::uint32_t, std::uint32_t> palette_of_first;
        for (std::uint32_t t = 0; t < palette_tiles; ++t) {
            float v = palette[t * kTile];
            std::uint32_t bits;
            std::memcpy(&bits, &v, sizeof(bits));
            palette_of_first[bits] = t;
        }

        Tally in1_tally, bias_tally, out_tally;
        std::set<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>> covered;
        for (const auto& [node, p] : pos) {
            std::uint32_t ev = base_event[node], tile = base_tile[node];
            const auto slot_hash = [&](std::uint32_t slot) { return events[(ev * page_words) + slot]; };
            for (std::uint32_t b = 0; b < bl.batch; ++b) {
                const std::uint32_t bb = fused ? 0 : broadcast_index(b, batch_dims(b_shape), out_batches);
                for (std::uint32_t bh = 0; bh < bl.nbh; ++bh) {
                    for (std::uint32_t bw = 0; bw < bl.nbw; ++bw) {
                        const std::uint32_t n0 = (p.in1_idx * cfg.per_core_N) + (bw * bl.in1_block_w);
                        for (std::uint32_t kb = 0; kb < bl.nbk; ++kb, ++ev) {
                            for (std::uint32_t kk = 0; kk < bl.in0_block_w; ++kk) {
                                for (std::uint32_t w = 0; w < bl.in1_block_w; ++w) {
                                    const std::uint32_t kt = (kb * bl.in0_block_w) + kk, n = n0 + w;
                                    if (n >= nt) {
                                        ++in1_tally.dont_care;
                                        continue;
                                    }
                                    const std::uint32_t page = s.transpose_b ? (((bb * b_rows) + n) * b_cols) + kt
                                                                             : (((bb * b_rows) + kt) * b_cols) + n;
                                    const std::uint32_t h = slot_hash((kk * bl.in1_block_w) + w);
                                    in1_tally.check(
                                        h == b_hash.of_page[page],
                                        {{"node", {node.x, node.y}},
                                         {"b", b},
                                         {"bh", bh},
                                         {"bw", bw},
                                         {"k", kb},
                                         {"kk", kk},
                                         {"w", w},
                                         {"want_page", page},
                                         {"got_page", b_hash.find(h)}});
                                }
                            }
                        }
                        if (has_bias && (bl.nbw > 1 || (b == 0 && bh == 0))) {
                            for (std::uint32_t w = 0; w < bl.bias_tiles; ++w) {
                                if (n0 + w >= nt) {
                                    ++bias_tally.dont_care;
                                    continue;
                                }
                                const std::uint32_t h = slot_hash(w);
                                bias_tally.check(
                                    h == bias_hash->of_page[n0 + w],
                                    {{"node", {node.x, node.y}},
                                     {"b", b},
                                     {"bh", bh},
                                     {"bw", bw},
                                     {"w", w},
                                     {"want_page", n0 + w},
                                     {"got_page", bias_hash->find(h)}});
                            }
                            ++ev;
                        }
                        for (std::uint32_t sh = 0; sh < bl.in0_nsb; ++sh) {
                            for (std::uint32_t sw = 0; sw < bl.in1_nsb; ++sw) {
                                for (std::uint32_t i = 0; i < bl.osh; ++i) {
                                    for (std::uint32_t j = 0; j < bl.osw; ++j, ++tile) {
                                        const std::uint32_t mf =
                                            (p.in0_idx * cfg.per_core_M) + (bh * bl.out_block_h) + (sh * bl.osh) + i;
                                        const std::uint32_t n = n0 + (sw * bl.osw) + j;
                                        const std::uint32_t ob = fused ? mf / mt_per : b;
                                        const std::uint32_t mt = fused ? mf % mt_per : mf;
                                        if (n >= nt || mt >= mt_per || ob >= out_batch_count) {
                                            ++out_tally.dont_care;
                                            continue;
                                        }
                                        covered.insert({ob, mt, n});
                                        bool ok = true;
                                        std::uint32_t first_bits = 0;
                                        for (std::uint32_t r = 0; r < kTile && (mt * kTile) + r < m_rows; ++r) {
                                            for (std::uint32_t c = 0; c < kTile && (n * kTile) + c < n_cols; ++c) {
                                                const float g =
                                                    out[(((static_cast<std::size_t>(ob) * m_rows) + (mt * kTile) + r) *
                                                         n_cols) +
                                                        (n * kTile) + c];
                                                const float want = palette
                                                    [(static_cast<std::size_t>(r) * palette_tiles * kTile) +
                                                     (tile * kTile) + c];
                                                ok &= g == want;
                                                if (r == 0 && c == 0) {
                                                    std::memcpy(&first_bits, &g, sizeof(first_bits));
                                                }
                                            }
                                        }
                                        const auto from = palette_of_first.find(first_bits);
                                        out_tally.check(
                                            ok,
                                            {{"node", {node.x, node.y}},
                                             {"out_batch", ob},
                                             {"mt", mt},
                                             {"nt", n},
                                             {"want_tile", tile},
                                             {"got_tile", from == palette_of_first.end() ? -1L : long{from->second}}});
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        json report = in1_tally.report("in1");
        report.update(bias_tally.report("bias"));
        report.update(out_tally.report("out"));
        report["index"] = index;
        report["nodes"] = pos.size();
        report["covered"] = covered.size();
        report["out_tiles"] = out_batch_count * mt_per * nt;
        std::cout << "IN1_WRITER_RESULT " << report.dump() << std::endl;
        EXPECT_EQ(in1_tally.bad, 0u);
        EXPECT_EQ(bias_tally.bad, 0u);
        EXPECT_EQ(out_tally.bad, 0u);
        EXPECT_GT(in1_tally.checked, 0u);
        EXPECT_EQ(covered.size(), std::size_t{out_batch_count} * mt_per * nt);
    });
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace ttnn::operations::matmul::model
