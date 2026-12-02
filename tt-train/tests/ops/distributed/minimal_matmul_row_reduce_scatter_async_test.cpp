// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-umd-workload/cluster.hpp>
#include <tuple>
#include <utility>
#include <vector>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xadapt.hpp>
#include <xtensor/core/xmath.hpp>
#include <xtensor/misc/xmanipulation.hpp>
#include <xtensor/views/xview.hpp>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/operations.hpp"
#include "metal/ops/minimal_matmul_row_reduce_scatter_async/device/stripe_layout.hpp"
#include "test_utils/mesh_utils.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"
#include "test_utils/relative_l2.hpp"
#include "ttnn/distributed/api.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"

namespace {
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;
using ttnn::experimental::prim::MinimalMatmulConfig;
namespace op = ttml::metal::ops::minimal_matmul_row_reduce_scatter_async;

constexpr uint32_t kRingSize = 4;
constexpr uint32_t kCalls = 4;
constexpr uint32_t kTile = tt::constants::TILE_HEIGHT;

// The ring's mesh axis: 0 on the 4x1 mesh, 1 on the 1x2 mesh of the two-device test.
uint32_t cluster_axis() {
    return ttml::autograd::ctx().get_device().shape()[0] > 1 ? 0 : 1;
}

class Mesh4x1MinimalMatmulRowReduceScatterAsyncTest : public ttml::test_utils::MeshFixture {
protected:
    Mesh4x1MinimalMatmulRowReduceScatterAsyncTest() : MeshFixture(tt::tt_metal::distributed::MeshShape(kRingSize, 1)) {
    }

    void SetUp() override {
        const char* root = std::getenv("TT_METAL_RUNTIME_ROOT");
        const auto cluster = tt::umd::Cluster::create_cluster_descriptor();
        // Metal reads the descriptor once per process: on a box too small for the ring it would break later tests.
        if (std::getenv(kMgdEnv) == nullptr && root != nullptr && cluster->get_arch() == tt::ARCH::BLACKHOLE &&
            cluster->get_number_of_chips() >= kRingSize) {
            const auto mgd = std::filesystem::path(root) / "tt-train/configs/mgd/bh_4_1_ring_ring.textproto";
            if (std::filesystem::exists(mgd)) {
                setenv(kMgdEnv, mgd.c_str(), 1);
                m_set_mgd = true;
            }
        }
        MeshFixture::SetUp();
    }

    void TearDown() override {
        MeshFixture::TearDown();
        if (m_set_mgd) {
            unsetenv(kMgdEnv);
        }
    }

    static constexpr const char* kMgdEnv = "TT_MESH_GRAPH_DESC_PATH";
    bool m_set_mgd = false;
};

class Mesh1x2MinimalMatmulRowReduceScatterAsyncTwoDevicesTest : public ttml::test_utils::Mesh1x2Fixture {};

struct Shape {
    uint32_t M;
    uint32_t K;
    uint32_t N;
};

struct Block {
    uint32_t M_block;
    uint32_t K_block;
    uint32_t N_block;
    uint32_t subblock_h;
    uint32_t subblock_w;
};

struct RunOptions {
    bool transpose_b = false;
    std::optional<uint32_t> num_links = 1U;
    bool bidirectional = false;
    std::optional<Block> block;
    uint32_t num_calls = kCalls;
    std::optional<ttnn::CoreCoord> grid;
    std::optional<ttnn::DeviceComputeKernelConfig> compute_config;
    bool barrier = false;
    float bound = 1e-2F;  // on the relative L2 error, see expect_close
};

// The device sees bf16 inputs, so the reference does too: the bounds then measure the op, not input rounding.
std::vector<float> bf16_uniform(size_t n, uint32_t seed) {
    auto v = ttml::test_utils::make_uniform_vector<float>(n, -1.0F, 1.0F, seed);
    for (float& value : v) {
        value = static_cast<float>(bfloat16(value));
    }
    return v;
}

struct Problem {
    Shape shape;
    uint32_t ring_size = 0;
    bool transpose_a = false;
    uint32_t batch = 1;    // M is the rows of all batch entries
    std::vector<float> x;  // per device [M, K], or [K, M] with transpose_a
    std::vector<float> w_kn;
    std::vector<float> w_nk;
    xt::xarray<float> y;  // [M, N], or for a spot check the output tiles listed in `tiles`
    std::vector<std::array<uint32_t, 2>> tiles;
    xt::xarray<float> tile_sums;
};

std::vector<std::array<uint32_t, 2>> spot_tiles(const Shape& s, uint32_t ring_size) {
    const uint32_t stripe_tiles = s.M / kTile / ring_size;
    const uint32_t n_tiles = s.N / kTile;
    const uint32_t columns = std::min<uint32_t>(n_tiles, 8);
    std::vector<std::array<uint32_t, 2>> tiles;
    for (uint32_t stripe = 0; stripe < ring_size; ++stripe) {
        for (const uint32_t r : {0U, stripe_tiles / 2, stripe_tiles - 1}) {
            for (uint32_t j = 0; j < columns; ++j) {
                tiles.push_back({(stripe * stripe_tiles) + r, ((2 * j) + 1) * n_tiles / (2 * columns)});
            }
        }
    }
    return tiles;
}

xt::xarray<float> input_rows(const Problem& p, const xt::xarray<float>& x, uint32_t d, uint32_t m0, uint32_t m1) {
    if (p.transpose_a) {
        return xt::transpose(xt::xarray<float>(xt::view(x, d, xt::all(), xt::range(m0, m1))));
    }
    return xt::view(x, d, xt::range(m0, m1), xt::all());
}

xt::xarray<float> summed_row_bands(const Problem& p, const xt::xarray<float>& x, uint32_t d) {
    const auto& s = p.shape;
    xt::xarray<float> xd = xt::view(x, d);
    if (p.transpose_a) {  // stored [K, M]
        xd.reshape({size_t{s.K}, size_t{s.M / kTile}, size_t{kTile}});
        return xt::transpose(xt::xarray<float>(xt::sum(xd, std::vector<size_t>{2})));
    }
    xd.reshape({size_t{s.M / kTile}, size_t{kTile}, size_t{s.K}});
    return xt::sum(xd, std::vector<size_t>{1});
}

Problem make_problem(const Shape& s, uint32_t ring_size, bool spot_check = false, bool transpose_a = false) {
    Problem p{.shape = s, .ring_size = ring_size, .transpose_a = transpose_a};
    p.x = bf16_uniform(static_cast<size_t>(ring_size) * s.M * s.K, 42);
    p.w_kn = bf16_uniform(static_cast<size_t>(ring_size) * s.K * s.N, 43);
    p.w_nk.resize(p.w_kn.size());
    for (uint32_t d = 0; d < ring_size; ++d) {
        const size_t base = static_cast<size_t>(d) * s.K * s.N;
        for (uint32_t k = 0; k < s.K; ++k) {
            for (uint32_t n = 0; n < s.N; ++n) {
                p.w_nk[base + (static_cast<size_t>(n) * s.K) + k] = p.w_kn[base + (static_cast<size_t>(k) * s.N) + n];
            }
        }
    }
    const xt::xarray<float> x = xt::adapt(
        p.x, transpose_a ? std::vector<size_t>{ring_size, s.K, s.M} : std::vector<size_t>{ring_size, s.M, s.K});
    const xt::xarray<float> w = xt::adapt(p.w_kn, std::vector<size_t>{ring_size, s.K, s.N});
    if (!spot_check) {
        p.y = xt::zeros<float>({s.M, s.N});
        for (uint32_t d = 0; d < ring_size; ++d) {
            const xt::xarray<float> xd = input_rows(p, x, d, 0, s.M);
            const xt::xarray<float> wd = xt::view(w, d);
            p.y += xt::linalg::dot(xd, wd);
        }
        return p;
    }
    p.tiles = spot_tiles(s, ring_size);
    p.y = xt::zeros<float>({p.tiles.size(), size_t{kTile}, size_t{kTile}});
    for (size_t i = 0; i < p.tiles.size(); ++i) {
        const auto [m, n] = p.tiles[i];
        for (uint32_t d = 0; d < ring_size; ++d) {
            const xt::xarray<float> x_rows = input_rows(p, x, d, m * kTile, (m + 1) * kTile);
            const xt::xarray<float> w_cols = xt::view(w, d, xt::all(), xt::range(n * kTile, (n + 1) * kTile));
            xt::view(p.y, i) += xt::linalg::dot(x_rows, w_cols);
        }
    }
    // A tile's sum is the product of its rows' sum and its columns' sum, so the sums of all tiles are one small matmul.
    p.tile_sums = xt::zeros<float>({s.M / kTile, s.N / kTile});
    for (uint32_t d = 0; d < ring_size; ++d) {
        xt::xarray<float> wd = xt::view(w, d);
        wd.reshape({size_t{s.K}, size_t{s.N / kTile}, size_t{kTile}});
        const xt::xarray<float> w_bands = xt::sum(wd, std::vector<size_t>{2});
        p.tile_sums += xt::linalg::dot(summed_row_bands(p, x, d), w_bands);
    }
    return p;
}

xt::xarray<float> checked_part(const Problem& p, const xt::xarray<float>& y) {
    if (p.tiles.empty()) {
        return y;
    }
    xt::xarray<float> part = xt::zeros<float>({p.tiles.size(), size_t{kTile}, size_t{kTile}});
    for (size_t i = 0; i < p.tiles.size(); ++i) {
        const auto [m, n] = p.tiles[i];
        xt::view(part, i) = xt::view(y, xt::range(m * kTile, (m + 1) * kTile), xt::range(n * kTile, (n + 1) * kTile));
    }
    return part;
}

float worst_tile_relative_l2(const xt::xarray<float>& ref, const xt::xarray<float>& out) {
    xt::xarray<float> diff2 = xt::square(out - ref);
    xt::xarray<float> ref2 = xt::square(ref);
    std::vector<size_t> tile_axes = {1, 2};
    if (ref.dimension() == 2) {
        const std::array<size_t, 4> tiled = {ref.shape()[0] / kTile, kTile, ref.shape()[1] / kTile, kTile};
        diff2.reshape(tiled);
        ref2.reshape(tiled);
        tile_axes = {1, 3};
    }
    const xt::xarray<float> error = xt::sqrt(xt::sum(diff2, tile_axes) / (xt::sum(ref2, tile_axes) + 1e-12F));
    return xt::amax(error)();
}

// Measured over this file at the default compute config: 0.0042 for the whole output, 0.0047 for the worst tile. A
// tile that missed one device's product is off by about 0.5, which the whole output would average out.
void expect_close(const xt::xarray<float>& ref, const xt::xarray<float>& out, float bound) {
    ASSERT_EQ(ref.shape(), out.shape());
    ASSERT_TRUE(
        ref.dimension() == 3 || (ref.dimension() == 2 && ref.shape()[0] % kTile == 0 && ref.shape()[1] % kTile == 0));
    EXPECT_LT(ttml::test_utils::relative_l2(out, ref), bound);
    EXPECT_LT(worst_tile_relative_l2(ref, out), bound);
}

// For outputs too large to compute whole on the CPU. Measured over this file: at most 0.02, while a tile that missed
// one device's product is typically off by 0.3.
void expect_tile_sums_close(const xt::xarray<float>& ref_sums, const xt::xarray<float>& y) {
    const std::array<size_t, 4> tiled = {y.shape()[0] / kTile, kTile, y.shape()[1] / kTile, kTile};
    const std::vector<size_t> tile_axes = {1, 3};
    xt::xarray<float> values = y;
    xt::xarray<float> squares = xt::square(y);
    values.reshape(tiled);
    squares.reshape(tiled);
    const xt::xarray<float> sums = xt::sum(values, tile_axes);
    ASSERT_EQ(ref_sums.shape(), sums.shape());
    const xt::xarray<float> norms2 = xt::sum(squares, tile_axes);
    EXPECT_TRUE(xt::all(xt::isfinite(norms2))) << "non-finite values in the output";
    const xt::xarray<float> error = xt::abs(sums - ref_sums) / (xt::sqrt(norms2) + 1e-12F);
    EXPECT_EQ(xt::sum(xt::cast<size_t>(!(error < 5e-2F)))(), 0U) << "tiles whose sum is off";
}

void expect_sharded_along(const ttnn::Tensor& y, int dim) {
    bool sharded = false;
    for (const auto& placement : y.tensor_topology().placements()) {
        if (const auto* split = std::get_if<tt::tt_metal::distributed::MeshMapperConfig::Shard>(&placement)) {
            EXPECT_EQ(split->dim, dim);
            sharded = true;
        }
    }
    EXPECT_TRUE(sharded);
}

xt::xarray<float> gather_stripes(const Problem& p, const ttnn::Tensor& out) {
    const auto& s = p.shape;
    const uint32_t entry_rows = s.M / p.batch;
    const uint32_t rows = entry_rows / p.ring_size;
    xt::xarray<float> y = xt::zeros<float>({s.M, s.N});
    const auto device_tensors = ttnn::distributed::get_device_tensors(out);
    EXPECT_EQ(device_tensors.size(), p.ring_size);
    for (uint32_t d = 0; d < device_tensors.size(); ++d) {
        EXPECT_EQ(device_tensors[d].logical_shape()[-2], rows);
        xt::xarray<float> stripe = ttml::core::to_xtensor(device_tensors[d]);
        EXPECT_EQ(stripe.size(), static_cast<size_t>(p.batch) * rows * s.N);
        stripe.reshape({p.batch, rows, s.N});
        for (uint32_t b = 0; b < p.batch; ++b) {
            const uint32_t row0 = (b * entry_rows) + (d * rows);
            xt::view(y, xt::range(row0, row0 + rows), xt::all()) = xt::view(stripe, b);
        }
    }
    return y;
}

void expect_matches(const Problem& p, const ttnn::Tensor& out, float scale = 1.0F, float bound = 1e-2F) {
    expect_sharded_along(out, static_cast<int>(out.logical_shape().rank()) - 2);
    const xt::xarray<float> y = gather_stripes(p, out);
    const xt::xarray<float> ref = p.y * scale;
    expect_close(ref, checked_part(p, y), bound);
    if (!p.tiles.empty()) {
        const xt::xarray<float> ref_sums = p.tile_sums * scale;
        expect_tile_sums_close(ref_sums, y);
    }
}

std::vector<tt::tt_metal::GlobalSemaphore> make_semaphores(ttnn::distributed::MeshDevice* device) {
    const auto grid = device->compute_with_storage_grid_size();
    const tt::tt_metal::CoreRangeSet cores(tt::tt_metal::CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    return {
        ttnn::global_semaphore::create_global_semaphore(device, cores, 0),
        ttnn::global_semaphore::create_global_semaphore(device, cores, 0)};
}

std::optional<MinimalMatmulConfig> make_config(
    const std::optional<Block>& block, const std::optional<ttnn::CoreCoord>& grid) {
    if (!block.has_value()) {
        return std::nullopt;
    }
    return MinimalMatmulConfig{
        .M_block_size = block->M_block,
        .K_block_size = block->K_block,
        .N_block_size = block->N_block,
        .subblock_h = block->subblock_h,
        .subblock_w = block->subblock_w,
        .compute_with_storage_grid_size =
            grid.value_or(ttml::autograd::ctx().get_device().compute_with_storage_grid_size())};
}

// Call i multiplies the first operand by kCallScales[i % 4], exact in bf16: a call that read a running sum an earlier
// call left in its buffer does not match its reference.
constexpr std::array<float, 4> kCallScales = {1.0F, -2.0F, 0.5F, -1.0F};

struct DeviceInputs {
    std::vector<ttnn::Tensor> x;
    ttnn::Tensor w;
    bool transpose_a = false;
    bool rank4 = false;
    float w_scale = 1.0F;

    const ttnn::Tensor& x_of(uint32_t call) const {
        return x[call % x.size()];
    }
    float scale_of(uint32_t call) const {
        return kCallScales[call % x.size()] * w_scale;
    }
};

std::vector<float> scaled(const std::vector<float>& values, float scale) {
    std::vector<float> result = values;
    for (float& value : result) {
        value *= scale;
    }
    return result;
}

DeviceInputs upload(
    const Problem& p, bool transpose_b, uint32_t variants = kCalls, bool rank4 = false, float w_scale = 1.0F) {
    auto* device = &ttml::autograd::ctx().get_device();
    const auto& s = p.shape;
    const uint32_t r = p.ring_size;
    const auto shard = ttnn::distributed::shard_tensor_to_mesh_mapper(*device, rank4 ? 2 : 0, cluster_axis());
    const auto shape = [&](uint32_t rows, uint32_t columns) {
        return rank4 ? ttnn::Shape({1, 1, rows, columns}) : ttnn::Shape({rows, columns});
    };
    const ttnn::Shape x_shape = p.transpose_a ? shape(r * s.K, s.M) : shape(r * s.M, s.K);
    std::vector<ttnn::Tensor> x;
    for (uint32_t v = 0; v < std::min<uint32_t>(variants, kCallScales.size()); ++v) {
        x.push_back(
            ttml::core::from_vector(scaled(p.x, kCallScales[v]), x_shape, device, ttnn::Layout::TILE, shard.get()));
    }
    return {
        .x = std::move(x),
        .w = ttml::core::from_vector(
            scaled(transpose_b ? p.w_nk : p.w_kn, w_scale),
            transpose_b ? shape(r * s.N, s.K) : shape(r * s.K, s.N),
            device,
            ttnn::Layout::TILE,
            shard.get()),
        .transpose_a = p.transpose_a,
        .rank4 = rank4,
        .w_scale = w_scale};
}

ttnn::Tensor make_buffer(const Shape& s, bool rank4 = false) {
    return ttml::core::zeros(
        rank4 ? ttnn::Shape({1, 1, s.M, s.N}) : ttnn::Shape({s.M, s.N}), &ttml::autograd::ctx().get_device());
}

ttnn::Tensor call_op(
    const DeviceInputs& in,
    uint32_t call,
    const ttnn::Tensor& buffer,
    const std::vector<tt::tt_metal::GlobalSemaphore>& semaphores,
    const RunOptions& opt,
    const std::optional<tt::tt_metal::GlobalSemaphore>& barrier = std::nullopt) {
    return ttml::metal::minimal_matmul_row_reduce_scatter_async(
        in.x_of(call),
        in.w,
        buffer,
        semaphores,
        cluster_axis(),
        opt.num_links,
        make_config(opt.block, opt.grid),
        std::nullopt,
        std::nullopt,
        opt.compute_config,
        in.transpose_a,
        opt.transpose_b,
        opt.bidirectional,
        barrier);
}

void run(const Problem& p, const DeviceInputs& in, const RunOptions& opt) {
    auto* device = &ttml::autograd::ctx().get_device();
    const std::array<ttnn::Tensor, 2> buffers = {make_buffer(p.shape, in.rank4), make_buffer(p.shape, in.rank4)};
    const auto semaphores = make_semaphores(device);
    std::optional<tt::tt_metal::GlobalSemaphore> barrier;
    if (opt.barrier) {
        barrier = make_semaphores(device).front();
    }
    std::vector<ttnn::Tensor> outputs;
    outputs.reserve(opt.num_calls);
    for (uint32_t i = 0; i < opt.num_calls; ++i) {
        const auto buffer = opt.barrier
                                ? ttml::core::empty(buffers[0].logical_shape(), device, ttnn::DRAM_MEMORY_CONFIG)
                                : buffers[i % 2];
        outputs.push_back(call_op(in, i, buffer, semaphores, opt, barrier));
    }
    for (uint32_t i = 0; i < opt.num_calls; ++i) {
        SCOPED_TRACE(testing::Message() << "call " << i);
        expect_matches(p, outputs[i], in.scale_of(i), opt.bound);
    }
}

std::string describe(const RunOptions& opt) {
    std::string block = "default";
    if (opt.block.has_value()) {
        block = std::to_string(opt.block->M_block) + "x" + std::to_string(opt.block->K_block) + "x" +
                std::to_string(opt.block->N_block) + "/" + std::to_string(opt.block->subblock_h) + "x" +
                std::to_string(opt.block->subblock_w);
    }
    return "links=" + (opt.num_links.has_value() ? std::to_string(*opt.num_links) : std::string("default")) +
           " transpose_b=" + std::to_string(opt.transpose_b) + " bidirectional=" + std::to_string(opt.bidirectional) +
           " block=" + block;
}

uint32_t ring_size() {
    return ttml::autograd::ctx().get_device().shape()[cluster_axis()];
}

// What the factory lays out for a call, from the op's own layout functions.
struct Plan {
    uint32_t M_blocks = 0;
    uint32_t N_blocks = 0;
    bool stage_in_l1 = false;
};

Plan plan(
    const Shape& s,
    const Block& block,
    const ttnn::CoreCoord& grid,
    uint32_t num_links,
    bool bidirectional,
    bool transpose_a) {
    const uint32_t ring = ring_size();
    const uint32_t M_tiles = s.M / kTile;
    const uint32_t N_tiles = s.N / kTile;
    const bool rows_on_x = op::rows_on_grid_x(M_tiles, N_tiles, ring, grid.x, grid.y);
    const op::StripeLayout layout = op::make_stripe_layout(
        M_tiles,
        N_tiles,
        ring,
        rows_on_x ? grid.x : grid.y,
        rows_on_x ? grid.y : grid.x,
        block.M_block,
        block.N_block,
        bidirectional && ring > 2 ? 2 : 1,
        transpose_a);
    const auto producers = static_cast<uint32_t>(op::assign_producers(grid.x * grid.y, num_links).front().size());
    return {
        layout.M_blocks, layout.N_blocks, layout.stages_in_l1(tt::div_up(s.K, kTile), producers, op::kTilesPerPacket)};
}
}  // namespace

TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, Smoke) {
    const Problem p = make_problem({512, 64, 128}, ring_size());
    run(p, upload(p, false, 1), RunOptions{.num_links = 1, .num_calls = 1});
}

TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, DefaultLinks) {
    const Problem p = make_problem({512, 64, 384}, ring_size());
    const DeviceInputs in = upload(p, false, 2);
    for (const bool bidirectional : {false, true}) {
        const RunOptions opt{.num_links = std::nullopt, .bidirectional = bidirectional, .num_calls = 2};
        SCOPED_TRACE(describe(opt));
        run(p, in, opt);
    }
}

TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, TinyShapes) {
    for (const uint32_t M : {128U, 512U}) {
        for (const uint32_t K : {32U, 288U}) {
            for (const uint32_t N : {32U, 320U}) {
                const Problem p = make_problem({M, K, N}, ring_size());
                const DeviceInputs in = upload(p, false);
                for (const uint32_t num_links : {1U, 2U}) {
                    for (const bool bidirectional : {false, true}) {
                        const RunOptions opt{.num_links = num_links, .bidirectional = bidirectional};
                        SCOPED_TRACE(
                            testing::Message() << "M=" << M << " K=" << K << " N=" << N << " " << describe(opt));
                        run(p, in, opt);
                    }
                }
            }
        }
    }
}

TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, TransposeATinyShapes) {
    for (const uint32_t M : {128U, 512U}) {
        for (const uint32_t K : {32U, 288U}) {
            for (const uint32_t N : {32U, 320U}) {
                const Problem p = make_problem({M, K, N}, ring_size(), false, true);
                for (const bool transpose_b : {false, true}) {
                    const DeviceInputs in = upload(p, transpose_b, 2);
                    for (const bool bidirectional : {false, true}) {
                        const RunOptions opt{
                            .transpose_b = transpose_b, .num_links = 2, .bidirectional = bidirectional, .num_calls = 2};
                        SCOPED_TRACE(
                            testing::Message() << "M=" << M << " K=" << K << " N=" << N << " " << describe(opt));
                        run(p, in, opt);
                    }
                }
            }
        }
    }
}

TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, KEndsInsideATile) {
    for (const uint32_t K : {40U, 300U}) {
        for (const bool transpose_a : {false, true}) {
            const Problem p = make_problem({512, K, 384}, ring_size(), false, transpose_a);
            for (const bool transpose_b : {false, true}) {
                const DeviceInputs in = upload(p, transpose_b, 2);
                const RunOptions opt{.transpose_b = transpose_b, .num_links = 2, .bidirectional = true, .num_calls = 2};
                SCOPED_TRACE(testing::Message() << "K=" << K << " transpose_a=" << transpose_a << " " << describe(opt));
                run(p, in, opt);
            }
        }
    }
}

TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, Rank4Operands) {
    const Problem p = make_problem({512, 256, 384}, ring_size());
    for (const bool transpose_b : {false, true}) {
        const DeviceInputs in = upload(p, transpose_b, 2, true);
        const RunOptions opt{.transpose_b = transpose_b, .num_links = 2, .bidirectional = true, .num_calls = 2};
        SCOPED_TRACE(describe(opt));
        run(p, in, opt);
    }
}

TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, BatchEntries) {
    constexpr uint32_t batch = 3;
    // Two N blocks per core, so the batch entries travel in both ring directions.
    const ttnn::CoreCoord grid{4, 2};
    const Block block{8, 8, 1, 4, 1};
    Problem p = make_problem({batch * 1024, 64, 128}, ring_size());
    p.batch = batch;
    ASSERT_GT(plan(p.shape, block, grid, 2, true, false).N_blocks, 1U);
    DeviceInputs in = upload(p, false, 2, true);
    for (auto& x : in.x) {
        x = ttnn::reshape(x, ttnn::Shape({batch, 1, p.shape.M / batch, p.shape.K}));
    }
    run(p, in, {.num_links = 2, .bidirectional = true, .block = block, .num_calls = 2, .grid = grid});
}

// With transpose_a the batch entries stack along K: the product is that of the [K, M] matrix.
TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, TransposeABatchEntries) {
    constexpr uint32_t batch = 2;
    const ttnn::CoreCoord grid{4, 2};
    const Block block{8, 8, 1, 4, 1};
    const Problem p = make_problem({512, batch * 128, 384}, ring_size(), false, true);
    ASSERT_GT(plan(p.shape, block, grid, 2, true, true).N_blocks, 1U);
    DeviceInputs in = upload(p, false, 2, true);
    for (auto& x : in.x) {
        x = ttnn::reshape(x, ttnn::Shape({batch, 1, p.shape.K / batch, p.shape.M}));
    }
    run(p, in, {.num_links = 2, .bidirectional = true, .block = block, .num_calls = 2, .grid = grid});
}

TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, SeveralMAndNBlocksPerCore) {
    const ttnn::CoreCoord grid{4, 4};
    const Block block{2, 4, 2, 2, 1};
    for (const uint32_t K : {256U, 64U}) {
        const Shape s{2048, K, 768};
        for (const bool transpose_a : {false, true}) {
            const Problem p = make_problem(s, ring_size(), false, transpose_a);
            const DeviceInputs in = upload(p, false, 2);
            for (const bool bidirectional : {false, true}) {
                const RunOptions opt{
                    .num_links = 2, .bidirectional = bidirectional, .block = block, .num_calls = 2, .grid = grid};
                SCOPED_TRACE(testing::Message() << "K=" << K << " transpose_a=" << transpose_a << " " << describe(opt));
                const Plan layout = plan(s, block, grid, 2, bidirectional, transpose_a);
                ASSERT_EQ(layout.M_blocks, 2U);
                ASSERT_EQ(layout.N_blocks, 3U);
                ASSERT_EQ(layout.stage_in_l1, K == 256);
                run(p, in, opt);
            }
        }
    }
}

TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, SenderOnEveryColumnOfTheSinkRow) {
    const ttnn::CoreCoord device_grid = ttml::autograd::ctx().get_device().compute_with_storage_grid_size();
    const ttnn::CoreCoord grid{4, device_grid.y};
    const Block block{4, 4, 2, 2, 1};
    for (const Shape& s :
         {Shape{1280, 256, 512}, Shape{512, 256, 1280}, Shape{1280, 1024, 512}, Shape{512, 1024, 1280}}) {
        for (const bool transpose_a : {false, true}) {
            const Problem p = make_problem(s, ring_size(), false, transpose_a);
            const DeviceInputs in = upload(p, false, 2);
            const RunOptions opt{.num_links = 2, .bidirectional = true, .block = block, .num_calls = 2, .grid = grid};
            SCOPED_TRACE(
                testing::Message() << "M=" << s.M << " K=" << s.K << " N=" << s.N << " transpose_a=" << transpose_a
                                   << " " << describe(opt));
            ASSERT_EQ(plan(s, block, grid, 2, true, transpose_a).stage_in_l1, s.K == 1024);
            run(p, in, opt);
        }
    }
}

// The bf16 accumulator rounds the partial sums at every K block: measured 0.010, and 0.011 for the worst tile.
TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, ComputeKernelConfigs) {
    using tt::tt_metal::MathFidelity;
    const auto arch = ttml::autograd::ctx().get_device().arch();
    struct Case {
        const char* name;
        ttnn::DeviceComputeKernelConfig config;
        std::optional<Block> block;
        float bound = 1e-2F;
    };
    const std::array<Case, 3> cases = {{
        {"HiFi4",
         ttnn::init_device_compute_kernel_config(arch, std::nullopt, MathFidelity::HiFi4, false, true, true),
         std::nullopt},
        {"bf16 accumulator",
         ttnn::init_device_compute_kernel_config(arch, std::nullopt, MathFidelity::HiFi2, false, false, true),
         std::nullopt,
         2e-2F},
        {"full-sync DST",
         ttnn::init_device_compute_kernel_config(arch, std::nullopt, MathFidelity::HiFi2, false, true, true, true),
         Block{4, 4, 4, 4, 2}},
    }};
    const Problem p = make_problem({1024, 512, 1024}, ring_size());
    const DeviceInputs in = upload(p, false, 2);
    for (const Case& c : cases) {
        const RunOptions opt{
            .num_links = 2,
            .bidirectional = true,
            .block = c.block,
            .num_calls = 2,
            .compute_config = c.config,
            .bound = c.bound};
        SCOPED_TRACE(c.name);
        run(p, in, opt);
    }
}

TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, SharedSemaphoresAcrossShapes) {
    auto* device = &ttml::autograd::ctx().get_device();
    const std::array<Shape, 3> shapes = {{{512, 512, 1024}, {1024, 256, 512}, {512, 1024, 2048}}};
    const Block block{4, 4, 1, 2, 1};
    constexpr uint32_t kRounds = 3;
    struct Layer {
        Problem p;
        DeviceInputs in;
        std::array<ttnn::Tensor, 2> buffers;
    };
    std::vector<Layer> layers;
    for (const auto& s : shapes) {
        ASSERT_GT(plan(s, block, device->compute_with_storage_grid_size(), 2, true, false).N_blocks, 1U);
        Problem p = make_problem(s, ring_size());
        DeviceInputs in = upload(p, true, kRounds);
        layers.push_back({std::move(p), std::move(in), {make_buffer(s), make_buffer(s)}});
    }
    const auto semaphores = make_semaphores(device);
    const RunOptions opt{.transpose_b = true, .num_links = 2, .bidirectional = true, .block = block};
    std::vector<std::tuple<uint32_t, uint32_t, ttnn::Tensor>> outputs;
    for (uint32_t round = 0; round < kRounds; ++round) {
        for (uint32_t l = 0; l < layers.size(); ++l) {
            outputs.emplace_back(l, round, call_op(layers[l].in, round, layers[l].buffers[round % 2], semaphores, opt));
        }
    }
    for (const auto& [l, round, y] : outputs) {
        SCOPED_TRACE(testing::Message() << "round " << round << " layer " << l);
        expect_matches(layers[l].p, y, layers[l].in.scale_of(round));
    }
}

// Calls 0 and 1 share a program; call 2 has one link instead of two, which is a new one.
TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, ProgramCacheHitWithOtherTensorsAndSemaphores) {
    auto* device = &ttml::autograd::ctx().get_device();
    device->clear_program_cache();
    const Shape s{1024, 512, 1024};
    const Block block{4, 4, 2, 2, 1};
    ASSERT_GT(plan(s, block, device->compute_with_storage_grid_size(), 2, true, false).N_blocks, 1U);
    const Problem p = make_problem(s, ring_size());
    const std::array<DeviceInputs, 2> inputs = {upload(p, true, 2), upload(p, true, 2, false, 0.5F)};
    const std::array<ttnn::Tensor, 2> buffers = {make_buffer(s), make_buffer(s)};
    const std::array<std::vector<tt::tt_metal::GlobalSemaphore>, 2> semaphores = {
        make_semaphores(device), make_semaphores(device)};
    size_t entries = 0;
    for (uint32_t i = 0; i < 3; ++i) {
        SCOPED_TRACE(testing::Message() << "call " << i);
        const RunOptions opt{.transpose_b = true, .num_links = i < 2 ? 2U : 1U, .bidirectional = true, .block = block};
        const auto y = call_op(inputs[i % 2], i, buffers[i % 2], semaphores[i == 0 ? 0 : 1], opt);
        if (i == 0) {
            entries = device->num_program_cache_entries();
        } else {
            EXPECT_EQ(device->num_program_cache_entries(), entries + (i - 1));
        }
        expect_matches(p, y, inputs[i % 2].scale_of(i));
        // Poisoning the counters of the first pair proves that later calls run on the second.
        for (const auto& semaphore : semaphores[0]) {
            semaphore.reset_semaphore_value(1000);
        }
    }
}

// With a barrier semaphore every call takes a buffer of its own, allocated where an ordinary tensor was filled and
// freed just before. Both ring directions carry blocks. Such a call is another program than one without the barrier.
// Then a shape whose backward direction carries no block, so its senders only take part in the barrier.
TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, BarrierSemaphoreWithABufferPerCall) {
    auto* device = &ttml::autograd::ctx().get_device();
    device->clear_program_cache();
    const Shape s{2048, 256, 768};
    const Problem p = make_problem(s, ring_size());
    const DeviceInputs in = upload(p, false);
    const RunOptions opt{
        .num_links = 2, .bidirectional = true, .block = Block{2, 4, 2, 2, 1}, .grid = ttnn::CoreCoord{4, 4}};
    const auto semaphores = make_semaphores(device);
    const auto barrier = make_semaphores(device).front();
    const auto kept = make_buffer(s);
    call_op(in, 0, kept, semaphores, opt);
    const size_t entries = device->num_program_cache_entries();
    std::vector<ttnn::Tensor> outputs;
    for (uint32_t i = 0; i < kCalls; ++i) {
        {
            const auto filled_and_freed = make_buffer(s);
        }
        const auto buffer = ttml::core::empty(ttnn::Shape({s.M, s.N}), device, ttnn::DRAM_MEMORY_CONFIG);
        outputs.push_back(call_op(in, i, buffer, semaphores, opt, barrier));
    }
    EXPECT_EQ(device->num_program_cache_entries(), entries + 1);
    for (uint32_t i = 0; i < kCalls; ++i) {
        SCOPED_TRACE(testing::Message() << "call " << i);
        expect_matches(p, outputs[i], in.scale_of(i), opt.bound);
    }
    RunOptions one_direction = opt;
    one_direction.bidirectional = false;
    EXPECT_THAT(
        [&] { call_op(in, 0, kept, semaphores, one_direction, barrier); },
        ThrowsMessage<std::runtime_error>(HasSubstr("barrier_semaphore needs both ring directions")));

    const Problem q = make_problem({512, 32, 32}, ring_size());  // one tile wide: one N block per core
    run(q, upload(q, false), RunOptions{.num_links = 2, .bidirectional = true, .barrier = true});
}

TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, TransposeAProgramCache) {
    auto* device = &ttml::autograd::ctx().get_device();
    device->clear_program_cache();
    const Shape s{512, 512, 1024};
    const Block block{4, 4, 2, 2, 1};
    for (const bool transpose_a : {false, true}) {  // sums travel in both directions
        ASSERT_GT(plan(s, block, device->compute_with_storage_grid_size(), 2, true, transpose_a).N_blocks, 1U);
    }
    const Problem plain = make_problem(s, ring_size());
    const Problem transposed = make_problem(s, ring_size(), false, true);
    const DeviceInputs plain_in = upload(plain, false, 1);
    const DeviceInputs transposed_in = upload(transposed, false, 2);
    const std::array<ttnn::Tensor, 3> buffers = {make_buffer(s), make_buffer(s), make_buffer(s)};
    const std::array<std::vector<tt::tt_metal::GlobalSemaphore>, 2> semaphores = {
        make_semaphores(device), make_semaphores(device)};
    const RunOptions opt{.num_links = 2, .bidirectional = true, .block = block};
    expect_matches(plain, call_op(plain_in, 0, buffers[0], semaphores[0], opt));
    const size_t entries_plain = device->num_program_cache_entries();
    expect_matches(transposed, call_op(transposed_in, 0, buffers[1], semaphores[0], opt));
    const size_t entries_both = device->num_program_cache_entries();
    EXPECT_GT(entries_both, entries_plain);
    for (const auto& semaphore : semaphores[0]) {
        semaphore.reset_semaphore_value(1000);
    }
    expect_matches(transposed, call_op(transposed_in, 1, buffers[2], semaphores[1], opt), transposed_in.scale_of(1));
    EXPECT_EQ(device->num_program_cache_entries(), entries_both);
}

TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, OutputIsLabelledAsSplitAlongItsRows) {
    auto* device = &ttml::autograd::ctx().get_device();
    const Shape s{512, 64, 128};
    const auto semaphores = make_semaphores(device);
    const std::array<ttnn::Tensor, 2> buffers = {make_buffer(s), make_buffer(s)};
    const auto w = ttml::core::zeros(ttnn::Shape({s.K, s.N}), device);
    const auto whole_x = ttml::core::zeros(ttnn::Shape({s.M, s.K}), device);
    const auto along_columns = ttnn::distributed::shard_tensor_to_mesh_mapper(*device, 1, cluster_axis());
    const auto split_x = ttml::core::from_vector(
        std::vector<float>(static_cast<size_t>(s.M) * ring_size() * s.K, 0.0F),
        ttnn::Shape({s.M, ring_size() * s.K}),
        device,
        ttnn::Layout::TILE,
        along_columns.get());
    uint32_t call = 0;
    for (const auto& x : {whole_x, split_x}) {
        const auto y = ttml::metal::minimal_matmul_row_reduce_scatter_async(
            x, w, buffers[call++ % 2], semaphores, cluster_axis(), 1U);
        expect_sharded_along(y, 0);
    }
}

// A transposed operand's label is read in the product's dims. The other mesh axis has one device here: it keeps a
// split of the columns, and a split of the rows reads as the whole on it.
TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, OutputLabelFollowsTheTransposes) {
    using Shard = tt::tt_metal::distributed::MeshMapperConfig::Shard;
    auto* device = &ttml::autograd::ctx().get_device();
    const Shape s{512, 64, 128};
    const auto semaphores = make_semaphores(device);
    const std::array<ttnn::Tensor, 2> buffers = {make_buffer(s), make_buffer(s)};
    const uint32_t other_axis = 1 - cluster_axis();
    const auto split_on_other_axis = [&](const ttnn::Shape& shape, int dim) {
        const auto mapper = ttnn::distributed::shard_tensor_to_mesh_mapper(*device, dim, other_axis);
        return ttml::core::from_vector(
            std::vector<float>(shape.volume(), 0.0F), shape, device, ttnn::Layout::TILE, mapper.get());
    };

    const DeviceInputs split_n{
        .x = {ttml::core::zeros(ttnn::Shape({s.M, s.K}), device)},
        .w = split_on_other_axis(ttnn::Shape({s.N, s.K}), 0)};
    const auto by_columns = call_op(split_n, 0, buffers[0], semaphores, {.transpose_b = true});
    ASSERT_EQ(by_columns.tensor_topology().placements().size(), 2U);
    const auto* columns = std::get_if<Shard>(&by_columns.tensor_topology().placements()[other_axis]);
    ASSERT_NE(columns, nullptr);
    EXPECT_EQ(columns->dim, 1);

    const DeviceInputs split_m{
        .x = {split_on_other_axis(ttnn::Shape({s.K, s.M}), 1)},
        .w = ttml::core::zeros(ttnn::Shape({s.K, s.N}), device),
        .transpose_a = true};
    expect_sharded_along(call_op(split_m, 0, buffers[1], semaphores, {}), 0);
}

TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, RejectsBadCalls) {
    auto* device = &ttml::autograd::ctx().get_device();
    const ttnn::CoreCoord grid = device->compute_with_storage_grid_size();
    const Shape s{512, 64, 128};
    const auto zeros = [&](const ttnn::Shape& shape) { return ttml::core::zeros(shape, device); };
    struct Call {
        ttnn::Tensor x;
        ttnn::Tensor w;
        ttnn::Tensor buffer;
        std::vector<tt::tt_metal::GlobalSemaphore> semaphores;
        std::optional<uint32_t> axis = cluster_axis();
        std::optional<uint32_t> num_links = 1U;
        std::optional<Block> block;
        bool transpose_a = false;
        std::optional<ttnn::MemoryConfig> memory_config;
    };
    const Call good{
        zeros(ttnn::Shape({s.M, s.K})),
        zeros(ttnn::Shape({s.K, s.N})),
        zeros(ttnn::Shape({s.M, s.N})),
        make_semaphores(device)};
    const auto run_call = [](const Call& c) {
        (void)ttml::metal::minimal_matmul_row_reduce_scatter_async(
            c.x,
            c.w,
            c.buffer,
            c.semaphores,
            c.axis,
            c.num_links,
            make_config(c.block, std::nullopt),
            c.memory_config,
            std::nullopt,
            std::nullopt,
            c.transpose_a);
    };
    const auto expect_rejected = [&](const Call& c, const char* message) {
        EXPECT_THAT([&] { run_call(c); }, ThrowsMessage<std::runtime_error>(HasSubstr(message))) << message;
    };
    EXPECT_NO_THROW(run_call(good));

    Call c = good;
    c.x = good.x.cpu();
    expect_rejected(c, "input must be an allocated device tensor");

    c = good;
    c.x = ttnn::to_memory_config(good.x, ttnn::L1_MEMORY_CONFIG);
    expect_rejected(c, "input must be in DRAM");

    c = good;
    c.memory_config = ttnn::L1_MEMORY_CONFIG;
    expect_rejected(c, "the output must be in DRAM");

    c = good;
    c.w = zeros(ttnn::Shape({2 * s.K, s.N}));
    expect_rejected(c, "inner dimensions must match");

    // With transpose_a the rows are the first operand's last dim.
    c = good;
    c.x = zeros(ttnn::Shape({512, 96}));
    c.w = zeros(ttnn::Shape({512, 64}));
    c.buffer = zeros(ttnn::Shape({96, 64}));
    c.transpose_a = true;
    expect_rejected(c, "M (96) must be a multiple of ring_size");

    c = good;
    c.w = zeros(ttnn::Shape({s.K, 48}));
    c.buffer = zeros(ttnn::Shape({s.M, 48}));
    expect_rejected(c, "N (48) must be a multiple of 32");

    c = good;
    c.buffer = zeros(ttnn::Shape({s.M / 2, s.N}));
    expect_rejected(c, "persistent_buffer must hold the full [M, N]");

    c = good;
    c.x = zeros(ttnn::Shape({s.M, s.N}));
    c.w = zeros(ttnn::Shape({s.N, s.N}));
    c.buffer = c.x;
    expect_rejected(c, "must not share a buffer with input or weight");

    c = good;
    c.x = zeros(ttnn::Shape({s.M, s.M}));
    c.w = zeros(ttnn::Shape({s.M, s.N}));
    c.buffer = c.w;
    expect_rejected(c, "must not share a buffer with input or weight");

    c = good;
    c.x = ttml::test_utils::filled_on_device_in_tiles({s.M, s.K}, 0.0F, {16, 32});
    expect_rejected(c, "input must use the default 32x32 tile");

    c = good;
    c.w = zeros(ttnn::Shape({2, 1, s.K / 2, s.N}));
    expect_rejected(c, "before the last two must be 1");

    c = good;
    c.x = zeros(ttnn::Shape({2, 1, 48, s.M}));
    c.transpose_a = true;
    expect_rejected(c, "batch entries stack along K");

    c = good;
    c.semaphores = {good.semaphores[0]};
    expect_rejected(c, "must hold 2 semaphores");

    c = good;
    c.semaphores = {good.semaphores[0], good.semaphores[0]};
    expect_rejected(c, "lists the same semaphore twice");

    c = good;
    c.axis = std::nullopt;
    c.num_links = std::nullopt;
    expect_rejected(c, "cluster_axis must be set");

    c = good;
    c.num_links = 0;
    expect_rejected(c, "num_links must be >= 1");

    // Two directions times as many links as the grid has columns: more senders than one row holds.
    c = good;
    c.num_links = static_cast<uint32_t>(grid.x);
    expect_rejected(c, "fabric senders (one per link and direction)");

    const auto available = static_cast<uint32_t>(ttnn::operations::ccl::common::get_num_links(*device, cluster_axis()));
    if (2 * (available + 1) <= grid.x) {
        c = good;
        c.num_links = available + 1;
        expect_rejected(c, "fabric links available on mesh axis");
    }

    c = good;
    c.block = Block{4, 4, 4, 3, 1};
    expect_rejected(c, "must be divisible by subblock_h");

    c = good;
    c.block = Block{4, 4, 8, 4, 2};
    expect_rejected(c, "destination registers");

    const auto x_shards = ttnn::distributed::get_device_tensors(good.x);
    const auto w_shards = ttnn::distributed::get_device_tensors(good.w);
    const auto buffer_shards = ttnn::distributed::get_device_tensors(good.buffer);
    c = good;
    c.x = x_shards[0];
    c.w = w_shards[0];
    c.buffer = buffer_shards[0];
    ASSERT_EQ(c.x.device_storage().get_coords().size(), 1U);
    expect_rejected(c, "of the same ring along mesh axis");

    // An op's output on that one device: its label still lists the whole mesh.
    c = good;
    c.x = ttnn::add(x_shards[0], x_shards[0]);
    ASSERT_EQ(c.x.device_storage().get_coords().size(), 1U);
    expect_rejected(c, "of the same ring along mesh axis");

    c = good;
    c.x = x_shards[0];
    c.w = w_shards[1];
    c.buffer = buffer_shards[0];
    expect_rejected(c, "must be on the same devices");
}

TEST_F(Mesh4x1MinimalMatmulRowReduceScatterAsyncTest, RejectsAPinnedGridOrientation) {
    auto* device = &ttml::autograd::ctx().get_device();
    const Shape s{512, 64, 128};
    const auto x = ttml::core::zeros(ttnn::Shape({s.M, s.K}), device);
    const auto w = ttml::core::zeros(ttnn::Shape({s.K, s.N}), device);
    const auto buffer = ttml::core::zeros(ttnn::Shape({s.M, s.N}), device);
    const auto semaphores = make_semaphores(device);
    // The op picks its own orientation, so it rejects a pinned one instead of ignoring it.
    for (const bool transpose : {false, true}) {
        SCOPED_TRACE(testing::Message() << "transpose_core_grid=" << transpose);
        const MinimalMatmulConfig config{
            .M_block_size = 1,
            .K_block_size = 1,
            .N_block_size = 1,
            .subblock_h = 1,
            .subblock_w = 1,
            .compute_with_storage_grid_size = device->compute_with_storage_grid_size(),
            .transpose_core_grid = transpose};
        EXPECT_THAT(
            [&] {
                (void)ttml::metal::minimal_matmul_row_reduce_scatter_async(
                    x, w, buffer, semaphores, cluster_axis(), 1U, config);
            },
            ThrowsMessage<std::runtime_error>(HasSubstr("must not set transpose_core_grid")));
    }
}

namespace {
struct SweepCase {
    const char* name;
    Shape shape;
    std::optional<Block> block;
    uint32_t num_calls = kCalls;
    bool one_direction = true;  // false: both directions only
};

const SweepCase kSweepCases[] = {
    {"Small_DefaultBlocks", {1024, 512, 1024}, std::nullopt},
    {"Small_Blocks4x4x4", {1024, 512, 1024}, Block{4, 4, 4, 2, 2}},
    {"Small_Blocks2x8x6", {1024, 512, 1024}, Block{2, 8, 6, 1, 3}},
    {"Small_Blocks4x4x2", {1024, 512, 1024}, Block{4, 4, 2, 2, 1}},
    {"BothDirections_512x64x768", {512, 64, 768}, Block{2, 2, 1, 1, 1}, kCalls, false},
    {"BothDirections_512x64x704", {512, 64, 704}, Block{2, 2, 1, 1, 1}, kCalls, false},
    {"BothDirections_1024x256x2048", {1024, 256, 2048}, Block{4, 4, 2, 2, 1}, kCalls, false},
    {"BothDirections_2048x512x2560", {2048, 512, 2560}, Block{4, 4, 1, 4, 1}, kCalls, false},
    {"RowsNotMultipleOfBlocks_8320x256x640", {8320, 256, 640}, Block{4, 4, 4, 2, 2}, 2},
    {"RowsNotMultipleOfBlocks_1664x160x352", {1664, 160, 352}, Block{4, 4, 4, 2, 2}, 2},
};

class Mesh4x1MinimalMatmulRowReduceScatterAsyncSweepTest
    : public Mesh4x1MinimalMatmulRowReduceScatterAsyncTest,
      public ::testing::WithParamInterface<std::tuple<SweepCase, bool>> {};

std::string SweepName(const ::testing::TestParamInfo<std::tuple<SweepCase, bool>>& info) {
    return std::string(std::get<1>(info.param) ? "TransposeA_" : "") + std::get<0>(info.param).name;
}
}  // namespace

// Disabled until minimal_matmul_row_reduce_scatter_async is wired into FSDP.
// To run this manually, call with --gtest_also_run_disabled_tests.
TEST_P(Mesh4x1MinimalMatmulRowReduceScatterAsyncSweepTest, DISABLED_MatchesReference) {
    const auto& [c, transpose_a] = GetParam();
    if (!c.one_direction) {  // a row for both directions has sums travelling backward too
        const ttnn::CoreCoord grid = ttml::autograd::ctx().get_device().compute_with_storage_grid_size();
        ASSERT_GT(plan(c.shape, c.block.value(), grid, 1, true, transpose_a).N_blocks, 1U);
    }
    const Problem p = make_problem(c.shape, ring_size(), false, transpose_a);
    for (const bool transpose_b : {false, true}) {
        const DeviceInputs in = upload(p, transpose_b, c.num_calls);
        for (const uint32_t num_links : {1U, 2U}) {
            for (const bool bidirectional : {false, true}) {
                if (!bidirectional && !c.one_direction) {
                    continue;
                }
                const RunOptions opt{
                    .transpose_b = transpose_b,
                    .num_links = num_links,
                    .bidirectional = bidirectional,
                    .block = c.block,
                    .num_calls = c.num_calls};
                SCOPED_TRACE(describe(opt));
                run(p, in, opt);
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    Mesh4x1Shapes,
    Mesh4x1MinimalMatmulRowReduceScatterAsyncSweepTest,
    ::testing::Combine(::testing::ValuesIn(kSweepCases), ::testing::Bool()),
    SweepName);

namespace {
struct LargeCase {
    const char* name;
    Shape shape;
    bool transpose_b;
    bool transpose_a = false;
};

const LargeCase kLargeCases[] = {
    {"SpRowParallel_8192x2752x4096", {8192, 2752, 4096}, true},
    {"SpColumnParallelDgrad_8192x1024x4096", {8192, 1024, 4096}, false},
    {"FsdpWqDw_4096x8192x4096", {4096, 8192, 4096}, false, true},
    {"FsdpW1Dw_11008x8192x4096", {11008, 8192, 4096}, false, true},
    {"FsdpW2Dw_4096x8192x11008", {4096, 8192, 11008}, false, true},
};

class Mesh4x1MinimalMatmulRowReduceScatterAsyncLargeTest : public Mesh4x1MinimalMatmulRowReduceScatterAsyncTest,
                                                           public ::testing::WithParamInterface<LargeCase> {};

std::string CaseName(const ::testing::TestParamInfo<LargeCase>& info) {
    return info.param.name;
}
}  // namespace

// Disabled until minimal_matmul_row_reduce_scatter_async is wired into FSDP.
// To run this manually, call with --gtest_also_run_disabled_tests.
TEST_P(Mesh4x1MinimalMatmulRowReduceScatterAsyncLargeTest, DISABLED_MatchesReference) {
    const LargeCase& c = GetParam();
    auto* device = &ttml::autograd::ctx().get_device();
    const Problem p = make_problem(c.shape, ring_size(), true, c.transpose_a);
    const DeviceInputs in = upload(p, c.transpose_b, 2);
    const auto available_links =
        static_cast<uint32_t>(ttnn::operations::ccl::common::get_num_links(*device, cluster_axis()));
    for (const bool bidirectional : {false, true}) {
        const RunOptions opt{
            .transpose_b = c.transpose_b,
            .num_links = std::min(4U, available_links),
            .bidirectional = bidirectional,
            .num_calls = 2};
        SCOPED_TRACE(describe(opt));
        run(p, in, opt);
    }
}

INSTANTIATE_TEST_SUITE_P(
    Mesh4x1LongSequences,
    Mesh4x1MinimalMatmulRowReduceScatterAsyncLargeTest,
    ::testing::ValuesIn(kLargeCases),
    CaseName);

// Two devices have one neighbour each: the op runs one direction over all the links, whatever bidirectional says.
TEST_F(Mesh1x2MinimalMatmulRowReduceScatterAsyncTwoDevicesTest, MatchesReference) {
    ASSERT_EQ(ring_size(), 2U);
    struct Case {
        Shape shape;
        std::optional<Block> block;
    };
    const std::array<Case, 3> cases = {
        {{{128, 32, 32}, std::nullopt}, {{1024, 512, 1024}, std::nullopt}, {{1024, 512, 1024}, Block{4, 4, 2, 2, 1}}}};
    for (const Case& c : cases) {
        for (const bool transpose_a : {false, true}) {
            const Problem p = make_problem(c.shape, ring_size(), false, transpose_a);
            for (const bool transpose_b : {false, true}) {
                const DeviceInputs in = upload(p, transpose_b);
                for (const uint32_t num_links : {1U, 2U}) {
                    for (const bool bidirectional : {false, true}) {
                        const RunOptions opt{
                            .transpose_b = transpose_b,
                            .num_links = num_links,
                            .bidirectional = bidirectional,
                            .block = c.block};
                        SCOPED_TRACE(
                            testing::Message() << "M=" << c.shape.M << " K=" << c.shape.K << " N=" << c.shape.N
                                               << " transpose_a=" << transpose_a << " " << describe(opt));
                        run(p, in, opt);
                    }
                }
                // Behind a barrier: on two devices a sender's partner is the neighbour's own sender.
                run(p, in, RunOptions{.transpose_b = transpose_b, .block = c.block, .barrier = true});
            }
        }
    }
}
