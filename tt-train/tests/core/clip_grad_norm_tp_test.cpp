// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <xtensor/containers/xarray.hpp>
#include <xtensor/generators/xbuilder.hpp>
#include <xtensor/views/xstrided_view.hpp>
#include <xtensor/views/xview.hpp>

#include "autograd/auto_context.hpp"
#include "autograd/tensor.hpp"
#include "core/clip_grad_norm.hpp"
#include "core/tt_tensor_utils.hpp"
#include "init/cpu_initializers.hpp"
#include "modules/module_base.hpp"
#include "ops/binary_ops.hpp"
#include "ops/distributed/comm_ops.hpp"
#include "ops/linear_op.hpp"
#include "ops/unary_ops.hpp"
#include "test_utils/grad_norm.hpp"
#include "test_utils/mesh_utils.hpp"
#include "test_utils/random_data.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/fill_pad/fill_pad.hpp"

using namespace ttml;

namespace {

// Tensor parallelism runs along mesh axis 1 and sharded tensors are split on their last dim. The mesh is 1x2, or 2x2
// with data parallelism on axis 0.
constexpr int kTpAxis = 1;
constexpr int kShardDim = 3;
constexpr uint32_t kTpSize = 2U;

// The norm is fp32 and its inputs are exact, so it must match an fp64 reference to a few fp32 ulps. The scaled grads
// are stored in bf16 and round to at most 2^-8 relative; kGradRtol adds room for the coefficient's few ulps.
using test_utils::kNormRtol;
constexpr double kGradRtol = 4e-3;

using Shape = std::vector<size_t>;
using test_utils::make_param;

// Values are multiples of 1/8 in [-4, 4], exactly representable in bf16, so inputs carry no rounding error.
// Seeded from the context generator, which the fixtures seed, so each test's data doesn't depend on test order.
xt::xarray<float> random_bf16_exact(const Shape& shape) {
    const auto seed = static_cast<uint32_t>(autograd::ctx().get_generator()());
    xt::xarray<float> values = test_utils::make_uniform_xarray<int>(shape, -32, 32, seed);
    return values / 8.0F;
}

// Scales the second half of `values` along `dim` by `factor`, a power of two so the values stay exact in bf16. The
// devices sharing a sharded grad then hold pieces of clearly different norms, so a reduction over the wrong mesh axis
// moves the norm well past the tolerance instead of landing near the right one.
xt::xarray<float> scale_second_half(xt::xarray<float> values, int dim, float factor) {
    xt::xstrided_slice_vector slice(values.dimension(), xt::all());
    const auto size = static_cast<std::ptrdiff_t>(values.shape(dim));
    slice[dim] = xt::range(size / 2, size);
    xt::strided_view(values, slice) *= factor;
    return values;
}

std::unique_ptr<ttnn::distributed::TensorToMesh> shard_mapper(int dim, std::optional<int> cluster_axis = kTpAxis) {
    return ttnn::distributed::shard_tensor_to_mesh_mapper(autograd::ctx().get_device(), dim, cluster_axis);
}

std::unique_ptr<ttnn::distributed::TensorToMesh> replicate_mapper() {
    return ttnn::distributed::replicate_tensor_to_mesh_mapper(autograd::ctx().get_device());
}

ttnn::Tensor distribute(const xt::xarray<float>& values, const ttnn::distributed::TensorToMesh& mapper) {
    return core::from_xtensor(values, &autograd::ctx().get_device(), ttnn::Layout::TILE, &mapper);
}

// A parameter's host copies: the full gradient the norm is taken over, and the piece each device holds before
// clipping.
struct HostGrad {
    xt::xarray<float> full;
    std::vector<xt::xarray<float>> pieces;
};

struct Grads {
    serialization::NamedParameters params;
    std::map<std::string, HostGrad> host;  // by parameter name
};

// Adds a parameter whose grad is `full` distributed by `mapper`. The values are exact in bf16, so the pieces read back
// are exactly what each device holds.
void add_grad(
    Grads& grads,
    const std::string& name,
    const xt::xarray<float>& full,
    const ttnn::distributed::TensorToMesh& mapper) {
    auto grad = distribute(full, mapper);
    grads.host[name] = HostGrad{.full = full, .pieces = core::to_xtensor(grad, core::IdentityComposer{})};
    grads.params[name] = make_param(grad);
}

using MakeValues = std::function<xt::xarray<float>(const Shape&)>;

// Parameters are named sharded_<i> and replicated_<i>. Sharded shapes are the full (unsharded) shapes; their last dim
// is split over `cluster_axis` (over the whole mesh under a single placement if nullopt), with the second piece scaled
// up.
Grads make_grads(
    const std::vector<Shape>& sharded_shapes,
    const std::vector<Shape>& replicated_shapes,
    std::optional<int> cluster_axis = kTpAxis,
    const MakeValues& make_values = random_bf16_exact) {
    Grads grads;
    const auto sharded = shard_mapper(kShardDim, cluster_axis);
    for (size_t i = 0; i < sharded_shapes.size(); ++i) {
        add_grad(
            grads,
            fmt::format("sharded_{}", i),
            scale_second_half(make_values(sharded_shapes[i]), kShardDim, 2.0F),
            *sharded);
    }
    const auto replicated = replicate_mapper();
    for (size_t i = 0; i < replicated_shapes.size(); ++i) {
        add_grad(grads, fmt::format("replicated_{}", i), make_values(replicated_shapes[i]), *replicated);
    }
    return grads;
}

// Single-tile pieces: each sharded grad splits into one tile per TP device.
Grads make_grads(
    uint32_t num_sharded,
    uint32_t num_replicated,
    std::optional<int> cluster_axis = kTpAxis,
    const MakeValues& make_values = random_bf16_exact) {
    return make_grads(
        std::vector<Shape>(num_sharded, Shape{1U, 1U, 32U, 32U * kTpSize}),
        std::vector<Shape>(num_replicated, Shape{1U, 1U, 32U, 32U}),
        cluster_axis,
        make_values);
}

// clip_grad_norm without error_if_nonfinite's host read, as a training step would call it.
autograd::TensorPtr clip(const serialization::NamedParameters& params, float max_norm, float p = 2.0F) {
    return core::clip_grad_norm(params, max_norm, p, /*error_if_nonfinite=*/false);
}

// Global p-norm over the full tensors, each counted once, in fp64.
double reference_norm(const Grads& grads, float p = 2.0F) {
    double pow_sum = 0.0;
    for (const auto& [_, host] : grads.host) {
        pow_sum += test_utils::pow_sum_fp64(host.full, p);
    }
    return std::pow(pow_sum, 1.0 / p);
}

void expect_close(const xt::xarray<float>& actual, const xt::xarray<float>& expected, const std::string& label) {
    EXPECT_TRUE(xt::allclose(actual, expected, kGradRtol, 0.0)) << label;
}

// Compares the on-device result against the host reference. The norm must match it on every device, bit for bit
// across devices so that every device scales by the same coefficient. Each device's gradient must equal its piece
// times the expected coefficient, and devices that held the same piece (the copies of a replicated grad, or DP rows)
// must end bit-identical, since replicas have to stay in lockstep.
void verify(const Grads& grads, const autograd::TensorPtr& norm, float max_norm, float p = 2.0F) {
    const size_t num_devices = autograd::ctx().get_device().num_devices();
    const double expected_norm = reference_norm(grads, p);
    const auto coef = static_cast<float>(std::min(1.0, max_norm / (expected_norm + 1e-6)));

    const auto norms = test_utils::norm_values(norm);
    ASSERT_EQ(norms.size(), num_devices);
    for (size_t d = 0; d < num_devices; ++d) {
        EXPECT_NEAR(norms[d], expected_norm, kNormRtol * expected_norm) << "norm on device " << d;
        EXPECT_TRUE(test_utils::same_bits(norms[d], norms[0])) << "norm on device " << d << " differs from device 0";
    }

    for (const auto& [name, host] : grads.host) {
        const auto per_device = core::to_xtensor(grads.params.at(name)->get_grad(), core::IdentityComposer{});
        ASSERT_EQ(per_device.size(), num_devices) << name;
        for (size_t d = 0; d < num_devices; ++d) {
            expect_close(per_device[d], host.pieces[d] * coef, fmt::format("{} on device {}", name, d));
            for (size_t first = 0; first < d; ++first) {
                if (xt::all(xt::equal(host.pieces[first], host.pieces[d]))) {
                    EXPECT_TRUE(xt::all(xt::equal(per_device[d], per_device[first])))
                        << name << " on device " << d << " differs from device " << first
                        << ", which held the same piece";
                    break;
                }
            }
        }
    }
}

// Each gradient's placements, which a launch over gradients placed differently must leave as they were.
std::map<std::string, std::string> placements(const serialization::NamedParameters& params) {
    std::map<std::string, std::string> result;
    for (const auto& [name, param] : params) {
        if (param->is_grad_initialized()) {
            result[name] = fmt::format("{}", param->get_grad().tensor_topology().placements());
        }
    }
    return result;
}

// Clips with max_norm = max_norm_ratio * the host norm and verifies the result, and that every gradient keeps its
// placements.
void clip_and_verify(const Grads& grads, float max_norm_ratio = 0.5F, float p = 2.0F) {
    const auto max_norm = static_cast<float>(max_norm_ratio * reference_norm(grads, p));
    const auto placements_before = placements(grads.params);
    const auto norm = clip(grads.params, max_norm, p);
    verify(grads, norm, max_norm, p);
    EXPECT_EQ(placements(grads.params), placements_before);
}

// Fills each grad's tile padding with a large value so a leak into the norm would show.
void poison_padding(serialization::NamedParameters& params) {
    for (auto& [_, param] : params) {
        param->set_grad(ttnn::fill_implicit_tile_padding(param->get_grad(), test_utils::kPaddingPoison));
    }
}

// A tensor-parallel MLP built from the ops that ttml.modules' ColumnParallelLinear and RowParallelLinear call: fc1
// takes the replicated input and keeps its output sharded, then GELU, then fc2 all-reduces its partial products and
// adds the replicated bias. fc1's weight and bias are sharded, fc2's weight is sharded and its bias is replicated.
class TpMlp : public modules::ModuleBase {
public:
    explicit TpMlp(uint32_t embedding_size) {
        const uint32_t hidden_size = embedding_size * 4U;
        m_fc1_weight = make_weight({1U, 1U, hidden_size, embedding_size}, embedding_size, *shard_mapper(2));
        m_fc1_bias = make_weight({1U, 1U, 1U, hidden_size}, embedding_size, *shard_mapper(3));
        m_fc2_weight = make_weight({1U, 1U, embedding_size, hidden_size}, hidden_size, *shard_mapper(3));
        m_fc2_bias = make_weight({1U, 1U, 1U, embedding_size}, hidden_size, *replicate_mapper());
        create_name("tp_mlp");
        register_tensor(m_fc1_weight, "fc1_weight");
        register_tensor(m_fc1_bias, "fc1_bias");
        register_tensor(m_fc2_weight, "fc2_weight");
        register_tensor(m_fc2_bias, "fc2_bias");
    }

    autograd::TensorPtr operator()(const autograd::TensorPtr& input) override {
        constexpr auto tp_axis = static_cast<uint32_t>(kTpAxis);
        auto hidden = ops::linear_op(ops::distributed::broadcast(input, tp_axis), m_fc1_weight, m_fc1_bias);
        auto partial = ops::linear_op(ops::gelu(hidden), m_fc2_weight, /*bias=*/nullptr);
        return ops::add(ops::distributed::all_reduce(partial, /*noop_backward=*/true, tp_axis), m_fc2_bias);
    }

private:
    // Uniform in +-1/sqrt(fan_in), as the TP linears initialise their weights.
    static autograd::TensorPtr make_weight(
        std::initializer_list<uint32_t> shape, uint32_t fan_in, const ttnn::distributed::TensorToMesh& mapper) {
        const float bound = 1.0F / std::sqrt(static_cast<float>(fan_in));
        return autograd::create_tensor(
            distribute(init::uniform_init(ttnn::Shape(shape), init::UniformRange{-bound, bound}), mapper));
    }

    autograd::TensorPtr m_fc1_weight;
    autograd::TensorPtr m_fc1_bias;
    autograd::TensorPtr m_fc2_weight;
    autograd::TensorPtr m_fc2_bias;
};

}  // namespace

// The 1x2 mesh opens once for the suite; every test starts from an empty program cache and the same seed.
class Mesh1x2ClipGradNormTpTest : public test_utils::Mesh1x2SuiteFixture {
protected:
    void SetUp() override {
        Mesh1x2SuiteFixture::SetUp();
        if (!IsSkipped()) {
            autograd::ctx().set_seed(42);
        }
    }
};

// Sharded and replicated gradients in one call, among them a sharded one whose pieces leave rows and columns of their
// last tiles as padding, which holds a large value. The sharded gradients' sums are gathered over the TP axis, the
// replicated ones are counted once: counting them per device would inflate the norm by ~22%.
TEST_F(Mesh1x2ClipGradNormTpTest, MixedMatchesHostReference) {
    auto grads = make_grads(2, 4);
    add_grad(
        grads,
        "sharded_unaligned",
        scale_second_half(random_bf16_exact({1U, 1U, 20U, 56U * kTpSize}), kShardDim, 2.0F),
        *shard_mapper(kShardDim));
    poison_padding(grads.params);

    clip_and_verify(grads);
}

// The same at p = 3, where each device's sums come from the SFPU power and the norm from the 1/p root of the gathered
// sums, rather than the square and the square root.
TEST_F(Mesh1x2ClipGradNormTpTest, MixedMatchesHostReferenceP3) {
    auto grads = make_grads(2, 4);
    add_grad(
        grads,
        "sharded_unaligned",
        scale_second_half(random_bf16_exact({1U, 1U, 20U, 56U * kTpSize}), kShardDim, 2.0F),
        *shard_mapper(kShardDim));
    poison_padding(grads.params);

    clip_and_verify(grads, /*max_norm_ratio=*/0.5F, /*p=*/3.0F);
}

// Second call with fresh gradient buffers of the same shapes must hit the program cache and still be correct.
TEST_F(Mesh1x2ClipGradNormTpTest, ProgramCacheHit) {
    auto* device = &autograd::ctx().get_device();

    auto first = make_grads(2, 2);
    clip(first.params, 1.0F);
    const auto entries_after_first = device->num_program_cache_entries();

    auto second = make_grads(2, 2);
    auto norm = clip(second.params, 1.0F);

    EXPECT_EQ(device->num_program_cache_entries(), entries_after_first);
    verify(second, norm, 1.0F);
}

// Sharded grads whose params carry a single placement for the whole mesh, as a mapper built without a cluster axis
// gives.
TEST_F(Mesh1x2ClipGradNormTpTest, CollapsedShardPlacement) {
    auto grads = make_grads(2, 2, /*cluster_axis=*/std::nullopt);
    ASSERT_EQ(grads.params.at("sharded_0")->get_value().tensor_topology().placements().size(), 1U);

    clip_and_verify(grads);
}

// A real TP block rather than synthetic grads: TpMlp after a forward and backward pass, against the host norm of its
// gathered grads. Which parameters are sharded comes from the block's structure here, not from the placements
// clip_grad_norm reads.
TEST_F(Mesh1x2ClipGradNormTpTest, TpMlpMatchesGatheredGrads) {
    constexpr uint32_t kEmbedding = 64U;
    TpMlp mlp(kEmbedding);
    const auto replicated = replicate_mapper();
    auto input = autograd::create_tensor(distribute(random_bf16_exact({2U, 1U, 32U, kEmbedding}), *replicated));
    auto output = mlp(input);
    output->set_grad(distribute(random_bf16_exact({2U, 1U, 32U, kEmbedding}), *replicated));
    output->backward();

    // The dim each sharded parameter is split on; fc2's bias is the block's one replicated parameter.
    const std::map<std::string, int> sharded_dims = {
        {"tp_mlp/fc1_weight", 2}, {"tp_mlp/fc1_bias", 3}, {"tp_mlp/fc2_weight", 3}};
    const std::string replicated_name = "tp_mlp/fc2_bias";
    Grads grads;
    grads.params = mlp.parameters();
    ASSERT_EQ(grads.params.size(), sharded_dims.size() + 1U);
    for (const auto& [name, param] : grads.params) {
        auto pieces = core::to_xtensor(param->get_grad(), core::IdentityComposer{});
        ASSERT_EQ(pieces.size(), kTpSize) << name;
        xt::xarray<float> full;
        if (name == replicated_name) {
            ASSERT_TRUE(xt::all(xt::equal(pieces[0], pieces[1]))) << name << " differs across devices";
            full = pieces[0];
        } else {
            ASSERT_TRUE(sharded_dims.contains(name)) << "unexpected parameter " << name;
            full = xt::concatenate(xt::xtuple(pieces[0], pieces[1]), sharded_dims.at(name));
        }
        grads.host[name] = HostGrad{.full = std::move(full), .pieces = std::move(pieces)};
    }

    clip_and_verify(grads);
}

// A zero norm leaves zero gradients zero, not NaN: the coefficient clamps to 1. This can't tell the 1e-6 guard from
// none, since max_norm / 0 = +inf clamps to 1 too, unless the SFPU reciprocal of 0 is NaN.
TEST_F(Mesh1x2ClipGradNormTpTest, ZeroGradients) {
    auto grads =
        make_grads(2, 2, kTpAxis, [](const Shape& shape) { return xt::xarray<float>(xt::zeros<float>(shape)); });

    auto norm = clip(grads.params, 1.0F);

    verify(grads, norm, 1.0F);
}

// error_if_nonfinite reads the norm back from every device and throws before anything is scaled; without it, the
// non-finite norm is returned. A finite norm must pass the check on a mesh.
TEST_F(Mesh1x2ClipGradNormTpTest, NonfiniteNorm) {
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    constexpr float kInf = std::numeric_limits<float>::infinity();

    auto finite = make_grads(1, 1);
    const auto max_norm = static_cast<float>(0.5 * reference_norm(finite));
    autograd::TensorPtr norm;
    ASSERT_NO_THROW(norm = core::clip_grad_norm(finite.params, max_norm, 2.0F, /*error_if_nonfinite=*/true));
    verify(finite, norm, max_norm);

    // Only device 0's piece holds the inf; the gather over the TP axis carries it to every device.
    auto full = random_bf16_exact({1U, 1U, 32U, 32U * kTpSize});
    full(0, 0, 0, 0) = kInf;
    serialization::NamedParameters sharded;
    sharded["inf"] = make_param(distribute(full, *shard_mapper(kShardDim)));
    EXPECT_THAT(
        [&] { core::clip_grad_norm(sharded, 1.0F, 2.0F, /*error_if_nonfinite=*/true); },
        ThrowsMessage<std::runtime_error>(HasSubstr("is non-finite on device 0")));
    for (const float device_norm : test_utils::norm_values(clip(sharded, 1.0F))) {
        EXPECT_FALSE(std::isfinite(device_norm));
    }

    // A replicated parameter whose copies of the grad have diverged, with the inf only in device 1's: device 0's norm
    // stays finite, so a check that read device 0 alone would let this through.
    auto diverged = random_bf16_exact({1U, 1U, 32U, 32U * kTpSize});
    diverged(0, 0, 0, 32U * kTpSize - 1U) = kInf;  // in device 1's half
    auto param = autograd::create_tensor(
        distribute(xt::xarray<float>(xt::zeros<float>(Shape{1U, 1U, 32U, 32U})), *replicate_mapper()));
    param->set_grad(distribute(diverged, *shard_mapper(kShardDim)));
    param->set_requires_grad(true);
    serialization::NamedParameters replicated;
    replicated["diverged"] = param;
    EXPECT_THAT(
        [&] { core::clip_grad_norm(replicated, 1.0F, 2.0F, /*error_if_nonfinite=*/true); },
        ThrowsMessage<std::runtime_error>(HasSubstr("is non-finite on device 1")));
}

// Parameters that don't require a grad, or have none yet, are left out of the norm and left untouched.
TEST_F(Mesh1x2ClipGradNormTpTest, SkipsParamsWithoutGrad) {
    auto grads = make_grads(1, 1);
    const auto frozen_values = random_bf16_exact({1U, 1U, 32U, 32U});
    // set_requires_grad(false) drops the grad, so set the grad on a tensor that never required one.
    auto frozen = autograd::create_tensor(core::zeros(ttnn::Shape({1U, 1U, 32U, 32U}), &autograd::ctx().get_device()));
    frozen->set_grad(distribute(frozen_values, *replicate_mapper()));
    grads.params["frozen"] = frozen;
    auto no_grad = autograd::create_tensor(core::zeros(ttnn::Shape({1U, 1U, 32U, 32U}), &autograd::ctx().get_device()));
    no_grad->set_requires_grad(true);
    grads.params["no_grad"] = no_grad;

    clip_and_verify(grads);

    EXPECT_FALSE(no_grad->is_grad_initialized());
    for (const auto& values : core::to_xtensor(frozen->get_grad(), core::IdentityComposer{})) {
        EXPECT_TRUE(xt::all(xt::equal(values, frozen_values))) << "frozen grad was scaled";
    }
}

// A mismatched gradient's error names it: params iterate in no fixed order, so the name is either the gradient found
// wrong or the one it was compared against.
TEST_F(Mesh1x2ClipGradNormTpTest, RejectsInvalidArguments) {
    using ::testing::AllOf;
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    auto grads = make_grads(1, 1);
    const auto& params = grads.params;
    constexpr float kInf = std::numeric_limits<float>::infinity();
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

    for (float p : {0.0F, -1.0F, kInf, kNan}) {
        EXPECT_THROW(clip(params, 1.0F, p), std::logic_error) << "p_norm_type " << p;
    }
    // A negative max_norm would flip the gradients' signs.
    for (float max_norm : {-1.0F, kInf, kNan}) {
        EXPECT_THAT(
            [&] { clip(params, max_norm); },
            ThrowsMessage<std::logic_error>(HasSubstr("max_norm must be finite and non-negative")))
            << "max_norm " << max_norm;
    }
    EXPECT_THROW(clip({}, 1.0F), std::logic_error) << "no params";

    auto* device = &autograd::ctx().get_device();
    const auto mapper = replicate_mapper();
    const auto values = random_bf16_exact({1U, 1U, 32U, 32U});

    // Gradients may be bf16 or fp32; any other dtype is refused.
    auto with_uint32 = params;
    with_uint32["uint32"] = make_param(core::from_xtensor<uint32_t, ttnn::DataType::UINT32>(
        xt::xarray<uint32_t>(xt::ones<uint32_t>({1U, 1U, 32U, 32U})), device, ttnn::Layout::TILE, mapper.get()));
    EXPECT_THAT(
        [&] { clip(with_uint32, 1.0F); },
        ThrowsMessage<std::logic_error>(AllOf(HasSubstr("BFLOAT16 or FLOAT32"), HasSubstr("uint32"))));

    auto with_l1 = params;
    with_l1["l1"] = make_param(ttnn::to_memory_config(distribute(values, *mapper), ttnn::L1_MEMORY_CONFIG));
    EXPECT_THAT(
        [&] { clip(with_l1, 1.0F); },
        ThrowsMessage<std::logic_error>(AllOf(HasSubstr("share one memory config"), HasSubstr("l1"))));
}

// Gradients of any rank in one call: 1D and 2D ones sharded on their last dim, 1D, 3D and 5D ones replicated. The 1D
// pieces leave all but one row of their tiles as padding.
TEST_F(Mesh1x2ClipGradNormTpTest, GradientsOfAnyRankMatchHostReference) {
    Grads grads;
    add_grad(grads, "sharded_1d", scale_second_half(random_bf16_exact({96U * kTpSize}), 0, 2.0F), *shard_mapper(0));
    add_grad(
        grads, "sharded_2d", scale_second_half(random_bf16_exact({40U, 48U * kTpSize}), 1, 2.0F), *shard_mapper(1));
    const auto replicated = replicate_mapper();
    add_grad(grads, "replicated_1d", random_bf16_exact({100U}), *replicated);
    add_grad(grads, "replicated_3d", random_bf16_exact({3U, 20U, 50U}), *replicated);
    add_grad(grads, "replicated_5d", random_bf16_exact({2U, 1U, 2U, 33U, 40U}), *replicated);

    clip_and_verify(grads);
}

// DP x TP: DP on mesh axis 0 and TP on axis 1, as after DDP gradient sync.
class Mesh2x2ClipGradNormTpTest : public test_utils::MeshFixture {
protected:
    Mesh2x2ClipGradNormTpTest() : MeshFixture(tt::tt_metal::distributed::MeshShape(2, 2), /*seed=*/42) {
    }
};

// DDP sync leaves the grads replicated across DP, so each DP row reduces its own copy over the TP axis and must reach
// the same result. Reducing over the DP axis instead would add each TP piece to its own copy.
TEST_F(Mesh2x2ClipGradNormTpTest, EveryDpRowMatchesHostReference) {
    auto grads = make_grads(2, 4);

    clip_and_verify(grads);
}

// Grads sharded on the DP axis (FSDP), on both axes (FSDP x TP), or across the whole mesh under a single placement are
// each reduced over the axes they are sharded on, alongside TP-sharded and replicated ones.
TEST_F(Mesh2x2ClipGradNormTpTest, ShardedOnAnyAxesMatchesHostReference) {
    using Shard = ttnn::distributed::MeshMapperConfig::Shard;
    auto grads = make_grads(1, 1);
    add_grad(
        grads,
        "fsdp",
        scale_second_half(random_bf16_exact({1U, 1U, 32U, 64U}), kShardDim, 4.0F),
        *shard_mapper(kShardDim, /*cluster_axis=*/0));
    const auto fsdp_tp = ttnn::distributed::create_mesh_mapper(
        autograd::ctx().get_device(), ttnn::distributed::MeshMapperConfig{.placements = {Shard{2}, Shard{kShardDim}}});
    add_grad(
        grads,
        "fsdp_tp",
        scale_second_half(scale_second_half(random_bf16_exact({1U, 1U, 64U, 64U}), 2, 4.0F), kShardDim, 2.0F),
        *fsdp_tp);
    add_grad(
        grads,
        "whole_mesh",
        scale_second_half(random_bf16_exact({1U, 1U, 32U, 128U}), kShardDim, 2.0F),
        *shard_mapper(kShardDim, /*cluster_axis=*/std::nullopt));

    clip_and_verify(grads);
}
