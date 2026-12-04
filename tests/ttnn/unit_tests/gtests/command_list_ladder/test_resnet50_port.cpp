// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The C++ ResNet50 of resnet50_cpp.hpp run normally, with no CommandList, on both op sets. Every test opens its own
// device, prepares the weights of the piece it runs, runs the piece twice on the same input and expects the two
// outputs to be finite and bit-identical. One more test compares the logits of the two op sets.
//
// Hangs. Each test sets an operation timeout on its device, unless TT_METAL_OPERATION_TIMEOUT_SECONDS already set
// one, so a hung program throws and fails that test only.
//
// Quasar convolutions. The Quasar conv2d reads TT_METAL_QSR_CONV_SPLIT_PROGRAM from the environment. These tests leave
// it as they find it, as quasar/tests/test_resnet50_functional.py does: unset, a convolution is one fused program.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include <tt-metalium/experimental/operation_timeout.hpp>

#include "tests/tt_metal/tt_metal/common/multi_device_fixture.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

#include "resnet50_cpp.hpp"

namespace command_list_ladder::resnet50 {
namespace {

constexpr uint32_t kWeightSeed = 50;
constexpr uint32_t kInputSeed = 7;

// A program that makes no dispatch progress for this long is taken to have hung. The timeout is a runtime option of
// the MetalEnv, not of the device: it stays set for later tests for as long as they share that MetalEnv.
constexpr std::chrono::seconds kHangTimeout{300};

// The Stable model is bfloat8_b and the Quasar model bfloat16, both LoFi, on random weights. The Python tests hold
// each model to its torch golden, not to the other; their thresholds for LoFi at batch 16 are 0.8846 (stable,
// resnet50_test_infra.py golden_pcc) and 0.98 (quasar validate()). This threshold is a guess below both: the test
// passed with it on a Wormhole n150, and the PCC it measured (the test's "pcc" property) was not written down.
// TODO: tighten to the measured value less a margin.
constexpr double kStableQuasarPcc = 0.85;

class Resnet50PortFixture : public tt::tt_metal::MeshDeviceFixtureBase {
protected:
    // l1_small_size is the device_params of the Python tests of both models.
    Resnet50PortFixture() :
        MeshDeviceFixtureBase(
            Config{
                .mesh_shape = MeshShape{1, 1}, .arch = tt::ARCH::WORMHOLE_B0, .num_cqs = 1, .l1_small_size = 24576}) {}

    void SetUp() override {
        MeshDeviceFixtureBase::SetUp();
        if (IsSkipped()) {
            return;
        }
        // The Python models hard-code 8x8, 8x7 and 8x4 shard grids, and the Quasar tests skip the 8x7 worker grid of
        // an n300 (quasar/tests/test_resnet50_functional.py:21).
        const auto grid = mesh_device_->compute_with_storage_grid_size();
        if (grid.x != 8 || grid.y != 8) {
            GTEST_SKIP() << "The ResNet50 port needs the 8x8 worker grid of a Wormhole n150, got " << grid.x << "x"
                         << grid.y;
        }
        if (tt::tt_metal::experimental::GetOperationTimeout(*mesh_device_).count() == 0.0f) {
            tt::tt_metal::experimental::SetOperationTimeout(*mesh_device_, kHangTimeout);
        }
    }

    ttnn::MeshDevice& device() { return *mesh_device_; }
};

class Resnet50Port : public Resnet50PortFixture, public ::testing::WithParamInterface<OpSet> {};

INSTANTIATE_TEST_SUITE_P(
    OpSets,
    Resnet50Port,
    ::testing::Values(OpSet::Stable, OpSet::Quasar),
    [](const ::testing::TestParamInfo<OpSet>& info) { return std::string(to_string(info.param)); });

// Reads a device tensor back and frees it, so the next run starts from the same allocator state.
std::vector<float> read_and_free(ttnn::Tensor& tensor) {
    std::vector<float> values = tensor.to_vector<float>();
    ttnn::deallocate(tensor);
    return values;
}

::testing::AssertionResult all_finite(const std::vector<float>& values) {
    if (values.empty()) {
        return ::testing::AssertionFailure() << "the output is empty";
    }
    for (size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i])) {
            return ::testing::AssertionFailure() << "element " << i << " of " << values.size() << " is " << values[i];
        }
    }
    return ::testing::AssertionSuccess();
}

::testing::AssertionResult bit_identical(const std::vector<float>& first, const std::vector<float>& second) {
    if (first.size() != second.size()) {
        return ::testing::AssertionFailure() << "sizes differ: " << first.size() << " and " << second.size();
    }
    size_t num_different = 0;
    size_t first_different = 0;
    for (size_t i = 0; i < first.size(); ++i) {
        if (std::memcmp(&first[i], &second[i], sizeof(float)) != 0) {
            if (num_different == 0) {
                first_different = i;
            }
            ++num_different;
        }
    }
    if (num_different == 0) {
        return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure() << num_different << " of " << first.size() << " elements differ, the first at "
                                         << first_different << ": " << first[first_different] << " and "
                                         << second[first_different];
}

double pearson(const std::vector<float>& a, const std::vector<float>& b) {
    double mean_a = 0.0;
    double mean_b = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        mean_a += a[i];
        mean_b += b[i];
    }
    mean_a /= static_cast<double>(a.size());
    mean_b /= static_cast<double>(a.size());
    double cov = 0.0;
    double var_a = 0.0;
    double var_b = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double da = a[i] - mean_a;
        const double db = b[i] - mean_b;
        cov += da * db;
        var_a += da * da;
        var_b += db * db;
    }
    return cov / std::sqrt(var_a * var_b);
}

// Runs the piece twice and expects two finite, bit-identical outputs of num_elements values. Returns the first.
std::vector<float> run_twice(const std::function<ttnn::Tensor()>& run, size_t num_elements) {
    ttnn::Tensor first_output = run();
    const std::vector<float> first = read_and_free(first_output);
    ttnn::Tensor second_output = run();
    const std::vector<float> second = read_and_free(second_output);
    EXPECT_EQ(first.size(), num_elements);
    EXPECT_TRUE(all_finite(first));
    EXPECT_TRUE(bit_identical(first, second));
    return first;
}

constexpr size_t kStage1Elements = size_t{kBatchSize} * 56 * 56 * 64;
constexpr size_t kStage1OutputElements = size_t{kBatchSize} * 56 * 56 * 256;
constexpr size_t kLogitElements = size_t{kBatchSize} * kNumClasses;

TEST_P(Resnet50Port, Stem) {
    const OpSet ops = GetParam();
    const Params host = random_host_params(kWeightSeed);
    const ttnn::Tensor image = random_host_image(kInputSeed);

    const ConvParams params = prepare_stem(ops, device(), host.stem, upload_image(ops, device(), image));
    run_twice([&] { return stem(ops, device(), params, upload_image(ops, device(), image)); }, kStage1Elements);
}

// layer1_module1: the variant with a downsample convolution on the residual.
TEST_P(Resnet50Port, BottleneckDownsample) {
    const OpSet ops = GetParam();
    const Params host = random_host_params(kWeightSeed);
    const BlockId block{1, 1};
    const auto input = [&] { return random_stage1_input(ops, device(), kInputSeed); };

    const BottleneckParams params = prepare_bottleneck(ops, device(), block, host.stages[0][0], input());
    run_twice([&] { return bottleneck(ops, device(), block, params, input()); }, kStage1OutputElements);
}

// layer1_module2: the variant whose residual is its input. Its input is layer1_module1's output, in the memory
// config that module leaves it in, so this test runs layer1_module1 first.
TEST_P(Resnet50Port, BottleneckIdentity) {
    const OpSet ops = GetParam();
    const Params host = random_host_params(kWeightSeed);

    const BottleneckParams module1 = prepare_bottleneck(
        ops, device(), BlockId{1, 1}, host.stages[0][0], random_stage1_input(ops, device(), kInputSeed));
    ttnn::Tensor module1_output =
        bottleneck(ops, device(), BlockId{1, 1}, module1, random_stage1_input(ops, device(), kInputSeed));
    const ttnn::MemoryConfig memory_config = module1_output.memory_config();
    const ttnn::Tensor host_input = module1_output.cpu();
    ttnn::deallocate(module1_output);
    const auto input = [&] { return host_input.to_device(&device(), memory_config); };

    const BlockId block{1, 2};
    const BottleneckParams params = prepare_bottleneck(ops, device(), block, host.stages[0][1], input());
    run_twice([&] { return bottleneck(ops, device(), block, params, input()); }, kStage1OutputElements);
}

// layer1: three bottlenecks.
TEST_P(Resnet50Port, Stage) {
    const OpSet ops = GetParam();
    const Params host = random_host_params(kWeightSeed);
    const auto input = [&] { return random_stage1_input(ops, device(), kInputSeed); };

    const std::vector<BottleneckParams> params = prepare_stage(ops, device(), 1, host.stages[0], input());
    run_twice([&] { return stage(ops, device(), 1, params, input()); }, kStage1OutputElements);
}

TEST_P(Resnet50Port, Head) {
    const OpSet ops = GetParam();
    const Params host = random_host_params(kWeightSeed);

    const HeadParams params = prepare_head(ops, device(), host.head);
    run_twice(
        [&] { return head(ops, device(), params, random_head_input(ops, device(), kInputSeed)); }, kLogitElements);
}

TEST_P(Resnet50Port, Full) {
    const OpSet ops = GetParam();
    const Params host = random_host_params(kWeightSeed);
    const ttnn::Tensor image = random_host_image(kInputSeed);

    const Params params = prepare(ops, device(), host, upload_image(ops, device(), image));
    run_twice([&] { return forward(ops, device(), params, upload_image(ops, device(), image)); }, kLogitElements);
}

// The two op sets on the same host weights and the same image.
TEST_F(Resnet50PortFixture, StableAndQuasarLogitsAgree) {
    const Params host = random_host_params(kWeightSeed);
    const ttnn::Tensor image = random_host_image(kInputSeed);

    const auto logits = [&](OpSet ops) {
        // The prepared weights are freed at the end of this scope, before the other op set uploads its own.
        const Params params = prepare(ops, device(), host, upload_image(ops, device(), image));
        ttnn::Tensor output = forward(ops, device(), params, upload_image(ops, device(), image));
        return read_and_free(output);
    };
    const std::vector<float> stable = logits(OpSet::Stable);
    const std::vector<float> quasar = logits(OpSet::Quasar);

    ASSERT_EQ(stable.size(), kLogitElements);
    ASSERT_EQ(quasar.size(), kLogitElements);
    ASSERT_TRUE(all_finite(stable));
    ASSERT_TRUE(all_finite(quasar));
    const double pcc = pearson(stable, quasar);
    RecordProperty("pcc", std::to_string(pcc));
    EXPECT_GE(pcc, kStableQuasarPcc) << "PCC of the Stable and Quasar logits";
}

}  // namespace
}  // namespace command_list_ladder::resnet50
