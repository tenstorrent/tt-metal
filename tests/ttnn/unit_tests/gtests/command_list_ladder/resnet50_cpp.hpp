// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// ResNet50 in plain TTNN C++, for one Wormhole n150 (8x8 worker grid) at batch 16. No CommandList is involved.
//
// The forward pass is written once and runs on either of two op sets:
//   Stable  the ops and configs of models/demos/vision/classification/resnet50/ttnn_resnet/tt/
//           ttnn_functional_resnet50.py (bfloat8_b activations and weights, LoFi)
//   Quasar  the ops and configs of models/demos/vision/classification/resnet50/quasar/tt/
//           ttnn_functional_resnet50.py (ttnn::operations::experimental::quasar, bfloat16, LoFi)
// Only the Wormhole branches of the two Python models are ported.
//
// What is checked. The structure follows the Python models; the numerics are not checked against torch. The port tests
// (test_resnet50_port.cpp) check that each piece runs, is deterministic and finite, and that the logits of the two op
// sets correlate. The forward pass is shared by both op sets, so a mistake in it (a wrong stride, a dropped ReLU)
// passes all of that. The ladder needs a ResNet50-shaped workload, not a correct classifier.
//
// Weights. random_host_params() makes host tensors in the form the Python models hold them after batch-norm folding.
// A prepare_*() call turns them into device tensors the way the Python models do: it runs the piece once with the host
// tensors, the convolutions prepare and upload their own weights, and the device tensors they return are kept. A piece
// run with prepared params launches device programs only; the forward functions refuse host params.
//
// Inputs. Every forward function takes its input by value and consumes it, as the Python models do: pass the only
// handle with std::move. (The Quasar reallocate refuses a tensor that has a second handle.)

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "ttnn/device.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace command_list_ladder::resnet50 {

enum class OpSet { Stable, Quasar };
std::string_view to_string(OpSet ops);

inline constexpr uint32_t kBatchSize = 16;
inline constexpr uint32_t kNumClasses = 1000;
inline constexpr std::array<uint32_t, 4> kBlocksPerStage = {3, 4, 6, 3};

// layer<stage>_module<number> of the Python models, both 1-based.
struct BlockId {
    uint32_t stage = 1;
    uint32_t number = 1;
};

struct ConvParams {
    ttnn::Tensor weight;
    ttnn::Tensor bias;
};

struct BottleneckParams {
    ConvParams conv1;
    ConvParams conv2;
    ConvParams conv3;
    std::optional<ConvParams> downsample;  // the first module of each stage
};

struct HeadParams {
    ttnn::Tensor weight;  // [1, 1, 2048, 1000]
    ttnn::Tensor bias;    // [1, 1, 1, 1000]
};

struct Params {
    ConvParams stem;  // the 7x7 stride-2 convolution folded to 4x4 stride 1 over 16 channels
    std::array<std::vector<BottleneckParams>, 4> stages;
    HeadParams head;
};

// ---- Host data: the same seed gives the same data ----

Params random_host_params(uint32_t seed);

// The image batch [16, 3, 224, 224], bfloat16 row-major, values in [0, 1).
ttnn::Tensor random_host_image(uint32_t seed);

// ---- Device inputs, in the memory config the piece receives in the full model ----

ttnn::Tensor upload_image(OpSet ops, ttnn::MeshDevice& device, const ttnn::Tensor& host_image);

// A random stand-in for the stem's output, which is the input of stage 1 and of layer1_module1.
ttnn::Tensor random_stage1_input(OpSet ops, ttnn::MeshDevice& device, uint32_t seed);

// A random stand-in for stage 4's output. The head starts by resharding, so it accepts any sharding; this one is
// block sharded on the grid stage 4 runs on.
ttnn::Tensor random_head_input(OpSet ops, ttnn::MeshDevice& device, uint32_t seed);

// A random stand-in for the fully connected layer's input: the pooled features [1, 1, 16, 2048], width sharded as the
// head reshards them.
ttnn::Tensor random_fc_input(OpSet ops, ttnn::MeshDevice& device, uint32_t seed);

// ---- Weight preparation: host params in, device params out. Each consumes example_input. ----

ConvParams prepare_stem(OpSet ops, ttnn::MeshDevice& device, const ConvParams& host, ttnn::Tensor example_input);
BottleneckParams prepare_bottleneck(
    OpSet ops, ttnn::MeshDevice& device, BlockId block, const BottleneckParams& host, ttnn::Tensor example_input);
std::vector<BottleneckParams> prepare_stage(
    OpSet ops,
    ttnn::MeshDevice& device,
    uint32_t stage_number,
    const std::vector<BottleneckParams>& host,
    ttnn::Tensor example_input);
// The head has no convolution: this only uploads, and launches no program.
HeadParams prepare_head(OpSet ops, ttnn::MeshDevice& device, const HeadParams& host);
Params prepare(OpSet ops, ttnn::MeshDevice& device, const Params& host, ttnn::Tensor example_image);

// ---- Forward pieces: prepared params and an input in, the output out ----

// Fold, the first convolution, the max pool, and the reshard and tilize in front of stage 1.
ttnn::Tensor stem(OpSet ops, ttnn::MeshDevice& device, const ConvParams& params, ttnn::Tensor image);

ttnn::Tensor bottleneck(
    OpSet ops, ttnn::MeshDevice& device, BlockId block, const BottleneckParams& params, ttnn::Tensor input);

// The reshard in front of the stage (stages 3 and 4), then its bottlenecks.
ttnn::Tensor stage(
    OpSet ops,
    ttnn::MeshDevice& device,
    uint32_t stage_number,
    const std::vector<BottleneckParams>& params,
    ttnn::Tensor input);

// Global average pool, fully connected layer, untilize and reshape to [16, 1, 1, 1000] (bfloat16, row-major).
ttnn::Tensor head(OpSet ops, ttnn::MeshDevice& device, const HeadParams& params, ttnn::Tensor input);

ttnn::Tensor forward(OpSet ops, ttnn::MeshDevice& device, const Params& params, ttnn::Tensor image);

// forward() in three parts: forward(image) is head_classifier(head_pool(body(image))).
// The stem and the four stages. `params.head` is not used.
ttnn::Tensor body(OpSet ops, ttnn::MeshDevice& device, const Params& params, ttnn::Tensor image);
// The head up to and including the global average pool: the pooled features [1, 1, 16, 2048].
ttnn::Tensor head_pool(OpSet ops, ttnn::MeshDevice& device, ttnn::Tensor input);
// The head behind the pool: reshard, fully connected layer, untilize and reshape.
ttnn::Tensor head_classifier(OpSet ops, ttnn::MeshDevice& device, const HeadParams& params, ttnn::Tensor pooled);

// ---- Sub-pieces: one op of the model, for tests that run less than a stem, a module or a head ----
//
// Each consumes its inputs like the pieces above: the tensor is freed by the op or when the call returns. Each takes
// what the op before it in the model returns, so a test makes its input by running the pieces in front of it.

// The fold and the reshape of the folded image to [1, 1, 16 * 115 * 115, 16].
ttnn::Tensor stem_fold(OpSet ops, ttnn::MeshDevice& device, ttnn::Tensor image);
// The first convolution, over stem_fold()'s output. `params` is what prepare_stem() returns.
ttnn::Tensor stem_conv(OpSet ops, ttnn::MeshDevice& device, const ConvParams& params, ttnn::Tensor folded);
// The max pool, over stem_conv()'s output.
ttnn::Tensor stem_max_pool(OpSet ops, ttnn::MeshDevice& device, ttnn::Tensor conv_output);

// The convolutions of a module. Conv1 (1x1, stride 1) and Downsample (1x1, the module's stride; modules numbered 1
// only) take the module's input; Conv2 (3x3, the module's stride) takes Conv1's output and Conv3 (1x1) Conv2's.
// The Quasar Downsample includes the reallocate of its output.
enum class BlockConv { Conv1, Conv2, Conv3, Downsample };
// `params` is that convolution's member of what prepare_bottleneck() returns for `block`.
ttnn::Tensor block_conv(
    OpSet ops, ttnn::MeshDevice& device, BlockId block, BlockConv which, const ConvParams& params, ttnn::Tensor input);

// The residual add and ReLU that end a module: lhs += rhs in place, so the result is at the address of `lhs`.
ttnn::Tensor add_relu(OpSet ops, ttnn::MeshDevice& device, ttnn::Tensor lhs, ttnn::Tensor rhs);

// The fully connected layer alone, with the head's program config.
ttnn::Tensor fc(OpSet ops, ttnn::MeshDevice& device, const HeadParams& params, ttnn::Tensor input);

}  // namespace command_list_ladder::resnet50
