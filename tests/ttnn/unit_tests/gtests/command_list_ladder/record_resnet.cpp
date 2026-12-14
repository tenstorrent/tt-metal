// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "record_resnet.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/command_list.hpp"
#include "ttnn/common/queue_id.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/types.hpp"

#include "ladder_copy_op.hpp"
#include "record_ttnn.hpp"
#include "ttnn_list.hpp"

namespace command_list_ladder {

using namespace tt::tt_metal;
namespace rn = resnet50;

namespace {

// Two replays with different data, as every rung needs, and no more: a case of the larger rungs is a whole run.
constexpr size_t kNumCases = 2;

constexpr uint32_t kWeightSeed = 50;
// The data of the run that prepares the weights, and of the input the recorded run is given. Neither is compared
// with anything. Case c uses kCaseSeed + c.
constexpr uint32_t kPrepareSeed = 7;
constexpr uint32_t kRecordSeed = 8;
constexpr uint32_t kCaseSeed = 20;
// Added to a seed for the second operand of a piece with two inputs.
constexpr uint32_t kSecondOperand = 100;

using Tensors = std::vector<ttnn::Tensor>;

// A vector holding the only handle of `tensor`. (An initializer list would copy it, and the Quasar reallocate refuses
// a tensor that has a second handle.)
Tensors one(ttnn::Tensor tensor) {
    Tensors tensors;
    tensors.push_back(std::move(tensor));
    return tensors;
}

// A piece of the model, as record_piece() records it.
struct Piece {
    // The manifest's names for what make_inputs returns, in order.
    std::vector<std::string> input_names;
    // Uploads the inputs holding the data of `seed`, and runs normally whatever the model runs in front of the piece.
    // Never called inside the record scope. Returns the only handle of each tensor.
    std::function<Tensors(uint32_t seed)> make_inputs;
    // The piece: device programs only. It consumes its inputs and returns its output.
    std::function<ttnn::Tensor(Tensors inputs)> run;
    // The prepared weights the piece reads.
    NamedTensors external;
    // Every other device tensor the rung holds across the record scope: prepared weights the piece is believed not to
    // read. They go into the recording's owners and not into its manifest.
    Tensors unlisted = {};
};

// Records `piece` by the discipline at the top of record_resnet.hpp. The recording's input slots are the addresses
// the recorded run's inputs had; nothing owns them, because the piece freed them. Its owners are the piece's
// external and unlisted tensors and the output: every tensor of the record half that is alive when the record
// scope closes.
Recording record_piece(distributed::MeshDevice& device, const Piece& piece) {
    // TTNN ops run on the calling thread's command queue, which is queue 0 unless something changed it.
    auto& cq = device.mesh_command_queue(0);

    Recording recording;
    for (const auto& [name, tensor] : piece.external) {
        recording.manifest.external.push_back(slot_of(name, tensor));
        recording.owners.push_back(std::make_shared<ttnn::Tensor>(tensor));
    }
    for (const ttnn::Tensor& tensor : piece.unlisted) {
        recording.owners.push_back(std::make_shared<ttnn::Tensor>(tensor));
    }

    // The reference: the piece run normally. Each run frees what it allocated before the next starts.
    recording.cases.resize(kNumCases);
    for (size_t c = 0; c < kNumCases; ++c) {
        Case& test_case = recording.cases[c];
        Tensors inputs = piece.make_inputs(kCaseSeed + static_cast<uint32_t>(c));
        TT_FATAL(inputs.size() == piece.input_names.size(), "make_inputs returned {} tensors", inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            test_case.inputs[piece.input_names[i]] = read_slot(cq, slot_of(piece.input_names[i], inputs[i]));
        }
        ttnn::Tensor output = piece.run(std::move(inputs));
        test_case.expected["output"] = read_slot(cq, slot_of("output", output));
        output.deallocate(/*force=*/true);
    }

    // Everything the recorded run needs is on the device, and every program before it has finished, before the record
    // scope opens.
    Tensors inputs = piece.make_inputs(kRecordSeed);
    for (size_t i = 0; i < inputs.size(); ++i) {
        recording.manifest.inputs.push_back(slot_of(piece.input_names[i], inputs[i]));
    }
    distributed::Finish(cq);

    {
        ttnn::command_list::CommandListBuilder builder(device);
        ttnn::Tensor output;
        {
            auto scope = builder.record_scope();
            output = piece.run(std::move(inputs));
        }
        add_output(recording, "output", output);
        recording.list = make_ttnn_list(builder.build(ttnn::QueueId{0}));
    }
    // The ops allocate their outputs and intermediates while recording, and the list uses those addresses.
    recording.features.needs.insert(Feature::RecordedAllocation);
    // The ResNet50 ops run on many nodes, each with its own arguments.
    recording.features.exercises.insert(Feature::PerNodeArguments);

    // The programs go with the cache. What their factories allocated for themselves is now held by the list alone.
    device.clear_program_cache();
    return recording;
}

void add_conv(NamedTensors& weights, const std::string& name, const rn::ConvParams& params) {
    weights.emplace_back(name + ".weight", params.weight);
    weights.emplace_back(name + ".bias", params.bias);
}

void add_block(NamedTensors& weights, const std::string& name, const rn::BottleneckParams& params) {
    add_conv(weights, name + ".conv1", params.conv1);
    add_conv(weights, name + ".conv2", params.conv2);
    add_conv(weights, name + ".conv3", params.conv3);
    if (params.downsample) {
        add_conv(weights, name + ".downsample", *params.downsample);
    }
}

void add_stage(NamedTensors& weights, uint32_t stage_number, const std::vector<rn::BottleneckParams>& params) {
    for (size_t m = 0; m < params.size(); ++m) {
        add_block(weights, "layer" + std::to_string(stage_number) + "_module" + std::to_string(m + 1), params[m]);
    }
}

NamedTensors conv_weights(const std::string& name, const rn::ConvParams& params) {
    NamedTensors weights;
    add_conv(weights, name, params);
    return weights;
}

NamedTensors head_weights(const rn::HeadParams& params) {
    return {{"fc.weight", params.weight}, {"fc.bias", params.bias}};
}

// The weights of the stem and the four layers.
NamedTensors body_weights(const rn::Params& params) {
    NamedTensors weights;
    add_conv(weights, "stem", params.stem);
    for (uint32_t s = 1; s <= params.stages.size(); ++s) {
        add_stage(weights, s, params.stages[s - 1]);
    }
    return weights;
}

// The tensors of `weights`, without their names. For Piece::unlisted and record_ops()'s keep_alive, where a tensor
// that is also listed as external does no harm.
Tensors tensors_of(const NamedTensors& weights) {
    Tensors tensors;
    for (const auto& [name, tensor] : weights) {
        tensors.push_back(tensor);
    }
    return tensors;
}

Tensors block_tensors(const rn::BottleneckParams& params) {
    NamedTensors weights;
    add_block(weights, "", params);
    return tensors_of(weights);
}

Tensors stage_tensors(const std::vector<rn::BottleneckParams>& params) {
    NamedTensors weights;
    add_stage(weights, 0, params);
    return tensors_of(weights);
}

void append(Tensors& tensors, const Tensors& more) { tensors.insert(tensors.end(), more.begin(), more.end()); }

ttnn::Tensor image(rn::OpSet ops, distributed::MeshDevice& device, uint32_t seed) {
    return rn::upload_image(ops, device, rn::random_host_image(seed));
}

}  // namespace

Recording record_T7_fold(distributed::MeshDevice& device, rn::OpSet ops) {
    return record_piece(
        device,
        Piece{
            .input_names = {"input"},
            .make_inputs = [&](uint32_t seed) { return one(image(ops, device, seed)); },
            .run = [&](Tensors inputs) { return rn::stem_fold(ops, device, std::move(inputs[0])); },
            .external = {},
        });
}

Recording record_T8_linear(distributed::MeshDevice& device, rn::OpSet ops, bool list_bias) {
    const rn::HeadParams params = rn::prepare_head(ops, device, rn::random_host_params(kWeightSeed).head);
    NamedTensors weights = head_weights(params);
    Tensors unlisted;
    if (!list_bias) {
        // T8's control: the list reads a tensor the manifest leaves out.
        TT_FATAL(weights.back().first == "fc.bias", "head_weights() no longer ends with the bias");
        unlisted.push_back(weights.back().second);
        weights.pop_back();
    }
    return record_piece(
        device,
        Piece{
            .input_names = {"input"},
            .make_inputs = [&](uint32_t seed) { return one(rn::random_fc_input(ops, device, seed)); },
            .run = [&](Tensors inputs) { return rn::fc(ops, device, params, std::move(inputs[0])); },
            .external = std::move(weights),
            .unlisted = std::move(unlisted),
        });
}

Recording record_T9_conv_1x1(distributed::MeshDevice& device, rn::OpSet ops) {
    const rn::BlockId block{1, 1};
    // The module's other convolutions are prepared with it and freed here.
    const rn::ConvParams params = rn::prepare_bottleneck(
                                      ops,
                                      device,
                                      block,
                                      rn::random_host_params(kWeightSeed).stages[0][0],
                                      rn::random_stage1_input(ops, device, kPrepareSeed))
                                      .conv1;
    return record_piece(
        device,
        Piece{
            .input_names = {"input"},
            .make_inputs = [&](uint32_t seed) { return one(rn::random_stage1_input(ops, device, seed)); },
            .run =
                [&](Tensors inputs) {
                    return rn::block_conv(ops, device, block, rn::BlockConv::Conv1, params, std::move(inputs[0]));
                },
            .external = conv_weights("layer1_module1.conv1", params),
        });
}

Recording record_T10_head(distributed::MeshDevice& device, rn::OpSet ops) {
    const rn::HeadParams params = rn::prepare_head(ops, device, rn::random_host_params(kWeightSeed).head);
    return record_piece(
        device,
        Piece{
            .input_names = {"input"},
            .make_inputs = [&](uint32_t seed) { return one(rn::random_head_input(ops, device, seed)); },
            .run = [&](Tensors inputs) { return rn::head(ops, device, params, std::move(inputs[0])); },
            .external = head_weights(params),
        });
}

Recording record_T10_head_after_pool(distributed::MeshDevice& device, rn::OpSet ops) {
    const rn::HeadParams params = rn::prepare_head(ops, device, rn::random_host_params(kWeightSeed).head);
    return record_piece(
        device,
        Piece{
            .input_names = {"input"},
            .make_inputs =
                [&](uint32_t seed) {
                    return one(rn::head_pool(ops, device, rn::random_head_input(ops, device, seed)));
                },
            .run = [&](Tensors inputs) { return rn::head_classifier(ops, device, params, std::move(inputs[0])); },
            .external = head_weights(params),
        });
}

Recording record_T11_add_relu(distributed::MeshDevice& device, rn::OpSet ops) {
    // Two activations of stage 4's shape and sharding: the operands of the last residual adds of the model.
    return record_piece(
        device,
        Piece{
            .input_names = {"lhs", "rhs"},
            .make_inputs =
                [&](uint32_t seed) {
                    Tensors inputs = one(rn::random_head_input(ops, device, seed));
                    inputs.push_back(rn::random_head_input(ops, device, seed + kSecondOperand));
                    return inputs;
                },
            .run =
                [&](Tensors inputs) { return rn::add_relu(ops, device, std::move(inputs[0]), std::move(inputs[1])); },
            .external = {},
        });
}

Recording record_T12_max_pool(distributed::MeshDevice& device, rn::OpSet ops) {
    // The first convolution's weights are needed to make the pool's input. The list does not read them.
    const rn::ConvParams stem =
        rn::prepare_stem(ops, device, rn::random_host_params(kWeightSeed).stem, image(ops, device, kPrepareSeed));
    return record_piece(
        device,
        Piece{
            .input_names = {"input"},
            .make_inputs =
                [&](uint32_t seed) {
                    return one(rn::stem_conv(ops, device, stem, rn::stem_fold(ops, device, image(ops, device, seed))));
                },
            .run = [&](Tensors inputs) { return rn::stem_max_pool(ops, device, std::move(inputs[0])); },
            .external = {},
            .unlisted = tensors_of(conv_weights("stem", stem)),
        });
}

Recording record_T13_conv(distributed::MeshDevice& device, rn::OpSet ops, ConvRung conv) {
    const rn::Params host = rn::random_host_params(kWeightSeed);

    if (conv == ConvRung::Stem) {
        const rn::ConvParams params = rn::prepare_stem(ops, device, host.stem, image(ops, device, kPrepareSeed));
        return record_piece(
            device,
            Piece{
                .input_names = {"input"},
                .make_inputs = [&](uint32_t seed) { return one(rn::stem_fold(ops, device, image(ops, device, seed))); },
                .run = [&](Tensors inputs) { return rn::stem_conv(ops, device, params, std::move(inputs[0])); },
                .external = conv_weights("stem", params),
            });
    }

    if (conv == ConvRung::Conv3x3Stride1) {
        const rn::BlockId block{1, 1};
        const rn::BottleneckParams params = rn::prepare_bottleneck(
            ops, device, block, host.stages[0][0], rn::random_stage1_input(ops, device, kPrepareSeed));
        return record_piece(
            device,
            Piece{
                .input_names = {"input"},
                .make_inputs =
                    [&](uint32_t seed) {
                        return one(
                            rn::block_conv(
                                ops,
                                device,
                                block,
                                rn::BlockConv::Conv1,
                                params.conv1,
                                rn::random_stage1_input(ops, device, seed)));
                    },
                .run =
                    [&](Tensors inputs) {
                        return rn::block_conv(
                            ops, device, block, rn::BlockConv::Conv2, params.conv2, std::move(inputs[0]));
                    },
                .external = conv_weights("layer1_module1.conv2", params.conv2),
                .unlisted = block_tensors(params),
            });
    }

    // The stride-2 convolutions are those of layer2_module1, whose input is stage 1's output.
    const std::vector<rn::BottleneckParams> stage1 =
        rn::prepare_stage(ops, device, 1, host.stages[0], rn::random_stage1_input(ops, device, kPrepareSeed));
    const auto stage2_input = [&](uint32_t seed) {
        return rn::stage(ops, device, 1, stage1, rn::random_stage1_input(ops, device, seed));
    };
    const rn::BlockId block{2, 1};
    const rn::BottleneckParams params =
        rn::prepare_bottleneck(ops, device, block, host.stages[1][0], stage2_input(kPrepareSeed));

    // Stage 1's weights and the rest of layer2_module1's stay allocated across the record scope.
    Tensors unlisted = stage_tensors(stage1);
    append(unlisted, block_tensors(params));

    if (conv == ConvRung::Conv3x3Stride2) {
        return record_piece(
            device,
            Piece{
                .input_names = {"input"},
                .make_inputs =
                    [&](uint32_t seed) {
                        return one(
                            rn::block_conv(ops, device, block, rn::BlockConv::Conv1, params.conv1, stage2_input(seed)));
                    },
                .run =
                    [&](Tensors inputs) {
                        return rn::block_conv(
                            ops, device, block, rn::BlockConv::Conv2, params.conv2, std::move(inputs[0]));
                    },
                .external = conv_weights("layer2_module1.conv2", params.conv2),
                .unlisted = unlisted,
            });
    }

    TT_FATAL(conv == ConvRung::Downsample1x1Stride2, "Unknown ConvRung");
    return record_piece(
        device,
        Piece{
            .input_names = {"input"},
            .make_inputs = [&](uint32_t seed) { return one(stage2_input(seed)); },
            .run =
                [&](Tensors inputs) {
                    return rn::block_conv(
                        ops, device, block, rn::BlockConv::Downsample, *params.downsample, std::move(inputs[0]));
                },
            .external = conv_weights("layer2_module1.downsample", *params.downsample),
            .unlisted = unlisted,
        });
}

Recording record_T14_bottleneck(distributed::MeshDevice& device, rn::OpSet ops, rn::BlockId block) {
    TT_FATAL(block.stage == 1 && (block.number == 1 || block.number == 2), "T14 records layer1_module1 or 2");
    const rn::Params host = rn::random_host_params(kWeightSeed);
    const auto stage1_input = [&](uint32_t seed) { return rn::random_stage1_input(ops, device, seed); };

    const rn::BlockId module1{1, 1};
    const rn::BottleneckParams module1_params =
        rn::prepare_bottleneck(ops, device, module1, host.stages[0][0], stage1_input(kPrepareSeed));
    if (block.number == 1) {
        NamedTensors weights;
        add_block(weights, "layer1_module1", module1_params);
        return record_piece(
            device,
            Piece{
                .input_names = {"input"},
                .make_inputs = [&](uint32_t seed) { return one(stage1_input(seed)); },
                .run =
                    [&](Tensors inputs) {
                        return rn::bottleneck(ops, device, module1, module1_params, std::move(inputs[0]));
                    },
                .external = std::move(weights),
            });
    }

    // layer1_module2's input is layer1_module1's output, in the memory config that module leaves it in. The list
    // does not read layer1_module1's weights.
    const auto module2_input = [&](uint32_t seed) {
        return rn::bottleneck(ops, device, module1, module1_params, stage1_input(seed));
    };
    const rn::BottleneckParams params =
        rn::prepare_bottleneck(ops, device, block, host.stages[0][1], module2_input(kPrepareSeed));
    NamedTensors weights;
    add_block(weights, "layer1_module2", params);
    return record_piece(
        device,
        Piece{
            .input_names = {"input"},
            .make_inputs = [&](uint32_t seed) { return one(module2_input(seed)); },
            .run = [&](Tensors inputs) { return rn::bottleneck(ops, device, block, params, std::move(inputs[0])); },
            .external = std::move(weights),
            .unlisted = block_tensors(module1_params),
        });
}

Recording record_T15_stage(distributed::MeshDevice& device, rn::OpSet ops, uint32_t stage_number) {
    TT_FATAL(stage_number >= 1 && stage_number <= 4, "No layer{}", stage_number);
    const rn::Params host = rn::random_host_params(kWeightSeed);

    // The layer's input: the layers in front of it, run normally. Each is prepared on the output of those before it.
    std::vector<std::vector<rn::BottleneckParams>> stages;
    const auto stage_input = [&](uint32_t seed) {
        ttnn::Tensor x = rn::random_stage1_input(ops, device, seed);
        for (uint32_t s = 1; s <= stages.size() && s < stage_number; ++s) {
            x = rn::stage(ops, device, s, stages[s - 1], std::move(x));
        }
        return x;
    };
    for (uint32_t s = 1; s <= stage_number; ++s) {
        // stage_input() runs the s - 1 layers prepared so far, which gives the input of layer s.
        std::vector<rn::BottleneckParams> prepared =
            rn::prepare_stage(ops, device, s, host.stages[s - 1], stage_input(kPrepareSeed));
        stages.push_back(std::move(prepared));
    }

    // The list reads the weights of this layer only.
    const std::vector<rn::BottleneckParams>& params = stages[stage_number - 1];
    NamedTensors weights;
    add_stage(weights, stage_number, params);
    Tensors unlisted;
    for (uint32_t s = 1; s < stage_number; ++s) {
        append(unlisted, stage_tensors(stages[s - 1]));
    }
    return record_piece(
        device,
        Piece{
            .input_names = {"input"},
            .make_inputs = [&](uint32_t seed) { return one(stage_input(seed)); },
            .run = [&](Tensors inputs) { return rn::stage(ops, device, stage_number, params, std::move(inputs[0])); },
            .external = std::move(weights),
            .unlisted = std::move(unlisted),
        });
}

Recording record_T16_stem(distributed::MeshDevice& device, rn::OpSet ops) {
    const rn::ConvParams params =
        rn::prepare_stem(ops, device, rn::random_host_params(kWeightSeed).stem, image(ops, device, kPrepareSeed));
    return record_piece(
        device,
        Piece{
            .input_names = {"input"},
            .make_inputs = [&](uint32_t seed) { return one(image(ops, device, seed)); },
            .run = [&](Tensors inputs) { return rn::stem(ops, device, params, std::move(inputs[0])); },
            .external = conv_weights("stem", params),
        });
}

namespace {

// The model, or the model up to the head.
ttnn::Tensor run_model(
    rn::OpSet ops, distributed::MeshDevice& device, Extent extent, const rn::Params& params, ttnn::Tensor input) {
    return extent == Extent::Full ? rn::forward(ops, device, params, std::move(input))
                                  : rn::body(ops, device, params, std::move(input));
}

// The weights run_model() reads.
NamedTensors model_weights(const rn::Params& params, Extent extent) {
    NamedTensors weights = body_weights(params);
    if (extent == Extent::Full) {
        for (const auto& weight : head_weights(params.head)) {
            weights.push_back(weight);
        }
    }
    return weights;
}

}  // namespace

Recording record_T17_resnet50(distributed::MeshDevice& device, rn::OpSet ops, Extent extent) {
    const rn::Params params =
        rn::prepare(ops, device, rn::random_host_params(kWeightSeed), image(ops, device, kPrepareSeed));
    return record_piece(
        device,
        Piece{
            .input_names = {"input"},
            .make_inputs = [&](uint32_t seed) { return one(image(ops, device, seed)); },
            .run = [&](Tensors inputs) { return run_model(ops, device, extent, params, std::move(inputs[0])); },
            .external = model_weights(params, extent),
            // With Extent::Body the head's weights are prepared and not read.
            .unlisted = tensors_of(model_weights(params, Extent::Full)),
        });
}

Recording record_T18_resnet50_patchable(distributed::MeshDevice& device, rn::OpSet ops, Extent extent) {
    ttnn::Tensor example_image = image(ops, device, kPrepareSeed);
    // The model takes its image height sharded in L1, and frees it. The patchable input is the same image in
    // interleaved DRAM, which the ingress copies into a tensor of the model's own spec: the model then runs in the
    // L1 it has in a normal run, and nothing of the test's stays allocated there.
    const TensorSpec model_input_spec = example_image.tensor_spec();
    const rn::Params params = rn::prepare(ops, device, rn::random_host_params(kWeightSeed), std::move(example_image));
    const NamedTensors weights = model_weights(params, extent);

    // The patchable output has the spec of what the model returns, which a normal run tells, but in interleaved DRAM.
    ttnn::Tensor example_output = run_model(ops, device, extent, params, image(ops, device, kPrepareSeed));
    const TensorSpec model_output_spec = example_output.tensor_spec();
    example_output.deallocate(/*force=*/true);

    const MemoryConfig dram{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    const TensorSpec input_spec(
        model_input_spec.logical_shape(),
        TensorLayout(model_input_spec.data_type(), model_input_spec.page_config(), dram));
    const TensorSpec output_spec(
        model_output_spec.logical_shape(),
        TensorLayout(model_output_spec.data_type(), model_output_spec.page_config(), dram));

    // Everything the replay half will read, write or patch to is allocated before recording, so nothing it uses can
    // land on an intermediate the list writes.
    const ttnn::Tensor input = ttnn::create_device_tensor(input_spec, &device);
    const ttnn::Tensor output = ttnn::create_device_tensor(output_spec, &device);
    const ttnn::Tensor input_spare = ttnn::create_device_tensor(input_spec, &device);
    const ttnn::Tensor output_spare = ttnn::create_device_tensor(output_spec, &device);

    // Cache::Warm runs the reference before the record scope opens, as record_piece() does.
    Recording recording = record_ops(
        device,
        {{"input", input}},
        [&]() -> OpsResult {
            ttnn::Tensor staged = ingress("input", input, model_input_spec);
            const ttnn::Tensor result = run_model(ops, device, extent, params, std::move(staged));
            egress("output", result, output);
            return {.outputs = {{"output", output}}, .external = weights};
        },
        Cache::Warm,
        // With Extent::Body the head's weights are prepared and not read.
        /*keep_alive=*/tensors_of(model_weights(params, Extent::Full)));
    add_input(recording, "input_spare", input_spare);
    add_output(recording, "output_spare", output_spare);
    recording.features.exercises.insert(Feature::PerNodeArguments);
    return recording;
}

}  // namespace command_list_ladder
