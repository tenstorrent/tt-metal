// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "record_ttnn.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>

#include "ttnn/command_list.hpp"
#include "ttnn/common/queue_id.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/normalization/softmax/softmax.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/types.hpp"

namespace command_list_symptoms {

using namespace tt::tt_metal;

namespace {

constexpr size_t kNumCases = 3;

// The replay side's handle to a TTNN command list.
class TtnnList final : public ReplayList {
public:
    explicit TtnnList(ttnn::command_list::CommandList list) : list_(std::move(list)) {}

    distributed::MeshCommandQueue& command_queue() override { return list_.command_queue(); }

    void enqueue(bool blocking) override { list_.enqueue(blocking, /*check_dram_overlap=*/true); }

    // TTNN update_args takes a ttnn::Tensor, which owns its MeshTensor, and MeshTensor does not copy. So this wraps
    // a second non-owning view of the same memory. update_args reads the tensor's address and keeps nothing.
    void update_tensor(const std::string& name, const MeshTensor& tensor, bool blocking) override {
        const TensorSpec& spec = tensor.tensor_spec();
        auto buffer = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = spec.compute_packed_buffer_size_bytes()},
            distributed::DeviceLocalBufferConfig{
                .page_size = spec.compute_page_size_bytes(),
                .buffer_type = spec.memory_config().buffer_type(),
                .sharding_args = spec.compute_buffer_sharding_args(),
            },
            &list_.device(),
            tensor.address());
        const ttnn::Tensor target(MeshTensor::from_buffer(std::move(*buffer), spec));
        list_.update_args({{name, target}}, blocking);
    }

private:
    ttnn::command_list::CommandList list_;
};

// A BFLOAT16 tile tensor in interleaved DRAM.
TensorSpec bfloat16_spec(const Shape& shape) {
    return TensorSpec(
        shape,
        TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
}

Slot slot_of(std::string name, const ttnn::Tensor& tensor) {
    return command_list_symptoms::slot_of(std::move(name), tensor.mesh_tensor());
}

void keep(Recording& recording, const ttnn::Tensor& tensor) {
    recording.owners.push_back(std::make_shared<ttnn::Tensor>(tensor));
}

// What one run of the ops made: the output, and a tensor the ops made for themselves and read, if any.
struct OpsResult {
    ttnn::Tensor output;
    std::vector<ttnn::Tensor> made_and_read;
};

// Records `ops`, which reads `input` and is called once inside the record scope and once per case outside it. The
// recording's owners are `input`, the recorded output and what the recorded run made for itself. With
// `external_name`, what it made for itself is listed as the manifest's external tensor of that name.
Recording record_ops(
    distributed::MeshDevice& device,
    const ttnn::Tensor& input,
    const std::function<OpsResult()>& ops,
    const std::string& external_name = "") {
    // TTNN ops run on the calling thread's command queue, which is queue 0 unless something changed it.
    auto& cq = device.mesh_command_queue(0);

    Recording recording;
    recording.manifest.inputs = {slot_of("input", input)};
    keep(recording, input);

    {
        ttnn::command_list::CommandListBuilder builder(device);
        std::optional<OpsResult> recorded;
        {
            auto scope = builder.record_scope();
            recorded = ops();
        }
        recording.manifest.outputs = {slot_of("output", recorded->output)};
        keep(recording, recorded->output);
        for (const ttnn::Tensor& tensor : recorded->made_and_read) {
            keep(recording, tensor);
            if (!external_name.empty()) {
                recording.manifest.external.push_back(slot_of(external_name, tensor));
            }
        }
        recording.list = std::make_unique<TtnnList>(builder.build(ttnn::QueueId{0}));
    }

    // The reference: the same ops run normally on each case's input. The command list is built, so nothing these
    // runs do to the cached programs can reach it.
    for (size_t c = 0; c < kNumCases; ++c) {
        Case test_case;
        test_case.inputs["input"] = random_bfloat16_bytes(
            recording.manifest.inputs[0].spec.compute_packed_buffer_size_bytes(), static_cast<uint32_t>(1 + 16 * c));
        write_slot(cq, recording.manifest.inputs[0], test_case.inputs["input"]);
        const OpsResult result = ops();
        test_case.expected["output"] = read_slot(cq, slot_of("output", result.output));
        recording.cases.push_back(std::move(test_case));
    }

    device.clear_program_cache();
    return recording;
}

}  // namespace

Recording record_abs(distributed::MeshDevice& device) {
    const ttnn::Tensor input = ttnn::create_device_tensor(bfloat16_spec(Shape{1, 1, 64, 64}), &device);
    return record_ops(device, input, [&]() -> OpsResult { return {.output = ttnn::abs(input)}; });
}

Recording record_masked_softmax(distributed::MeshDevice& device, bool list_mask) {
    const ttnn::Tensor input = ttnn::create_device_tensor(bfloat16_spec(Shape{1, 1, 64, 64}), &device);
    const TensorSpec mask_spec = bfloat16_spec(Shape{1, 1, 32, 64});
    std::vector<float> mask_values(mask_spec.logical_shape().volume());
    for (size_t i = 0; i < mask_values.size(); ++i) {
        mask_values[i] = -2.0f + (static_cast<float>(i % 13) / 4.0f);
    }
    return record_ops(
        device,
        input,
        [&]() -> OpsResult {
            // Host work that happens once, at record time: a replay does not repeat the upload.
            ttnn::Tensor mask = ttnn::Tensor::from_vector(mask_values, mask_spec, &device);
            ttnn::Tensor output = ttnn::scale_mask_softmax(input, 0.5f, mask);
            return {.output = output, .made_and_read = {mask}};
        },
        list_mask ? "mask" : "");
}

Recording record_consumes_input(distributed::MeshDevice& device) {
    auto& cq = device.mesh_command_queue(0);
    const TensorSpec spec = bfloat16_spec(Shape{1, 1, 128, 128});
    const auto run = [](ttnn::Tensor input) {
        ttnn::Tensor negated = ttnn::neg(input);
        input.deallocate(/*force=*/true);
        ttnn::Tensor output = ttnn::relu(negated);
        negated.deallocate(/*force=*/true);
        return output;
    };

    Recording recording;
    // The reference runs come first here, each on an input of its own, because a run frees its input.
    for (size_t c = 0; c < kNumCases; ++c) {
        Case test_case;
        test_case.inputs["input"] =
            random_bfloat16_bytes(spec.compute_packed_buffer_size_bytes(), static_cast<uint32_t>(1 + 16 * c));
        const ttnn::Tensor input = ttnn::create_device_tensor(spec, &device);
        write_slot(cq, slot_of("input", input), test_case.inputs["input"]);
        const ttnn::Tensor output = run(input);
        test_case.expected["output"] = read_slot(cq, slot_of("output", output));
        recording.cases.push_back(std::move(test_case));
    }

    const ttnn::Tensor input = ttnn::create_device_tensor(spec, &device);
    recording.manifest.inputs = {slot_of("input", input)};
    {
        ttnn::command_list::CommandListBuilder builder(device);
        std::optional<ttnn::Tensor> output;
        {
            auto scope = builder.record_scope();
            output = run(input);
        }
        recording.manifest.outputs = {slot_of("output", *output)};
        keep(recording, *output);
        recording.list = std::make_unique<TtnnList>(builder.build(ttnn::QueueId{0}));
    }
    EXPECT_EQ(recording.manifest.outputs[0].address, recording.manifest.inputs[0].address)
        << "the output was expected to take the address of the input, which the ops freed";

    device.clear_program_cache();
    return recording;
}

}  // namespace command_list_symptoms
