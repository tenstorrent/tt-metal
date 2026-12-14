// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "record_ttnn.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>

#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/command_list.hpp"
#include "ttnn/common/queue_id.hpp"
#include "ttnn/device_operation_detail.hpp"
#include "ttnn/operations/data_movement/pad/pad.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp"
#include "ttnn/operations/data_movement/sharded/reshard/reshard.hpp"
#include "ttnn/operations/data_movement/sharded/sharded_to_interleaved/sharded_to_interleaved.hpp"
#include "ttnn/operations/data_movement/tilize/tilize.hpp"
#include "ttnn/operations/data_movement/untilize/untilize.hpp"
#include "ttnn/operations/data_movement/untilize_with_unpadding/untilize_with_unpadding.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/normalization/softmax/softmax.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/types.hpp"

#include "ladder_copy_op.hpp"
#include "ttnn_list.hpp"

namespace command_list_ladder {

using namespace tt::tt_metal;

namespace {

constexpr size_t kNumCases = 3;

// A BFLOAT16 tensor in interleaved DRAM.
TensorSpec bfloat16_spec(const Shape& shape, Layout layout) {
    return TensorSpec(
        shape,
        TensorLayout(
            DataType::BFLOAT16, PageConfig(layout), MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
}

ttnn::Tensor allocate(distributed::MeshDevice& device, const TensorSpec& spec) {
    return ttnn::create_device_tensor(spec, &device);
}

void keep(Recording& recording, const ttnn::Tensor& tensor) {
    recording.owners.push_back(std::make_shared<ttnn::Tensor>(tensor));
}

bool is_recording() { return ttnn::device_operation::detail::is_recording_command_list(); }

}  // namespace

Slot slot_of(std::string name, const ttnn::Tensor& tensor) { return slot_of(std::move(name), tensor.mesh_tensor()); }

void add_input(Recording& recording, const std::string& name, const ttnn::Tensor& tensor) {
    recording.manifest.inputs.push_back(slot_of(name, tensor));
    keep(recording, tensor);
}

void add_output(Recording& recording, const std::string& name, const ttnn::Tensor& tensor) {
    recording.manifest.outputs.push_back(slot_of(name, tensor));
    keep(recording, tensor);
}

Recording record_ops(
    distributed::MeshDevice& device,
    const NamedTensors& inputs,
    const std::function<OpsResult()>& ops,
    Cache cache,
    const std::vector<ttnn::Tensor>& keep_alive) {
    // TTNN ops run on the calling thread's command queue, which is queue 0 unless something changed it.
    auto& cq = device.mesh_command_queue(0);

    Recording recording;
    for (const auto& [name, tensor] : inputs) {
        add_input(recording, name, tensor);
    }
    for (const ttnn::Tensor& tensor : keep_alive) {
        keep(recording, tensor);
    }

    recording.cases.resize(kNumCases);
    for (size_t c = 0; c < kNumCases; ++c) {
        for (size_t i = 0; i < inputs.size(); ++i) {
            const Slot& slot = recording.manifest.inputs[i];
            const auto seed = static_cast<uint32_t>(1 + (16 * c) + i);
            recording.cases[c].inputs[slot.name] =
                random_bfloat16_bytes(slot.spec.compute_packed_buffer_size_bytes(), seed);
        }
    }

    // The reference: the same ops run normally on each case's inputs. What each run allocates is freed before the
    // next.
    const auto run_reference = [&] {
        for (Case& test_case : recording.cases) {
            for (const auto& [name, tensor] : inputs) {
                write_slot(cq, slot_of(name, tensor), test_case.inputs.at(name));
            }
            const OpsResult result = ops();
            for (const auto& [name, tensor] : result.outputs) {
                test_case.expected[name] = read_slot(cq, slot_of(name, tensor));
            }
        }
    };

    if (cache == Cache::Warm) {
        run_reference();
    }

    {
        ttnn::command_list::CommandListBuilder builder(device);
        OpsResult recorded;
        {
            auto scope = builder.record_scope();
            recorded = ops();
        }
        for (const auto& [name, tensor] : recorded.outputs) {
            add_output(recording, name, tensor);
        }
        for (const auto& [name, tensor] : recorded.external) {
            recording.manifest.external.push_back(slot_of(name, tensor));
            keep(recording, tensor);
        }
        for (const auto& [name, tensor] : recorded.unlisted) {
            keep(recording, tensor);
        }
        if (!recorded.unlisted.empty()) {
            // A control: the list reads a tensor the manifest leaves out.
            recording.features.needs.insert(Feature::ExternalTensors);
        }
        // The ops allocate their outputs and intermediates while recording, and the list uses those addresses.
        recording.features.needs.insert(Feature::RecordedAllocation);
        recording.list = make_ttnn_list(builder.build(ttnn::QueueId{0}));
    }

    // The list is built, so nothing these runs do to the cached programs can reach it.
    if (cache == Cache::Cold) {
        run_reference();
    }

    // The programs go with the cache. What their factories allocated for themselves is now held by the list alone.
    device.clear_program_cache();
    return recording;
}

Recording record_T1(distributed::MeshDevice& device) {
    const ttnn::Tensor input = allocate(device, bfloat16_spec(Shape{1, 1, 64, 64}, Layout::TILE));
    return record_ops(
        device, {{"input", input}}, [&]() -> OpsResult { return {.outputs = {{"output", ttnn::abs(input)}}}; });
}

Recording record_T1_native_bind(distributed::MeshDevice& device) {
    const ttnn::Tensor input = allocate(device, bfloat16_spec(Shape{1, 1, 64, 64}, Layout::TILE));
    return record_ops(device, {{"input", input}}, [&]() -> OpsResult {
        if (!is_recording()) {
            return {.outputs = {{"output", ttnn::abs(input)}}};
        }
        ttnn::command_list::CmdListBindScope binds(
            "ttnn.abs", {{.name = "input", .invoke_name = "input_tensor", .value = input}});
        ttnn::Tensor output = ttnn::abs(input);
        // Warns that "input" reached no recorded program.
        binds.finish();
        return {.outputs = {{"output", output}}};
    });
}

Recording record_T2(distributed::MeshDevice& device) {
    const TensorSpec spec = bfloat16_spec(Shape{1, 1, 64, 64}, Layout::TILE);
    // Everything the replay half will read, write or patch to is allocated before recording, so nothing it uses can
    // land on an intermediate the list writes.
    const ttnn::Tensor input = allocate(device, spec);
    const ttnn::Tensor output = allocate(device, spec);
    const ttnn::Tensor input_spare = allocate(device, spec);
    const ttnn::Tensor output_spare = allocate(device, spec);

    Recording recording = record_ops(device, {{"input", input}}, [&]() -> OpsResult {
        const ttnn::Tensor staged = ingress("input", input);
        const ttnn::Tensor result = ttnn::abs(staged);
        egress("output", result, output);
        return {.outputs = {{"output", output}}};
    });
    add_input(recording, "input_spare", input_spare);
    add_output(recording, "output_spare", output_spare);
    return recording;
}

Recording record_T3(distributed::MeshDevice& device, Cache cache) {
    const TensorSpec spec = bfloat16_spec(Shape{1, 1, 64, 64}, Layout::TILE);
    const ttnn::Tensor input_a = allocate(device, spec);
    const ttnn::Tensor input_b = allocate(device, spec);
    Recording recording = record_ops(
        device,
        {{"input_a", input_a}, {"input_b", input_b}},
        [&]() -> OpsResult {
            const size_t before = device.num_program_cache_entries();
            ttnn::Tensor output_a = ttnn::abs(input_a);
            const size_t between = device.num_program_cache_entries();
            ttnn::Tensor output_b = ttnn::abs(input_b);
            EXPECT_EQ(device.num_program_cache_entries(), between) << "the second abs must be a program cache hit";
            if (is_recording()) {
                EXPECT_EQ(between - before, cache == Cache::Cold ? 1u : 0u)
                    << "the first recorded abs must be a program cache " << (cache == Cache::Cold ? "miss" : "hit");
            }
            return {.outputs = {{"output_a", output_a}, {"output_b", output_b}}};
        },
        cache);
    recording.features.exercises.insert(Feature::ProgramReuse);
    return recording;
}

Recording record_T4(distributed::MeshDevice& device) {
    const ttnn::Tensor input = allocate(device, bfloat16_spec(Shape{1, 1, 128, 128}, Layout::TILE));
    return record_ops(device, {{"input", input}}, [&]() -> OpsResult {
        ttnn::Tensor first = ttnn::neg(input);
        const DeviceAddr first_address = first.mesh_tensor().address();
        ttnn::Tensor second = ttnn::relu(first);
        const DeviceAddr second_address = second.mesh_tensor().address();
        first.deallocate(/*force=*/true);

        ttnn::Tensor third = ttnn::neg(second);
        EXPECT_EQ(third.mesh_tensor().address(), first_address)
            << "the third output was expected to reuse the address of the first, which was deallocated";
        second.deallocate(/*force=*/true);

        ttnn::Tensor fourth = ttnn::abs(third);
        EXPECT_EQ(fourth.mesh_tensor().address(), second_address)
            << "the fourth output was expected to reuse the address of the second, which was deallocated";
        third.deallocate(/*force=*/true);
        return {.outputs = {{"output", fourth}}};
    });
}

Recording record_T5a(distributed::MeshDevice& device, Mask mask_fate) {
    const ttnn::Tensor input = allocate(device, bfloat16_spec(Shape{1, 1, 64, 64}, Layout::TILE));
    const TensorSpec mask_spec = bfloat16_spec(Shape{1, 1, 32, 64}, Layout::TILE);
    std::vector<float> mask_values(mask_spec.logical_shape().volume());
    for (size_t i = 0; i < mask_values.size(); ++i) {
        mask_values[i] = -2.0f + (static_cast<float>(i % 13) / 4.0f);
    }
    Recording recording = record_ops(device, {{"input", input}}, [&]() -> OpsResult {
        // Host work that happens once, at record time: replay does not repeat the upload, only reads what it left.
        ttnn::Tensor mask = ttnn::Tensor::from_vector(mask_values, mask_spec, &device);
        ttnn::Tensor output = ttnn::scale_mask_softmax(input, 0.5f, mask);
        switch (mask_fate) {
            case Mask::Listed: return {.outputs = {{"output", output}}, .external = {{"mask", mask}}};
            // T5a's controls: the list reads a tensor the manifest leaves out.
            case Mask::Unlisted: return {.outputs = {{"output", output}}, .unlisted = {{"mask", mask}}};
            case Mask::Freed: mask.deallocate(/*force=*/true); break;
        }
        return {.outputs = {{"output", output}}};
    });
    // The upload of the mask is not in the list, so the mask is an external tensor whatever the manifest says.
    recording.features.needs.insert(Feature::RecordedHostWrite);
    recording.features.needs.insert(Feature::ExternalTensors);
    return recording;
}

Recording record_T5b(distributed::MeshDevice& device) {
    constexpr uint32_t width = 32;
    const ttnn::Tensor input = allocate(device, bfloat16_spec(Shape{1, 1, 32, width}, Layout::ROW_MAJOR));
    Recording recording = record_ops(device, {{"input", input}}, [&]() -> OpsResult {
        ttnn::Tensor output = ttnn::pad(
            input,
            ttsl::SmallVector<std::array<uint32_t, 2>>{{0, 0}, {0, 0}, {0, 0}, {0, width}},
            /*value=*/3.0f,
            /*use_multicore=*/false);
        return {.outputs = {{"output", output}}};
    });
    // pad's factory allocates and fills a tensor of its own, which the list reads and no manifest can list.
    recording.features.needs.insert(Feature::RecordedHostWrite);
    recording.features.needs.insert(Feature::ExternalTensors);
    return recording;
}

Recording record_T6_tilize_untilize(distributed::MeshDevice& device) {
    const ttnn::Tensor input = allocate(device, bfloat16_spec(Shape{1, 1, 64, 64}, Layout::ROW_MAJOR));
    return record_ops(device, {{"input", input}}, [&]() -> OpsResult {
        const ttnn::Tensor tiled = ttnn::tilize(input);
        const ttnn::Tensor result = ttnn::abs(tiled);
        // The last element to keep in each dimension: all of it. This is the untilize that ttnn::untilize falls back
        // to; see record_T6_untilize_default_route.
        ttnn::Tensor output = ttnn::untilize_with_unpadding(result, Shape{0, 0, 63, 63});
        return {.outputs = {{"output", output}}};
    });
}

Recording record_T6_untilize_default_route(distributed::MeshDevice& device) {
    const ttnn::Tensor input = allocate(device, bfloat16_spec(Shape{1, 1, 64, 64}, Layout::ROW_MAJOR));
    return record_ops(device, {{"input", input}}, [&]() -> OpsResult {
        const ttnn::Tensor tiled = ttnn::tilize(input);
        const ttnn::Tensor result = ttnn::abs(tiled);
        ttnn::Tensor output = ttnn::untilize(result);
        return {.outputs = {{"output", output}}};
    });
}

Recording record_T6_sharding(distributed::MeshDevice& device) {
    // Sixteen tiles: eight rows of two.
    const ttnn::Tensor input = allocate(device, bfloat16_spec(Shape{1, 1, 256, 64}, Layout::TILE));
    // Four nodes in a row, four tiles each.
    const MemoryConfig height_sharded{
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec{CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{3, 0})), {64, 64}, ShardOrientation::ROW_MAJOR}};
    // Two by two nodes, four tiles each.
    const MemoryConfig block_sharded{
        TensorMemoryLayout::BLOCK_SHARDED,
        BufferType::L1,
        ShardSpec{CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{1, 1})), {128, 32}, ShardOrientation::ROW_MAJOR}};
    const MemoryConfig interleaved{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    return record_ops(device, {{"input", input}}, [&]() -> OpsResult {
        const ttnn::Tensor sharded = ttnn::interleaved_to_sharded(input, height_sharded);
        const ttnn::Tensor activated = ttnn::relu(sharded);
        const ttnn::Tensor resharded = ttnn::reshard(activated, block_sharded);
        ttnn::Tensor output = ttnn::sharded_to_interleaved(resharded, interleaved);
        return {.outputs = {{"output", output}}};
    });
}

Recording record_T6_reshape_view(distributed::MeshDevice& device) {
    const ttnn::Tensor input = allocate(device, bfloat16_spec(Shape{1, 1, 256, 64}, Layout::TILE));
    // Whole tiles in the last two dimensions before and after, so the reshape only relabels the same tiles.
    const Shape view_shape{1, 2, 128, 64};
    const DeviceAddr input_address = input.mesh_tensor().address();

    // The reshape alone records nothing: there is no list to build from it.
    {
        ttnn::command_list::CommandListBuilder builder(device);
        {
            auto scope = builder.record_scope();
            const ttnn::Tensor view = ttnn::reshape(input, view_shape);
            EXPECT_EQ(view.mesh_tensor().address(), input_address) << "the reshape was expected to be a view";
        }
        std::string error;
        try {
            (void)builder.build(ttnn::QueueId{0});
        } catch (const std::exception& e) {
            error = e.what();
        }
        EXPECT_NE(error.find("Cannot build an empty CommandList"), std::string::npos)
            << "a reshape that is a view was expected to record nothing, but build() gave: "
            << (error.empty() ? "a list" : error);
    }

    return record_ops(device, {{"input", input}}, [&]() -> OpsResult {
        const ttnn::Tensor view = ttnn::reshape(input, view_shape);
        EXPECT_EQ(view.mesh_tensor().address(), input_address) << "the reshape was expected to be a view";
        ttnn::Tensor output = ttnn::abs(view);
        return {.outputs = {{"output", output}}};
    });
}

}  // namespace command_list_ladder
