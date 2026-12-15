// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "record_metal.hpp"

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/execution/command_list.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "metal_programs.hpp"

namespace command_list_symptoms {

using namespace tt::tt_metal;

namespace {

// num_tiles bfloat16 tiles, interleaved in DRAM.
TensorSpec dram_tile_spec(uint32_t num_tiles) {
    return TensorSpec(
        Shape{32 * num_tiles, 32},
        TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
}

std::shared_ptr<MeshTensor> allocate(distributed::MeshDevice& device, const TensorSpec& tensor_spec) {
    return std::make_shared<MeshTensor>(MeshTensor::allocate_on_device(device, tensor_spec));
}

// Command-list tensor parameters, each given as {its name, the TensorParameter of `program` it patches}.
CmdListParameters tensor_parameters(
    const Program& program, std::initializer_list<std::pair<const char*, const char*>> names) {
    CmdListParameters parameters;
    for (const auto& [list_name, param_name] : names) {
        parameters.tensor_parameters[CmdListTensorArgName{list_name}] = {
            {.program = std::cref(program), .param_name = TensorParamName{param_name}}};
    }
    return parameters;
}

// The reference. For each of three sets of random inputs, writes them to the manifest's input slots, calls
// run_normally, which enqueues the programs the normal way, and keeps what the output slots then hold.
void add_cases(Recording& recording, distributed::MeshCommandQueue& cq, const std::function<void()>& run_normally) {
    for (const uint32_t seed : {1u, 2u, 3u}) {
        Case test_case;
        uint32_t input_index = 0;
        for (const Slot& slot : recording.manifest.inputs) {
            test_case.inputs[slot.name] =
                random_bfloat16_bytes(slot.spec.compute_packed_buffer_size_bytes(), 16 * seed + input_index++);
            write_slot(cq, slot, test_case.inputs[slot.name]);
        }
        run_normally();
        for (const Slot& slot : recording.manifest.outputs) {
            test_case.expected[slot.name] = read_slot(cq, slot);
        }
        recording.cases.push_back(std::move(test_case));
    }
}

}  // namespace

Recording record_add_weights(distributed::MeshDevice& device, bool list_weights) {
    auto& cq = device.mesh_command_queue(0);
    const TensorSpec tensor_spec = dram_tile_spec(4);
    const Stage stage{.tiles_per_node = {4}, .add_weights = true};
    auto input = allocate(device, tensor_spec);
    auto output = allocate(device, tensor_spec);
    auto weights = allocate(device, tensor_spec);

    Recording recording;
    recording.manifest.inputs = {slot_of("input", *input)};
    recording.manifest.outputs = {slot_of("output", *output)};
    recording.owners = {input, output, weights};

    const Slot weights_slot = slot_of("weights", *weights);
    write_slot(cq, weights_slot, random_bfloat16_bytes(tensor_spec.compute_packed_buffer_size_bytes(), /*seed=*/7));
    if (list_weights) {
        recording.manifest.external = {weights_slot};
    }
    const StageTensors tensors{*input, *output, weights.get()};

    // The same program run normally. It is gone before anything is recorded.
    {
        auto reference = make_stage_workload(device, "symptoms_add_weights_reference", stage, tensors);
        add_cases(recording, cq, [&] { distributed::EnqueueMeshWorkload(cq, reference, /*blocking=*/true); });
    }

    // The builder, the workload and its program end with this function.
    auto workload = make_stage_workload(device, "symptoms_add_weights", stage, tensors);
    const Program& program = workload.get_programs().begin()->second;
    CommandListBuilder builder(device);
    builder.add(cq, workload, tensor_parameters(program, {{"input", "src"}, {"output", "dst"}}));
    recording.list = make_metal_list(builder.build(cq));
    return recording;
}

// Every stage reverses the order of its 16 tiles. A stage run in place would read tiles it had already overwritten:
// its reader gets at most a few tiles ahead of its writer, and 16 is more than twice that.
Recording record_chain(distributed::MeshDevice& device) {
    constexpr uint32_t kNumPrograms = 2;
    auto& cq = device.mesh_command_queue(0);
    const TensorSpec tensor_spec = dram_tile_spec(16);

    Recording recording;
    auto intermediate = allocate(device, tensor_spec);
    auto input = allocate(device, tensor_spec);
    auto output = allocate(device, tensor_spec);
    recording.manifest.scratch = {slot_of("intermediate", *intermediate)};
    recording.manifest.inputs = {slot_of("input", *input)};
    recording.manifest.outputs = {slot_of("output", *output)};
    // Not the intermediate: it is freed when this function returns.
    recording.owners = {input, output};

    // One workload per stage. The salt makes each a different binary.
    auto make_workloads = [&](const std::string& workload_name) {
        std::vector<distributed::MeshWorkload> workloads;
        workloads.reserve(kNumPrograms);
        for (uint32_t i = 0; i < kNumPrograms; ++i) {
            const MeshTensor& source = i == 0 ? *input : *intermediate;
            const MeshTensor& destination = i + 1 == kNumPrograms ? *output : *intermediate;
            workloads.push_back(make_stage_workload(
                device,
                workload_name + "_" + std::to_string(i),
                Stage{.tiles_per_node = {16}, .reversed = true, .salt = i},
                StageTensors{source, destination}));
        }
        return workloads;
    };

    // The same programs run normally, one after another. They are gone before anything is recorded.
    {
        auto reference = make_workloads("symptoms_chain_reference");
        add_cases(recording, cq, [&] {
            for (auto& workload : reference) {
                distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/true);
            }
        });
    }

    auto workloads = make_workloads("symptoms_chain");
    CommandListBuilder builder(device);
    for (uint32_t i = 0; i < kNumPrograms; ++i) {
        const Program& program = workloads[i].get_programs().begin()->second;
        builder.add(
            cq, workloads[i], tensor_parameters(program, {i == 0 ? std::pair{"input", "src"} : std::pair{"output", "dst"}}));
    }
    recording.list = make_metal_list(builder.build(cq));
    return recording;
}

}  // namespace command_list_symptoms
