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

#include <tt_stl/assert.hpp>

#include "tests/tt_metal/tt_metal/api/metal2_host_api/test_helpers.hpp"

#include "metal_programs.hpp"

namespace command_list_ladder {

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

// Eight bfloat16 tiles height-sharded over the L1 of nodes (0, 0) to (3, 0), two to a shard.
constexpr uint32_t kNumShards = 4;
constexpr uint32_t kTilesPerShard = 2;

TensorSpec l1_sharded_spec() {
    return test_helpers::MakeShardedTensorParameter(
               "unused", Shape{32 * kTilesPerShard * kNumShards, 32}, {32 * kTilesPerShard, 32}, kNumShards)
        .spec;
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
// run_normally, which enqueues the rung's programs the normal way, and keeps what the output slots then hold.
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

// TODO: manifest.footprint_known is set by hand where each Recording below is made, and taken back for M4's control.
// Set it in one place instead, where the recording is finished: a finish_metal(recording, list, footprint_known)
// around make_metal_list(), with record_stage passing !stage.add_weights || list_weights. Not done uncompiled.

// Records one stage from slot "input" to slot "output", both patchable if `patchable`. A stage that adds weights
// reads them from a tensor of fixed random data, which is slot "weights" of manifest.external if `list_weights`.
// With `patchable_tiles`, for a stage on one node, the list also has the runtime parameters "num_tiles" and
// "start_tile": the tiles the node works on. Each names the argument of every kernel that holds that value.
Recording record_stage(
    distributed::MeshDevice& device,
    const std::string& name,
    const Stage& stage,
    const TensorSpec& tensor_spec,
    bool patchable = true,
    bool list_weights = true,
    bool patchable_tiles = false) {
    auto& cq = device.mesh_command_queue(0);
    auto input = allocate(device, tensor_spec);
    auto output = allocate(device, tensor_spec);

    Recording recording;
    // Every tensor the list touches is allocated in this function and is in the manifest.
    recording.manifest.footprint_known = true;
    recording.manifest.inputs = {slot_of("input", *input)};
    recording.manifest.outputs = {slot_of("output", *output)};
    recording.owners = {input, output};
    if (stage.tiles_per_node.size() > 1) {
        recording.features.exercises.insert(Feature::PerNodeArguments);
    }

    std::shared_ptr<MeshTensor> weights;
    if (stage.add_weights) {
        weights = allocate(device, tensor_spec);
        const Slot slot = slot_of("weights", *weights);
        write_slot(cq, slot, random_bfloat16_bytes(tensor_spec.compute_packed_buffer_size_bytes(), /*seed=*/7));
        recording.owners.push_back(weights);
        if (list_weights) {
            recording.manifest.external = {slot};
        } else {
            // M4's control: the list reads a tensor the manifest leaves out.
            recording.manifest.footprint_known = false;
            recording.features.needs.insert(Feature::ExternalTensors);
        }
    }
    const StageTensors tensors{*input, *output, weights.get()};

    // The same program run normally. It is gone before anything is recorded.
    {
        auto reference = make_stage_workload(device, name + "_reference", stage, tensors);
        add_cases(recording, cq, [&] { distributed::EnqueueMeshWorkload(cq, reference, /*blocking=*/true); });
    }

    auto workload = make_stage_workload(device, name, stage, tensors);
    const Program& program = workload.get_programs().begin()->second;
    CmdListParameters parameters =
        patchable ? tensor_parameters(program, {{"input", "src"}, {"output", "dst"}}) : CmdListParameters{};
    if (patchable_tiles) {
        TT_FATAL(stage.tiles_per_node.size() == 1, "Only a stage on one node has patchable tiles");
        const auto arg = [&](const char* kernel, const char* arg_name) {
            return CmdListRuntimeArgInfo{
                .program = std::cref(program),
                .kernel_name = KernelSpecName{kernel},
                .arg_name = arg_name,
                .nodes = {NodeCoord{0, 0}},
            };
        };
        parameters.runtime_parameters[CmdListRuntimeArgName{"num_tiles"}] = {
            arg("reader", "num_pages"), arg("compute", "num_tiles"), arg("writer", "num_pages")};
        parameters.runtime_parameters[CmdListRuntimeArgName{"start_tile"}] = {
            arg("reader", "start_id"), arg("writer", "start_id")};
    }
    CommandListBuilder builder(device);
    builder.add(cq, workload, parameters);
    recording.list = make_metal_list(builder.build(cq));
    return recording;
}

// Records num_programs stages in one list, each reading what the one before wrote:
//
//     input -> intermediate0 -> intermediate1 -> ... -> output
//
// Slots "input" and "output" are patchable. The intermediates are freed when this returns, and are the manifest's
// scratch. They are the first tensors allocated, so the lowest in DRAM, which is where the allocator puts the next
// tensor of their size once they are free.
//
// Every stage reverses the order of its 16 tiles. A stage run in place would read tiles it had already overwritten:
// its reader gets at most a few tiles ahead of its writer, and 16 is more than twice that.
Recording record_chain(distributed::MeshDevice& device, const std::string& name, uint32_t num_programs) {
    auto& cq = device.mesh_command_queue(0);
    const TensorSpec tensor_spec = dram_tile_spec(16);

    Recording recording;
    // Every tensor the list touches is allocated in this function and is in the manifest.
    recording.manifest.footprint_known = true;
    std::vector<std::shared_ptr<MeshTensor>> intermediates;
    for (uint32_t i = 0; i + 1 < num_programs; ++i) {
        intermediates.push_back(allocate(device, tensor_spec));
        recording.manifest.scratch.push_back(slot_of("intermediate" + std::to_string(i), *intermediates.back()));
    }
    auto input = allocate(device, tensor_spec);
    auto output = allocate(device, tensor_spec);
    recording.manifest.inputs = {slot_of("input", *input)};
    recording.manifest.outputs = {slot_of("output", *output)};
    recording.owners = {input, output};

    // One workload per stage. The salt makes each a different binary.
    auto make_workloads = [&](const std::string& workload_name) {
        std::vector<distributed::MeshWorkload> workloads;
        workloads.reserve(num_programs);
        for (uint32_t i = 0; i < num_programs; ++i) {
            const MeshTensor& source = i == 0 ? *input : *intermediates[i - 1];
            const MeshTensor& destination = i + 1 == num_programs ? *output : *intermediates[i];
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
        auto reference = make_workloads(name + "_reference");
        add_cases(recording, cq, [&] {
            for (auto& workload : reference) {
                distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/true);
            }
        });
    }

    auto workloads = make_workloads(name);
    CommandListBuilder builder(device);
    for (uint32_t i = 0; i < num_programs; ++i) {
        const Program& program = workloads[i].get_programs().begin()->second;
        CmdListParameters parameters;
        if (i == 0) {
            parameters = tensor_parameters(program, {{"input", "src"}});
        } else if (i + 1 == num_programs) {
            parameters = tensor_parameters(program, {{"output", "dst"}});
        }
        builder.add(cq, workloads[i], parameters);
    }
    recording.list = make_metal_list(builder.build(cq));
    return recording;
}

}  // namespace

// Written out in full on purpose, although record_stage() and add_cases() could build it: this is the first rung, and
// it shows every step of a record half in one place.
Recording record_M1(distributed::MeshDevice& device) {
    auto& cq = device.mesh_command_queue(0);
    // Four tiles.
    const TensorSpec tensor_spec(
        Shape{64, 64},
        TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
    auto input = std::make_shared<MeshTensor>(MeshTensor::allocate_on_device(device, tensor_spec));
    auto output = std::make_shared<MeshTensor>(MeshTensor::allocate_on_device(device, tensor_spec));

    Recording recording;
    // Every tensor the list touches is allocated in this function and is in the manifest.
    recording.manifest.footprint_known = true;
    recording.manifest.inputs = {slot_of("input", *input)};
    recording.manifest.outputs = {slot_of("output", *output)};
    recording.owners = {input, output};

    // The reference: the same program run normally on each case's input. It is gone before anything is recorded.
    {
        auto reference = make_abs_workload(device, "ladder_m1_reference", *input, *output);
        for (const uint32_t seed : {1u, 2u, 3u}) {
            Case test_case;
            test_case.inputs["input"] = random_bfloat16_bytes(tensor_spec.compute_packed_buffer_size_bytes(), seed);
            write_slot(cq, recording.manifest.inputs[0], test_case.inputs["input"]);
            distributed::EnqueueMeshWorkload(cq, reference, /*blocking=*/true);
            test_case.expected["output"] = read_slot(cq, recording.manifest.outputs[0]);
            recording.cases.push_back(std::move(test_case));
        }
    }

    // The builder, the workload and its program end with this function. The list and the two tensors go on.
    auto workload = make_abs_workload(device, "ladder_m1", *input, *output);
    const Program& program = workload.get_programs().begin()->second;
    CommandListBuilder builder(device);
    builder.add(
        cq,
        workload,
        CmdListParameters{
            .tensor_parameters =
                {
                    {CmdListTensorArgName{"input"},
                     std::vector<CmdListTensorArgInfo>{
                         {.program = std::cref(program), .param_name = TensorParamName{"input_tensor"}}}},
                    {CmdListTensorArgName{"output"},
                     std::vector<CmdListTensorArgInfo>{
                         {.program = std::cref(program), .param_name = TensorParamName{"output_tensor"}}}},
                },
        });
    recording.list = make_metal_list(builder.build(cq));
    return recording;
}

Recording record_M2(distributed::MeshDevice& device) {
    // 16 tiles dealt unevenly to eight nodes, so every node has its own start and count.
    return record_stage(device, "ladder_m2", Stage{.tiles_per_node = {1, 3, 2, 2, 4, 1, 1, 2}}, dram_tile_spec(16));
}

Recording record_M3(distributed::MeshDevice& device) { return record_chain(device, "ladder_m3", 2); }

Recording record_M4(distributed::MeshDevice& device, bool list_weights) {
    return record_stage(
        device,
        "ladder_m4",
        Stage{.tiles_per_node = {4}, .add_weights = true},
        dram_tile_spec(4),
        /*patchable=*/true,
        list_weights);
}

Recording record_M5(distributed::MeshDevice& device) {
    auto& cq = device.mesh_command_queue(0);
    const TensorSpec tensor_spec = dram_tile_spec(4);
    const Stage stage{.tiles_per_node = {4}};
    auto input0 = allocate(device, tensor_spec);
    auto output0 = allocate(device, tensor_spec);
    auto input1 = allocate(device, tensor_spec);
    auto output1 = allocate(device, tensor_spec);

    Recording recording;
    // Every tensor the list touches is allocated in this function and is in the manifest.
    recording.manifest.footprint_known = true;
    recording.manifest.inputs = {slot_of("input0", *input0), slot_of("input1", *input1)};
    recording.manifest.outputs = {slot_of("output0", *output0), slot_of("output1", *output1)};
    recording.owners = {input0, output0, input1, output1};
    recording.features.exercises.insert(Feature::ProgramReuse);

    // One program run normally on the first pair of tensors, then on the second. It is gone before anything is
    // recorded.
    {
        auto reference = make_stage_workload(device, "ladder_m5_reference", stage, {*input0, *output0});
        Program& program = reference.get_programs().begin()->second;
        add_cases(recording, cq, [&] {
            program.set_program_run_args(stage_run_args(stage, {*input0, *output0}));
            distributed::EnqueueMeshWorkload(cq, reference, /*blocking=*/true);
            program.set_program_run_args(stage_run_args(stage, {*input1, *output1}));
            distributed::EnqueueMeshWorkload(cq, reference, /*blocking=*/true);
        });
    }

    // One program added twice, the way a TTNN op that hits the program cache is: bound to the first pair of tensors,
    // then to the second, with its own parameter names each time.
    auto workload = make_stage_workload(device, "ladder_m5", stage, {*input0, *output0});
    Program& program = workload.get_programs().begin()->second;
    CommandListBuilder builder(device);
    builder.add(cq, workload, tensor_parameters(program, {{"input0", "src"}, {"output0", "dst"}}));
    program.set_program_run_args(stage_run_args(stage, {*input1, *output1}));
    builder.add(cq, workload, tensor_parameters(program, {{"input1", "src"}, {"output1", "dst"}}));
    recording.list = make_metal_list(builder.build(cq));
    return recording;
}

Recording record_M6(distributed::MeshDevice& device) {
    return record_stage(
        device,
        "ladder_m6",
        Stage{.tiles_per_node = std::vector<uint32_t>(kNumShards, kTilesPerShard)},
        l1_sharded_spec());
}

Recording record_M6_borrowed(distributed::MeshDevice& device, bool patchable) {
    return record_stage(
        device,
        "ladder_m6_borrowed",
        Stage{.tiles_per_node = std::vector<uint32_t>(kNumShards, kTilesPerShard), .borrowed = true},
        l1_sharded_spec(),
        patchable);
}

Recording record_M7(distributed::MeshDevice& device, uint32_t num_programs) {
    return record_chain(device, "ladder_m7", num_programs);
}

Recording record_M8(distributed::MeshDevice& device) { return record_chain(device, "ladder_m8", 2); }

Recording record_M9(distributed::MeshDevice& device) {
    return record_stage(
        device,
        "ladder_m9",
        Stage{.tiles_per_node = {kM9NumTiles}},
        dram_tile_spec(kM9NumTiles),
        /*patchable=*/true,
        /*list_weights=*/true,
        /*patchable_tiles=*/true);
}

Recording record_M10(distributed::MeshDevice& device) {
    return record_stage(device, "ladder_m10", Stage{.tiles_per_node = {4}}, dram_tile_spec(4));
}

}  // namespace command_list_ladder
