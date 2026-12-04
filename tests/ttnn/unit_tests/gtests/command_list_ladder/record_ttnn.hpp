// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The record halves of the first TTNN rungs, and the helpers later TTNN rungs record with.

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/mesh/mesh_device.hpp>

#include "ttnn/tensor/tensor.hpp"

#include "seam.hpp"

namespace command_list_ladder {

// The slot of a device tensor.
Slot slot_of(std::string name, const ttnn::Tensor& tensor);

using NamedTensors = std::vector<std::pair<std::string, ttnn::Tensor>>;

// What one run of a rung's ops made.
struct OpsResult {
    // Read back after a reference run. From the recorded run, the manifest's outputs.
    NamedTensors outputs;
    // Device tensors the ops read and made themselves, such as a constant uploaded from the host. From the recorded
    // run, the manifest's persistent state.
    NamedTensors persistent;
};

// When the reference runs: the same ops, run normally, which give each case its expected outputs.
enum class Cache {
    // After the list is built, so every op is first called while recording, as the first use of its program.
    Cold,
    // Before recording, so every op is recorded on a program cache hit.
    Warm,
};

// Records `ops` over `inputs` and returns the recording: the list, a manifest of `inputs` and of what the recorded
// run returned, three cases, and the tensors behind the manifest as owners.
//
// `inputs` are allocated BFLOAT16 device tensors, which `ops` reads; `ops` is called once inside the record scope
// and once per case outside it, and must do the same thing each time. Tensors `ops` drops are freed when it returns,
// inside the record scope when recording. The builder is destroyed and the program cache cleared before this returns.
Recording record_ops(
    tt::tt_metal::distributed::MeshDevice& device,
    const NamedTensors& inputs,
    const std::function<OpsResult()>& ops,
    Cache cache = Cache::Cold);

// Adds a device tensor to a recording's manifest and owners. For tensors beyond those record_ops() lists, which must
// be allocated before record_ops() is called if the replay half is to use them.
void add_input(Recording& recording, const std::string& name, const ttnn::Tensor& tensor);
void add_output(Recording& recording, const std::string& name, const ttnn::Tensor& tensor);

// Every rung below has cases whose inputs are keyed by input slot name and expected outputs by output slot name.

// T1: ttnn::abs. Slots "input" and "output", neither patchable.
Recording record_T1(tt::tt_metal::distributed::MeshDevice& device);
// T1 with the op's own input bound as the command-list parameter "input". ttnn::abs maps no parameters, so the bind
// reaches no program and the list has no parameter "input".
Recording record_T1_native_bind(tt::tt_metal::distributed::MeshDevice& device);

// T2: ingress -> ttnn::abs -> egress. Slots "input" and "output" are patchable by those names. Slots "input_spare"
// and "output_spare" are tensors to patch them to, allocated before recording so they are clear of everything the
// list reads or writes.
Recording record_T2(tt::tt_metal::distributed::MeshDevice& device);

// T3: ttnn::abs recorded twice, on "input_a" and "input_b", from one program cache entry. Outputs "output_a" and
// "output_b".
Recording record_T3(tt::tt_metal::distributed::MeshDevice& device, Cache cache);

// T4: neg -> relu -> neg -> abs with each intermediate deallocated as soon as it has been read, so the third and
// fourth outputs take the addresses of the first and second.
Recording record_T4(tt::tt_metal::distributed::MeshDevice& device);

// T5a: ttnn::scale_mask_softmax with a mask uploaded from the host inside the record scope. The mask is the
// persistent slot "mask".
Recording record_T5a(tt::tt_metal::distributed::MeshDevice& device);
// T5b: single-core row-major ttnn::pad, whose factory allocates an L1 tensor holding the pad value. Only the list
// keeps that tensor alive, and the manifest cannot list it.
Recording record_T5b(tt::tt_metal::distributed::MeshDevice& device);

// T6: tilize -> abs -> untilize_with_unpadding, from a row-major input to a row-major output.
Recording record_T6_tilize_untilize(tt::tt_metal::distributed::MeshDevice& device);
// T6 with ttnn::untilize, which routes this input to a program that is not built from a ProgramSpec.
Recording record_T6_untilize_default_route(tt::tt_metal::distributed::MeshDevice& device);
// T6: interleaved_to_sharded (height, L1) -> relu -> reshard (block) -> sharded_to_interleaved.
Recording record_T6_sharding(tt::tt_metal::distributed::MeshDevice& device);
// T6: reshape as a view, which records nothing, then abs of the view.
Recording record_T6_reshape_view(tt::tt_metal::distributed::MeshDevice& device);

}  // namespace command_list_ladder
