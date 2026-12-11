// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// A test-local TTNN device operation that copies one tensor into another, and maps both tensors as command-list
// parameters. No ResNet op maps its tensors, so a recorded chain cannot have its own input or output patched. Wrapped
// in an ingress copy and an egress copy, any chain can:
//
//     ttnn::Tensor x = ingress("input", input);     // the list's "input" is patchable
//     ttnn::Tensor y = some_ops(x);
//     egress("output", y, output);                  // the list's "output" is patchable
//
// The cost is one copy at each end of every replay. Record halves only: this needs TTNN.

#include <string>

#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>

#include "ttnn/tensor/tensor.hpp"

namespace command_list_ladder {

// Copies `source` into `destination` a page at a time on one node. Both must be device tensors with the same page size
// and number of pages; layout, data type, DRAM or L1, and interleaved or sharded do not matter, and need not be the
// same at both ends. The kernels address pages through a TensorAccessor, so page i of one is page i of the other.
//
// While a TTNN CommandListBuilder is recording on this thread, a name that is not empty makes that tensor the list's
// tensor parameter of that name, for update_args. Outside a recording the names are ignored, so the same code gives
// the reference run.
void ladder_copy(
    const ttnn::Tensor& source,
    const ttnn::Tensor& destination,
    const std::string& source_name = "",
    const std::string& destination_name = "");

// Copies `source` into a new tensor with the same spec and returns it. `source` is the list's parameter `name`.
ttnn::Tensor ingress(const std::string& name, const ttnn::Tensor& source);
// As above, into a new tensor with `staged_spec`: for a chain whose first op wants its input in a memory config that
// the patchable tensor should not have, such as sharded L1.
ttnn::Tensor ingress(const std::string& name, const ttnn::Tensor& source, const tt::tt_metal::TensorSpec& staged_spec);

// Copies `value` into `destination`. `destination` is the list's parameter `name`.
void egress(const std::string& name, const ttnn::Tensor& value, const ttnn::Tensor& destination);

}  // namespace command_list_ladder
