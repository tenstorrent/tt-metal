// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Regime SPANS in place of the codegen conv2d: where a SpansPlan's output and its store go. The plan
// rule is spans_choice (conv2d_codegen_plan.cpp), the program Conv2dCodegenSpansProgramFactory
// (conv2d_codegen_program_factory.hpp), the kernels device/kernels_codegen/conv2d_spans*.
//
// The call's input lies in L1 row-major, in sticks of 16 values back to back, height-sharded; the output takes the
// native op's shards. IN PLACE, where those lie on the cores of the input's shards: each core computes the tile-rows
// of its own output shard from its own input shard, where it lies: every window tile is unpacked straight from the
// input. Of the input only the seam rows move (the few rows a core's windows read that are not whole in its own
// shard: its hart reads them into its store). STAGED, where the input's shards lie elsewhere: each core's hart reads
// all the rows its windows read into its store, and the window tiles are unpacked from there. Either way one core
// reads the prepared weight and bias out of the DRAM and sends them to every other core in one multicast, and the
// program has no dataflow buffer.

#include <cstdint>

#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_plan.hpp"
#include "ttnn/tensor/types.hpp"

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

// The output of a SpansPlan: height-sharded in L1 on the plan's cores (the native op's), in their order, a shard the
// plan's spans_rows tile-rows.
tt::tt_metal::MemoryConfig spans_output_memory_config(const Plan& plan);

// The store of a SpansPlan: a tensor that only reserves Plan::spans_store_tiles() tiles at one address of the L1 of
// every core of the grid, which the route allocates for the call.
tt::tt_metal::TensorSpec spans_store_spec(
    const Plan& plan, const tt::tt_metal::CoreCoord& grid, tt::tt_metal::DataType dtype);

// Whether the input's shards at `input_address` of L1 and the store at `store_address` lie far enough up for the
// unpackers' descriptors of the window: in place a descriptor's base lies below its buffer by the sticks ahead of it
// that a core may name (the head rows' ahead of the shard; a shard's and the head rows' ahead of the staged tail
// rows), and an address does not go below zero. Where they do not, the plan cannot run with these tensors.
bool spans_bases_fit(const Plan& plan, std::uint64_t input_address, std::uint64_t store_address);

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
