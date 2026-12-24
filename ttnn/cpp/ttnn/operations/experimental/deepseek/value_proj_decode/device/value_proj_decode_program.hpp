// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>
#include <vector>

#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "ttnn/distributed/types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "value_proj_decode_device_operation.hpp"

// The program of value_proj_decode in pieces, for its own factory and for the one that runs it behind the attention in
// one program (flash_mqa_decode with w_uv / w_o).
namespace ttnn::operations::experimental::deepseek::value_proj_decode {

// Program semaphores the op uses; with token_tiles one more per token follows them (see add_program).
inline constexpr uint32_t kNumSems = 3;

struct Plan {
    uint32_t tokens = 0, heads = 0, cores = 0;
    uint32_t k_uv = 0;           // W_uv's rows (tiles)
    uint32_t uv_n = 0, o_n = 0;  // weight columns (tiles) a core
    uint32_t core_faces = 0;     // of a core's partial
    uint32_t link_cores = 0, reducers_per_link = 0, group_faces = 0;
    std::vector<tt::tt_metal::CoreCoord> core_list, senders;
    tt::tt_metal::CoreRangeSet grid, reducers, sender_set;
};
Plan make_plan(
    const operation_attributes_t& args, const Tensor& w_uv, const Tensor& w_o, uint32_t heads, uint32_t tokens);

// What outlives a launch: a chip can be a step ahead of its neighbours, so a step's groups land in one of two halves of
// the scratch, counted by its own semaphore; every reducer / sender RISC counts the steps itself.
struct Persistent {
    uint32_t scratch = 0, even = 0, odd = 0, iter0 = 0, iter1 = 0;
    tt::tt_metal::Buffer* scratch_buffer = nullptr;
};
// Allocates it into the workload, which keeps it.
Persistent make_persistent(
    tt::tt_metal::WorkloadDescriptor& workload,
    tt::tt_metal::distributed::MeshDevice* device,
    const Plan& plan,
    uint32_t ring_size);

using Args = std::vector<std::variant<uint32_t, tt::tt_metal::Buffer*>>;

// Everything but the weight cores' kernels, which the caller creates from the arguments here.
struct Pieces {
    tt::tt_metal::KernelDescriptor::NamedCompileTimeArgs named_args;
    std::vector<Args> reader_args, writer_args;  // per weight core, in plan.core_list order
    uint32_t cb_a = 0;                           // the input's CB, at one address on every weight core
};
// token_tiles: the input is one [k_uv] row of [heads, 32] tiles per token, multicast into cb_a by another part of the
// program, which then sets semaphore first_sem + kNumSems + token on every weight core. Otherwise `input` is the
// tensor.
Pieces add_program(
    tt::tt_metal::ProgramDescriptor& desc,
    const operation_attributes_t& args,
    const Tensor* input,
    const Tensor& w_uv,
    const Tensor& w_o,
    const Tensor& output,
    const ttnn::MeshCoordinate& coord,
    const Plan& plan,
    const Persistent& keep,
    uint8_t first_cb,
    uint32_t first_sem);

// This op's own weight-core kernels on `cores` (all of them reducers, or none).
void add_kernels(
    tt::tt_metal::ProgramDescriptor& desc,
    const operation_attributes_t& args,
    const Pieces& pieces,
    const Plan& plan,
    const tt::tt_metal::CoreRangeSet& cores,
    bool reduces,
    bool token_tiles);

// a_rows: tile rows of the input a core multiplies by its W_uv columns (token_tiles: one a token).
void validate_weights(
    const operation_attributes_t& args,
    const Tensor& w_uv,
    const Tensor& w_o,
    uint32_t heads,
    uint32_t kv_lora,
    uint32_t a_rows);
tt::tt_metal::TensorSpec output_spec(const Tensor& w_o, uint32_t tokens);
tt::tt_metal::TensorTopology output_topology(const Tensor& like, uint32_t cluster_axis);

}  // namespace ttnn::operations::experimental::deepseek::value_proj_decode
