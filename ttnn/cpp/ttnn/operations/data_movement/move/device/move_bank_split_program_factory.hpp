// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/metal_v2_artifacts.hpp"
#include "move_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

// Where the move programs' CB, DFB or scratchpad starts: the L1 allocator base aligned to the DRAM alignment, which is
// how the program allocator places its first program-local L1 allocation. Each move program has only one.
uint32_t move_l1_program_local_base(const Tensor& output);

// CBs and scratchpads are placed from move_l1_program_local_base up and must end at or below this address: the lowest
// live L1 buffer, including the output, or the move's L1 input if that is lower. The input is already deallocated, so
// neither the allocator nor the program's CB and DFB validation keeps CBs off it.
uint32_t move_l1_cb_limit(const Tensor& input, const Tensor& output);

// Size of each page the bank-split kernel stages in its scratchpad.
uint32_t move_bank_split_staging_page_size(const Tensor& input, const Tensor& output);

// How many pages the bank-split kernel reads before writing them back: as many as fit below move_l1_cb_limit, capped.
// At least 1, even if that page doesn't fit; validate_move_bank_split_staging then raises.
uint32_t move_bank_split_pages_per_batch(const Tensor& input, const Tensor& output);

// Raises if the bank-split staging scratchpad of pages_per_batch pages would reach the move's L1 input or another L1
// buffer.
void validate_move_bank_split_staging(const Tensor& input, const Tensor& output, uint32_t pages_per_batch);

// Program factory for MULTI_CORE_BANK_SPLIT strategy: each core copies every page of the banks it owns.
struct MoveBankSplitProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const MoveOperationAttributes& operation_attributes,
        const MoveTensorArgs& tensor_args,
        Tensor& tensor_return_value);
};

}  // namespace ttnn::prim
