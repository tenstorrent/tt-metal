// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_program_factory.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

// One call of the codegen conv2d on its plan, whichever design the plan is of (cg::PlanKind). The route allocates
// the output (and a LanesPlan's, a SpansPlan's or a ColumnsPlan's store, and puts a host input on the device) before
// the launch, so the output is one of the tensor arguments.
struct Conv2dCodegenDeviceOperation {
    using operation_attributes_t = Conv2dCodegenParams;
    using tensor_args_t = Conv2dCodegenInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<
        Conv2dCodegenProgramFactory,
        Conv2dCodegenPadgridProgramFactory,
        Conv2dCodegenPadgridRowPassProgramFactory,
        Conv2dCodegenPlanesProgramFactory,
        Conv2dCodegenNeoChannelsProgramFactory,
        Conv2dCodegenKsplitProgramFactory,
        Conv2dCodegenLanesProgramFactory,
        Conv2dCodegenLanesS2ProgramFactory,
        Conv2dCodegenLanesLocalProgramFactory,
        Conv2dCodegenSpansProgramFactory,
        Conv2dCodegenColumnsProgramFactory,
        Conv2dCodegenColumnsS2ProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    // The plan (every field the program reads), the compute configuration, the activation and the tensors' specs:
    // every runtime argument is a function of these, so a cache hit only rebinds the tensors (and, for a program
    // whose kernels tell this launch's words in L1 from an earlier launch's, renews the launch's nonce).
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

Tensor conv2d_codegen(const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs);

}  // namespace ttnn::prim
