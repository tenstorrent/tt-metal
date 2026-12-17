// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/transformer/sdpa/device/sdpa_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

struct SDPAProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const SDPAParams& operation_attributes, const SDPAInputs& tensor_args, Tensor& tensor_return_value);
};

// With runtime_seq_len it is the same program, keyed without the sequence
// lengths; a cache hit at another length rewrites the cached program's
// runtime args (the work split and the K/V chains follow the length). It
// is a factory of its own so that the other callers keep the
// binding-only hit path.
struct SDPARuntimeSeqLenFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const SDPAParams& operation_attributes, const SDPAInputs& tensor_args, Tensor& tensor_return_value);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const SDPAParams& operation_attributes,
        const SDPAInputs& tensor_args,
        Tensor& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_coordinate);
};

// Returns 2 when a core may get more than one Q chunk and 1 otherwise. The
// factor sizes the Q circular buffer, so a runtime_seq_len program keys on it.
// It takes the Q split from sdpa_q_split, which the factory's schedule uses.
uint32_t sdpa_q_buffer_factor(const SDPAParams& operation_attributes, const SDPAInputs& tensor_args);

}  // namespace ttnn::prim
