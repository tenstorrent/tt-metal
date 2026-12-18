// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Device-op wrapper for the rfft (half-length real-input) path.
//
// Kept separate from FFTDeviceOperation so the existing complex-FFT
// dispatcher is untouched.  Hooks in the standard ttnn device-op
// machinery (select_program_factory / validate / compute_output_specs /
// create_output_tensors / compute_program_hash) that are required by
// ttnn::device_operation::launch<>.

#pragma once

#include <optional>
#include <tuple>
#include <variant>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/device_operation.hpp"

#include "rfft_device_operation_types.hpp"
#include "single_pass_large_rfft_factory.hpp"
#include "single_pass_large_rfft_r4_factory.hpp"

namespace ttnn::experimental::prim {

struct RfftDeviceOperation {
    using operation_attributes_t = RfftParams;
    using tensor_args_t = RfftTensorArgs;

    // Returns (real, imag) of the scipy-packed one-sided spectrum.
    using spec_return_value_t = std::tuple<tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::tuple<Tensor, Tensor>;

    // Only one factory for now.  variant used anyway so the plumbing
    // mirrors FFTDeviceOperation and lifts cleanly to a future radix-4 /
    // bf16 / inverse factory.
    using program_factory_t =
        std::variant<SinglePassLargeRfftFactory, SinglePassLargeRfftR4Factory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t&, const tensor_args_t&);
    static tt::stl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

// Public prim entry point for rfft.  Fetches the inner SPL twiddles and the
// outer unscramble twiddles from the shared host caches, builds the args,
// and launches RfftDeviceOperation.
//
// Input:  input_real  (B, N_logical) fp32 ROW_MAJOR, N_logical pow-2 in [4096, 8192]
// Output: (real, imag) each of shape (B, N_logical/2) fp32 ROW_MAJOR
//         (scipy packing — DC in slot 0 real, Nyquist in slot 0 imag)
std::tuple<Tensor, Tensor> rfft(
    const Tensor& input_real,
    ttnn::experimental::prim::FFTPrecision precision = ttnn::experimental::prim::FFTPrecision::Precise);

}  // namespace ttnn::prim
