// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tuple>
#include <variant>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/device_operation.hpp"

#include "fft_device_operation_types.hpp"
#include "single_tile_stockham_factory.hpp"
#include "batched_stockham_factory.hpp"
#include "single_pass_large_stockham_factory.hpp"
#include "single_pass_large_r4_factory.hpp"

namespace ttnn::experimental::prim {

struct FFTDeviceOperation {
    using operation_attributes_t = FFTParams;
    using tensor_args_t = FFTTensorArgs;

    // We return TWO tensors (real + imag of the FFT/IFFT output).
    // tuple, not pair: tt_stl reflection has no specialization for std::pair.
    using spec_return_value_t = std::tuple<tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::tuple<Tensor, Tensor>;

    // Program factories.  All N > 1024 pow-2 (two/three-pass), non-pow-2
    // (Bluestein), and IFFT paths are handled by the C++ composite router
    // in fft.cpp before prim::fft is invoked, so this variant only needs
    // the small-N Stockham factories plus the new single-pass-large path.
    //   - SingleTileStockhamFactory      : forward FFT, B == 1, N in [2, 1024]
    //   - BatchedStockhamFactory         : forward FFT, B  > 1 OR complex,
    //                                      N in [2, 1024]
    //   - SinglePassLargeStockhamFactory : forward FFT, large_single_pass=true,
    //                                      N in (1024, 8192] (WH budget)
    //   - SinglePassLargeR4Factory       : forward FFT, large_single_pass=true,
    //                                      N == 4096, opt-in via env
    //                                      TT_FFT_USE_R4=1 (Phase 2e recon)
    using program_factory_t = std::variant<
        SingleTileStockhamFactory,
        BatchedStockhamFactory,
        SinglePassLargeStockhamFactory,
        SinglePassLargeR4Factory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t&);
    static tt::stl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

// Public entry point used by the op-API layer (fft.cpp).
// `large_single_pass=true` routes to SinglePassLargeStockhamFactory for
// pow-2 N in (1024, 8192] and bypasses the small-N validation.
std::tuple<Tensor, Tensor> fft(
    const Tensor& input_real,
    bool inverse,
    const std::optional<Tensor>& input_imag,
    ttnn::experimental::prim::FFTPrecision precision = ttnn::experimental::prim::FFTPrecision::Precise,
    bool large_single_pass = false);

}  // namespace ttnn::prim
