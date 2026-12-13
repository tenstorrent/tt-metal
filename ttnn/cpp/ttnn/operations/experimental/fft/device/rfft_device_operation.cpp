// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include "rfft_device_operation.hpp"

#include "ttnn/device_operation.hpp"
#include "stockham_host.hpp"

namespace ttnn::experimental::prim {

namespace {

constexpr bool is_pow2_rfft_op(uint32_t n) { return n != 0u && (n & (n - 1u)) == 0u; }

}  // namespace

RfftDeviceOperation::program_factory_t RfftDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t& args) {
    // Phase 2f-D: on BH at N_logical=4096, route to the fused rfft-r4
    // factory (PASS A r4 butterflies + PASS B SFPU unscramble, writer
    // UNCHANGED).  Everything else stays on the Phase 2c r2 rfft path.
    //
    // BH-only because the combined CB count (~42) overflows WH's 32-slot
    // limit (see notes/18-phase2f-bh-unblocked.md).  N_logical=8192 on BH
    // and all WH rfft stays on SinglePassLargeRfftFactory until the
    // Phase 2f-E widen lands.
    const auto& input = args.input_real;
    const auto* device = input.device();
    const uint32_t N_logical = static_cast<uint32_t>(input.padded_shape()[-1]);
    if (device != nullptr && device->arch() == tt::ARCH::BLACKHOLE &&
        (N_logical == 4096u || N_logical == 8192u)) {
        return SinglePassLargeRfftR4Factory{};
    }
    return SinglePassLargeRfftFactory{};
}

void RfftDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t&, const tensor_args_t& args) {
    const auto& input = args.input_real;

    TT_FATAL(
        input.dtype() == tt::tt_metal::DataType::FLOAT32,
        "rfft: fp32 only in v1 (got {}).",
        static_cast<int>(input.dtype()));
    TT_FATAL(
        input.layout() == tt::tt_metal::Layout::ROW_MAJOR,
        "rfft: ROW_MAJOR only (got {}).",
        static_cast<int>(input.layout()));

    const auto& shape = input.padded_shape();
    TT_FATAL(shape.size() >= 1 && shape.size() <= 4, "rfft: input must have 1-4 dims (got {}).", shape.size());

    const uint32_t N_logical = shape[-1];
    // N_logical >= 4096 (not 2048) because the inner FFT is at N_inner = N_logical/2,
    // and we require N_inner > 1024 so the inner engine is SPL (not the single-tile
    // batch FFT).  N_logical = 2048 rfft would need the batch-FFT engine inside,
    // which is a separate code path — out of v1 scope.
    TT_FATAL(
        is_pow2_rfft_op(N_logical) && N_logical >= 4096u && N_logical <= 8192u,
        "rfft: N_logical={} must be pow-2 in [4096, 8192].",
        N_logical);

    uint32_t B = 1u;
    for (int d = 0; d < static_cast<int>(shape.size()) - 1; ++d) {
        B *= static_cast<uint32_t>(shape[d]);
    }
    TT_FATAL(is_pow2_rfft_op(B) && B >= 1u, "rfft: B={} must be pow-2 >= 1.", B);
}

RfftDeviceOperation::spec_return_value_t RfftDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& args) {
    using namespace tt::tt_metal;
    const auto& in_r = args.input_real;
    const auto& in_shape = in_r.padded_shape();
    const uint32_t N_logical = in_shape[-1];
    const uint32_t N_inner = N_logical / 2u;

    // Output shape: same as input but last dim = N_inner.
    ttnn::SmallVector<uint32_t> out_dims(in_shape.cbegin(), in_shape.cend());
    out_dims[out_dims.size() - 1] = N_inner;
    const ttnn::Shape out_shape{std::move(out_dims)};

    const TensorSpec out_spec(
        out_shape, TensorLayout(in_r.dtype(), PageConfig(Layout::ROW_MAJOR), in_r.memory_config()));
    return {out_spec, out_spec};
}

RfftDeviceOperation::tensor_return_value_t RfftDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    using namespace tt::tt_metal;
    const auto [re_spec, im_spec] = compute_output_specs(attrs, args);
    auto* device = args.input_real.device();
    return {create_device_tensor(re_spec, device), create_device_tensor(im_spec, device)};
}

tt::stl::hash::hash_t RfftDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    return tt::tt_metal::operation::hash_operation<RfftDeviceOperation>(
        attrs, args.input_real.dtype(), args.input_real.memory_config(), args.input_real.padded_shape());
}

}  // namespace ttnn::experimental::prim

// ─────────────────────────────────────────────────────────────────────
// Public prim entry point.
// ─────────────────────────────────────────────────────────────────────

namespace ttnn::prim {

std::tuple<Tensor, Tensor> rfft(
    const Tensor& input_real, ttnn::experimental::prim::FFTPrecision precision) {
    using OperationType = ttnn::experimental::prim::RfftDeviceOperation;

    OperationType::operation_attributes_t attrs{.precision = precision};

    const auto& shape = input_real.padded_shape();
    const uint32_t N_logical = static_cast<uint32_t>(shape[-1]);
    uint32_t B = 1u;
    for (int d = 0; d < static_cast<int>(shape.size()) - 1; ++d) {
        B *= static_cast<uint32_t>(shape[d]);
    }

    TT_FATAL(
        input_real.layout() == tt::tt_metal::Layout::ROW_MAJOR,
        "prim::rfft: ROW_MAJOR only.");
    TT_FATAL(
        input_real.dtype() == tt::tt_metal::DataType::FLOAT32,
        "prim::rfft: fp32 only in v1.");
    TT_FATAL(
        fft_stockham::is_pow2(N_logical) && N_logical >= 4096u && N_logical <= 8192u,
        "prim::rfft: N_logical={} must be pow-2 in [4096, 8192] (inner FFT must be SPL).",
        N_logical);
    TT_FATAL(
        fft_stockham::is_pow2(B) && B >= 1u,
        "prim::rfft: B={} must be pow-2 >= 1.",
        B);

    const uint32_t N_inner = N_logical / 2u;
    auto md = input_real.device()->get_mesh_device();

    // Inner SPL twiddles — reuse existing cache.
    auto spl_plan = fft_stockham::get_cached_single_pass_large_plan(md, N_inner);
    // Outer unscramble twiddles — new cache.
    auto outer_plan = fft_stockham::get_cached_outer_rfft_twiddles(md, N_logical);

    OperationType::tensor_args_t args{
        .input_real = input_real,
        .tw_real = spl_plan->tw_r,
        .tw_imag = spl_plan->tw_i,
        .outer_tw_real = outer_plan->outer_tw_r,
        .outer_tw_imag = outer_plan->outer_tw_i,
    };

    return ttnn::device_operation::launch<OperationType>(attrs, args);
}

}  // namespace ttnn::prim
