// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fft_device_operation.hpp"

#include <cstdlib>

#include "ttnn/device_operation.hpp"
#include "stockham_host.hpp"

namespace ttnn::experimental::prim {

namespace {

// Compile-time check: is N a power of two?
constexpr bool is_pow2(uint32_t n) { return n != 0u && (n & (n - 1u)) == 0u; }

}  // namespace

FFTDeviceOperation::program_factory_t FFTDeviceOperation::select_program_factory(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    const auto& input = args.input_real;
    const auto& shape = input.padded_shape();
    const uint32_t N = static_cast<uint32_t>(shape[-1]);

    // Compute product of leading dims (batch size).
    uint32_t B = 1u;
    for (int d = 0; d < static_cast<int>(shape.size()) - 1; ++d) {
        B *= static_cast<uint32_t>(shape[d]);
    }

    // Only forward FFT reaches prim::fft directly.  Inverse and all
    // large-N / non-pow-2 cases are routed by the ttnn::experimental::fft
    // C++ composite in fft.cpp and never reach this dispatcher.
    TT_FATAL(
        !attrs.inverse,
        "prim::fft: inverse must be handled by the composite router in fft.cpp "
        "(small_pow2_ifft / fft_two_pass / fft_three_pass_auto / bluestein_dispatch).");

    const auto dt = input.dtype();
    TT_FATAL(
        dt == tt::tt_metal::DataType::FLOAT32 || dt == tt::tt_metal::DataType::BFLOAT16,
        "prim::fft: only Float32 and BFloat16 inputs are supported (got {}).",
        static_cast<int>(dt));
    // N validation:
    //   - Default (large_single_pass = false): N in [2, 1024]  ← existing contract
    //   - large_single_pass = true           : N in (1024, 8192]  ← new fast path
    if (attrs.large_single_pass) {
        TT_FATAL(
            is_pow2(N) && N > 1024u && N <= 8192u,
            "prim::fft(large_single_pass): N={} must be a power of two in (1024, 8192].",
            N);
    } else {
        TT_FATAL(
            is_pow2(N) && N >= 2u && N <= 1024u,
            "prim::fft: only pow-2 N in [2, 1024] reaches this dispatcher; "
            "N={} should have been routed via fft_two_pass / fft_three_pass_auto / "
            "bluestein_dispatch in fft.cpp.",
            N);
    }
    TT_FATAL(
        is_pow2(B) && B >= 1u,
        "prim::fft: the product of the leading dimensions B={} must be a positive power of two. "
        "Pad those dimensions up to the next power of two, run the FFT, then slice the padding off.",
        B);

    // Complex-input case (used by the composite router when it feeds an
    // already-complex tensor into a single Stockham pass).  Both halves
    // must be layout/dtype/shape-compatible.
    if (attrs.input_imag_provided) {
        const auto& imag = args.input_imag;
        TT_FATAL(
            imag.dtype() == dt && imag.layout() == input.layout() && imag.padded_shape() == shape,
            "prim::fft: input_imag must match input_real in dtype/layout/shape.");
    }
    if (attrs.large_single_pass) {
        // Phase 2e: N=4096 defaults to the radix-4 factory (1.53× faster than
        // the radix-2 path at N=4096, measured cryo-EM 2026-12-04).  Set
        // TT_FFT_USE_R2=1 to force the old radix-2 path for A/B comparisons.
        // Phase 2f-A canary: N=2048 opt-in to the r4+r2-cleanup path via
        // TT_FFT_R4_N2048=1 for correctness validation.  Not yet default
        // because the r4 path at NUM_TILES=2 runs SFPU at 50% utilization
        // (half the tile is garbage); perf parity with r2 is not expected
        // and is not the goal of this canary — the goal is to prove the
        // HAS_R2_CLEANUP code path before applying it to the rfft kernel.
        // N=8192 still unsupported (NUM_TILES=8 needs reader restructure).
        if (N == 4096u) {
            if (const char* env = std::getenv("TT_FFT_USE_R2"); !(env && env[0] == '1')) {
                return SinglePassLargeR4Factory{};
            }
        } else if (N == 2048u) {
            if (const char* env = std::getenv("TT_FFT_R4_N2048"); env && env[0] == '1') {
                return SinglePassLargeR4Factory{};
            }
        }
        return SinglePassLargeStockhamFactory{};
    }
    if (attrs.input_imag_provided) {
        return BatchedStockhamFactory{};
    }
    if (B == 1u) {
        return SingleTileStockhamFactory{};
    }
    return BatchedStockhamFactory{};
}

void FFTDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    const auto& input = args.input_real;

    TT_FATAL(
        input.dtype() == tt::tt_metal::DataType::FLOAT32 || input.dtype() == tt::tt_metal::DataType::BFLOAT16,
        "fft: only Float32 and BFloat16 inputs are supported (got {}).",
        static_cast<int>(input.dtype()));

    TT_FATAL(
        input.layout() == tt::tt_metal::Layout::ROW_MAJOR,
        "fft: only ROW_MAJOR layout is supported (got {}).",
        static_cast<int>(input.layout()));

    const auto& shape = input.padded_shape();
    TT_FATAL(shape.size() >= 1 && shape.size() <= 4, "fft: input must have 1-4 dimensions (got {}).", shape.size());

    const uint32_t N = shape[-1];
    TT_FATAL(N >= 2u, "fft: FFT length N must be >= 2 (got {}).", N);
    if (attrs.large_single_pass) {
        TT_FATAL(
            N > 1024u && N <= 8192u,
            "prim::fft(large_single_pass): N={} must be in (1024, 8192].",
            N);
    } else {
        TT_FATAL(
            N <= 1024u,
            "prim::fft: N={} out of small-N range (2..1024).  Large-N routing "
            "should have intercepted this in fft.cpp.",
            N);
    }

    if (attrs.inverse) {
        TT_FATAL(attrs.input_imag_provided, "fft (inverse): both real and imag spectrum tensors required.");
        TT_FATAL(
            args.input_imag.dtype() == input.dtype() && args.input_imag.layout() == input.layout() &&
                args.input_imag.padded_shape() == shape,
            "fft (inverse): spectrum_real and spectrum_imag must match "
            "in dtype/layout/shape.");
    }
}

FFTDeviceOperation::spec_return_value_t FFTDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& args) {
    // Output spectrum has the same shape/dtype/layout as the real input.
    return {args.input_real.tensor_spec(), args.input_real.tensor_spec()};
}

FFTDeviceOperation::tensor_return_value_t FFTDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& args) {
    using namespace tt::tt_metal;

    auto make_like = [&](const Tensor& ref) -> Tensor { return create_device_tensor(ref.tensor_spec(), ref.device()); };

    return {make_like(args.input_real), make_like(args.input_real)};
}

tt::stl::hash::hash_t FFTDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    const auto& shape = args.input_real.padded_shape();
    // attrs carries input_imag_provided, which keeps a real-only call
    // (SingleTileStockhamFactory, index 0) and a complex call
    // (BatchedStockhamFactory, index 1) on separate cache entries. Without
    // that bit, a real-only N=32 bf16 test that runs first caches
    // factory_index=0; the Bluestein b_cyc FFT (complex, same shape) then
    // gets a cache HIT and reuses the real-only program, which binds the
    // zero tensor as the imaginary input — corrupting plan->B_re for every
    // subsequent Bluestein call.  FftRadixPassDeviceOperation has the same
    // fix; see that file's comment for the full rationale.
    return tt::tt_metal::operation::hash_operation<FFTDeviceOperation>(
        attrs, args.input_real.dtype(), args.input_real.memory_config(), shape);
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

std::tuple<Tensor, Tensor> fft(
    const Tensor& input_real,
    bool inverse,
    const std::optional<Tensor>& input_imag,
    ttnn::experimental::prim::FFTPrecision precision,
    bool large_single_pass) {
    using OperationType = ttnn::experimental::prim::FFTDeviceOperation;

    OperationType::operation_attributes_t attrs{
        .inverse = inverse,
        .precision = precision,
        .input_imag_provided = input_imag.has_value(),
        .large_single_pass = large_single_pass,
    };
    const auto& shape = input_real.padded_shape();
    const uint32_t N = static_cast<uint32_t>(shape[-1]);
    uint32_t B = 1u;
    for (int d = 0; d < static_cast<int>(shape.size()) - 1; ++d) {
        B *= static_cast<uint32_t>(shape[d]);
    }
    // Build the twiddle table only after these checks.  For the small-N
    // path, get_cached_batch_plan writes N/2 entries into each 1024-wide
    // tile, so N > 1024 would corrupt the heap before launch() reaches
    // validate_on_program_cache_miss.  The large path uses a separate
    // multi-tile twiddle generator (get_cached_single_pass_large_plan).
    TT_FATAL(
        input_real.layout() == tt::tt_metal::Layout::ROW_MAJOR,
        "prim::fft: only ROW_MAJOR layout is supported.");
    TT_FATAL(
        input_real.dtype() == tt::tt_metal::DataType::FLOAT32 ||
            input_real.dtype() == tt::tt_metal::DataType::BFLOAT16,
        "prim::fft: only Float32 and BFloat16 inputs are supported.");
    if (large_single_pass) {
        TT_FATAL(
            fft_stockham::is_pow2(N) && N > 1024u && N <= 8192u,
            "prim::fft(large_single_pass): N={} must be a power of two in (1024, 8192].",
            N);
    } else {
        TT_FATAL(
            fft_stockham::is_pow2(N) && N >= 2u && N <= 1024u,
            "prim::fft: N={} must be a power of two in [2, 1024].",
            N);
    }
    TT_FATAL(
        fft_stockham::is_pow2(B) && B >= 1u,
        "prim::fft: the product of the leading dimensions B={} must be a positive power of two. "
        "Pad those dimensions up to the next power of two, run the FFT, then slice the padding off.",
        B);
    auto md = input_real.device()->get_mesh_device();
    // Pick the appropriate twiddle cache for the routed factory.
    ttnn::Tensor tw_r, tw_i;
    if (large_single_pass) {
        auto plan = fft_stockham::get_cached_single_pass_large_plan(md, N);
        tw_r = plan->tw_r;
        tw_i = plan->tw_i;
    } else {
        auto plan = fft_stockham::get_cached_batch_plan(md, N);
        tw_r = plan->tw_r;
        tw_i = plan->tw_i;
    }
    // For the single-pass-large path, the zero imag tensor must match the
    // (B, N) real input shape; the default get_cached_zero_imag returns
    // (B, 1024) which only matches the small-N case.
    auto zeros = input_imag.has_value()
                     ? nullptr
                     : (large_single_pass
                            ? fft_stockham::get_cached_zero_imag_n(md, input_real.dtype(), B, N)
                            : fft_stockham::get_cached_zero_imag(md, input_real.dtype(), B));

    OperationType::tensor_args_t args{
        .input_real = input_real,
        .input_imag = input_imag.has_value() ? *input_imag : zeros->zero,
        .tw_real = std::move(tw_r),
        .tw_imag = std::move(tw_i)};

    return ttnn::device_operation::launch<OperationType>(attrs, args);
}

}  // namespace ttnn::prim
