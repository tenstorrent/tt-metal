// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// SinglePassLargeStockhamFactory — Metal 2.0 ProgramSpec factory for the
// SINGLE-PASS LARGE Stockham FFT path.
//
// Motivation (Borys's suggestion, Nov 2026): for pow-2 N in (1024, N_max]
// with large-enough batch, the row + full twiddle table fit in L1 on both
// Wormhole and Blackhole.  The existing two-pass route is over-engineered
// for this regime — it adds 3 transposes and 1 between-pass twiddle to work
// around a cap that only exists because the baseline Stockham kernel held
// its state in exactly one tile.
//
// This factory lifts that restriction: it holds the row state across
// NUM_TILES = N / 1024 tiles, loads the full twiddle table once per core
// (reused across all batch rows handled by that core), and runs all
// log₂(N) butterfly stages in-L1 with no inter-stage DRAM traffic.
//
// Scope v1 (this header is just the scaffold; see .cpp for status):
//   - Forward FFT only (inverse routed through two-pass as before)
//   - fp32 complex input
//   - 1024 < N ≤ N_max(arch)        N_max(BH)=16384, N_max(WH)=8192
//   - Batch B ≥ 16 (smaller batches keep using two-pass for 64-core parallelism)
//
// Routing: selected by ttnn::experimental::fft() in fft.cpp via
// single_pass_large_eligible(); dispatched as its own prim op (not a
// variant of FFTDeviceOperation, because FFTDeviceOperation asserts N≤1024).

#pragma once

#include <tuple>

#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "fft_device_operation_types.hpp"

namespace ttnn::experimental::prim {

struct SinglePassLargeStockhamFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const FFTParams& operation_attributes,
        const FFTTensorArgs& tensor_args,
        std::tuple<ttnn::Tensor, ttnn::Tensor>& tensor_return_value);
};

}  // namespace ttnn::experimental::prim
