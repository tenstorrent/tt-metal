// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 compute kernel for tests/ttnn/unit_tests/kernel_lib/quasar/test_chain_skip_compute_quasar.py: one
// eltwise_chain call site per lifecycle, built with and without CKL_ELTWISE_CHAIN_SKIP_COMPUTE.
//
// Exactly one CASE_* define picks the call site:
//   CASE_STREAM    out = a * b, every buffer waited/popped and reserved/pushed per tile.
//   CASE_STAGED    out = a * b, inputs waited upfront and popped at the end, output reserved upfront and pushed
//                  at the end, in blocks of 4 tiles.
//   CASE_CALLER    out = a * b, one tile per call; the kernel waits, reserves, pops and pushes around the chain.
//   CASE_UNARY     out = exp(a).
//   CASE_DEST_ACC  out[r] = sum over c of a[r, c] + b[r, c], accumulated in DEST. Compile-time args whole_shape
//                  (one output tile for the whole grid) and caller_managed (the kernel reserves and pushes it).
//   CASE_L1_ACC    out = sum of the tiles of a, accumulated through the compute-owned ring acc in L1.
//   CASE_BRANCH    out = -(a * b) for mode 0, a + b otherwise: a runtime_if that holds caller-managed BinaryFpu
//                  readers, then a runtime_if with a DEST-only element.
//
// Runtime args: rows, cols (the iteration grid; rows is 1 except for CASE_DEST_ACC), and mode (CASE_BRANCH).

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"

using namespace compute_kernel_lib;

void kernel_main() {
    [[maybe_unused]] const uint32_t rows = get_arg(args::rows);
    const uint32_t cols = get_arg(args::cols);

#if defined(CASE_STREAM)
    DataflowBuffer a(dfb::in_a);
    DataflowBuffer b(dfb::in_b);
    DataflowBuffer out(dfb::out);
    compute_kernel_hw_startup(dfb::in_a, dfb::in_b, dfb::out);
    eltwise_chain(
        IterationShape::tiles(cols),
        BinaryFpu<BinaryFpuOp::Mul, input(dfb::in_a), input(dfb::in_b)>{a, b},
        PackTile<output(dfb::out)>{out});

#elif defined(CASE_STAGED)
    DataflowBuffer a(dfb::in_a);
    DataflowBuffer b(dfb::in_b);
    DataflowBuffer out(dfb::out);
    compute_kernel_hw_startup(dfb::in_a, dfb::in_b, dfb::out);
    eltwise_chain(
        IterationShape::tiles(cols).block_size(4),
        BinaryFpu<
            BinaryFpuOp::Mul,
            input(dfb::in_a, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
            input(dfb::in_b, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block)>{a, b},
        PackTile<output(dfb::out, ReservePolicy::Upfront, PushPolicy::AtEnd)>{out});

#elif defined(CASE_CALLER)
    DataflowBuffer a(dfb::in_a);
    DataflowBuffer b(dfb::in_b);
    DataflowBuffer out(dfb::out);
    compute_kernel_hw_startup(dfb::in_a, dfb::in_b, dfb::out);
    for (uint32_t i = 0; i < cols; ++i) {
        a.wait_front(1);
        b.wait_front(1);
        out.reserve_back(1);
        eltwise_chain(
            IterationShape::one_tile(),
            BinaryFpu<
                BinaryFpuOp::Mul,
                input(dfb::in_a, WaitPolicy::None, PopPolicy::None),
                input(dfb::in_b, WaitPolicy::None, PopPolicy::None)>{a, b},
            PackTile<output(dfb::out, ReservePolicy::None, PushPolicy::None)>{out});
        a.pop_front(1);
        b.pop_front(1);
        out.push_back(1);
    }

#elif defined(CASE_UNARY)
    DataflowBuffer a(dfb::in_a);
    DataflowBuffer out(dfb::out);
    compute_kernel_hw_startup(dfb::in_a, dfb::out);
    eltwise_chain(IterationShape::tiles(cols), CopyTile<input(dfb::in_a)>{a}, Exp<>{}, PackTile<output(dfb::out)>{out});

#elif defined(CASE_DEST_ACC)
    constexpr bool whole_shape = get_arg(args::whole_shape) != 0;
    constexpr bool caller_managed = get_arg(args::caller_managed) != 0;
    constexpr DestAccumulation mode = whole_shape ? DestAccumulation::WholeShape : DestAccumulation::PerRow;
    DataflowBuffer a(dfb::in_a);
    DataflowBuffer b(dfb::in_b);
    DataflowBuffer out(dfb::out);
    compute_kernel_hw_startup(dfb::in_a, dfb::in_b, dfb::out);
    using Accumulate = BinaryFpu<
        BinaryFpuOp::Add,
        input(dfb::in_a, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
        input(dfb::in_b, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
        Dst::D0,
        mode>;
    constexpr ReservePolicy reserve =
        caller_managed ? ReservePolicy::None : (whole_shape ? ReservePolicy::OneUpfront : ReservePolicy::PerOuter);
    constexpr PushPolicy push =
        caller_managed ? PushPolicy::None : (whole_shape ? PushPolicy::OneAtEnd : PushPolicy::PerOuter);
    using Pack = PackTile<output(dfb::out, reserve, push, DataFormatReconfig::Enabled, TileAddressing::Direct, mode)>;
    const uint32_t output_tiles = whole_shape ? 1 : rows;
    if constexpr (caller_managed) {
        out.reserve_back(output_tiles);
    }
    eltwise_chain(IterationShape::grid(rows, cols), Accumulate{a, b}, Pack{out});
    if constexpr (caller_managed) {
        out.push_back(output_tiles);
    }

#elif defined(CASE_L1_ACC)
    DataflowBuffer a(dfb::in_a);
    DataflowBuffer acc(dfb::acc);
    DataflowBuffer out(dfb::out);
    compute_kernel_hw_startup(dfb::in_a, dfb::acc);
    eltwise_chain(
        IterationShape::tiles(cols),
        CopyTile<input(dfb::in_a, WaitPolicy::PerTile, PopPolicy::PerTile, DataFormatReconfig::Disabled)>{a},
        PackTile<output(
            dfb::acc,
            ReservePolicy::OneUpfront,
            PushPolicy::OneAtEnd,
            DataFormatReconfig::Disabled,
            TileAddressing::Direct,
            DestAccumulation::Disabled,
            L1Accumulation::Enabled)>{acc});
    eltwise_chain(IterationShape::one_tile(), CopyTile<input(dfb::acc)>{acc}, PackTile<output(dfb::out)>{out});

#elif defined(CASE_BRANCH)
    const uint32_t mode = get_arg(args::mode);
    DataflowBuffer a(dfb::in_a);
    DataflowBuffer b(dfb::in_b);
    DataflowBuffer out(dfb::out);
    compute_kernel_hw_startup(dfb::in_a, dfb::in_b, dfb::out);
    constexpr auto held_a = input(dfb::in_a, WaitPolicy::None, PopPolicy::None);
    constexpr auto held_b = input(dfb::in_b, WaitPolicy::None, PopPolicy::None);
    for (uint32_t i = 0; i < cols; ++i) {
        a.wait_front(1);
        b.wait_front(1);
        eltwise_chain(
            IterationShape::one_tile(),
            runtime_if(mode == 0, BinaryFpu<BinaryFpuOp::Mul, held_a, held_b>{a, b})
                .otherwise(BinaryFpu<BinaryFpuOp::Add, held_a, held_b>{a, b}),
            runtime_if(mode == 0, Negative<Dst::D0>{}),
            PackTile<output(dfb::out)>{out});
        a.pop_front(1);
        b.pop_front(1);
    }

#else
#error "skip_compute.cpp: define one CASE_*"
#endif
}
