// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter compute. Two roles, picked by the MRS_PORT define:
//
// Matmul core (col_chunk): `steps` pieces in transport order, each computed column by column: nw passes of
//   (1 x Kt) x (Kt x 1) through compute_kernel_lib::matmul_block with the whole K in one block (one fp32 DEST tile, no
//   spill). A for the step (Kt tiles) stays fronted for the nw passes and is popped after the last (cb_act holds three
//   steps). W is resident (cb_wgt, never popped; in1 NoWaitNoPop): column 0 first (K rows adjacent), then columns
//   1..nw-1 by K row; In1BaseOffsetFn / in1 row stride pick a column. Step 0 (W still arriving): column 0 as soon as
//   its W block is in, then columns 1..nw-1 as one K-blocked (1 x Kt) x (Kt x (nw - 1)) pass that follows the W blocks
//   (fp32 spill via cb_acc, A popped per K block). Each column packs one bf16 tile (steps 0..steps-2): step 0's
//   column 0 into cb_part0 (pushed by the writer, BRISC), every later column into cb_part (pushed by the reader,
//   NCRISC, once W is resident), so column 0 of a piece reaches the transport before the piece is complete.
//   Steps 1..: column 0 (1 x 1), then columns 1..nw-1 in one (1 x (nw - 1)) pass: two chunks per
//   step (piece layout [column 0 of every feeder | columns 1.. feeder-major]).
//   Own block (last step): the columns pack fp32 into cb_acc, then the core adds its nw tiles of the landed
//   (G-1)-chip sum (cb_landed) in fp32 DEST and packs bf16 into cb_out (written to the outputs by the writer).
//
// Port core: the fp32 add of the landed upstream sum and this chip's partial (compute_kernel_lib::add, bf16 in, fp32
//   DEST, bf16 out) for every relayed step into cb_sum (sent on). The own block's add runs on the matmul cores.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/mrs_common.hpp"
#ifdef MRS_PORT
#include "api/compute/eltwise_binary.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#else
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#endif

namespace ckl = compute_kernel_lib;

#ifdef MRS_PORT
void kernel_main() {
    constexpr uint32_t cb_land = get_compile_time_arg_val(0);
    constexpr uint32_t cb_local = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(2);
    constexpr uint32_t steps = get_compile_time_arg_val(3);
    const uint32_t T = get_arg_val<uint32_t>(0);
    const uint32_t pad = get_arg_val<uint32_t>(1);  // pages that round each relayed piece up to whole packets

    compute_kernel_hw_startup(cb_land, cb_local, cb_sum);
    DataflowBuffer land(cb_land), local(cb_local), sum(cb_sum);
    const auto shape = ckl::IterationShape::tiles(T);
#ifdef MRS_ABL_NO_ADD
    // Ablation: the add's CB handshakes only (unpack waits / pops, pack reserves / pushes), no math.
    auto stub_add = [&](uint32_t out) {
        for (uint32_t i = 0; i < T; ++i) {
            cb_wait_front(cb_land, 1);
            cb_wait_front(cb_local, 1);
            cb_reserve_back(out, 1);
            cb_push_back(out, 1);
            cb_pop_front(cb_land, 1);
            cb_pop_front(cb_local, 1);
        }
    };
#endif
    for (uint32_t t = 1; t + 1 < steps; ++t) {
        MaybeDeviceZoneScope("port-add-relay");
#ifdef MRS_ABL_NO_ADD
        stub_add(cb_sum);
#else
        ckl::add<ckl::input(cb_land), ckl::input(cb_local), ckl::output(cb_sum)>(shape, land, local, sum);
#endif
        // The sender waits for and pops whole packets, so a packet never straddles the end of cb_sum
        // (cb_pop_front only wraps on an exact hit): pad the piece to whole packets (never sent).
        if (pad > 0) {
            cb_reserve_back(cb_sum, pad);
            cb_push_back(cb_sum, pad);
        }
    }
}
#else
namespace {
constexpr uint32_t cb_act = get_compile_time_arg_val(0);
constexpr uint32_t cb_wgt = get_compile_time_arg_val(1);
constexpr uint32_t cb_acc = get_compile_time_arg_val(2);
constexpr uint32_t cb_part = get_compile_time_arg_val(3);
constexpr uint32_t kb = get_compile_time_arg_val(4);
constexpr uint32_t nkb = get_compile_time_arg_val(5);
constexpr uint32_t nw = get_compile_time_arg_val(6);
constexpr uint32_t steps = get_compile_time_arg_val(7);
constexpr uint32_t cb_landed = get_compile_time_arg_val(8);  // own block: this core's tiles of the landed sum (bf16)
constexpr uint32_t cb_out = get_compile_time_arg_val(9);     // own block: landed + partial (bf16), written out
constexpr uint32_t cb_part0 = get_compile_time_arg_val(10);  // step 0's column 0 (pushed by BRISC on NoC1)
constexpr uint32_t Kt = kb * nkb;

// col_chunk W layout in cb_wgt: [column 0: Kt tiles, K rows adjacent | columns 1..nw-1: Kt rows of (nw - 1) tiles].
// Column j of K row k sits at col_base(j) + k col_stride(j).
constexpr uint32_t rest_w = nw - 1;
ALWI constexpr uint32_t col_base(uint32_t j) { return j == 0 ? 0 : Kt + (j - 1); }
ALWI constexpr uint32_t col_stride(uint32_t j) { return j == 0 ? 1 : rest_w; }

// W arrives with the first step: column 0 as one block, then columns 1.. kb K rows at a time.
struct WaitColumn0 {
    bool first_step;
    ALWI void operator()(uint32_t, uint32_t, bool) const {
        if (first_step) {
            cb_wait_front(cb_wgt, Kt);
        }
    }
};
struct WaitRestBlock {
    ALWI void operator()(uint32_t block, uint32_t, bool) const { cb_wait_front(cb_wgt, Kt + (block + 1) * kb * rest_w); }
};

struct ColumnOffset {
    uint32_t j;
    ALWI uint32_t operator()(uint32_t) const { return col_base(j); }
};
struct RestBlockOffset {
    ALWI uint32_t operator()(uint32_t block) const { return Kt + block * kb * rest_w; }
};

// One output column of one step: (1 x Kt) x (Kt x 1), the whole K in one block (one DEST tile, no spill). A (Kt
// tiles, the whole step) stays fronted for the step's columns (in0_policy Retain) or is popped (last column).
template <ckl::LastBlockTarget target, ckl::InputPolicy in0_policy, typename PreFn>
ALWI void mm_col(CircularBuffer& act, CircularBuffer& wgt, CircularBuffer& out, CircularBuffer& interm, uint32_t j,
                 PreFn pre) {
    ckl::matmul_block<
            false,
            false,
            target,
            ckl::OutputCBLayout::SubblockMajor,
            ckl::matmul_config::InitMode::Short,
            in0_policy,
            ckl::InputPolicy::NoWaitNoPop,
            ckl::NoPostCompute,
            PreFn,
            ckl::NoPostKBlock,
            0,
            ckl::NoKBlockInnerDimFn,
            ckl::NoIn0Source,
            ColumnOffset>(
            act,
            wgt,
            out,
            interm,
            ckl::MatmulBlockShape::of(1, 1, 1, 1, Kt, 1),
            {},
            pre,
            col_stride(j),
            0,
            {},
            {},
            {},
            ColumnOffset{j});
}

struct RestOffset {
    ALWI uint32_t operator()(uint32_t) const { return Kt; }
};

// Steps 1..: two chunks, each packed (and pushed to the port by the writer) on its own: column 0 (1 x 1, A kept), then
// columns 1..nw-1 as one (1 x Kt) x (Kt x (nw - 1)) pass (whole K in one block, in0 reused across the columns, A popped).
template <ckl::LastBlockTarget target>
ALWI void mm_step_cols(CircularBuffer& act, CircularBuffer& wgt, CircularBuffer& out, CircularBuffer& interm) {
    MaybeDeviceZoneScope("mm-step");
    {
        MaybeDeviceZoneScope("mm-col0");
        mm_col<target, ckl::InputPolicy::WaitAndRetainOnLastBlock>(act, wgt, out, interm, 0, ckl::NoPreKBlock{});
    }
    ckl::matmul_block<
            false,
            false,
            target,
            ckl::OutputCBLayout::SubblockMajor,
            ckl::matmul_config::InitMode::Short,
            ckl::InputPolicy::WaitAndPopPerKBlock,
            ckl::InputPolicy::NoWaitNoPop,
            ckl::NoPostCompute,
            ckl::NoPreKBlock,
            ckl::NoPostKBlock,
            0,
            ckl::NoKBlockInnerDimFn,
            ckl::NoIn0Source,
            RestOffset>(
            act,
            wgt,
            out,
            interm,
            ckl::MatmulBlockShape::of(1, 1, 1, rest_w, Kt, 1),
            {},
            {},
            rest_w,
            0,
            {},
            {},
            {},
            RestOffset{});
}

// Step 0 (W still arriving): column 0 alone as soon as W column 0 is in (A kept), then columns 1..nw-1 as one
// (1 x Kt) x (Kt x (nw - 1)) K-blocked pass that follows the W blocks (A popped per K block, fp32 spill via cb_acc).
ALWI void mm_step0(CircularBuffer& act, CircularBuffer& wgt, CircularBuffer& out, CircularBuffer& out0,
                   CircularBuffer& acc) {
    MaybeDeviceZoneScope("mm-step");
    {
        MaybeDeviceZoneScope("mm-col0");
        mm_col<ckl::LastBlockTarget::Out, ckl::InputPolicy::WaitAndRetainOnLastBlock>(act, wgt, out0, out0, 0,
                                                                                      WaitColumn0{true});
    }
    ckl::matmul_block<
            false,
            false,
            ckl::LastBlockTarget::Out,
            ckl::OutputCBLayout::SubblockMajor,
            ckl::matmul_config::InitMode::Short,
            ckl::InputPolicy::WaitAndPopPerKBlock,
            ckl::InputPolicy::NoWaitNoPop,
            ckl::NoPostCompute,
            WaitRestBlock,
            ckl::NoPostKBlock,
            0,
            ckl::NoKBlockInnerDimFn,
            ckl::NoIn0Source,
            RestBlockOffset>(
            act,
            wgt,
            out,
            acc,
            ckl::MatmulBlockShape::of(1, 1, 1, rest_w, kb, nkb),
            {},
            WaitRestBlock{},
            rest_w,
            0,
            {},
            {},
            {},
            RestBlockOffset{});
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_wgt, cb_part);
    CircularBuffer act(cb_act), wgt(cb_wgt), acc(cb_acc), part(cb_part), part0(cb_part0);
    static_assert(steps >= 2, "col_chunk: step 0 is a pushed step");
    mm_step0(act, wgt, part, part0, acc);
    for (uint32_t t = 1; t + 1 < steps; ++t) {
        // Out target with a single K block: no spill; the interm placeholder is the output itself (same format).
        mm_step_cols<ckl::LastBlockTarget::Out>(act, wgt, part, part);
    }
    // Own block: the core finishes its tiles of the reduce-scatter itself (no push, no port add).
    // The partial stays fp32 (cb_acc, one tile per column): the final add sums fp32 + the bf16 landed tiles.
    constexpr uint32_t cb_own = cb_acc;
    mm_step_cols<ckl::LastBlockTarget::Interm>(act, wgt, part, acc);
    {
        MaybeDeviceZoneScope("mm-final-add");
        DataflowBuffer landed_b(cb_landed), own_b(cb_own), out_b(cb_out);
        ckl::add<ckl::input(cb_landed), ckl::input(cb_own), ckl::output(cb_out)>(
            ckl::IterationShape::tiles(nw), landed_b, own_b, out_b);
    }
}
#endif
