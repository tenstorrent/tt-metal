// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core compute (TRISCs). fp32 DEST, half sync (a 1 x NW subblock, NW <= 4).
//
// Per step t (transport order, G steps): one compute_kernel_lib::matmul_block call over the whole K of this core's
// 1 x NW output tiles, K-blocks of kb tiles accumulated by the packer into the fp32 cb_interm (packer L1 acc); the
// last K-block reloads that sum into DEST, finishes its matmul and then, for t >= 1, adds the arrival (the partial
// sum of the same tiles from the upstream chip, bf16) in fp32 DEST before the bf16 pack: DEST += arrival + 0, an FPU
// add accumulated onto DEST (acc_to_dest) against a zero tile, so the partial never leaves fp32 for the add. The
// result goes to cb_stage (t < G-1: the port forwards it) or cb_out (t = G-1: this chip's own block).
//
// W is resident in cb_w (pushed once by the writer, never popped): in1 is NoWaitNoPop with a per-K-block offset,
// and the pre-K-block hook waits until the writer has landed the K-blocks the matmul is about to read (step 0
// streams W at DRAM pace; later steps find it all there).
//
// The arrival add runs in the helper's PostComputeFn (matmul_block_helpers.hpp, PostComputeFn: "per-subblock hook
// on the MATH thread, last K-block, before pack"): the partial sits in DEST there, and the eltwise binary helper
// (kernel_lib/eltwise) works CB -> CB, which would pack the fp32 partial and read it back every step.

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/cb_api.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "mrs_zones.hpp"

using namespace compute_kernel_lib;

namespace {

// Pre-K-block hook: wait until the resident W holds the K-blocks up to and including this one.
struct WaitWeights {
    uint32_t cb;
    uint32_t tiles_per_k_block;
    ALWI void operator()(uint32_t block, uint32_t, bool) const { cb_wait_front(cb, (block + 1) * tiles_per_k_block); }
};

// in1 base offset: K-block `block` of the resident W ([k][NW] tiles from the CB base).
struct WeightsOffset {
    uint32_t tiles_per_k_block;
    ALWI uint32_t operator()(uint32_t block) const { return block * tiles_per_k_block; }
};

// Post-compute hook (last K-block, DEST holds the step's fp32 partial): DEST[j] += arrival[j] + 0.
struct AddArrival {
    bool enabled;
    uint32_t cb_arrival;
    uint32_t cb_zero;
    uint32_t slot_tiles;
    ALWI void operator()(uint32_t num_tiles) const {
        if (!enabled) {
            return;
        }
        cb_wait_front(cb_arrival, slot_tiles);
        reconfig_data_format(cb_arrival, cb_zero);  // srcA = arrival (bf16), srcB = zero (bf16)
        add_init(cb_arrival, cb_zero, true /* acc_to_dest */);
        for (uint32_t j = 0; j < num_tiles; ++j) {
            add_tiles(cb_arrival, cb_zero, j, 0, j);
        }
        cb_pop_front(cb_arrival, slot_tiles);
    }
};

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_interm = get_compile_time_arg_val(2);
    constexpr uint32_t cb_zero = get_compile_time_arg_val(3);
    constexpr uint32_t cb_arrival = get_compile_time_arg_val(4);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(5);
    constexpr uint32_t cb_out = get_compile_time_arg_val(6);
    constexpr uint32_t kb = get_compile_time_arg_val(7);
    constexpr uint32_t nkb = get_compile_time_arg_val(8);
    constexpr uint32_t NW = get_compile_time_arg_val(9);
    constexpr uint32_t steps = get_compile_time_arg_val(10);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_w, cb_stage);
    cb_wait_front(cb_zero, 1);  // the writer's zero tile; never popped

    CircularBuffer act_buf(cb_act), w_buf(cb_w), interm_buf(cb_interm), stage_buf(cb_stage), out_buf(cb_out);
    const auto shape = MatmulBlockShape::of(1, 1, 1, NW, kb, nkb);
    const WaitWeights wait_w{cb_w, kb * NW};
    const WeightsOffset w_offset{kb * NW};

    auto step = [&](uint32_t t) {
        const AddArrival add{t > 0, cb_arrival, cb_zero, NW};
        CircularBuffer& target = (t + 1 < steps) ? stage_buf : out_buf;
        matmul_block<
            false,                                // transpose
            true,                                 // packer_l1_acc: fp32 K-accumulation in cb_interm
            LastBlockTarget::Out,                 // last K-block: reload, finish, add arrival, pack bf16
            OutputCBLayout::SubblockMajor,        // one 1 x NW subblock
            matmul_config::InitMode::Short,       // re-init after the previous step's arrival add
            InputPolicy::WaitAndPopPerKBlock,     // A streams
            InputPolicy::NoWaitNoPop>(            // W resident (waited by WaitWeights)
            act_buf,
            w_buf,
            target,
            interm_buf,
            shape,
            add,
            wait_w,
            NW,
            0,
            NoPostKBlock{},
            NoKBlockInnerDimFn{},
            NoIn0Source{},
            w_offset);
    };
    {
        MaybeDeviceZoneScope("mrs_mm_first");  // step 0: paced by the weight feed
        step(0);
    }
    {
        MaybeDeviceZoneScope("mrs_mm_rest");  // steps 1 .. G-1: W resident, each ends on its arrival
        for (uint32_t t = 1; t < steps; ++t) {
            step(t);
        }
    }
}
