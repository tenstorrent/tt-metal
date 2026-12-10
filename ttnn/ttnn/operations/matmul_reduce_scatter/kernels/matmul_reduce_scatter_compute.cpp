// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// matmul_reduce_scatter compute (TRISCs). Role by the MRS_ROLE define:
//   0 matmul core: per piece, compute_kernel_lib::matmul_block (TileRowMajor output, packer L1 accumulation in an fp32
//     interm across K-blocks, fp32 DEST) -> mt x nt bf16 tiles into the handoff CB.
//   1 / 2 worker: per packet of PK tiles: copy (chain start), own + arrival (relay / one-sided final) or own + East
//     arrival + West arrival (line final), all in fp32 DEST, packed bf16 (compute_kernel_lib add / copy /
//     eltwise_chain). Padding tiles of a short packet are processed and never sent.

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/debug/kernel_profiler.hpp"
#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif

#if MRS_ROLE == 0
#include "api/compute/matmul.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#ifdef MRS_L1ARR
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#endif

void kernel_main() {
    constexpr uint32_t cb_act = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w = get_compile_time_arg_val(2);
    constexpr uint32_t cb_interm = get_compile_time_arg_val(3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(4);
    constexpr uint32_t mt = get_compile_time_arg_val(5);
    constexpr uint32_t nt = get_compile_time_arg_val(6);
    constexpr uint32_t kb = get_compile_time_arg_val(7);
    constexpr uint32_t nkb = get_compile_time_arg_val(8);
    constexpr uint32_t sbh = get_compile_time_arg_val(9);
    constexpr uint32_t sbw = get_compile_time_arg_val(10);
    constexpr uint32_t npieces = get_compile_time_arg_val(11);
    constexpr bool l1_acc = nkb > 1;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_w, cb_out);
    CircularBuffer act(cb_act), w(cb_w), out(cb_out);
    CircularBuffer interm(l1_acc ? cb_interm : cb_out);
    using namespace compute_kernel_lib;
    const auto shape = MatmulBlockShape::of(mt / sbh, nt / sbw, sbh, sbw, kb, nkb);
    MaybeDeviceZoneScope("mm-matmul");
#ifdef MRS_L1ARR
    // L1 arrivals: a piece with an arrival (bit st of its common-arg mask: stream st landed in cb_arr[st], P tiles)
    // gets its matmul packed bf16 into cb_mm, then own + arrival(s) in fp32 DEST into the handoff (same precision as
    // the worker add it replaces). Both helpers reconfigure the data formats on every call.
    constexpr uint32_t cb_mm = get_compile_time_arg_val(12);
    constexpr uint32_t cb_a0 = get_compile_time_arg_val(13);
    constexpr uint32_t cb_a1 = get_compile_time_arg_val(14);
    constexpr uint32_t P = get_compile_time_arg_val(15);
    CircularBuffer mm(cb_mm);
    CircularBuffer interm_mm(l1_acc ? cb_interm : cb_mm);
    DataflowBuffer d_mm(cb_mm), d_a0(cb_a0), d_a1(cb_a1), d_out(cb_out);
    constexpr auto ashape = IterationShape::tiles(P).block_size(P);  // clamped to the DEST capacity
    for (uint32_t k = 0; k < npieces; ++k) {
        const uint32_t mask = get_common_arg_val<uint32_t>(k);
        if (mask == 0) {
            matmul_block<false, l1_acc, LastBlockTarget::Out, OutputCBLayout::TileRowMajor>(act, w, out, interm, shape);
            continue;
        }
        matmul_block<false, l1_acc, LastBlockTarget::Out, OutputCBLayout::TileRowMajor>(act, w, mm, interm_mm, shape);
        if (mask == 1) {
            add<input(cb_mm), input(cb_a0), output(cb_out)>(ashape, d_mm, d_a0, d_out);
        } else if (mask == 2) {
            add<input(cb_mm), input(cb_a1), output(cb_out)>(ashape, d_mm, d_a1, d_out);
        } else {
            eltwise_chain(
                ashape,
                BinaryFpu<BinaryFpuOp::Add, input(cb_mm), input(cb_a0)>{d_mm, d_a0},
                DestReuseBinary<BinaryFpuOp::Add, input(cb_a1), DestReuseType::DEST_TO_SRCA>{d_a1},
                PackTile<output(cb_out)>{d_out});
        }
    }
#else
    for (uint32_t k = 0; k < npieces; ++k) {
        matmul_block<false, l1_acc, LastBlockTarget::Out, OutputCBLayout::TileRowMajor>(act, w, out, interm, shape);
    }
#endif
}

#else
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

void kernel_main() {
    constexpr uint32_t cb_own = get_compile_time_arg_val(0);
    constexpr uint32_t cb_a = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b = get_compile_time_arg_val(2);
    constexpr uint32_t cb_send = get_compile_time_arg_val(3);
    constexpr uint32_t PK = get_compile_time_arg_val(4);
    const uint32_t n_items = get_arg_val<uint32_t>(0);
    if (n_items == 0) {
        return;
    }
    compute_kernel_hw_startup(cb_own, cb_a, cb_send);
    using namespace compute_kernel_lib;
    DataflowBuffer own(cb_own), arr_a(cb_a), arr_b(cb_b), send(cb_send);
    constexpr auto shape = IterationShape::tiles(PK).block_size(PK);  // clamped to the DEST capacity
    MaybeDeviceZoneScope("wk-add");
    for (uint32_t it = 0; it < n_items; ++it) {
        const uint32_t word = get_arg_val<uint32_t>(1 + it);
        const uint32_t mode = word & 3;
        const uint32_t n = word >> 4;
        const uint32_t npk = (n + PK - 1) / PK;
        for (uint32_t j = 0; j < npk; ++j) {
            if (mode == 0) {
                copy<input(cb_own), output(cb_send)>(shape, own, send);
            } else if (mode == 1) {
                add<input(cb_own), input(cb_a), output(cb_send)>(shape, own, arr_a, send);
            } else if (mode == 2) {
                add<input(cb_own), input(cb_b), output(cb_send)>(shape, own, arr_b, send);
            } else {
                eltwise_chain(
                    shape,
                    BinaryFpu<BinaryFpuOp::Add, input(cb_own), input(cb_a)>{own, arr_a},
                    DestReuseBinary<BinaryFpuOp::Add, input(cb_b), DestReuseType::DEST_TO_SRCA>{arr_b},
                    PackTile<output(cb_send)>{send});
            }
        }
    }
}
#endif
