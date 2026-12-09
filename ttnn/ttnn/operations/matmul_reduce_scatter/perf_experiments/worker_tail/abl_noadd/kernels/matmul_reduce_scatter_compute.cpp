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
    for (uint32_t k = 0; k < npieces; ++k) {
        matmul_block<false, l1_acc, LastBlockTarget::Out, OutputCBLayout::TileRowMajor>(act, w, out, interm, shape);
    }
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
        DeviceZoneScopedN("tz-add-item");
        for (uint32_t j = 0; j < npk; ++j) {
            if (mode == 0) {
                copy<input(cb_own), output(cb_send)>(shape, own, send);
            } else if (mode == 1 && MRS_ROLE == 2) {
                copy<input(cb_own), output(cb_send)>(shape, own, send);
                cb_wait_front(cb_a, PK);
                cb_pop_front(cb_a, PK);
            } else if (mode == 1) {
                add<input(cb_own), input(cb_a), output(cb_send)>(shape, own, arr_a, send);
            } else if (mode == 2 && MRS_ROLE == 2) {
                copy<input(cb_own), output(cb_send)>(shape, own, send);
                cb_wait_front(cb_b, PK);
                cb_pop_front(cb_b, PK);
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
