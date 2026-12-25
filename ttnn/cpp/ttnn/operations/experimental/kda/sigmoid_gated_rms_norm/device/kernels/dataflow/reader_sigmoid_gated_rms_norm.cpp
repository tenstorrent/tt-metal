// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"

template <
    uint32_t Vt,
    uint32_t H,
    uint32_t Mt,
    uint32_t epsilon_bits,
    uint32_t gate_row_tiles,
    uint32_t gate_offset_tiles,
    uint32_t per_head,
    uint32_t stride,
    uint32_t offset>
TT_KERNEL void reader(uint32_t wi_start, uint32_t wi_count) {
    const auto x_acc = TensorAccessor(tensor::input);
    const auto g_acc = TensorAccessor(tensor::gate);
    const auto w_acc = TensorAccessor(tensor::weight);
    DataflowBuffer x(dfb::x);
    DataflowBuffer gate(dfb::gate);
    DataflowBuffer weight(dfb::weight);
    DataflowBuffer epsilon(dfb::epsilon);
    Noc noc;

    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        dfb::scaler,
        ckernel::PoolType::AVG,
        ckernel::ReduceDim::REDUCE_ROW,
        Vt * tt::constants::TILE_WIDTH>();
    generate_bcast_col_scalar(epsilon, epsilon_bits);

    auto load_weight = [&](uint32_t head) {
        weight.reserve_back(Vt);
        for (uint32_t vt = 0; vt < Vt; vt++) {
            noc.async_read(
                w_acc,
                weight,
                weight.get_entry_size(),
                {.page_id = head * Vt + vt},
                {.offset_bytes = vt * weight.get_entry_size()});
        }
        noc.async_read_barrier();
        weight.push_back(Vt);
    };
    if constexpr (!per_head) {
        load_weight(0);
    }

    for (uint32_t i = 0; i < wi_count; i++) {
        const uint32_t wi = wi_start + i;
        const uint32_t bh = wi / Mt;
        const uint32_t mt = wi % Mt;
        const uint32_t b = bh / H;
        const uint32_t h = bh % H;
        if constexpr (per_head) {
            load_weight(h);
        }
        const uint32_t x_base = wi * Vt * stride;
        const uint32_t gate_base = (b * Mt + mt) * gate_row_tiles + gate_offset_tiles + h * Vt;
        x.reserve_back(Vt);
        gate.reserve_back(Vt);
        for (uint32_t vt = 0; vt < Vt; vt++) {
            if constexpr (stride == 1) {
                noc.async_read(
                    x_acc, x, x.get_entry_size(), {.page_id = x_base + vt}, {.offset_bytes = vt * x.get_entry_size()});
            } else {
                // Select one scan update per token while reading face-major tiles.
                // A row of a face is 16 elements of either BF16 or FP32.
                const uint32_t row_bytes = x.get_entry_size() / 64;
                for (uint32_t row = 0; row < 32; ++row) {
                    const uint32_t src = row * stride + offset;
                    const uint32_t tile = x_base + (src / 32) * Vt + vt;
                    for (uint32_t face = 0; face < 2; ++face) {
                        const uint32_t from = ((src / 16 % 2) * 32 + face * 16 + src % 16) * row_bytes;
                        const uint32_t to = (vt * 64 + (row / 16) * 32 + face * 16 + row % 16) * row_bytes;
                        // DRAM reads on Blackhole require matching low six address bits.
                        // Stage misaligned BF16 rows in the still-empty gate buffer.
                        if ((from ^ to) & 32) {
                            noc.async_read(
                                x_acc,
                                gate,
                                row_bytes,
                                {.page_id = tile, .offset_bytes = from},
                                {.offset_bytes = to ^ 32});
                        } else {
                            noc.async_read(
                                x_acc, x, row_bytes, {.page_id = tile, .offset_bytes = from}, {.offset_bytes = to});
                        }
                    }
                }
            }
        }
        if constexpr (stride > 1) {
            if (x.get_entry_size() == 2048) {
                noc.async_read_barrier();
                const auto* stage = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(gate.get_write_ptr());
                auto* active = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.get_write_ptr());
                for (uint32_t row = 0; row < Vt * 64; ++row) {
                    if (((row * stride + offset) ^ row) & 1) {
#pragma GCC unroll 8
                        for (uint32_t j = 0; j < 8; ++j) {
                            active[row * 8 + j] = stage[(row ^ 1) * 8 + j];
                        }
                    }
                }
            }
        }
        for (uint32_t vt = 0; vt < Vt; vt++) {
            noc.async_read(
                g_acc,
                gate,
                gate.get_entry_size(),
                {.page_id = gate_base + vt},
                {.offset_bytes = vt * gate.get_entry_size()});
        }
        noc.async_read_barrier();
        x.push_back(Vt);
        gate.push_back(Vt);
    }
}
