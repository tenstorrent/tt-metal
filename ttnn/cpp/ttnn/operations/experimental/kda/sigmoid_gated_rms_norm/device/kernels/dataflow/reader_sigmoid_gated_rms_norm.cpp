// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/tile_constants.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

template <
    uint32_t Vt,
    uint32_t H,
    uint32_t Mt,
    uint32_t epsilon_bits,
    uint32_t gate_row_tiles,
    uint32_t gate_offset_tiles,
    uint32_t per_head>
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
    auto read_row = [&](const auto& src, auto& dst, uint32_t first) {
        dst.reserve_back(Vt);
        const uint32_t bytes = dst.get_entry_size();
        for (uint32_t vt = 0; vt < Vt; ++vt) {
            noc.async_read(src, dst, bytes, {.page_id = first + vt}, {.offset_bytes = vt * bytes});
        }
    };
    for (uint32_t i = 0; i < wi_count; ++i) {
        const uint32_t wi = wi_start + i;
        const uint32_t bh = wi / Mt;
        const uint32_t mt = wi % Mt;
        const uint32_t b = bh / H;
        const uint32_t h = bh % H;
        // The worker may start mid-head. Reuse its weight until crossing a head boundary.
        const bool load_weight = i == 0 || (per_head && mt == 0);
        if (load_weight) {
            read_row(w_acc, weight, per_head ? h * Vt : 0);
        }
        read_row(x_acc, x, wi * Vt);
        read_row(g_acc, gate, (b * Mt + mt) * gate_row_tiles + gate_offset_tiles + h * Vt);
        noc.async_read_barrier();
        if (load_weight) {
            weight.push_back(Vt);
        }
        x.push_back(Vt);
        gate.push_back(Vt);
    }
}
