// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t count = get_arg(args::count);
    constexpr bool write = get_arg(args::write_update);
    constexpr bool extra = get_arg(args::extra_read);
    constexpr uint32_t streams = 3;
    constexpr uint32_t inputs = streams + write;
    constexpr uint32_t outputs = (write ? streams : 1) + extra;
    constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
    const auto coeff = get_arg(args::coefficients);
    DataflowBuffer src(dfb::src);
    DataflowBuffer dst(dfb::dst);
    compute_kernel_hw_startup(dfb::src, dfb::dst);
    copy_init(dfb::src);
    binop_with_scalar_tile_init();
    add_binary_tile_init();
    typecast_tile_init<f32, bf16>();
    if constexpr (write && extra) {
        copy_dest_values_init();
    }

    for (uint32_t i = 0; i < count; ++i) {
        src.wait_front(inputs);
        tile_regs_acquire();
        if constexpr (write) {
            // Keep the two FP32 products separate until the add. Contracting them changes BF16 ties.
            for (uint32_t s = 0; s < streams; ++s) {
                copy_tile(dfb::src, s, s);
                mul_unary_tile(s, coeff[s]);
            }
            for (uint32_t s = 0; s < streams; ++s) {
                copy_tile(dfb::src, streams, streams);
                mul_unary_tile(streams, coeff[streams + s]);
                add_binary_tile(s, streams, s);
                typecast_tile<f32, bf16>(s);
            }
        }
        // A dual read reuses the source tiles. A fused read consumes the three rounded writer results.
        for (uint32_t out = write ? streams : 0; out < outputs; ++out) {
            const uint32_t base = (write ? 2 : out) * streams;
            for (uint32_t s = 0; s < streams; ++s) {
                if constexpr (write) {
                    copy_dest_values<DataFormat::Float32>(s, out + s);
                } else {
                    copy_tile(dfb::src, s, out + s);
                }
                mul_unary_tile(out + s, coeff[base + s]);
            }
            add_binary_tile(out, out + 1, out);
            add_binary_tile(out, out + 2, out);
            typecast_tile<f32, bf16>(out);
        }
        tile_regs_commit();
        src.pop_front(inputs);
        dst.reserve_back(outputs);
        tile_regs_wait();
        for (uint32_t s = 0; s < outputs; ++s) {
            pack_tile(s, dfb::dst, s);
        }
        tile_regs_release();
        dst.push_back(outputs);
    }
}
