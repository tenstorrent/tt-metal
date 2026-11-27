// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// qr injector: reads each Rb x kb_q K-block of qr once and multicasts it to the Q rectangle (multicast_blocks).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "indexer_fused_injector.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_qr_block = get_compile_time_arg_val(0);
    constexpr uint32_t Rb = get_compile_time_arg_val(1);
    constexpr uint32_t kb_q = get_compile_time_arg_val(2);
    constexpr uint32_t Kt_q = get_compile_time_arg_val(3);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t depth = get_compile_time_arg_val(5);
    constexpr auto qr_args = TensorAccessorArgs<6>();
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("qr_ct_offset"), get_named_compile_time_arg_val("qr_rt_offset")>();
    constexpr uint32_t block_tiles = Rb * kb_q;
    constexpr uint32_t num_k_blocks = Kt_q / kb_q;

    const uint32_t qr_addr = get_common_arg_val<uint32_t>(0);
    const auto qr = TensorAccessor(qr_args, qr_addr, tile_bytes);

    Noc noc;
    auto pipe = mc.sender(noc);
    DeviceZoneScopedN("qr_inj");
    multicast_blocks(
        cb_qr_block, depth, block_tiles, block_tiles * tile_bytes, num_k_blocks, pipe, [&](uint32_t kb, uint32_t dst) {
            for (uint32_t i = 0; i < Rb; ++i) {
                for (uint32_t kk = 0; kk < kb_q; ++kk) {
                    noc_async_read_tile(i * Kt_q + kb * kb_q + kk, qr, dst + (i * kb_q + kk) * tile_bytes);
                }
            }
        });
}
