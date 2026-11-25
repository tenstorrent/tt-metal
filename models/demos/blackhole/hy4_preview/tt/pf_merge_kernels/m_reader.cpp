// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// hy4opt: fused sparse-attention column-merge scale, reader (core r = token tile-row r). Reads the constant tiles (SL: 2 fp32 tiles
// [sink logit of heads 0..31 / 32..63, replicated over rows] -> cb_sl; OH: 8 fp32 tiles one-hot of this device's column -> cb_oh) and the
// gathered stats of tile-row r: sg [8,1,n,128] bf16 TILE (page = s * (TR * 4) + r * 4 + j, j = 0,1 raw max of heads c*32.., j = 2,3 sums)
// -> cb_m pages [c * 8 + s], cb_l pages [c * 8 + s]. CT: 0 cb_m, 1 cb_l, 2 cb_sl, 3 cb_oh, 4 TR, accessors sg, sl, oh. Common: addrs. RT: r.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_m = get_compile_time_arg_val(0);
    constexpr uint32_t cb_l = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sl = get_compile_time_arg_val(2);
    constexpr uint32_t cb_oh = get_compile_time_arg_val(3);
    constexpr uint32_t TR = get_compile_time_arg_val(4);
    constexpr auto sg_args = TensorAccessorArgs<5>();
    constexpr auto sl_args = TensorAccessorArgs<sg_args.next_compile_time_args_offset()>();
    constexpr auto oh_args = TensorAccessorArgs<sl_args.next_compile_time_args_offset()>();
    const uint32_t r = get_arg_val<uint32_t>(0);
    const auto sg_acc = TensorAccessor(sg_args, get_common_arg_val<uint32_t>(0), 2048);
    const auto sl_acc = TensorAccessor(sl_args, get_common_arg_val<uint32_t>(1), 4096);
    const auto oh_acc = TensorAccessor(oh_args, get_common_arg_val<uint32_t>(2), 4096);
    Noc noc;
    experimental::CB m(cb_m), l(cb_l), sl(cb_sl), oh(cb_oh);
    m.reserve_back(16);
    l.reserve_back(16);
    sl.reserve_back(2);
    oh.reserve_back(8);
    for (uint32_t t = 0; t < 2; ++t) {
        noc.async_read(sl_acc, sl, 4096, {.page_id = t, .offset_bytes = 0}, {.offset_bytes = t * 4096});
    }
    for (uint32_t s = 0; s < 8; ++s) {
        noc.async_read(oh_acc, oh, 4096, {.page_id = s, .offset_bytes = 0}, {.offset_bytes = s * 4096});
        for (uint32_t c = 0; c < 2; ++c) {
            noc.async_read(
                sg_acc, m, 2048, {.page_id = s * (TR * 4) + r * 4 + c, .offset_bytes = 0}, {.offset_bytes = (c * 8 + s) * 2048});
            noc.async_read(
                sg_acc, l, 2048, {.page_id = s * (TR * 4) + r * 4 + 2 + c, .offset_bytes = 0}, {.offset_bytes = (c * 8 + s) * 2048});
        }
    }
    noc.async_read_barrier();
    m.push_back(16);
    l.push_back(16);
    sl.push_back(2);
    oh.push_back(8);
}
