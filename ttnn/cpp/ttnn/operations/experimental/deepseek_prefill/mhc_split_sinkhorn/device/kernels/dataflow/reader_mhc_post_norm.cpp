// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "../mhc_post_norm.hpp"

void kernel_main() {
    using namespace mhcn;
    constexpr uint32_t cols = get_compile_time_arg_val(0);
    constexpr auto fp = TensorAccessorArgs<2>();
    constexpr auto bf = TensorAccessorArgs<fp.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(fp, get_arg_val<uint32_t>(0));
    const auto h = TensorAccessor(bf, get_arg_val<uint32_t>(1));
    const auto fn = TensorAccessor(fp, get_arg_val<uint32_t>(4));
    const auto scale = TensorAccessor(bf, get_arg_val<uint32_t>(5));
    const uint32_t row = get_arg_val<uint32_t>(6);
    const uint32_t start = get_arg_val<uint32_t>(7) * block_width;
    const uint32_t count = get_arg_val<uint32_t>(8);
    constexpr bool engram = get_named_compile_time_arg_val("engram");
    constexpr uint32_t raw_tiles = engram ? 2 : 3;
    // Read [post, comb, pre] or just [gate, pre]. The optional comb is the last argument.
    constexpr uint32_t args[] = {2, engram ? 3u : 9u, 3};
    cb_reserve_back(raw, raw_tiles);
    for (uint32_t i = 0; i < raw_tiles; ++i) {
        const auto tensor = TensorAccessor(fp, get_arg_val<uint32_t>(args[i]));
        noc_async_read(tensor.get_noc_addr(row), get_write_ptr(raw) + 4096 * i, 4096);
    }
    noc_async_read_barrier();
    cb_push_back(raw, raw_tiles);

    // One block fits in each FIFO. Issue independent reads for every stream.
    // Engram stores the shared value after four keys in each projected row.
    const uint32_t value_row = engram ? row * (n + 1) + n : row;
    cb_reserve_back(streams, n * count);
    cb_reserve_back(sublayer, count);
    for (uint32_t c = 0; c < count; ++c) {
        noc_async_read(h.get_noc_addr(value_row * cols + start + c), get_write_ptr(sublayer) + 2048 * c, 2048);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read(
                x.get_noc_addr((row * n + i) * cols + start + c), get_write_ptr(streams) + 4096 * (n * c + i), 4096);
        }
    }
    noc_async_read_barrier();
    cb_push_back(streams, n * count);
    cb_push_back(sublayer, count);
    cb_reserve_back(weight, n * count);
    for (uint32_t c = 0; c < count; ++c) {
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read(fn.get_noc_addr(i * cols + start + c), get_write_ptr(weight) + 4096 * (n * c + i), 4096);
        }
    }
    noc_async_read_barrier();
    cb_push_back(weight, n * count);

    // Gather just the two faces of the BF16 vector's first row. Expand
    // their four parity groups into SFPU vectors, one slot per (column, group).
    cb_reserve_back(gamma_raw, 1);
    const uint32_t scratch = get_write_ptr(gamma_raw);
    for (uint32_t c = 0; c < count; ++c) {
        for (uint32_t face = 0; face < 2; ++face) {
            noc_async_read(scale.get_noc_addr(start + c, 512 * face), scratch + 128 * c + 64 * face, 32);
        }
    }
    noc_async_read_barrier();
    cb_reserve_back(norm_scale, 1);
    const auto* src = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scratch);
    auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(norm_scale));
    for (uint32_t c = 0; c < count; ++c) {
        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t v = 4 * c + g;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint32_t idx = (v / 8) * 256 + (4 * ((v % 8) / 2) + lane / 8) * 16 + 2 * (lane % 8) + v % 2;
                dst[idx] = uint32_t(src[64 * c + 32 * (g / 2) + 2 * (lane % 8) + g % 2]) << 16;
            }
        }
    }
    cb_push_back(norm_scale, 1);
}
