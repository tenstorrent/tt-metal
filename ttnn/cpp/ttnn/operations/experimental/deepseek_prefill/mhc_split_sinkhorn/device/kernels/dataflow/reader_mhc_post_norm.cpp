// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc_semaphore.h"
#include "../mhc_post_norm.hpp"

void kernel_main() {
    using namespace mhcn;
    constexpr uint32_t cols = get_compile_time_arg_val(0);
    constexpr auto fp = TensorAccessorArgs<2>();
    constexpr auto bf = TensorAccessorArgs<fp.next_compile_time_args_offset()>();
    constexpr auto stream_args = TensorAccessorArgs<bf.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(stream_args, get_arg_val<uint32_t>(0));
    const auto h = TensorAccessor(bf, get_arg_val<uint32_t>(1));
    const auto fn = TensorAccessor(fp, get_arg_val<uint32_t>(4));
    constexpr auto gamma_args = TensorAccessorArgs<stream_args.next_compile_time_args_offset()>();
    const auto scale = TensorAccessor(gamma_args, get_arg_val<uint32_t>(5));
    constexpr bool fp32_gamma = get_named_compile_time_arg_val("bf16_streams");
    const uint32_t stream_bytes = get_tile_size(streams);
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
    const uint32_t x_base = get_write_ptr(streams);
    const uint32_t h_base = get_write_ptr(sublayer);
    // Prioritize the first two columns. The SFPU can mix each column as
    // soon as its four streams and sublayer tile are resident.
    auto issue = [&](uint32_t c) {
        noc_async_read_set_trid(1 + c);
        noc_async_read(h.get_noc_addr(value_row * cols + start + c), h_base + 2048 * c, 2048);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read(
                x.get_noc_addr((row * n + i) * cols + start + c), x_base + stream_bytes * (n * c + i), stream_bytes);
        }
    };
    constexpr uint32_t window = 2;
    for (uint32_t c = 0; c < window && c < count; ++c) {
        issue(c);
    }
    cb_reserve_back(weight, n * count);
    constexpr uint32_t weight_rows = get_named_compile_time_arg_val("weight_rows");
    constexpr uint32_t weight_tag = 1 + block_width;
    const uint32_t base = get_write_ptr(weight);
    noc_async_read_set_trid(weight_tag);
    for (uint32_t tile = row % weight_rows; tile < n * count; tile += weight_rows) {
        const uint32_t c = tile % count, i = tile / count;
        noc_async_read(fn.get_noc_addr(i * cols + start + c), base + 4096 * (n * c + i), 4096);
    }
    for (uint32_t c = 0; c < count; ++c) {
        noc_async_read_barrier_with_trid(1 + c);
        cb_push_back(streams, n);
        cb_push_back(sublayer, 1);
        if (c + window < count) {
            issue(c + window);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier_with_trid(weight_tag);
    if constexpr (weight_rows > 1) {
        // All workers reserve the full weight FIFO once at the same L1
        // address. Each page has exactly one writer, including locally.
        const uint32_t first = get_arg_val<uint32_t>(engram ? 9 : 10);
        const uint32_t x0 = first >> 16, y0 = first & 0xffff;
        for (uint32_t tile = row; tile < n * block_width; tile += weight_rows) {
            const uint32_t offset = n * (tile % block_width) + tile / block_width;
            const uint32_t addr = base + 4096 * offset;
            noc_async_write_multicast(
                addr, get_noc_multicast_addr(x0, y0, x0, y0 + weight_rows - 1, addr), 4096, weight_rows - 1);
        }
        noc_async_write_barrier();
        const uint32_t ready = get_semaphore(weights_ready);
        for (uint32_t peer = 0; peer < weight_rows; ++peer) {
            if (peer != row) {
                noc_semaphore_inc(get_noc_addr(x0, y0 + peer, ready), 1);
            }
        }
        noc_async_atomic_barrier();
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready), weight_rows - 1);
    }
    cb_push_back(weight, n * count);

    // Gather just the two faces of the BF16 vector's first row. Expand
    // their four parity groups into SFPU vectors, one slot per (column, group).
    cb_reserve_back(gamma_raw, 1);
    const uint32_t scratch = get_write_ptr(gamma_raw);
    for (uint32_t c = 0; c < count; ++c) {
        for (uint32_t face = 0; face < 2; ++face) {
            noc_async_read(
                scale.get_noc_addr(start + c, (fp32_gamma ? 1024 : 512) * face),
                scratch + 128 * c + 64 * face,
                fp32_gamma ? 64 : 32);
        }
    }
    noc_async_read_barrier();
    cb_reserve_back(norm_scale, 1);
    auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(norm_scale));
    for (uint32_t c = 0; c < count; ++c) {
        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t v = 4 * c + g;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint32_t idx = (v / 8) * 256 + (4 * ((v % 8) / 2) + lane / 8) * 16 + 2 * (lane % 8) + v % 2;
                const auto face = scratch + 128 * c + 64 * (g / 2);
                const auto col = 2 * (lane % 8) + g % 2;
                if constexpr (fp32_gamma) {
                    dst[idx] = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(face)[col];
                } else {
                    dst[idx] = uint32_t(reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(face)[col]) << 16;
                }
            }
        }
    }
    cb_push_back(norm_scale, 1);
}
