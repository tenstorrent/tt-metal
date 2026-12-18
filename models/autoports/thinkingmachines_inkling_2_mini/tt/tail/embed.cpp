// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#ifdef COMPILE_FOR_TRISC
#include "../kernels/residual.hpp"
#else
#include "../kernels/stream.hpp"
#endif

void kernel_main() {
    DataflowBuffer weight(0), gamma(1), output(16);
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    for (uint32_t row = start; row < rows; row += 72) {
#ifdef COMPILE_FOR_TRISC
        weight.wait_front(1);
        gamma.wait_front(1);
        output.reserve_back(1);
        const uint32_t w = weight.get_tile_address(0);
        const uint32_t g = gamma.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        using namespace ink::rv;
        const auto* x = reinterpret_cast<const uint16_t*>(w);
        const auto* scale = reinterpret_cast<const float*>(g);
        auto* y = reinterpret_cast<float*>(output.get_write_ptr() << 4);
        auto ss = splat(0.f);
        for (unsigned j = 0; j < hidden; j += lanes) {
            auto v = bf16_load(x + j);
            ss = madd(v, v, ss);
        }
        auto inv = rms_inv(sum(ss));
        for (unsigned j = 0; j < hidden; j += lanes) {
            save(y + j, mul(mul(bf16_load(x + j), inv), read(scale + j)));
        }
#endif
        output.push_back(1);
        gamma.pop_front(1);
        weight.pop_front(1);
#else
        const Noc noc;
        DataflowBuffer consumed(3);
        constexpr auto args = TensorAccessorArgs<0>();
        const auto tensor = TensorAccessor(args, get_arg_val<uint32_t>(2));
#ifdef COMPILE_FOR_BRISC
        output.wait_front(1);
        noc.async_write(output, tensor, 9216, {}, {.page_id = row});
        noc.async_write_barrier();
        output.pop_front(1);
        // The pack RISC reads the input directly in L1. The unpack RISC can
        // pop the input CBs before pack finishes reading the current row.
        if (row + 72 < rows) {
            consumed.reserve_back(1);
            consumed.push_back(1);
        }
#else
        constexpr auto table_args = TensorAccessorArgs<args.next_compile_time_args_offset()>();
        constexpr auto gamma_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
        const auto scale = TensorAccessor(gamma_args, get_arg_val<uint32_t>(3));
        DataflowBuffer ids(2);
        ids.reserve_back(1);
        noc.async_read(tensor, ids, 128, {.page_id = 0, .offset_bytes = (row / 32) * 128}, {});
        noc.async_read_barrier();
        const uint32_t id = reinterpret_cast<volatile const uint32_t*>(ids.get_write_ptr())[row % 32];
        if (row != start) {
            consumed.wait_front(1);
            consumed.pop_front(1);
        }
        gamma.reserve_back(1);
        weight.reserve_back(1);
        noc.async_read(scale, gamma, 9216, {.page_id = 0}, {});
        // Keep padded/unused entries inside the embedding table.
        const uint32_t index = id < 201024 ? id : 0u;
        const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(4 + index / 16384));
        noc.async_read(table, weight, 4608, {.page_id = index % 16384}, {});
        noc.async_read_barrier();
        weight.push_back(1);
        gamma.push_back(1);
#endif
#endif
    }
}
