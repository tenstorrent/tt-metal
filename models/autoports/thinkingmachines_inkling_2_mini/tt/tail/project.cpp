// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#ifdef COMPILE_FOR_TRISC
#include "../kernels/gemm.hpp"
#include "../kernels/front.hpp"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
using namespace ckernel;
#else
#include "../kernels/front_io.hpp"
#endif

namespace {
constexpr uint32_t workers = 72;
constexpr uint32_t columns = 1563;

#ifdef COMPILE_FOR_TRISC
void prepare_hidden(uint32_t i, uint32_t rows) {
    if (i < rows) {
        DataflowBuffer in(6), mixed(7);
        in.wait_front(7);
        mixed.reserve_back(2);
        const uint32_t addr = in.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        using namespace ink::rv;
        const auto* states = reinterpret_cast<const float*>(addr);
        auto* y = reinterpret_cast<float*>(mixed.get_write_ptr() << 4);
        mix(states, states + 5 * hidden, states + 6 * hidden, y, 5, true);
        auto* rounded = reinterpret_cast<uint16_t*>(y + hidden);
        for (unsigned j = 0; j < hidden; j += lanes) {
            bf16_store(rounded + j, read(y + j));
        }
#endif
        mixed.push_back(2);
        in.pop_front(7);
    }
    // Enter the shared input stage as a pure recipient of the multicast.
    ink::channel_input(rows, rows, 5, 1);
}
#elif defined(COMPILE_FOR_BRISC)
void deliver_hidden(uint32_t i, uint32_t rows) {
    constexpr auto sa = TensorAccessorArgs<0>();
    constexpr auto qa = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    DataflowBuffer in(6), mixed(7), landing(2);
    const Noc noc;
    ink::Group grid(11);
    landing.reserve_back(72);
    if (i < rows) {
        const uint32_t source = get_arg_val<uint32_t>(10);
        in.reserve_back(7);
        for (uint32_t b = 0; b < 5; ++b) {
            const auto state = TensorAccessor(sa, get_arg_val<uint32_t>(2 + b));
            noc.async_read(state, in, 9216, {.page_id = source}, {.offset_bytes = b * 9216});
        }
        const auto params = TensorAccessor(qa, get_arg_val<uint32_t>(7));
        for (uint32_t j = 0; j < 2; ++j) {
            noc.async_read(params, in, 9216, {.page_id = j}, {.offset_bytes = (5 + j) * 9216});
        }
        noc.async_read_barrier();
        in.push_back(7);
        mixed.wait_front(2);
        const uint32_t save = get_arg_val<uint32_t>(8);
        if (save) {
            const auto hidden = TensorAccessor(sa, save);
            noc.async_write(mixed, hidden, 9216, {}, {.page_id = i});
        }
        grid.send(mixed.get_read_ptr() + 9216, i, 0);
    }
    grid.complete(i, rows);
    if (i < rows) {
        mixed.pop_front(2);
    }
    landing.push_back(72);
}
#endif
}  // namespace

void kernel_main() {
    const uint32_t i = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
#ifdef COMPILE_FOR_TRISC
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    prepare_hidden(i, rows);
    reconfig_data_format<SrcOrder::Reverse>(0, 1);
    pack_reconfig_data_format(16);
    DataflowBuffer x(0), w(1), y(16);
    x.wait_front(72);
    for (uint32_t tile = i; tile < columns; tile += workers) {
        matmul_block_init(0, 1, 0, 1, 1, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 72; k += 8) {
            w.wait_front(8);
            for (uint32_t j = 0; j < 8; ++j) {
                matmul_block(0, 1, k + j, j, 0, 0, 1, 1, 1);
            }
            w.pop_front(8);
        }
        mul_unary_tile(0, __builtin_bit_cast(uint32_t, 1.f / 30));
        tanh_tile_init();
        tanh_tile(0);
        mul_unary_tile(0, __builtin_bit_cast(uint32_t, 30.f));
        tile_regs_commit();
        y.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        y.push_back(1);
    }
    x.pop_front(72);
#elif defined(COMPILE_FOR_BRISC)
    constexpr auto sa = TensorAccessorArgs<0>();
    constexpr auto qa = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    constexpr auto oa = TensorAccessorArgs<qa.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(oa, get_arg_val<uint32_t>(9));
    deliver_hidden(i, rows);
    DataflowBuffer src(16);
    const Noc noc;
    for (uint32_t tile = i; tile < columns; tile += workers) {
        src.wait_front(1);
        for (uint32_t r = 0; r < rows; ++r) {
            uint32_t off = (r / 16) * 2048 + (r % 16) * 64;
            noc.async_write(src, out, 64, {.offset_bytes = off}, {.page_id = r, .offset_bytes = tile * 128});
            noc.async_write(
                src, out, 64, {.offset_bytes = off + 1024}, {.page_id = r, .offset_bytes = tile * 128 + 64});
        }
        noc.async_write_barrier();
        src.pop_front(1);
    }
#else
    constexpr auto wa = TensorAccessorArgs<0>();
    for (uint32_t tile = i; tile < columns; tile += workers) {
        constexpr uint32_t section = columns / 3;
        const auto w = TensorAccessor(wa, get_arg_val<uint32_t>(2 + tile / section));
        ink::stream<1, 72, 8>(w, (tile % section) * 72);
    }
#endif
}
