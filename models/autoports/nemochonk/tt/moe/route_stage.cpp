// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

uint64_t peer(uint32_t arg, uint32_t offset) {
    uint32_t xy = get_arg_val<uint32_t>(arg);
    return get_noc_addr(xy >> 16, xy & 65535, offset);
}

// Store each projection stripe on its eventual owner. Consumers start in
// the following program, after all eight disjoint face writes have retired.
template <uint32_t peers, uint32_t part, uint32_t first>
void distribute(uint32_t row, uint32_t pass, uint32_t src, uint32_t dst) {
    constexpr uint32_t stripe = part * 8;
    for (uint32_t j = 0; j < peers; ++j) {
        uint32_t i = (j + row) % peers;
        auto to = peer(first + i, dst + pass * stripe + row * 32);
        for (uint32_t off = 0; off < part; off += 32) {
            noc_async_write_one_packet(src + i * part + off, to + 8 * off, 32);
        }
    }
}

void kernel_main() {
    constexpr auto g = TensorAccessorArgs<0>();
    const auto gamma = TensorAccessor(g, get_arg_val<uint32_t>(2), 6144);
    const auto old = get_arg_val<uint32_t>(1), dst = get_arg_val<uint32_t>(3);
    cb_reserve_back(3, 18);
    cb_reserve_back(5, 3);
    cb_reserve_back(6, 1);
    noc_async_read(gamma.get_noc_addr(0), get_write_ptr(5), 6144);
    for (uint32_t i = 0; i < 2; ++i) {
        noc_async_read(peer(4 + i, old), get_write_ptr(3) + i * 36864, 36864);
    }
    auto scaler = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
    for (uint32_t i = 0; i < 512; ++i) {
        scaler[i] = i % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(6, 1);
    noc_async_read_barrier();
    cb_push_back(3, 18);
    cb_push_back(5, 3);
    for (uint32_t i = 0; i < 2; ++i) {
        cb_wait_front(10, 9);
        const auto src = get_read_ptr(10);
#if NEMO_ROUTE_STAGE == 2
        const auto row = get_arg_val<uint32_t>(0);
        distribute<16, 768, 6>(row, i, src + 6144, dst);
#if NEMO_ROUTED_PRECISION & 1
        distribute<24, 512, 22>(row, i, src + 6144, dst);
#else
        distribute<24, 256, 22>(row, i, src, dst);
#endif
#else
        noc_async_write(src, peer(4 + i, dst), 18432);
#endif
        noc_async_write_barrier();
        cb_pop_front(10, 9);
    }
}
