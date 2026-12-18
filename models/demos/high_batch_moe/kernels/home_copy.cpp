// SPDX-License-Identifier: Apache-2.0
// Direct inverse of each expert assignment. Each route uses both links, split by record parity.
// The final atomic follows the data to that destination on the same fabric connection.
// Arguments: kernel_args.HOME_COPY_CT / HOME_COPY_RT. CT_TX, CT_BUF (L1), CT_COUNTER (L1), CT_ACCESSORS:
// TensorAccessorArgs(src), (info), (out). RT_SRC / RT_INFO / RT_OUT: their addresses, RT_GATE_XY, RT_MESH_ID, RT_LINK,
// RT_MASK, RT_PEERS.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t TX = get_compile_time_arg_val(CT_TX), B = get_compile_time_arg_val(CT_BUF);
    constexpr uint32_t cnt = get_compile_time_arg_val(CT_COUNTER), R = 7680, PIPE = 12;
    constexpr uint32_t banks = 1;
    constexpr uint32_t ring = B + (TX + 16) * 4, hdr = ring + R * PIPE * banks;
    constexpr auto a = TensorAccessorArgs<CT_ACCESSORS>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(RT_SRC), R);
    const auto info = TensorAccessor(b, get_arg_val<uint32_t>(RT_INFO), (TX + 16) * 4);
    const auto out = TensorAccessor(c, get_arg_val<uint32_t>(RT_OUT), R);
    const uint32_t gxy = get_arg_val<uint32_t>(RT_GATE_XY);
    const uint16_t mesh = get_arg_val<uint32_t>(RT_MESH_ID);
    const uint32_t li = get_arg_val<uint32_t>(RT_LINK) & 1, mask = get_arg_val<uint32_t>(RT_MASK);
    auto w = [](uint32_t addr) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr); };

    uint32_t left = mask;
    while (left) {
        const uint32_t slot = __builtin_ctz(left);
        const uint32_t h = slot;
        left &= left - 1;
        constexpr uint32_t meta = B;
        noc_async_read(info.get_noc_addr(h), meta, (TX + 16) * 4);
        constexpr uint32_t step = 1;
        noc_async_read_barrier();
        invalidate_l1_cache();
        uint32_t n = w(meta)[TX];
        auto fetch = [&](uint32_t j, uint32_t base) {
            uint32_t m = 0;
            for (; m < PIPE && j + step * m < n; ++m) {
                noc_async_read(src.get_noc_addr(h * TX + j + step * m), base + m * R, R);
            }
            return m;
        };
        uint32_t current = ring;
        uint32_t pending = fetch(li, current);
        for (uint32_t j = li; j < n; j += step * PIPE) {
            noc_async_read_barrier();
            const uint32_t m = pending;
            const uint32_t next = banks == 2 && current == ring ? ring + PIPE * R : ring;
            if constexpr (banks == 2) {
                pending = fetch(j + step * PIPE, next);
            }
            for (uint32_t i = 0; i < m; ++i) {
                const uint32_t row = w(meta)[j + i * step];
                noc_async_write(current + i * R, out.get_noc_addr(row), R);
            }
            noc_async_writes_flushed();
            if constexpr (banks == 1) {
                pending = fetch(j + step * PIPE, next);
            }
            current = next;
        }
    }
    noc_async_write_barrier();
    const uint32_t epoch = w(cnt)[0] + 1;
    w(cnt)[0] = epoch;
    uint32_t peers = get_arg_val<uint32_t>(RT_PEERS);
    while (peers) {
        const uint32_t peer = __builtin_ctz(peers);
        peers &= peers - 1;
        noc_semaphore_wait_min(w(cnt + (2 * peer + 1) * 64), epoch);
        noc_semaphore_wait_min(w(cnt + (2 * peer + 2) * 64), epoch);
    }
}
