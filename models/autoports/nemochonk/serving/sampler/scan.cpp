// SPDX-License-Identifier: Apache-2.0
// One worker owns one contiguous TP shard page (1024 columns) per row.
// Logits stay in L1 between the unperturbed and filtered Gumbel maxima.
#include "api/dataflow/dataflow_api.h"
#include "layout.hpp"
#include "math.hpp"

void kernel_main() {
    using namespace sample;
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr uint32_t page = get_compile_time_arg_val(1);
    constexpr auto args = TensorAccessorArgs<2>();
    const auto logits = TensorAccessor(args, get_arg_val<uint32_t>(0), page * 4);
    const uint32_t work = get_arg_val<uint32_t>(1);
    auto table = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_arg_val<uint32_t>(2));
    const uint32_t rank = get_arg_val<uint32_t>(3);
    const uint32_t block = get_arg_val<uint32_t>(4);
    const uint32_t x = get_arg_val<uint32_t>(5), y = get_arg_val<uint32_t>(6);
    const uint32_t first = (rank * workers + block) * columns;
    cb_reserve_back(0, 1);
    const uint32_t base = get_write_ptr(0);
    const uint32_t out = base + batch * 4 * columns;
    auto result = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out);
    auto ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out + line);
    for (uint32_t r = 0; r < batch; ++r) {
        const uint32_t offset = (r * workers + block) * columns;
        noc_async_read(logits.get_noc_addr(offset / page) + (offset % page) * 4, base + r * 4 * columns, 4 * columns);
    }
    noc_async_read_barrier();
    for (uint32_t round = 0; round < 2; ++round) {
        if (round) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(control_sem)), 1);
            noc_async_read(get_noc_addr(x, y, work + control), out + line, control_size);
            noc_async_read_barrier();
        }
        for (uint32_t r = 0; r < batch; ++r) {
            const auto row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + r * columns * 4);
            uint32_t best = 0, winner = 0xffffffffU;
            if (!round) {
                for (uint32_t j = 0; j < columns; ++j) {
                    const uint32_t score = key(row[j]);
                    if (score > best) {
                        best = score;
                        winner = first + j;
                    }
                }
            } else {
                const auto c = ctl + r * 5;
                const uint32_t threshold = c[0], pos = c[1], lo = c[2], hi = c[3], t = c[4];
                if (!t || (pos >> 31)) {
                    continue;  // retain the unperturbed local maximum
                }
                const float temperature = __builtin_bit_cast(float, t);
                for (uint32_t j = 0; j < columns; ++j) {
                    const uint32_t value = row[j];
                    if (key(value) < threshold) {
                        continue;
                    }
                    const uint32_t score = draw_key(value, first + j, pos, lo, hi, temperature, table);
                    if (score > best) {
                        best = score;
                        winner = first + j;
                    }
                }
            }
            result[2 * r] = best;
            result[2 * r + 1] = winner;
        }
        noc_async_write(out, get_noc_addr(x, y, work + block * line), line);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(lists_sem)), 1);
        noc_async_atomic_barrier();
    }
}
