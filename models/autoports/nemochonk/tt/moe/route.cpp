// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void notify(uint32_t worker, uint32_t sem) {
    uint32_t xy = get_arg_val<uint32_t>(8 + worker);
    noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(sem)), 1);
}

// Convert a sigmoid in [0,1] to Q25. Compare in signed Q25 after applying
// the load-balancing offset, but use the original sigmoid for weighting.
uint32_t fixed(uint32_t fp) {
    uint32_t exponent = (fp >> 23) & 255;
    if (exponent < 102) {
        return 0;
    }
    return ((fp & 0x7fffff) | 0x800000) << 2 >> (127 - exponent);
}

// Integer fraction to FP32 without a software FP runtime on the reader RISC.
uint32_t probability(uint32_t x, uint32_t sum) {
    if (!x || !sum) {
        return 0;
    }
    // x/sum * 3.16, scaling both operands to leave space for the remainder.
    uint32_t a = x * 79;
    uint32_t b = (sum >> 2) * 25;
    if (!b) {
        return 0;
    }
    uint32_t exponent = 125;
    while (a < b) {
        a <<= 1;
        --exponent;
    }
    while (a >= b && a - b >= b) {
        a >>= 1;
        ++exponent;
    }
    a -= b;
    uint32_t mantissa = 0;
    for (uint32_t bit = 0; bit < 23; ++bit) {
        a <<= 1;
        mantissa <<= 1;
        if (a >= b) {
            a -= b;
            mantissa += 1;
        }
    }
    return (exponent << 23) | mantissa;
}

void kernel_main() {
    const uint32_t bx = get_arg_val<uint32_t>(0);
    const uint32_t by = get_arg_val<uint32_t>(1);
    auto addr = [&](uint32_t arg) { return get_noc_addr(bx, by, get_arg_val<uint32_t>(arg)); };
    constexpr auto gargs = TensorAccessorArgs<0>();
    constexpr auto bargs = TensorAccessorArgs<gargs.next_compile_time_args_offset()>();
    const auto gamma = TensorAccessor(gargs, get_arg_val<uint32_t>(6), 6144);
    const auto bias = TensorAccessor(bargs, get_arg_val<uint32_t>(7), 2048);
    cb_reserve_back(3, 9);
    cb_reserve_back(5, 3);
    cb_reserve_back(6, 1);
    cb_reserve_back(14, 3);
    noc_async_read(addr(2), get_write_ptr(3), 18432);
    noc_async_read(gamma.get_noc_addr(0), get_write_ptr(5), 6144);
    auto buffer = get_write_ptr(14);
    noc_async_read(bias.get_noc_addr(0), buffer, 2048);
    auto scaler = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
    for (uint32_t i = 0; i < 512; ++i) {
        scaler[i] = i % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(6, 1);
    noc_async_read_barrier();
    cb_push_back(3, 9);
    cb_push_back(5, 3);
    cb_wait_front(10, 3);
    noc_async_write(get_read_ptr(10), addr(3), 6144);
    noc_async_write_barrier();
    cb_pop_front(10, 3);
    for (uint32_t i = 0; i < 40; ++i) {
        notify(i, 1);
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 40);
    noc_async_read(addr(4), buffer + 2048, 2048);
    noc_async_read_barrier();
    invalidate_l1_cache();
    auto offsets = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buffer);
    auto scores = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buffer + 2048);
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buffer + 4096);
    int32_t best[10];
    uint32_t top[10] = {};
    for (uint32_t i = 0; i < 10; ++i) {
        best[i] = -2147483647;
    }
    for (uint32_t i = 0; i < 512; ++i) {
        int32_t value = static_cast<int32_t>(fixed(scores[i])) + offsets[i];
        if (value <= best[9]) {
            continue;
        }
        uint32_t j = 9;
        while (j && best[j - 1] < value) {
            best[j] = best[j - 1];
            top[j] = top[j - 1];
            --j;
        }
        best[j] = value;
        top[j] = i;
    }
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 10; ++i) {
        ids[i] = top[i];
        sum += fixed(scores[top[i]]);
    }
    for (uint32_t i = 0; i < 10; ++i) {
        ids[i + 16] = probability(fixed(scores[top[i]]), sum);
    }
    asm volatile("fence" ::: "memory");
    noc_async_write(buffer + 4096, addr(5), 128);
    noc_async_write_barrier();
    for (uint32_t i = 0; i < 72; ++i) {
        if (i < 24 || i >= 40) {
            notify(i, 3);
        }
        if (i >= 40) {
            notify(i, 4);
        }
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), 320);
    for (uint32_t i = 0; i < 24; ++i) {
        notify(i, 5);
    }
    noc_async_atomic_barrier();
}
