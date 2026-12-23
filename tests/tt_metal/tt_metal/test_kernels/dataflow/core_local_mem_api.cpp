// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 kernel (named compile-time args). Wormhole/Blackhole only: it times its L1 reads with
// c_tensix_core::read_wall_clock(), which only the tt-1xx headers have.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "api/dataflow/endpoints.h"
#include "experimental/kernel_args.h"
#include "internal/tt-1xx/risc_common.h"

template <bool use_legacy_api>
void access_memory(uint32_t src_addr, uint32_t end_addr, uint32_t num_iterations, volatile uint64_t* results) {
    uint64_t start = c_tensix_core::read_wall_clock();
    for (uint32_t i = 0; i < num_iterations; i++) {
        // Unroll both inner loops so per-byte loop overhead (pointer advance + branch) is
        // amortized 8x. Without it, the legacy and new-API loops compile to byte-identical
        // 4-instruction bodies, but I-cache warmup of the second loop biases speedup by
        // ~0.05–0.1% — right at this test's tolerance, so it flakes. Unrolling drops
        // overhead from ~50% to ~10% of the loop and brings the ratio inside tolerance.
        if constexpr (use_legacy_api) {
            volatile uint32_t* data = reinterpret_cast<volatile uint32_t*>(src_addr);
#pragma GCC unroll 8
            while (data < reinterpret_cast<volatile uint32_t*>(end_addr)) {
                [[maybe_unused]] volatile uint32_t word = data[0];
                data++;
            }
        } else {
            CoreLocalMem<std::uint32_t> mem(src_addr);
            const CoreLocalMem<std::uint32_t> end(end_addr);
#pragma GCC unroll 8
            while (mem < end) {
                [[maybe_unused]] volatile uint32_t word = mem[0];
                mem++;
            }
        }
    }
    uint64_t cycles_elapsed = c_tensix_core::read_wall_clock() - start;
    results[0] = cycles_elapsed & 0xFFFFFFFF;
    results[1] = (cycles_elapsed >> 32) & 0xFFFFFFFF;
}

void kernel_main() {
    constexpr uint32_t cycles_addr = get_arg(args::cycles_addr);
    constexpr uint32_t src_addr = get_arg(args::src_addr);
    constexpr uint32_t num_bytes = get_arg(args::num_bytes);
    constexpr uint32_t num_iterations = get_arg(args::num_iterations);
    constexpr uint32_t neighbor_worker_core_x = get_arg(args::neighbor_worker_core_x);
    constexpr uint32_t neighbor_worker_core_y = get_arg(args::neighbor_worker_core_y);
    constexpr uint32_t pattern = get_arg(args::pattern);

    uint32_t end_addr = src_addr + num_bytes;

    // Try reading
    access_memory<false>(src_addr, end_addr, num_iterations, &((volatile uint64_t*)(cycles_addr))[0]);
    access_memory<true>(src_addr, end_addr, num_iterations, &((volatile uint64_t*)(cycles_addr))[1]);

    // Try using a more complex type
    struct TestStruct {
        uint32_t foo;
        uint64_t bar;
    };

    CoreLocalMem<TestStruct> struct_mem(src_addr);
    struct_mem->foo = pattern;
    struct_mem->bar = pattern + 1;
    while (struct_mem->foo != pattern) {
    }
    while (struct_mem->bar != pattern + 1) {
    }

    // Try writing with operator[]
    CoreLocalMem<std::uint32_t> mem(src_addr);
    for (uint32_t i = 0; i < num_bytes / sizeof(uint32_t); i++) {
        mem[i] = pattern + i;
    }

    // Try sending with NoC API
    Noc noc;
    UnicastEndpoint unicast_endpoint;
    noc.async_write<NocOptions::CUSTOM_VC>(
        mem,
        unicast_endpoint,
        num_bytes,
        {},
        {
            .noc_x = neighbor_worker_core_x,
            .noc_y = neighbor_worker_core_y,
            .addr = src_addr,
        },
        NocOptVals{.vc = 0});
    noc.async_write_barrier();

    // Try clear data here before reading from neighbor core
    for (uint32_t i = 0; i < num_bytes / sizeof(uint32_t); i++) {
        mem[i] = 0;
    }

    // Try reading from neighbor core
    noc.async_read(
        unicast_endpoint,
        mem,
        num_bytes,
        {
            .noc_x = neighbor_worker_core_x,
            .noc_y = neighbor_worker_core_y,
            .addr = src_addr,
        },
        {});
    noc.async_read_barrier();

    // Try reading with operator[]
    for (uint32_t i = 0; i < num_bytes / sizeof(uint32_t); i++) {
        if (mem[i] != pattern + i) {
            while (true) {
            }
        }
    }

    // Pointer arithmetic (hangs if incorrect)
    while (mem[0] != pattern) {
    }
    while (mem[4] != pattern + 4) {
    }
    while (mem[8] != pattern + 8) {
    }

    // Add offset to pointer
    uint32_t mid_index = num_bytes / sizeof(uint32_t) / 2;
    auto mid = mem + mid_index;

    // Pointer arithmetic lands on the same address as a handle constructed from the raw address
    const CoreLocalMem<std::uint32_t> mid_from_addr(src_addr + mid_index * sizeof(uint32_t));
    if (mid != mid_from_addr) {
        while (true) {
        }
    }

    // Address-of the element (&*mid / &mid[0]) is the raw address
    if (reinterpret_cast<uintptr_t>(&*mid) != src_addr + mid_index * sizeof(uint32_t) || &mid[0] != &*mid) {
        while (true) {
        }
    }

    uint32_t middle_value = pattern + mid_index;
    while (mid[0] != middle_value) {
    }
    while (mid[4] != middle_value + 4) {
    }
    while (mid[8] != middle_value + 8) {
    }

    // Subtract two pointers
    auto diff = mid - mem;
    if ((uint32_t)diff != mid_index) {
        while (true) {
        }
    }

    // Increment and decrement operators
    auto inc_mem = mem;
    inc_mem++;
    while (inc_mem[0] != pattern + 1) {
    }
    while (inc_mem[4] != pattern + 5) {
    }
    while (inc_mem[8] != pattern + 9) {
    }
    auto dec_mem = mid;
    dec_mem--;
    while (dec_mem[0] != middle_value - 1) {
    }
    while (dec_mem[4] != middle_value + 3) {
    }
    while (dec_mem[8] != middle_value + 7) {
    }

    --inc_mem;
    while (inc_mem[0] != pattern) {
    }
    while (inc_mem[4] != pattern + 4) {
    }
    while (inc_mem[8] != pattern + 8) {
    }
    ++dec_mem;
    while (dec_mem[0] != middle_value) {
    }
    while (dec_mem[4] != middle_value + 4) {
    }
    while (dec_mem[8] != middle_value + 8) {
    }

    // Copy constructor
    auto copy_mem = mem;
    if (copy_mem != mem) {
        while (true) {
        }
    }
    while (copy_mem[0] != pattern) {
    }
    while (copy_mem[4] != pattern + 4) {
    }
    while (copy_mem[8] != pattern + 8) {
    }

    // Copy assignment operator
    auto copy_assign_mem = mem;
    copy_assign_mem = mem;
    if (copy_assign_mem != mem) {
        while (true) {
        }
    }
    while (copy_assign_mem[0] != pattern) {
    }
    while (copy_assign_mem[4] != pattern + 4) {
    }
    while (copy_assign_mem[8] != pattern + 8) {
    }
}
