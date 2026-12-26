// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_core's reduce-scatter sum on sum core s (QWEN38_GDN_CORE_RS_SUM_CORES): the RS core gathers the four devices'
// chunks of this device's out_tiles tiles (row 0, 64 B per tile, chunk d at slot + d x chunk bytes) and writes the
// slot's address into this core's go semaphore; NCRISC raises the half's `ready` at start, waits for go, reads the four
// pieces of each of its SUM_TILES tiles into S_PIECES (zero-padded tiles, rank order); the compute adds them in fp32
// (p3_outrs' sum()); BRISC writes the summed tiles (rows 1-31 zero) into `out` tiles s x SUM_TILES ...
// Compile-time args: 0 ready sem id, 1 go sem id, 2 chunk bytes, 3.. accessor out.
// Runtime args: 0 s, 1-2 RS core NoC (x, y), 3-4 exchange core NoC (x, y) (ready), 5 out addr.

#include "../../halfprog/kernels/halfprog.h"
#include "../../p3_outrs/kernels/phase_outrs_cbs.h"

constexpr uint32_t ready_sem = get_compile_time_arg_val(0);
constexpr uint32_t go_sem = get_compile_time_arg_val(1);
constexpr uint32_t chunk_bytes = get_compile_time_arg_val(2);
constexpr auto out_args = TensorAccessorArgs<3>();
constexpr uint32_t SUM_TILES = 5, DEVICES = 4, T16 = 2048;

using namespace outrs_phase;

void kernel_main() {
    const uint32_t s = get_arg_val<uint32_t>(0);
#if !defined(COMPILE_FOR_BRISC)
    halfprog::Ready::arrive(ready_sem, get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4));
    cb_reserve_back(S_ZERO, 1);
    halfprog::zero_l1(get_write_ptr(S_ZERO), T16);
    cb_push_back(S_ZERO, 1);
    cb_reserve_back(S_PIECES, SUM_TILES * DEVICES);
    const uint32_t l1 = get_write_ptr(S_PIECES);
    halfprog::zero_l1(l1, SUM_TILES * DEVICES * T16);
    volatile tt_l1_ptr uint32_t* go = halfprog::word(get_semaphore(go_sem));
    while (*go == 0) {
        invalidate_l1_cache();
    }
    const uint32_t slot = *go;
    const uint32_t rx = get_arg_val<uint32_t>(1), ry = get_arg_val<uint32_t>(2);
    for (uint32_t j = 0; j < SUM_TILES; ++j) {
        const uint32_t t = s * SUM_TILES + j;
        for (uint32_t d = 0; d < DEVICES; ++d) {
            const uint64_t src = get_noc_addr(rx, ry, slot + d * chunk_bytes + t * 64);
            const uint32_t dst = l1 + (j * DEVICES + d) * T16;
            noc_async_read(src, dst, 32);
            noc_async_read(src + 32, dst + 512, 32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(S_PIECES, SUM_TILES * DEVICES);
#else
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(5));
    cb_wait_front(S_OUT, SUM_TILES);
    const uint32_t src = get_read_ptr(S_OUT);
    for (uint32_t j = 0; j < SUM_TILES; ++j) {
        noc_async_write(src + j * T16, out.get_noc_addr(s * SUM_TILES + j), T16);
    }
    noc_async_write_barrier();
    cb_pop_front(S_OUT, SUM_TILES);
#endif
    noc_async_atomic_barrier();
}
