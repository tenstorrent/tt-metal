// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows_attend hub writer: the program's multicasts to the whole grid.  Once every part and merge runs the program:
// the query tiles and the selection's stages (part_reader.cpp); then the peaks and the scales as columns; last the
// gated rows, which the merges collected in this core's stage, with the call number for the out-projection workers'
// flag words. Compile-time args: 0 rows R, 1 parts. Runtime args: 0 started count, 1 its calls, 2 raisers, 3 stage, 4
// flag word, 5 its calls, 6-9 the grid's NoC rectangle,
//   10 its cores without this one.

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/started.h"
#include "../../kernels/settle.h"
#include "attend.h"

using namespace attend;

constexpr uint32_t rows = get_compile_time_arg_val(0), parts = get_compile_time_arg_val(1);

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

void kernel_main() {
    const fused_started::Started started{get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1)};
    const uint32_t stage = get_arg_val<uint32_t>(3), flag = get_arg_val<uint32_t>(4);
    const uint32_t x0 = get_arg_val<uint32_t>(6), y0 = get_arg_val<uint32_t>(7);
    const uint32_t x1 = get_arg_val<uint32_t>(8), y1 = get_arg_val<uint32_t>(9), cores = get_arg_val<uint32_t>(10);
    const auto grid = [&](uint32_t addr) {
        return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, addr)
                              : get_noc_multicast_addr(x1, y1, x0, y0, addr);
    };
    const auto raise = [&](uint32_t semaphore, uint32_t value = 1) {
        const uint32_t addr = get_semaphore(semaphore);
        words(addr)[0] = value;
        settle(addr);
        noc_async_write_barrier();
        noc_semaphore_set_multicast(addr, grid(addr), cores);
    };
    const uint32_t scratch = get_write_ptr(CB_SCRATCH);
    for (uint32_t done = 0; done < 2 * T32; done += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), scratch + done, MEM_ZEROS_SIZE);
    }
    const uint32_t call = fused_started::Started{flag, get_arg_val<uint32_t>(5)}.begin();
    started.begin_and_wait(get_arg_val<uint32_t>(2));
    if constexpr (rows > 1) {
        raise(SEM_STAGE, RUNNING);
    }
    cb_wait_front(CB_QT, DIM_TILES);
    noc_async_write_barrier();
    noc_async_write_multicast(get_read_ptr(CB_QT), grid(get_write_ptr(CB_Q)), DIM_TILES * T16, cores);
    raise(SEM_Q);
    if constexpr (rows > 1) {
        // a stage's word may still be leaving when the next one is written: flush in between
        const auto arrived = [&](uint32_t round) {
            noc_semaphore_wait_min(words(get_semaphore(SEM_SELECT)), round * parts);
            noc_async_writes_flushed();
            invalidate_l1_cache();
        };
        arrived(1);
        raise(SEM_STAGE, MARKED);
        arrived(2);
        const uint32_t counts = get_write_ptr(CB_COUNTS), list = get_write_ptr(CB_LIST);
        uint32_t total = 0;
        for (uint32_t p = 0; p < parts; ++p) {
            const uint32_t count = words(counts)[p];
            words(counts)[p] = total;
            total += count;
        }
        words(counts)[parts] = total;
        settle(counts + parts * 4);
        noc_async_write_barrier();
        noc_async_write_multicast(counts, grid(counts), (parts + 1) * 4, cores);
        raise(SEM_STAGE, COUNTED);
        arrived(3);
        noc_async_write_barrier();
        noc_async_write_multicast(list, grid(list), total * 4, cores);
        raise(SEM_STAGE, LISTED);
    }
    noc_async_read_barrier();

    // folded values -> column 0 of a zero tile, multicast
    const auto send_column = [&](uint32_t from, uint32_t cb, uint32_t semaphore) {
        cb_wait_front(CB_FOLDED, 1);
        volatile tt_l1_ptr uint32_t* folded = words(get_read_ptr(CB_FOLDED));
        volatile tt_l1_ptr uint32_t* column = words(from);
        for (uint32_t t = 0; t < QUERIES; ++t) {
            column[element(t, 0)] = folded[folded_element(t)];
        }
        settle(from + (element(QUERIES - 1, 0)) * 4);
        cb_pop_front(CB_FOLDED, 1);
        noc_async_write_barrier();
        noc_async_write_multicast(from, grid(get_write_ptr(cb)), T32, cores);
        raise(semaphore);
    };
    send_column(scratch, CB_PEAK, SEM_PEAK);
    send_column(scratch + T32, CB_SCALE, SEM_SCALE);

    noc_semaphore_wait_min(words(get_semaphore(SEM_GATED)), DIM_TILES);
    noc_async_write_barrier();
    noc_async_write_multicast(stage, grid(stage), OUT_TILES * S16, cores);
    noc_async_writes_flushed();
    words(scratch)[0] = call;
    settle(scratch);
    noc_async_write_barrier();
    noc_semaphore_set_multicast(scratch, grid(flag), cores);
    noc_async_full_barrier();
    cb_pop_front(CB_QT, DIM_TILES);
}
