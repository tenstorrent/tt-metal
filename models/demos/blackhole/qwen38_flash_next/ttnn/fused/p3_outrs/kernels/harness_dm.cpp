// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Stand-alone harness of the out-projection + reduce-scatter P3 phases (phase_outrs.h) on every core but the harness
// exchange core: the device functions P3's token_dm calls, driven by `iterations` x (outproj at g = 2i + 1 with round
// i, sum at g = 2i + 2 reading round i's slot), the end at release 2 x iterations + 1.  NCRISC raises the exchange
// core's global started count once (fused/kernels/started.h).  Each RISC reads the exchange core's instance word e0
// once into its half of the harness scratch CB (P3 passes the slot base instead). Compile-time args: 0 release sem, 1
// ext sem, 2 iterations, 3 weight lookahead (phases), 4 scratch cb, 5 slot bytes,
//   6 land offset of the instance words (2 x slot bytes), 7.. accessors: gated, block_out, stamps.
// Runtime args: 0 .. outrs_phase::ARGS - 1 the phase Args, then the exchange core's started-count address, the stamps
//   tensor address (uint32 rows of 16 words, one per core: stage marks of the last call), this core's row.

#include "phase_outrs.h"
#include "../../kernels/started.h"

constexpr uint32_t release_sem = get_compile_time_arg_val(0);
constexpr uint32_t ext_sem = get_compile_time_arg_val(1);
constexpr uint32_t iterations = get_compile_time_arg_val(2);
constexpr uint32_t lookahead = get_compile_time_arg_val(3);
constexpr uint32_t scratch_cb = get_compile_time_arg_val(4);
constexpr uint32_t slot_bytes = get_compile_time_arg_val(5);
constexpr uint32_t instance_offset = get_compile_time_arg_val(6);
constexpr auto gated_args = TensorAccessorArgs<7>();
constexpr auto block_args = TensorAccessorArgs<gated_args.next_compile_time_args_offset()>();
constexpr auto stamp_args = TensorAccessorArgs<block_args.next_compile_time_args_offset()>();

using namespace outrs_phase;

void kernel_main() {
    const Args a = Args::load(0);
    const uint32_t started_addr = get_arg_val<uint32_t>(ARGS);
    volatile tt_l1_ptr uint32_t* release = w32(get_semaphore(release_sem));
    const uint64_t ext = get_noc_addr(a.xx, a.xy, get_semaphore(ext_sem));
    State s;
#if !defined(COMPILE_FOR_BRISC)
    fused_started::Started{started_addr, 0}.raise(a.xx, a.xy);
    noc_async_atomic_barrier();
    const uint32_t scratch = get_write_ptr(scratch_cb);
#else
    const uint32_t scratch = get_write_ptr(scratch_cb) + 32;
#endif
    // e0: the exchange core's BRISC instance word as it was at this launch's start (it advances only at the launch's
    // end)
    noc_async_read(get_noc_addr(a.xx, a.xy, a.land + instance_offset), scratch, 16);
    noc_async_read_barrier();
    const uint32_t e0 = *w32(scratch);
    for (uint32_t it = 0; it < iterations; ++it) {
        const uint32_t g = 2 * it;
        const uint32_t slot = a.land + ((e0 + it) & 1) * slot_bytes;
#if !defined(COMPILE_FOR_BRISC)
        if (a.role == ROLE_WORKER) {
            worker_reader(a, s, release, g + 1, lookahead);
        } else if (a.role == ROLE_SUM) {
            sum_reader(a, s, release, g + 2, slot);
        }
#else
        if (a.role == ROLE_WORKER) {
            worker_writer(a, s, release, g + 1, slot, TensorAccessor(gated_args, a.gated_addr), ext);
        } else if (a.role == ROLE_SUM) {
            sum_writer(a, s, release, g + 2, TensorAccessor(block_args, a.block_out_addr), ext);
        }
#endif
    }
    wait_release(release, 2 * iterations + 1);
#if defined(COMPILE_FOR_BRISC)
    if (a.role != ROLE_NONE) {
        volatile tt_l1_ptr uint32_t* buf = w32(scratch);  // 32 B of BRISC's half: marks 0-5, role, index
        for (uint32_t i = 0; i < 6; ++i) {
            buf[i] = s.mark[i];
        }
        buf[6] = a.role;
        buf[7] = a.index;
        noc_async_write(
            scratch,
            TensorAccessor(stamp_args, get_arg_val<uint32_t>(ARGS + 1)).get_noc_addr(get_arg_val<uint32_t>(ARGS + 2)),
            32);
        noc_async_write_barrier();
    }
#endif
    noc_async_atomic_barrier();
}
