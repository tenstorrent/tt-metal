// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// SPM2 (DESIGN.md §2.43 R1): sparse_matmul's in0 receiver, RISCV_1 on NoC1, on the column-part cores x > 0 of a group
// when the activation is multicast (AutomatmulSparse::mc). The group's first core (mm2d_in0_sender, AMM_SPARSE without
// SKIP_MCAST) reads each item's activation blocks and multicasts them along the group's row segment. This kernel
// builds the same item list from the mask (amm_sparse.h, the same bytes as the sender's and the core's in1
// reader-writer), so it knows the block count and, with AMM_SP_RES, the replayed blocks (an item whose in0 batch is the
// previous item's: the sender does not multicast them, the slots still hold them). Per multicast block, tt-metal's
// in0 receiver handshake (reader_bmm_tile_layout_in0_receiver.cpp): reserve the slot, set the own flag INVALID,
// increment the sender's semaphore, wait for the flag the sender multicasts after the data, push.
// DRAM: only the mask / index rows (amm_sparse.h read_rows: <= 1024 B per command on NoC1), through their accessor.
// Compile-time args: 0 block tiles, 1 K blocks per item, 2 / 3 the sender / receiver semaphore ids, then the mask /
// index accessor (from 4); named: cb_in0, cb_sparsity and build_list's sp_*. Runtime args: 0 / 1 the sender's NoC
// coordinates, 2 the mask / index address, 3 the group g.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#if defined(AMM_RD1) && !defined(AMM_SP_RD_MAX)
#define AMM_SP_RD_MAX 1024
#endif
#include "amm_sparse.h"

void kernel_main() {
    constexpr uint32_t block_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t nblocks = get_compile_time_arg_val(1);
    constexpr uint32_t sem_s_id = get_compile_time_arg_val(2);
    constexpr uint32_t sem_r_id = get_compile_time_arg_val(3);
    constexpr auto sp_args = TensorAccessorArgs<4>();
    constexpr uint32_t cb_in0 = get_named_compile_time_arg_val("cb_in0");
    const uint32_t snd_x = get_arg_val<uint32_t>(0), snd_y = get_arg_val<uint32_t>(1);
    const uint32_t sp_addr = get_arg_val<uint32_t>(2), g = get_arg_val<uint32_t>(3);

    const amm_sp::List lst = amm_sp::build_list<false, false, get_named_compile_time_arg_val("sp_T"),
                                                get_named_compile_time_arg_val("sp_E"),
                                                get_named_compile_time_arg_val("sp_pages"),
                                                get_named_compile_time_arg_val("sp_page_bytes"),
                                                get_named_compile_time_arg_val("sp_stride"),
                                                get_named_compile_time_arg_val("sp_idx"),
                                                get_named_compile_time_arg_val("sp_d0one"),
                                                get_named_compile_time_arg_val("sp_G"),
                                                get_named_compile_time_arg_val("sp_cap")>(
        TensorAccessor(sp_args, sp_addr), get_write_ptr(get_named_compile_time_arg_val("cb_sparsity")), g);
    const uint32_t ntot = lst.n * nblocks;

    const uint32_t sem_r_addr = get_semaphore(sem_r_id);
    volatile tt_l1_ptr uint32_t* sem_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_r_addr);
    const uint64_t snd_sem = get_noc_addr(snd_x, snd_y, get_semaphore(sem_s_id));
#ifdef AMM_SP_CRED
#ifdef AMM_SP_RES
#error "AMM_SP_CRED: a non-resident activation only"
#endif
    amm_sp::in0_recv_cred<cb_in0, block_tiles>(ntot, sem_r, snd_sem);  // SPM11: credits ahead of the flags
    return;
#endif
#ifdef AMM_SP_RES
    // the sender's replay rule (mm2d_in0_sender AMM_SP_RES): item j replays when its in0 batch is item j - 1's
    uint32_t j = 0, kb = 0;
#endif
    for (uint32_t blk = 0; blk < ntot; ++blk) {
        cb_reserve_back(cb_in0, block_tiles);
#ifdef AMM_SP_RES
        const bool rep = j > 0 && lst.aux[j] == lst.aux[j - 1];
        if (++kb == nblocks) {
            kb = 0;
            ++j;
        }
        if (rep) {
            cb_push_back(cb_in0, block_tiles);  // the slot still holds this K block of the same activation rows
            continue;
        }
#endif
        DeviceZoneScopedN("I0R_WAIT");
        noc_semaphore_set(sem_r, INVALID);
        noc_semaphore_inc(snd_sem, 1);
        noc_semaphore_wait(sem_r, VALID);
        cb_push_back(cb_in0, block_tiles);
    }
}
