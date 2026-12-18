// Chunked GDP prefill, phase 2 (serial scan, one core per (head, v tile)): S^T_{c+1} = A_c S^T_c + B_c, the state
// kept exact in fp32 and fed to the matrix engine as hi + lo tf32 parts. Full-sync DST (8 fp32 tiles): per chunk one
// pass: B_c -> dst 0..3, += A_c hi + A_c lo, then the split in place (hi = tf32(S) -> dst 4..7, lo = S - hi -> 0..3).
// hi / lo go to cb_hi / cb_lo (the next chunk's operands) and to cb_so (the writer: S^T_c as hi, lo for phase 3);
// after the last chunk S itself goes to cb_so (the final state). Runtime arg 0: chunks.
#include "chunk_compute.h"
#include "chunk_cbs.h"
#include "api/compute/copy_dest_values.h"
using namespace gc;
using namespace gcb;

// dst 0..3 = S -> hi in 4..7, lo in 0..3; pack hi, lo to cb_hi, cb_lo and (writer) cb_so
ALWI void split_pack() {
    for (uint32_t m = 0; m < 4; ++m) {
        GC_SFPU(ckernel::sfpu::gc_split_hi_lo<8>, m);  // one pass: hi -> 4 + m, lo -> m
    }
    tile_regs_commit();
    tile_regs_wait();
    packn(cb_hi, 4, 4);
    packn(cb_lo, 0, 4);
#ifdef GC_LO_BF16
    cb_reserve_back(cb_so, 4);
    pack_reconfig_data_format(cb_so);
    for (uint32_t m = 0; m < 4; ++m) {
        pack_tile(4 + m, cb_so);  // hi (fp32)
    }
    cb_push_back(cb_so, 4);
    cb_reserve_back(cb_sol, 4);
    pack_reconfig_data_format(cb_sol);
    for (uint32_t m = 0; m < 4; ++m) {
        pack_tile(m, cb_sol);  // lo (bf16)
    }
    cb_push_back(cb_sol, 4);
#else
    cb_reserve_back(cb_so, 8);
    pack_reconfig_data_format(cb_so);
    for (uint32_t m = 0; m < 8; ++m) {
        pack_tile((m + 4) & 7, cb_so);  // hi 0..3, then lo 0..3
    }
    cb_push_back(cb_so, 8);
#endif
}

void kernel_main() {
    const uint32_t nch = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_ain, cb_hi, cb_so);
    // the initial state
    cb_wait_front(cb_s0, 4);
    acq();
    cp_init(cb_s0);
    for (uint32_t m = 0; m < 4; ++m) {
        copy_tile(cb_s0, m, m);
    }
    split_pack();
    rel();
    cb_pop_front(cb_s0, 4);
    for (uint32_t c = 0; c < nch; ++c) {
        {
            GC_ZONE("c2-wait");
            cb_wait_front(cb_ain, 16);
            cb_wait_front(cb_bin, 4);
            cb_wait_front(cb_hi, 4);
            cb_wait_front(cb_lo, 4);
        }
        GC_ZONE("c2-step");
        acq();
        cp_init(cb_bin);
        for (uint32_t m = 0; m < 4; ++m) {
            copy_tile(cb_bin, m, m);
        }
        mm_init(cb_ain, cb_hi);
        for (uint32_t m = 0; m < 4; ++m) {
            for (uint32_t k = 0; k < 4; ++k) {
                matmul_tiles(cb_ain, cb_hi, m * 4 + k, k, m);
            }
        }
        mm_init_lo(cb_ain, cb_lo);
        for (uint32_t m = 0; m < 4; ++m) {
            for (uint32_t k = 0; k < 4; ++k) {
                matmul_lo(cb_ain, cb_lo, m * 4 + k, k, m);
            }
        }
        cb_pop_front(cb_ain, 16);
        cb_pop_front(cb_bin, 4);
        cb_pop_front(cb_hi, 4);
        cb_pop_front(cb_lo, 4);
        if (c + 1 < nch) {
            split_pack();
        } else {
            commit();
            packn(cb_so, 0, 4);  // the final state
        }
        rel();
    }
}
