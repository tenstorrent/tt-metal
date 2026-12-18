// Chunked GDP prefill, phase 2 (serial scan, one core per (head, v tile)): S^T_{c+1} = A_c S^T_c + B_c, the state
// kept exact in fp32 and fed to the matrix engine as hi + lo tf32 parts. Emits S^T_c (chunk start) for every chunk,
// then the final state. Runtime arg 0: chunks.
#include "chunk_compute.h"
#include "chunk_cbs.h"
using namespace gc;
using namespace gcb;
void kernel_main() {
    const uint32_t nch = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_ain, cb_hi, cb_so);
    // the initial state into cb_s (the CB the loop packs back into: one producer per CB)
    cb_wait_front(cb_s0, 4);
    acq();
    cp_init(cb_s0);
    for (uint32_t m = 0; m < 4; ++m) {
        copy_tile(cb_s0, m, m);
    }
    commit();
    packn(cb_s, 0, 4);
    rel();
    cb_pop_front(cb_s0, 4);
    for (uint32_t c = 0; c < nch; ++c) {
        cb_wait_front(cb_s, 4);
        split_hi_lo(cb_s, 4, cb_hi, cb_lo, cb_so);
        cb_pop_front(cb_s, 4);
        cb_wait_front(cb_ain, 16);
        cb_wait_front(cb_bin, 4);
        cb_wait_front(cb_hi, 4);
        cb_wait_front(cb_lo, 4);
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
        mm_init(cb_ain, cb_lo);
        for (uint32_t m = 0; m < 4; ++m) {
            for (uint32_t k = 0; k < 4; ++k) {
                matmul_tiles(cb_ain, cb_lo, m * 4 + k, k, m);
            }
        }
        commit();
        packn(cb_s, 0, 4);
        rel();
        cb_pop_front(cb_ain, 16);
        cb_pop_front(cb_bin, 4);
        cb_pop_front(cb_hi, 4);
        cb_pop_front(cb_lo, 4);
    }
    // final state
    cb_wait_front(cb_s, 4);
    acq();
    cp_init(cb_s);
    for (uint32_t m = 0; m < 4; ++m) {
        copy_tile(cb_s, m, m);
    }
    commit();
    packn(cb_so, 0, 4);
    rel();
    cb_pop_front(cb_s, 4);
}
