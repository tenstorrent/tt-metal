// all-reduce lane, TRISC: result = (s0 + s1) + (s2 + s3) in chip order on every chip (bitwise equal replicas)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
constexpr uint32_t NP = get_compile_time_arg_val(1), PT = get_compile_time_arg_val(2);
constexpr uint32_t CB_RES = 8, CB_OWN = 9;
void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0), iters = get_arg_val<uint32_t>(1);
    uint32_t cb[4];
    for (uint32_t q = 0; q < 4; q++) cb[q] = q == me ? CB_OWN : q;
    compute_kernel_hw_startup(CB_OWN, CB_OWN, CB_RES);
    cb_reserve_back(CB_RES, NP * PT);  // generation 0 = the input
    cb_push_back(CB_RES, NP * PT);
    for (uint32_t it = 0; it < iters * NP; it++) {
        for (uint32_t q = 0; q < 4; q++) cb_wait_front(cb[q], PT);
        tile_regs_acquire();
        for (uint32_t q = 0; q < 4; q += 2) {
            add_init(cb[q], cb[q + 1], q > 0);
            for (uint32_t j = 0; j < PT; j++) add_tiles(cb[q], cb[q + 1], j, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_RES, PT);
        for (uint32_t j = 0; j < PT; j++) pack_tile(j, CB_RES);
        cb_push_back(CB_RES, PT);
        tile_regs_release();
        for (uint32_t q = 0; q < 4; q++) cb_pop_front(cb[q], PT);
    }
}
