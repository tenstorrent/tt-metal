// Probe: matmul_block throughput with resident CBs (no data movement). in0 [TH,32] tiles, in1 32x32 tiles.
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t CT = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t REPS = get_compile_time_arg_val(3);
    constexpr uint32_t in0 = 0, in1 = 1, out = 16;
    compute_kernel_hw_startup(in0, in1, out);
    matmul_block_init(in0, in1, false, CT, 1, K);
    for (uint32_t r = 0; r < REPS; ++r) {
        for (uint32_t nb = 0; nb < NB; ++nb) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < K; ++k) {
                matmul_block(in0, in1, k, k * CT, 0, false, CT, 1, K);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < CT; ++t) {
                pack_tile(t, out, t);
            }
            tile_regs_release();
        }
    }
}
