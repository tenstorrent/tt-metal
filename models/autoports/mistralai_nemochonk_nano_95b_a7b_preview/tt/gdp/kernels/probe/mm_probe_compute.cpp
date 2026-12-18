// Matrix-engine probe for the chunked GDP recurrence: `iters` times, C[Mt x Nt] = A[Mt x Kt] @ B[Kt x Nt] (+ the
// same with a second A, "hi/lo" exact-fp32 split, when `split`), DST blocks of up to 4 output tiles, packed to cb_o.
// Operands are never popped (timing only). Runtime args: Mt, Nt, Kt, split, iters.
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t Mt = get_arg_val<uint32_t>(0), Nt = get_arg_val<uint32_t>(1), Kt = get_arg_val<uint32_t>(2);
    const uint32_t split = get_arg_val<uint32_t>(3), iters = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_a = 0, cb_b = 1, cb_o = 16;
    compute_kernel_hw_startup(cb_a, cb_b, cb_o);
    matmul_init(cb_a, cb_b);
    cb_wait_front(cb_a, 2 * Mt * Kt);
    cb_wait_front(cb_b, Kt * Nt);
    for (uint32_t it = 0; it < iters; ++it) {
        for (uint32_t m = 0; m < Mt; ++m) {
            for (uint32_t n0 = 0; n0 < Nt; n0 += 4) {
                const uint32_t nb = Nt - n0 < 4 ? Nt - n0 : 4;
                tile_regs_acquire();
                for (uint32_t s = 0; s <= split; ++s) {
                    for (uint32_t k = 0; k < Kt; ++k) {
                        for (uint32_t n = 0; n < nb; ++n) {
                            matmul_tiles(cb_a, cb_b, s * Mt * Kt + m * Kt + k, k * Nt + n0 + n, n);
                        }
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_o, nb);
                for (uint32_t n = 0; n < nb; ++n) {
                    pack_tile(n, cb_o);
                }
                cb_push_back(cb_o, nb);
                tile_regs_release();
                cb_wait_front(cb_o, nb);
                cb_pop_front(cb_o, nb);
            }
        }
    }
}
