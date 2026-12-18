// SPDX-License-Identifier: Apache-2.0
// MoE decode, COMBINE role (tt/moe/role.py): core k sums latent tiles [3k, 3k+3) of every row tile over the NW expert
// workers' partials (fp32, SFPU adds) and writes the chip partial slice to the red core: into its acc landing slot
// [rank] when the tiles belong to this chip's reduce-scatter slice, else into the red core's send buffer for the
// owning chip (+ the matching red semaphore).
//   part landing (CB over workers + combine cores): [NW][RT][3] fp32 [R,32] tiles
#include "../../fused/kernels/fused_common.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#endif

namespace {
constexpr uint32_t R = get_named_compile_time_arg_val("moe_R");
constexpr uint32_t RT = get_named_compile_time_arg_val("moe_RT");
constexpr uint32_t NW = get_named_compile_time_arg_val("moe_NW");
constexpr uint32_t cb_part = get_named_compile_time_arg_val("moe_cb_part");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("moe_cb_out");
constexpr uint32_t TB32 = R * 32 * 4;
}  // namespace

void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
#if defined(COMPILE_FOR_NCRISC)
    ncf::ArgCursor a{0, false};
    const uint32_t s_part = a.next();
    noc_semaphore_wait_min(ncf::sem_ptr(ncf::resolve_sem(s_part)), NW);
    tr.mark(0x101);
    cb_reserve_back(cb_part, NW * RT * 3);
    cb_push_back(cb_part, NW * RT * 3);
#elif defined(COMPILE_FOR_TRISC)
    compute_kernel_hw_startup(cb_part, cb_part, cb_out);
    cb_wait_front(cb_part, NW * RT * 3);
    cb_reserve_back(cb_out, RT * 3);
    // full-sync DEST (8 fp32 tiles): accumulator in 0, up to 7 partials per round in 1..7 (few inits)
    for (uint32_t i = 0; i < RT * 3; ++i) {  // i = rt * 3 + j
        tile_regs_acquire();
        copy_init(cb_part);
        copy_tile(cb_part, i, 0);
        for (uint32_t w0 = 1; w0 < NW; w0 += 7) {
            const uint32_t nw = NW - w0 < 7 ? NW - w0 : 7;
            copy_init(cb_part);
            for (uint32_t q = 0; q < nw; ++q) {
                copy_tile(cb_part, (w0 + q) * RT * 3 + i, 1 + q);
            }
            add_binary_tile_init();
            for (uint32_t q = 0; q < nw; ++q) {
                add_binary_tile(0, 1 + q, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_out, i);
        tile_regs_release();
    }
    cb_push_back(cb_out, RT * 3);
    tr.mark(0x301);
#elif defined(COMPILE_FOR_BRISC)
    ncf::ArgCursor a{0, false};
    const uint32_t dst = ncf::resolve_addr(a.next());  // first tile of row tile 0 on the red core
    const uint32_t rstride = a.next();                 // bytes between row tiles there
    const uint32_t red_x = a.next();
    const uint32_t red_y = a.next();
    const uint32_t sem = a.next();
    cb_wait_front(cb_out, RT * 3);
    const uint32_t src = get_read_ptr(cb_out);
    for (uint32_t rt = 0; rt < RT; ++rt) {
        noc_async_write(src + rt * 3 * TB32, get_noc_addr(red_x, red_y, dst + rt * rstride), 3 * TB32);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(red_x, red_y, ncf::resolve_sem(sem)), 1);
    noc_async_atomic_barrier();
    tr.mark(0x201);
#endif
}
