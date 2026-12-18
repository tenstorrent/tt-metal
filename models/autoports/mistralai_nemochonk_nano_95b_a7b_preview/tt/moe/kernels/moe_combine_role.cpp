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
#ifdef TRISC_MATH
#include "moe_sfpu.h"
#endif
#endif

namespace {
constexpr uint32_t R = get_named_compile_time_arg_val("moe_R");
constexpr uint32_t RT = get_named_compile_time_arg_val("moe_RT");
constexpr uint32_t NW = get_named_compile_time_arg_val("moe_NW");
constexpr uint32_t CT = get_named_compile_time_arg_val("moe_CT");  // latent tiles per combine core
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
    cb_reserve_back(cb_part, NW * RT * CT);
    cb_push_back(cb_part, NW * RT * CT);
#elif defined(COMPILE_FOR_TRISC)
    compute_kernel_hw_startup(cb_part, cb_part, cb_out);
    cb_wait_front(cb_part, NW * RT * CT);
    cb_reserve_back(cb_out, RT * CT);
    // full-sync DEST (8 fp32 tiles): partials copied into 0..7 (0 = running sum), one SFPU sum pass per round (unpack
    // and SFPU inits once: only copies and the SFPU sum run in the loop)
    copy_init(cb_part);
    MATH(moe_sfpu::init());
    for (uint32_t i = 0; i < RT * CT; ++i) {  // i = rt * CT + j
        tile_regs_acquire();
        uint32_t w = 0;
        while (w < NW) {
            const uint32_t first = w == 0 ? 0 : 1;
            const uint32_t nw = NW - w < 8 - first ? NW - w : 8 - first;
            for (uint32_t q = 0; q < nw; ++q) {
                copy_tile(cb_part, (w + q) * RT * CT + i, first + q);
            }
            MATH(moe_sfpu::sum<moe_sfpu::it_for<R>>(0, first + nw));
            w += nw;
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_out, i);
        tile_regs_release();
    }
    cb_push_back(cb_out, RT * CT);
    tr.mark(0x301);
#elif defined(COMPILE_FOR_BRISC)
    ncf::ArgCursor a{0, false};
    const uint32_t lead = a.next();  // combine core 0 relays the routers' route records to the experts (1 multicast)
    if (lead) {
        const uint32_t s_rlead = a.next();
        const uint32_t routes = a.next();
        const uint32_t nbytes = a.next();
        ncf::Dest d;
        d.load(a);
        noc_semaphore_wait_min(ncf::sem_ptr(ncf::resolve_sem(s_rlead)), lead);
        tr.mark(0x200);
        d.write(routes, 0, nbytes);
        d.signal();
        tr.mark(0x202);
    }
    const uint32_t dst = ncf::resolve_addr(a.next());  // first tile of row tile 0 on the red core
    const uint32_t rstride = a.next();                 // bytes between row tiles there
    const uint32_t red_x = a.next();
    const uint32_t red_y = a.next();
    const uint32_t sem = a.next();
    cb_wait_front(cb_out, RT * CT);
    const uint32_t src = get_read_ptr(cb_out);
    for (uint32_t rt = 0; rt < RT; ++rt) {
        noc_async_write(src + rt * CT * TB32, get_noc_addr(red_x, red_y, dst + rt * rstride), CT * TB32);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(red_x, red_y, ncf::resolve_sem(sem)), 1);
    noc_async_atomic_barrier();
    tr.mark(0x201);
#endif
}
