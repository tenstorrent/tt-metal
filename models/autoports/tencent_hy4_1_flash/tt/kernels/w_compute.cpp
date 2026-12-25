// W core, compute: multiplies the segments of the weight stream in place in the ring.
// Segment (8 words): in rows, out columns, block columns, half tiles, bfp4, in0 offset, out offset, stream bytes.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"

constexpr uint32_t BURST = 16384, SYNC = get_compile_time_arg_val(0), SLOTS = get_compile_time_arg_val(1), NSEG = get_compile_time_arg_val(2);
constexpr uint32_t W0 = 0, I0 = 4, O0 = 6;  // weights: bfp8 32, bfp8 16, bfp4 32, bfp4 16; in0: 32, 16; out: 32, 16
constexpr uint32_t WBYTES[4] = {1088, 544, 576, 288};

inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    const uint32_t ring = get_common_arg_val<uint32_t>(0), in0 = get_common_arg_val<uint32_t>(1), out = get_common_arg_val<uint32_t>(2);
    [[maybe_unused]] volatile uint32_t* res = reinterpret_cast<volatile uint32_t*>(get_common_arg_val<uint32_t>(3));
    compute_kernel_hw_startup<SrcOrder::Reverse>(I0, W0, O0);
    uint32_t shape = 0;  // tile height programmed now: 0 = 32 rows, 1 = 16
    uint32_t off = 0, freed = 0;  // stream position in bytes, bursts given back
    for (uint32_t s = 0; s < NSEG; ++s) {
        const uint32_t a = 4 + s * 8;
        const uint32_t nr = get_common_arg_val<uint32_t>(a), nc = get_common_arg_val<uint32_t>(a + 1), ct = get_common_arg_val<uint32_t>(a + 2);
        const uint32_t half = get_common_arg_val<uint32_t>(a + 3), f = get_common_arg_val<uint32_t>(a + 4) * 2 + half;
        const uint32_t w = W0 + f, i = I0 + half, o = O0 + half, tb = WBYTES[f], start = off;
        if (half != shape) {  // tile geometry changes too: the plain reconfig leaves it as it was (wrong values)
            reconfig_full_operand<SrcOrder::Reverse>(i, w);
            pack_reconfig_data_format<true>(o);
            shape = half;
        } else {
            reconfig_data_format<SrcOrder::Reverse>(i, w);
            pack_reconfig_data_format(o);
        }
        UNPACK((get_local_cb_interface(i).fifo_rd_ptr = (in0 + get_common_arg_val<uint32_t>(a + 5)) >> 4));
        PACK((get_local_cb_interface(o).fifo_wr_ptr = (out + get_common_arg_val<uint32_t>(a + 6)) >> 4));
        uint32_t cur = 0;
        for (uint32_t c = 0; c < nc; c += ct) {
            const uint32_t cc = nc - c < ct ? nc - c : ct;
            if (cc != cur) {
                matmul_block_init(i, w, 0, cc, 1, nr);
                cur = cc;
            }
            tile_regs_acquire();
            for (uint32_t k = 0; k < nr; ++k) {
                const uint32_t end = off + cc * tb;
                cb_wait_front(SYNC, (end + BURST - 1) / BURST - freed);
                UNPACK((get_local_cb_interface(w).fifo_rd_ptr = (ring + off % (SLOTS * BURST)) >> 4));
                matmul_block(i, w, k, 0, 0, 0, cc, 1, nr);
                off = end;
                if (off / BURST > freed) {
                    cb_pop_front(SYNC, off / BURST - freed);
                    freed = off / BURST;
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cc; ++j) pack_tile<true>(j, o, c + j);
            tile_regs_release();
        }
        off = start + get_common_arg_val<uint32_t>(a + 7);  // skip the alignment padding
        if (off / BURST > freed) {
            cb_wait_front(SYNC, off / BURST - freed);
            cb_pop_front(SYNC, off / BURST - freed);
            freed = off / BURST;
        }
        PACK((ckernel::tensix_sync()));  // the RISC runs ahead of the packer; stamp when it has finished
        PACK((res[4 + s] = now()));
    }
    if (off % BURST) {
        cb_wait_front(SYNC, 1);
        cb_pop_front(SYNC, 1);
    }
}
