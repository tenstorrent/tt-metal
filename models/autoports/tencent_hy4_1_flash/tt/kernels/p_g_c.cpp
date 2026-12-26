// Prefill, glue, compute: per-tile work between two stages. Arguments: count, then 8 words per run of n tiles:
// operation, n, source, source stride, destination, destination stride, two more offsets (all bytes from the shared block's address)
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#include "p_sfpu.hpp"
enum : uint32_t { COPY = 0, GLU = 1, ROUTE = 2, ADD4 = 3 };
constexpr uint32_t IN = 0, O16 = 1, O32 = 2;
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <int p> struct copy16_ { static sfpi_inline void run() { dst_reg[p] = nearest16(dst_reg[p]); } };
PLANES(copy16, G_PLANES)
// columns 0-15 gate, 16-31 up -> silu(gate) up in columns 0-15
template <int q> struct glu_ { static sfpi_inline void run() {
    constexpr int p = q / 8 * 16 + q % 8;
    vFloat g = dst_reg[p];
    dst_reg[64] = g;
    vFloat y = sigmoid32(g);
    y = y * dst_reg[64];
    dst_reg[p] = nearest16(y * dst_reg[p + 8]);
} };
PLANES(glu, 16)
// tile 0 = logits, 1 = biases -> 0 = score, 1 = score + bias
template <int p> struct route_ { static sfpi_inline void run() {
    vFloat y = sigmoid32(dst_reg[p]);
    dst_reg[p] = y;
    dst_reg[32 + p] = y + dst_reg[32 + p];
} };
PLANES(route, 32)
template <int p> struct add4_ { static sfpi_inline void run() {
    vFloat s = vFloat(dst_reg[p]) + dst_reg[32 + p];
    s = s + dst_reg[64 + p];
    dst_reg[p] = nearest16(s + dst_reg[96 + p]);
} };
PLANES(add4, 32)
}  // namespace ckernel::sfpu
#endif
#define SFPU(fn) { MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, fn, 0, VectorMode::RC_custom))); }
inline void load(uint32_t at, uint32_t dst) {
    UNPACK((get_local_cb_interface(IN).fifo_rd_ptr = at >> 4));
    copy_tile(IN, 0, dst);
}
inline void store(uint32_t cb, uint32_t at, uint32_t dst) {
    PACK((get_local_cb_interface(cb).fifo_wr_ptr = at >> 4));
    pack_tile<true>(dst, cb, 0);
}
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), runs = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(IN, O16);
    copy_init(IN);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    uint32_t out = O16;
    for (uint32_t k = 0; k < runs; ++k) {
        uint32_t w[8];
        for (uint32_t i = 0; i < 8; ++i) w[i] = get_arg_val<uint32_t>(1 + 8 * k + i);
        const uint32_t op = w[0], o = op == ROUTE ? O32 : O16;
        if (o != out) pack_reconfig_data_format(out = o);
        for (uint32_t i = 0; i < w[1]; ++i) {
            const uint32_t s = B + w[2] + i * w[3], d = B + w[4] + i * w[5];
            tile_regs_acquire();
            load(s, 0);
#ifndef G_OUT8  // to bfp8 the packer rounds to nearest itself, from fp32
            if (op == COPY) SFPU(copy16);
#endif
            if (op == GLU) SFPU(glu);
            if (op == ROUTE) {
                load(B + w[6], 1);
                SFPU(route);
            }
            if (op == ADD4) {
                for (uint32_t c = 1; c < 4; ++c) load(s + c * w[6], c);
                SFPU(add4);
            }
            tile_regs_commit();
            tile_regs_wait();
            store(o, d, 0);
            if (op == ROUTE) store(O32, d + w[7], 1);
            tile_regs_release();
        }
    }
}
