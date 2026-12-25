// helpers of the boundary's compute kernels: tiles at explicit L1 addresses through format-only CBs
#pragma once
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#include "bnd.hpp"
#define BSFPU(fn) { MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, fn, 0, VectorMode::RC_custom))); }
inline void rd_at(uint32_t cb, uint32_t addr) { UNPACK((get_local_cb_interface(cb).fifo_rd_ptr = addr >> 4)); }
inline void wr_at(uint32_t cb, uint32_t addr) { PACK((get_local_cb_interface(cb).fifo_wr_ptr = addr >> 4)); }
inline void load(uint32_t addr, uint32_t dst) { rd_at(bnd::C_DST, addr); copy_tile(bnd::C_DST, 0, dst); }
inline void begin_sfpu(uint32_t cb = bnd::C_DST) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
}
inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
