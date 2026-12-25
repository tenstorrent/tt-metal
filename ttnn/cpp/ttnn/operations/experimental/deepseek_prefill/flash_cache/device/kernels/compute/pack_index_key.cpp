// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/bcast.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/common/kernels/round_bfp.hpp"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#endif

void kernel_main() {
    constexpr uint32_t input = 0, scale = 1, decoded = 2, output = 3;
    compute_kernel_hw_startup(input, output);
    CircularBuffer count(4);
    count.wait_front(1);
    const bool incoming = count.read_tile_value(0, 0) != 0;
    count.pop_front(1);
    if (!incoming) {
        return;
    }
    // Match per_token_cast_back: unpack E4M3 to FP32 DEST then multiply the
    // decoded tile and the original FP32 per-row scale at HiFi4.
    pack_reconfig_data_format(decoded);
    copy_init(input);
    cb_wait_front(input, 1);
    cb_reserve_back(decoded, 1);
    tile_regs_acquire();
    copy_tile(input, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, decoded);
    tile_regs_release();
    cb_push_back(decoded, 1);
    cb_pop_front(input, 1);

    reconfig_data_format(decoded, scale);
    mul_bcast_cols_init(decoded, scale);
    pack_reconfig_data_format(output);
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    cb_wait_front(decoded, 1);
    cb_wait_front(scale, 1);
    cb_reserve_back(output, 1);
    tile_regs_acquire();
    mul_tiles_bcast_cols(decoded, scale, 0, 0, 0);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::ckv_round_bfp_face<7>, 0, VectorMode::RC)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, output);
    tile_regs_release();
    cb_push_back(output, 1);
    cb_pop_front(decoded, 1);
    cb_pop_front(scale, 1);
}
