// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC Sinkhorn normalisations, the same tile sequence as ops_magi2.MHCSinkhorn's ttnn ops: per token-tile and
// per step k (2 * iters steps, column sums first),
//     s = m @ K_k            (FPU matmul, HiFi4, fp32 dest; K = 0/1 column-sum / row-sum matrix, as ttnn.matmul)
//     m = m / (s + eps)      (fp32 SFPU add and divide, m copied to dest exactly, as ttnn.add / ttnn.divide)
// m lives in two fp32 CBs written together: *_MM feeds the matmul, *_CP the unpack-to-dest copy (fp32 exact).
// The reader's CBs (IN_*: logits and row maxima) feed logits_to_m, which writes this kernel's own CBs (A_*) for the
// steps; the last step packs to OUT. BATCH units go through the steps together (one dest acquire and one pack per
// step for all of them: 2 dest tiles per unit, full sync); the per-tile ops are unchanged.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/reconfig_data_format.h"
#include "work_split.hpp"

namespace {
constexpr uint32_t F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t BF16 = static_cast<uint32_t>(DataFormat::Float16_b);

constexpr uint32_t CB_IN_MM = get_compile_time_arg_val(0);
constexpr uint32_t CB_IN_CP = get_compile_time_arg_val(1);
constexpr uint32_t CB_K = get_compile_time_arg_val(2);
constexpr uint32_t CB_A_MM = get_compile_time_arg_val(3);
constexpr uint32_t CB_A_CP = get_compile_time_arg_val(4);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(5);
constexpr uint32_t STEPS = get_compile_time_arg_val(6);  // 2 * iterations
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(7);
constexpr uint32_t BATCH = get_compile_time_arg_val(8);
static_assert(BATCH >= 1 && 2 * BATCH <= 8, "2 dest tiles per unit");

#include "sinkhorn_steps.inc"

}  // namespace

void kernel_main() {
    // the matmul operands' formats (CB_IN_MM only unpacks to dest)
    compute_kernel_hw_startup(CB_A_MM, CB_K, CB_OUT);
    const uint32_t count = core_work().count;
    CircularBuffer cbk(CB_K);
    cbk.wait_front(2);  // tile 0: column sums, tile 1: row sums
    for (uint32_t t = 0; t < count; t += BATCH) {
        const uint32_t nb = count - t < BATCH ? count - t : BATCH;
        for (uint32_t b = 0; b < nb; ++b) {
            logits_to_m();
        }
        for (uint32_t k = 0; k < STEPS; ++k) {
            step(nb, k & 1, k + 1 == STEPS);
        }
    }
    cbk.pop_front(2);
}
