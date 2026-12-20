// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/dataflow/circular_buffer.h"

// One 1x2 matmul whose unpack init takes TTSYNC_GATE_INIT and whose call takes TTSYNC_GATE_CALL as the Auto TTSync
// value (test_matmul_ttsync_gate.cpp). The tiles' contents are not read back. The defines pick how the two are run:
// - none: matmul_block_init and matmul_block, on all threads;
// - TTSYNC_GATE_UNPACK_ONLY: the same, with the call on the unpack thread only, so an assert there leaves no other
//   thread inside the matmul;
// - TTSYNC_GATE_LLK_INIT: a second unpack init through llk_unpack_AB_matmul_init with that value, after
//   matmul_block_init;
// - TTSYNC_GATE_LLK: the unpack init and call of llk_unpack_AB_matmul_api.h alone.
void kernel_main() {
    constexpr std::uint32_t in0 = tt::CBIndex::c_0;
    constexpr std::uint32_t in1 = tt::CBIndex::c_1;
    constexpr std::uint32_t out = tt::CBIndex::c_16;
    constexpr std::uint32_t ct_dim = 2;

    for (const std::uint32_t cb : {in0, in1}) {
        CircularBuffer buffer(cb);
        buffer.reserve_back(ct_dim);
        buffer.push_back(ct_dim);
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out);

#ifdef TTSYNC_GATE_LLK
    UNPACK((llk_unpack_AB_matmul_init<TTSYNC_GATE_INIT>(in0, in1, 0, ct_dim, 1, 1)));
    UNPACK((llk_unpack_AB_matmul<TTSYNC_GATE_CALL>(in0, in1, 0, 0, ct_dim, 1, 1)));
#else
    matmul_block_init<false, TTSYNC_GATE_INIT>(in0, in1, 0, ct_dim, 1, 1);
#ifdef TTSYNC_GATE_LLK_INIT
    UNPACK((llk_unpack_AB_matmul_init<TTSYNC_GATE_LLK_INIT>(in0, in1, 0, ct_dim, 1, 1)));
#endif
#ifdef TTSYNC_GATE_UNPACK_ONLY
    UNPACK((matmul_block<false, TTSYNC_GATE_CALL>(in0, in1, 0, 0, 0, false, ct_dim, 1, 1)));
#else
    tile_regs_acquire();
    matmul_block<false, TTSYNC_GATE_CALL>(in0, in1, 0, 0, 0, false, ct_dim, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
#endif
#endif
}
