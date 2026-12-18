// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention ring core, compute: format conversion only, through the eltwise chain helper.
//   phase A: old ring tiles bf8 -> bf16 (exact), cb_rin -> cb_rout
//   phase B: new ring tiles bf16 -> bf8 (packer rounding), cb_nin -> cb_nout
// Tile counts are fixed (independent of the chunk): the reader pads phase B to RING_NEW_TILES position tiles.
//
// Phase B truncates each value to 6 fraction bits in DEST before the bf8 pack (a chain UnaryOp element over the
// SFPU bitwise AND): the packer derives a 16-value group's shared exponent after rounding, so a group maximum like
// 1.99 rounds up to 2.0 and coarsens the whole group to twice the step (measured: 1.5-step errors). With the bits
// the packer would round already zero, the shared exponent is the group max's and every value lands within one
// bf8 step of its bf16 value (the ring contract).

#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/bitwise.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/operations/swa_halo_attention/device/kernels/swa_halo_attention_args.hpp"

namespace {
// Keep sign, exponent and the top 6 fraction bits of an fp32 DEST value (bfloat8_b holds 6 fraction bits).
template <compute_kernel_lib::Dst Slot = compute_kernel_lib::Dst::D0>
struct TruncToBf8 : compute_kernel_lib::UnaryOp<TruncToBf8<Slot>, Slot> {
    static ALWI void init() { bitwise_and_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        bitwise_and_tile<DataFormat::Int32>(compute_kernel_lib::to_u32(Slot) + slot_offset, 0xFFFE0000u);
    }
};
}  // namespace

void kernel_main() {
    DeviceZoneScopedN("SWA-RING_COMPUTE");
    using namespace compute_kernel_lib;
    using namespace swa_halo_attention;
    constexpr uint32_t cb_rin = get_compile_time_arg_val(ring_compute_ct::CB_RIN);
    constexpr uint32_t cb_rout = get_compile_time_arg_val(ring_compute_ct::CB_ROUT);
    constexpr uint32_t cb_nin = get_compile_time_arg_val(ring_compute_ct::CB_NIN);
    constexpr uint32_t cb_nout = get_compile_time_arg_val(ring_compute_ct::CB_NOUT);
    constexpr uint32_t kv_t = get_compile_time_arg_val(ring_compute_ct::KV_T);
    constexpr uint32_t old_rows = get_compile_time_arg_val(ring_compute_ct::OLD_ROWS);
    constexpr uint32_t new_rows = get_compile_time_arg_val(ring_compute_ct::NEW_ROWS);

    DataflowBuffer rin(cb_rin), rout(cb_rout), nin(cb_nin), nout(cb_nout);
    compute_kernel_hw_startup(cb_rin, cb_rout);
    eltwise_chain(
        IterationShape::tiles(old_rows * kv_t), CopyTile<input(cb_rin)>{rin}, PackTile<output(cb_rout)>{rout});
    eltwise_chain(
        IterationShape::tiles(new_rows * kv_t),
        CopyTile<input(cb_nin)>{nin},
        TruncToBf8<>{},
        PackTile<output(cb_nout)>{nout});
}
