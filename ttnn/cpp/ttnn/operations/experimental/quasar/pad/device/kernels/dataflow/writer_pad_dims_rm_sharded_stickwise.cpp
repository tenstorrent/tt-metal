// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 port of the width-only (stickwise) sharded pad writer (private to
// PadRmShardedWidthOnlyProgramFactory). Device-side NoC logic is unchanged; resource access moves to
// the Metal 2.0 named handles (dfb::/args::):
//   - c_16 output shard -> dfb::cb_output_shard (borrowed-from-output; writer PRODUCER, reader CONSUMER). The
//     shard is addressed through tensor::output: on Quasar DM a DFB pointer is the uncached L1 alias, which the
//     NoC doesn't take.
//   - c_1 pad stick     -> scratch::pad (writer-private scratchpad; no longer a self-loop DFB, which Gen2 rejects).
#include <stdint.h>
#include <type_traits>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#if !defined(ARCH_QUASAR)
// ckernel.h is unusable from a Quasar DM build and Quasar has no load_blocking.
#include "ckernel.h"
#endif

// Fill the pad stick with the padding value, viewing the scratchpad as elements of the padding value's size. The NoC
// writes that copy the stick out read it from L1, so the stores must reach L1 first. On Quasar DM the scoped lock's
// release flushes them from the RISC's caches. On WH/BH a load waits for an earlier store only if it starts at the
// same address, so the last element stored is read back at its own width.
template <uint32_t padding_value_num_bytes, uint32_t num_bytes>
FORCE_INLINE void fill_pad_with_padding_value(
    const ScratchpadBindingToken& pad_token, const uint32_t padding_value_as_u32) {
    static_assert(
        padding_value_num_bytes == 2 || padding_value_num_bytes == 4, "padding_value_num_bytes is not 2 or 4");
    using T = std::conditional_t<padding_value_num_bytes == 4, uint32_t, uint16_t>;
    constexpr uint32_t num_elts =
        num_bytes / padding_value_num_bytes;  // constexpr so that this division happens once on host

    const Scratchpad<volatile T> pad(pad_token);
    {
        const auto pad_lock = pad.scoped_lock(0, num_elts);
        for (uint32_t i = 0; i < num_elts; i++) {
            pad[i] = static_cast<T>(padding_value_as_u32);
        }
    }
#if !defined(ARCH_QUASAR)
    (void)ckernel::load_blocking(&pad[num_elts - 1]);
#endif
}

void kernel_main() {
    constexpr uint32_t padded_stick_bytes = get_arg(args::padded_stick_bytes);
    // The output rows sit at the aligned page stride, the same step the reader takes.
    constexpr uint32_t padded_stick_step = get_arg(args::padded_stick_step);
    constexpr uint32_t padded_shard_height = get_arg(args::padded_shard_height);
    constexpr uint32_t padding_value_as_u32 = get_arg(args::padding_value_as_u32);
    constexpr uint32_t padding_value_num_bytes = get_arg(args::padding_value_num_bytes);

    DataflowBuffer cb_output_shard(dfb::cb_output_shard);
    Scratchpad<uint8_t> pad(scratch::pad);
    const auto s_out = TensorAccessor(tensor::output);

    Noc noc;

    cb_output_shard.reserve_back(padded_shard_height);

    fill_pad_with_padding_value<padding_value_num_bytes, padded_stick_bytes>(scratch::pad, padding_value_as_u32);

    uint32_t output_stick_addr = noc_address_backend::extract_local_address(s_out.get_noc_addr(0));
    for (uint32_t h = 0; h < padded_shard_height; h++) {
        noc.async_write(
            pad,
            UnicastEndpoint{},
            padded_stick_bytes,
            {.offset_bytes = 0},
            {.noc_x = (uint32_t)my_x[noc.get_noc_id()],
             .noc_y = (uint32_t)my_y[noc.get_noc_id()],
             .addr = output_stick_addr});
        noc.async_write_barrier();

        cb_output_shard.push_back(1);

        output_stick_addr += padded_stick_step;
    }
}
