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
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

#define u16_l1_ptr volatile tt_l1_ptr uint16_t*
#define u32_l1_ptr volatile tt_l1_ptr uint32_t*

// Fill the pad stick with the padding value. The scoped lock's release makes the stores visible to the NoC
// writes that copy the stick out: on Quasar DM they land in the RISC's caches, and the release flushes them to L1
// (it does nothing on WH/BH).
template <uint32_t padding_value_num_bytes, uint32_t num_bytes>
inline __attribute__((always_inline)) void fill_pad_with_padding_value(
    const Scratchpad<uint8_t>& pad, const uint32_t padding_value_as_u32) {
    constexpr uint32_t num_elts =
        num_bytes / padding_value_num_bytes;  // constexpr so that this division happens once on host
    const auto pad_lock = pad.scoped_lock(0, num_bytes);

    if constexpr (padding_value_num_bytes == 4) {
        u32_l1_ptr pad_as_u32 = reinterpret_cast<u32_l1_ptr>(&pad[0]);
        for (uint32_t i = 0; i < num_elts; i++) {
            pad_as_u32[i] = padding_value_as_u32;
        }
    } else if constexpr (padding_value_num_bytes == 2) {
        uint16_t padding_value_as_u16 = static_cast<uint16_t>(padding_value_as_u32);
        u16_l1_ptr pad_as_u16 = reinterpret_cast<u16_l1_ptr>(&pad[0]);
        for (uint32_t i = 0; i < num_elts; i++) {
            pad_as_u16[i] = padding_value_as_u16;
        }
    } else {
        static_assert(
            padding_value_num_bytes == 2 || padding_value_num_bytes == 4, "padding_value_num_bytes is not 2 or 4");
    }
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

    fill_pad_with_padding_value<padding_value_num_bytes, padded_stick_bytes>(pad, padding_value_as_u32);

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
