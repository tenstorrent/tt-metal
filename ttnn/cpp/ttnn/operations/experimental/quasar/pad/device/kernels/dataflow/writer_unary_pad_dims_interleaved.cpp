// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#if !defined(ARCH_QUASAR)
// ckernel.h is unusable from a Quasar DM build and Quasar has no load_blocking.
#include "ckernel.h"
#endif

void kernel_main() {
    const uint32_t num_unpadded_W = get_arg(args::num_unpadded_W);
    const uint32_t num_padded_Wt = get_arg(args::num_padded_Wt);
    const uint32_t num_unpadded_Z = get_arg(args::num_unpadded_Z);
    const uint32_t num_padded_Zt = get_arg(args::num_padded_Zt);
    const uint32_t num_unpadded_Yt = get_arg(args::num_unpadded_Yt);
    const uint32_t num_padded_Yt = get_arg(args::num_padded_Yt);
    const uint32_t num_unpadded_Xt = get_arg(args::num_unpadded_Xt);
    const uint32_t num_padded_Xt = get_arg(args::num_padded_Xt);
    constexpr uint32_t pad_value = get_arg(args::pad_value);

    const auto s1 = TensorAccessor(tensor::output);
    Noc noc;
    DataflowBuffer cb_out0(dfb::src0);
    Scratchpad<volatile uint32_t> pad(scratch::pad);

    const uint32_t tile_size = cb_out0.get_entry_size();

    // Fill the pad tile with the pad value. The scoped lock's release makes the stores visible to the NoC
    // writes below: on Quasar DM they land in the RISC's caches, and the release flushes them to L1 (it does
    // nothing on WH/BH).
    {
        const uint32_t num_elems = tile_size / sizeof(uint32_t);
        const auto pad_lock = pad.scoped_lock(0, num_elems);
        for (uint32_t z = 0; z < num_elems; z++) {
            pad[z] = pad_value;
        }
    }
    // The NoC writes below source the words just stored, so the stores must reach L1 first.
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    flush_l2_cache_range(static_cast<uintptr_t>(pad_buffer_l1_addr), static_cast<size_t>(tile_size));
#else
    (void)ckernel::load_blocking(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pad_buffer_l1_addr) +
        (tile_size + sizeof(uint32_t) - 1) / sizeof(uint32_t) - 1);
#endif

    uint32_t src_tile_id = 0;
    uint32_t dst_tile_id = 0;

    auto pad_tiles = [&](uint32_t num_tiles) {
        for (uint32_t pad_tile = 0; pad_tile < num_tiles; pad_tile++) {
            noc.async_write(pad, s1, tile_size, {.offset_bytes = 0}, {.page_id = dst_tile_id, .offset_bytes = 0});
            dst_tile_id++;
        }
        noc.async_write_barrier();
    };

    for (uint32_t w = 0; w < num_unpadded_W; w++) {
        for (uint32_t z = 0; z < num_unpadded_Z; z++) {
            for (uint32_t yt = 0; yt < num_unpadded_Yt; yt++) {
                for (uint32_t xt = 0; xt < num_unpadded_Xt; xt++) {
                    cb_out0.wait_front(1);
                    noc.async_write(
                        cb_out0, s1, tile_size, {.offset_bytes = 0}, {.page_id = dst_tile_id, .offset_bytes = 0});
                    noc.async_write_barrier();
                    cb_out0.pop_front(1);
                    dst_tile_id++;
                }
                pad_tiles(num_padded_Xt);
            }
            pad_tiles(num_padded_Yt);
        }
        pad_tiles(num_padded_Zt);
    }
    pad_tiles(num_padded_Wt);
}
