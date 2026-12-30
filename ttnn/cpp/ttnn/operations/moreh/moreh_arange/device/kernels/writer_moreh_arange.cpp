// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdlib>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "internal/local_mem/address_access.h"
#include "api/numeric/bfloat16.h"

#define TILE_WIDTH 32

void kernel_main() {
    uint32_t tile_offset = get_arg(args::tile_offset);
    uint32_t num_tiles = get_arg(args::num_tiles);
    uint32_t start = get_arg(args::start);
    uint32_t step = get_arg(args::step);

    const auto s0 = TensorAccessor(tensor::output);

    union value {
        float f;
        uint32_t u;
    };
    value start_u, step_u;

    start_u.u = start;
    step_u.u = step;

    Noc noc;
    Scratchpad<uint8_t> out(scratch::out);
    uint32_t num_bytes_per_tile = out.size_in_bytes();

    for (uint32_t t = 0; t < num_tiles; t++) {
        uint32_t tile_idx = tile_offset + t;

#ifdef OUTPUT_DTYPE_BFLOAT16
        Scratchpad<uint16_t> ptr(scratch::out);
        for (uint32_t w = 0; w < 16; w++) {
            int32_t idx = w + tile_idx * TILE_WIDTH;
            value val;
            val.f = start_u.f + step_u.f * idx;
            ptr[w] = fp32_to_bf16(val.f);
        }
        for (uint32_t w = 0; w < 16; w++) {
            int32_t idx = (w + 16) + tile_idx * TILE_WIDTH;
            value val;
            val.f = start_u.f + step_u.f * idx;
            ptr[w + 256] = fp32_to_bf16(val.f);
        }
#endif
#ifdef OUTPUT_DTYPE_INT32
        // start and step are int32 bit patterns; wrap-around uint32 math equals int32 math.
        Scratchpad<uint32_t> ptr(scratch::out);
        for (uint32_t w = 0; w < 16; w++) {
            int32_t idx = w + tile_idx * TILE_WIDTH;
            ptr[w] = start + step * static_cast<uint32_t>(idx);
        }
        for (uint32_t w = 0; w < 16; w++) {
            int32_t idx = (w + 16) + tile_idx * TILE_WIDTH;
            ptr[w + 256] = start + step * static_cast<uint32_t>(idx);
        }
#endif
#ifdef OUTPUT_DTYPE_FLOAT32
        Scratchpad<uint32_t> ptr(scratch::out);
        for (uint32_t w = 0; w < 16; w++) {
            int32_t idx = w + tile_idx * TILE_WIDTH;
            value val;
            val.f = start_u.f + step_u.f * idx;
            ptr[w] = val.u;
        }
        for (uint32_t w = 0; w < 16; w++) {
            int32_t idx = (w + 16) + tile_idx * TILE_WIDTH;
            value val;
            val.f = start_u.f + step_u.f * idx;
            ptr[w + 256] = val.u;
        }
#endif
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
        // Quasar DM: the stores above land in the RISC's cache; the NoC reads L1 directly. No-op on WH/BH.
        flush_l2_cache_range(
            static_cast<uintptr_t>(local_mem::detail::AddressAccess::address(out.local_mem())),
            static_cast<size_t>(num_bytes_per_tile));
#endif

        noc.async_write(out, s0, num_bytes_per_tile, {.offset_bytes = 0}, {.page_id = tile_idx});
        noc.async_write_barrier();
    }
}
