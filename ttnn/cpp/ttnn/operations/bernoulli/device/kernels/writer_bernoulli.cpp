// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#include "api/tile_constants.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

using namespace tt;

void kernel_main() {
    auto start_id = get_arg(args::start_id);
    auto num_tiles = get_arg(args::num_tiles);
    uint32_t end_id = start_id + num_tiles;

    const auto output_addrg = TensorAccessor(tensor::output);

    Noc noc;
    DataflowBuffer in_dfb(dfb::in);
    DataflowBuffer intermed_dfb(dfb::intermed);
    // Staging tile for the output, writer-private.
    const Scratchpad<uint32_t> intermed1(scratch::intermed1);

    const uint32_t page_bytes = intermed1.size_in_bytes();
    // The RISC fills the tile that the NoC then writes out: on Quasar DM through the uncached L1 alias, as
    // DataflowBuffer::get_write_ptr() does (the NoC maps it back).
    uint32_t intermed1_cb_write_ptr =
        static_cast<uint32_t>(local_mem::detail::AddressAccess::address(intermed1.local_mem()));
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    intermed1_cb_write_ptr += MEM_L1_UNCACHED_BASE;
#endif

    for (uint32_t i = start_id; i < end_id; ++i) {
        in_dfb.wait_front(1);
        intermed_dfb.wait_front(1);

        uint32_t intermed_cb_read_ptr = intermed_dfb.get_read_ptr();
        uint32_t in_cb_read_ptr = in_dfb.get_read_ptr();

        auto in_cb_addr = reinterpret_cast<uint8_t*>(in_cb_read_ptr);
        auto intermed_cb_addr = reinterpret_cast<float*>(intermed_cb_read_ptr);
        auto intermed1_cb_addr = reinterpret_cast<uint8_t*>(intermed1_cb_write_ptr);

        for (uint32_t k = 0; k < constants::TILE_WIDTH; k++) {
            for (uint32_t j = 0; j < constants::TILE_HEIGHT; j++) {
                float rand_float = *intermed_cb_addr;

                float input = 0;
#ifdef INPUT_DTYPE_FLOAT32
                input = *reinterpret_cast<float*>(in_cb_addr);
                in_cb_addr += 4;
#endif
#ifdef INPUT_DTYPE_BFLOAT16  // cast: uint16 => uint32 => float and write to input variable.
                uint16_t* in_u16_ptr = reinterpret_cast<uint16_t*>(in_cb_addr);
                uint32_t u32 = static_cast<uint32_t>(*in_u16_ptr) << 16;
                float* f_ptr = reinterpret_cast<float*>(&u32);
                input = *f_ptr;
                in_cb_addr += 2;
#endif
                float output = 0;
                if (rand_float < input) {
                    output = 1;
                }

#ifdef OUTPUT_DTYPE_FLOAT32
                *(float*)intermed1_cb_addr = output;
                intermed1_cb_addr += 4;
#endif
#ifdef OUTPUT_DTYPE_BFLOAT16
                uint16_t* out_u16_ptr = reinterpret_cast<uint16_t*>(&output) + 1;
                *(uint16_t*)intermed1_cb_addr = *out_u16_ptr;
                intermed1_cb_addr += 2;
#endif
                intermed_cb_addr += 1;
            }
        }
        in_dfb.pop_front(1);
        intermed_dfb.pop_front(1);

        noc.async_write(
            CoreLocalMem<uint32_t>(intermed1_cb_write_ptr),
            output_addrg,
            page_bytes,
            {},
            {.page_id = i});
        noc.async_write_barrier();
    }
}
