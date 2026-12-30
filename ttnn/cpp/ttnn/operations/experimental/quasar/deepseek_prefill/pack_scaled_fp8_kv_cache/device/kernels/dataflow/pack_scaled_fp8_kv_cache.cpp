// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t start_row = get_arg(args::start_row);
    const uint32_t num_rows = get_arg(args::num_rows);

    constexpr uint32_t latent_bytes = get_arg(args::latent_bytes);
    constexpr uint32_t scale_bytes = get_arg(args::scale_bytes);
    constexpr uint32_t rope_bytes = get_arg(args::rope_bytes);
    constexpr uint32_t scale_offset = latent_bytes;
    constexpr uint32_t rope_offset = latent_bytes + scale_bytes;

    const auto latent = TensorAccessor(tensor::latent);
    const auto scales = TensorAccessor(tensor::scales);
    const auto rope = TensorAccessor(tensor::rope);
    const auto output = TensorAccessor(tensor::output);

    Noc noc;
    Scratchpad<uint8_t> scratch(scratch::staging);
    for (uint32_t row = start_row; row < start_row + num_rows; ++row) {
        noc.async_read(latent, scratch, latent_bytes, {.page_id = row}, {.offset_bytes = 0});
        noc.async_read_barrier();
        noc.async_write(scratch, output, latent_bytes, {.offset_bytes = 0}, {.page_id = row});
        noc.async_write_barrier();

        noc.async_read(scales, scratch, scale_bytes, {.page_id = row}, {.offset_bytes = 0});
        noc.async_read_barrier();
        noc.async_write(
            scratch, output, scale_bytes, {.offset_bytes = 0}, {.page_id = row, .offset_bytes = scale_offset});
        noc.async_write_barrier();

        noc.async_read(rope, scratch, rope_bytes, {.page_id = row}, {.offset_bytes = 0});
        noc.async_read_barrier();
        noc.async_write(
            scratch, output, rope_bytes, {.offset_bytes = 0}, {.page_id = row, .offset_bytes = rope_offset});
        noc.async_write_barrier();
    }
}
