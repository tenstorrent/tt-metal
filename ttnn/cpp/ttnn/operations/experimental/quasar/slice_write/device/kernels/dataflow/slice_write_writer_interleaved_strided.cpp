// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar (Metal-2) slice_write writer for an interleaved input. Ported from the shared
// experimental/slice_write writer to the Metal-2 bound/named model:
//   * input CB  -> bound DataflowBuffer `dfb::in0` (filled by the reader, drained here).
//   * dst       -> bound TensorAccessor `tensor::dst` (the interleaved output).
//   * strided last dim: the output rows are read back into the node-local Scratchpad `scratch::rows`,
//     the input elements are dropped in at their strided positions, and the rows are written out again.
//     The shared op used a second CB for this, but this kernel both fills and drains it, which Quasar
//     does not allow for a dataflow buffer.
//   * per-dim geometry (num_unpadded/num_padded/id_per_dim/rev_stride) -> positional runtime varargs.

#include <stdint.h>
#include <algorithm>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t output_stick_size = get_arg(args::output_stick_size);
    const uint32_t input_stick_size = get_arg(args::input_stick_size);
    const uint32_t stick_size_offset = get_arg(args::stick_size_offset);
    const uint32_t num_dims = get_arg(args::num_dims);
    const uint32_t start_id = get_arg(args::start_id);
    const uint32_t num_sticks_per_core = get_arg(args::num_sticks_per_core);
    const uint32_t num_sticks_per_core_read = get_arg(args::num_sticks_per_core_read);
    const uint32_t num_read_per_barrier = get_arg(args::num_read_per_barrier);

    constexpr uint32_t alignment_offset = get_arg(args::alignment_offset);
    constexpr uint32_t page_begins_offset = get_arg(args::page_begins_offset);
    constexpr uint32_t element_size = get_arg(args::element_size);
    constexpr uint32_t last_dim_strided = get_arg(args::last_dim_strided);
    constexpr uint32_t row_scratch_stride = get_arg(args::row_scratch_stride);

    // Positional runtime varargs: [ num_unpadded[0..num_dims) , num_padded[0..num_dims) ,
    //   id_per_dim[0..num_dims) , rev_stride[0..num_dims) ]. id_per_dim is mutated as the write walks
    //   the output, so all four are copied into local arrays (the host rejects ranks above 8).
    constexpr uint32_t MAX_RANK = 8;
    uint32_t num_unpadded_sticks[MAX_RANK];
    uint32_t num_padded_sticks[MAX_RANK];
    uint32_t id_per_dim[MAX_RANK];
    uint32_t rev_stride[MAX_RANK];
    for (uint32_t j = 0; j < num_dims; ++j) {
        num_unpadded_sticks[j] = get_vararg(j);
        num_padded_sticks[j] = get_vararg(num_dims + j);
        id_per_dim[j] = get_vararg(2 * num_dims + j);
        rev_stride[j] = get_vararg(3 * num_dims + j);
    }

    const auto s0 = TensorAccessor(tensor::dst);
    const uint32_t noc_write_size = std::min(output_stick_size, input_stick_size);

    Noc noc;
    DataflowBuffer cb_in(dfb::in0);
    Scratchpad<uint8_t> rows_buf(scratch::rows);  // NB: local must not be named `rows` (shadows scratch::rows)

    uint32_t dst_stick_id = start_id;
    uint32_t src_stick_id = start_id;
    uint32_t sticks_read = 0;
    uint32_t sticks_written = 0;
    for (uint32_t iter = 0; iter < num_sticks_per_core_read and sticks_written < num_sticks_per_core; ++iter) {
        if constexpr (last_dim_strided) {
            // Read this batch's output rows. The read-back walk must not consume the write walk's id_per_dim.
            uint32_t src_id_per_dim[MAX_RANK];
            for (uint32_t j = 0; j < num_dims; j++) {
                src_id_per_dim[j] = id_per_dim[j];
            }
            uint32_t read_offset = 0;
            for (uint32_t i = 0; i < num_read_per_barrier and sticks_read < num_sticks_per_core; ++i) {
                sticks_read++;
                noc.async_read(
                    s0, rows_buf, output_stick_size, {.page_id = src_stick_id}, {.offset_bytes = read_offset});
                read_offset += row_scratch_stride;
                src_stick_id += rev_stride[1];
                for (uint32_t j = 0; j < num_dims; j++) {
                    src_id_per_dim[j]++;
                    if (src_id_per_dim[j] == num_unpadded_sticks[j]) {
                        src_id_per_dim[j] = 0;
                        src_stick_id += num_padded_sticks[j];
                    } else {
                        break;
                    }
                }
            }
            noc.async_read_barrier();
        }

        cb_in.wait_front(num_read_per_barrier);
        uint32_t src_offset = 0;
        uint32_t row_offset = 0;
        for (uint32_t i = 0; i < num_read_per_barrier and sticks_written < num_sticks_per_core; ++i) {
            sticks_written++;
            if constexpr (last_dim_strided) {
                {
                    // Drop the input elements into the output row at their strided positions. The lock makes
                    // the CPU see the NoC-read row and publishes its stores before the NoC write below.
                    const auto row_lock = rows_buf.scoped_lock(row_offset, output_stick_size);
                    const uint32_t out_base = row_offset + page_begins_offset;
                    volatile tt_l1_ptr uint8_t* in_stick = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(
                        static_cast<uintptr_t>(cb_in.get_read_ptr() + src_offset + alignment_offset));
                    uint32_t out_index = 0;
                    for (uint32_t j = 0; j < input_stick_size / element_size; j++) {
                        for (uint32_t byte = 0; byte < element_size; byte++) {
                            rows_buf[out_base + out_index * element_size + byte] = in_stick[j * element_size + byte];
                        }
                        out_index += rev_stride[0];
                    }
                }
                noc.async_write(
                    rows_buf, s0, output_stick_size, {.offset_bytes = row_offset}, {.page_id = dst_stick_id});
                row_offset += row_scratch_stride;
            } else {
                noc.async_write(
                    cb_in,
                    s0,
                    noc_write_size,
                    {.offset_bytes = src_offset + alignment_offset},
                    {.page_id = dst_stick_id, .offset_bytes = page_begins_offset});
            }
            src_offset += stick_size_offset;
            dst_stick_id += rev_stride[1];
            for (uint32_t j = 0; j < num_dims; j++) {
                id_per_dim[j]++;
                if (id_per_dim[j] == num_unpadded_sticks[j]) {
                    id_per_dim[j] = 0;
                    dst_stick_id += num_padded_sticks[j];
                } else {
                    break;
                }
            }
        }
        noc.async_write_barrier();
        cb_in.pop_front(num_read_per_barrier);
    }
}
