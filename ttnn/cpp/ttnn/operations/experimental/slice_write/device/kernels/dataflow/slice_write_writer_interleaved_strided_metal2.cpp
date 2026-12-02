// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// NOTE: This is the Metal 2.0 fork of slice_write_writer_interleaved_strided.cpp, which lives beside it.
// Ops ported to Metal 2.0 bind this file; the original serves the consumers still on the legacy API.
// Until the last of them migrates and the original is retired, changes here likely belong there too.

#include <stdint.h>
#include <algorithm>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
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

#ifdef DEBUG
    DPRINT("output_stick_size: {}\n", output_stick_size);
    DPRINT("input_stick_size: {}\n", input_stick_size);
    DPRINT("stick_size_offset: {}\n", stick_size_offset);
    DPRINT("num_dims: {}\n", num_dims);
    DPRINT("start_id: {}\n", start_id);
    DPRINT("num_sticks_per_core: {}\n", num_sticks_per_core);
    DPRINT("num_sticks_per_core_read: {}\n", num_sticks_per_core_read);
    DPRINT("num_read_per_barrier: {}\n", num_read_per_barrier);

#endif
    // per_dim_args holds 4 * num_dims words: the unpadded and padded stick counts per dim, this core's
    // starting index in each dim, then the per-dim strides. The loops below read rev_stride[1] even when
    // num_dims == 1, one word past the array (the value goes unused then), so the block is walked through
    // plain pointers rather than the array view's bounds-checked operator[].
    const tt_l1_ptr uint32_t* num_unpadded_sticks = get_arg(args::per_dim_args).begin();
    const volatile tt_l1_ptr uint32_t* num_padded_sticks = num_unpadded_sticks + num_dims;
    const volatile tt_l1_ptr uint32_t* id_per_dim_args = num_padded_sticks + num_dims;
    const volatile tt_l1_ptr uint32_t* rev_stride = id_per_dim_args + num_dims;
    // Copied out of the RTA block: Metal 2.0 runtime args are read-only.
    constexpr uint32_t max_num_dims = 8;  // ttnn::MAX_NUM_DIMENSIONS
    ASSERT(num_dims <= max_num_dims);
    uint32_t id_per_dim[max_num_dims];
    for (uint32_t j = 0; j < num_dims; j++) {
        id_per_dim[j] = id_per_dim_args[j];
    }

#ifdef DEBUG
    DPRINT("num_input_sticks_per_dim: ");
    for (uint32_t i = 0; i < num_dims; i++) {
        DPRINT("{} ", num_unpadded_sticks[i]);
    }
    DPRINT("\nnum_output_sticks_per_dim: ");
    for (uint32_t i = 0; i < num_dims; i++) {
        DPRINT("{} ", num_padded_sticks[i]);
    }
    DPRINT("\nrev_stride: ");
    for (uint32_t i = 0; i < num_dims; i++) {
        DPRINT("{} ", rev_stride[i]);
    }
    DPRINT("\nid_per_dim: ");
    for (uint32_t i = 0; i < num_dims; i++) {
        DPRINT("{} ", id_per_dim[i]);
    }
    DPRINT("\n");
#endif
    constexpr uint32_t alignment_offset = get_arg(args::alignment_offset);
    constexpr uint32_t page_begins_offset = get_arg(args::page_begins_offset);
    constexpr uint32_t element_size = get_arg(args::element_size);

    const auto s0 = TensorAccessor(tensor::dst);
    const uint32_t noc_write_size = std::min(output_stick_size, input_stick_size);

    Noc noc;
    DataflowBuffer dfb_in(dfb::in);
#ifdef LAST_DIM_STRIDED
    // dfb::out is only bound (and only used) when the last dim is strided.
    DataflowBuffer dfb_out(dfb::out);
#endif

    uint32_t dst_stick_id = start_id;
    uint32_t src_stick_id = start_id;
    uint32_t sticks_read = 0;
    uint32_t sticks_written = 0;
    for (uint32_t iter = 0; iter < num_sticks_per_core_read and sticks_written < num_sticks_per_core; ++iter) {
#ifdef LAST_DIM_STRIDED
        // read output rows in batches if striding on last dim
        dfb_out.reserve_back(num_read_per_barrier);
        uint32_t read_offset = 0;
        // Read-back must not consume the write loop's id_per_dim.
        uint32_t src_id_per_dim[max_num_dims];
        for (uint32_t j = 0; j < num_dims; j++) {
            src_id_per_dim[j] = id_per_dim[j];
        }
        for (uint32_t i = 0; i < num_read_per_barrier and sticks_read < num_sticks_per_core; ++i) {
            sticks_read++;
            noc.async_read(s0, dfb_out, output_stick_size, {.page_id = src_stick_id}, {.offset_bytes = read_offset});
            read_offset += output_stick_size;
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
        dfb_out.push_back(num_read_per_barrier);
#endif

        // begin writing
        dfb_in.wait_front(num_read_per_barrier);
#ifdef LAST_DIM_STRIDED
        dfb_out.wait_front(num_read_per_barrier);
        uint32_t output_offset = 0;
#endif
        uint32_t src_offset = 0;
        for (uint32_t i = 0; i < num_read_per_barrier and sticks_written < num_sticks_per_core; ++i) {
            sticks_written++;
#ifdef LAST_DIM_STRIDED
            // fill the read output row with the input with stride
            volatile tt_l1_ptr uint8_t* out_stick = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(
                dfb_out.get_read_ptr() + output_offset + page_begins_offset);
            volatile tt_l1_ptr uint8_t* in_stick =
                reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dfb_in.get_read_ptr() + src_offset + alignment_offset);
            uint32_t out_index = 0;
            for (uint32_t j = 0; j < input_stick_size / element_size; j++) {
                // general writing for all data types byte by byte
                for (uint32_t byte = 0; byte < element_size; byte++) {
                    out_stick[out_index * element_size + byte] = in_stick[j * element_size + byte];
                }
                out_index += rev_stride[0];
            }
            noc.async_write(dfb_out, s0, output_stick_size, {.offset_bytes = output_offset}, {.page_id = dst_stick_id});
            output_offset += output_stick_size;
#else
            noc.async_write(
                dfb_in,
                s0,
                noc_write_size,
                {.offset_bytes = src_offset + alignment_offset},
                {.page_id = dst_stick_id, .offset_bytes = page_begins_offset});
#endif
#ifdef DEBUG
            DPRINT("SRC L1 : {} Dst Stick ID {} sticks_written: {} Coord ", src_offset, dst_stick_id, sticks_written);
            for (uint32_t j = 0; j < num_dims; j++) {
                DPRINT(", {} ", id_per_dim[j]);
            }
            DPRINT("\n");
#endif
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
        dfb_in.pop_front(num_read_per_barrier);
#ifdef LAST_DIM_STRIDED
        // dfb_out is filled, read back, and written out within this iteration; pop it (after the
        // write barrier) so the scratch DFB is balanced each iteration.
        dfb_out.pop_front(num_read_per_barrier);
#endif
    }
}
