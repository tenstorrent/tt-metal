// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <algorithm>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#ifdef SHARDED_RM_SCRATCH
#include "api/scratchpad.h"
#include "ttnn/operations/data_movement/common/kernels/common.hpp"
#endif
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
    // Byte offset applied to every output page; the accessor's base stays the output buffer's own base address.
    const uint32_t dst_page_offset = get_arg(args::dst_page_offset);

#ifdef UNPAD_INPUT_WIDTH
    const uint32_t padding_width_ntiles = get_arg(args::padding_width_ntiles);
#endif

#ifdef DEBUG
    DPRINT("output_stick_size: {}\n", output_stick_size);
    DPRINT("input_stick_size: {}\n", input_stick_size);
    DPRINT("stick_size_offset: {}\n", stick_size_offset);
    DPRINT("num_dims: {}\n", num_dims);
    DPRINT("start_id: {}\n", start_id);
    DPRINT("num_sticks_per_core: {}\n", num_sticks_per_core);
    DPRINT("num_sticks_per_core_read: {}\n", num_sticks_per_core_read);
    DPRINT("num_read_per_barrier: {}\n", num_read_per_barrier);
    DPRINT("dst_page_offset: {}\n", dst_page_offset);
#ifdef UNPAD_INPUT_WIDTH
    DPRINT("padding_width_ntiles: {}\n", padding_width_ntiles);
#endif

#endif
    // per_dim_args holds 3 * num_dims words: the unpadded and padded stick counts per dim, then this
    // core's starting index in each dim.
    const tt_l1_ptr uint32_t* num_unpadded_sticks = get_arg(args::per_dim_args).begin();
    const volatile tt_l1_ptr uint32_t* num_padded_sticks = num_unpadded_sticks + num_dims;
    const volatile tt_l1_ptr uint32_t* id_per_dim_args = num_padded_sticks + num_dims;
    // Copied out of the RTA block: Metal 2.0 runtime args are read-only.
    constexpr uint32_t max_num_dims = 8;  // ttnn::MAX_NUM_DIMENSIONS
    ASSERT(num_dims <= max_num_dims);
    uint32_t id_per_dim[max_num_dims];
    for (uint32_t j = 0; j < num_dims; j++) {
        id_per_dim[j] = id_per_dim_args[j];
    }
    constexpr uint32_t page_offset = get_arg(args::page_offset);

    const auto s0 = TensorAccessor(tensor::dst);
    const uint32_t noc_write_size = std::min(output_stick_size, input_stick_size);

    Noc noc;
    DataflowBuffer dfb_out0(dfb::out0);
#ifdef SHARDED_RM_SCRATCH
    Scratchpad<uint8_t> scratch_buf(scratch::sharded_rm_scratch);
    constexpr uint32_t dst_write_alignment =
        decltype(s0)::is_dram ? NOC_DRAM_WRITE_ALIGNMENT_BYTES : NOC_L1_WRITE_ALIGNMENT_BYTES;
    const uint32_t dst_misalignment = dst_page_offset & (dst_write_alignment - 1);
    constexpr uint32_t scratch_page_size = get_arg(args::sharded_rm_scratch_page_size);
#endif

    uint32_t dst_stick_id = start_id;
    uint32_t sticks_read = 0;
    for (uint32_t iter = 0; iter < num_sticks_per_core_read and sticks_read < num_sticks_per_core; ++iter) {
        dfb_out0.wait_front(num_read_per_barrier);
        // The read pointer is taken once per batch; reading it through the DFB per stick costs ~1% on sharded inputs.
        const CoreLocalMem<uint8_t> batch_src(dfb_out0.get_read_ptr());
        uint32_t src_offset = 0;
#ifdef SHARDED_RM_SCRATCH
        uint32_t scratch_slot = 0;
#endif

        for (uint32_t i = 0; i < num_read_per_barrier and sticks_read < num_sticks_per_core; ++i) {
            sticks_read++;
#ifdef UNPAD_INPUT_WIDTH
            if ((id_per_dim[0] + padding_width_ntiles + 1) <= num_unpadded_sticks[0] && noc_write_size > 0) {
                noc.async_write(
                    batch_src,
                    s0,
                    noc_write_size,
                    {.offset_bytes = src_offset},
                    {.page_id = dst_stick_id, .offset_bytes = dst_page_offset});
            }
#elif defined(SHARDED_RM_SCRATCH)
            if (noc_write_size > 0) {
                if (dst_misalignment == 0) {
                    noc.async_write(
                        batch_src,
                        s0,
                        noc_write_size,
                        {.offset_bytes = src_offset + page_offset},
                        {.page_id = dst_stick_id, .offset_bytes = dst_page_offset});
                } else {
                    const uint32_t scratch_offset = scratch_slot * scratch_page_size + dst_misalignment;
                    tt::data_movement::common::tt_memmove<false, false, false, 0>(
                        noc,
                        scratch_buf.local_mem() + scratch_offset,
                        batch_src + (src_offset + page_offset),
                        noc_write_size);
                    noc.async_write(
                        scratch_buf,
                        s0,
                        noc_write_size,
                        {.offset_bytes = scratch_offset},
                        {.page_id = dst_stick_id, .offset_bytes = dst_page_offset});
                    if (scratch_slot == 1) {
                        noc.async_write_barrier();
                    }
                    scratch_slot ^= 1;
                }
            }
#else
            if (noc_write_size > 0) {
                noc.async_write(
                    batch_src,
                    s0,
                    noc_write_size,
                    {.offset_bytes = src_offset + page_offset},
                    {.page_id = dst_stick_id, .offset_bytes = dst_page_offset});
            }
#endif
#ifdef DEBUG
            DPRINT(
                "SRC L1 : {} Dst Stick ID {} sticks_read: {} Coord {}, {}, {}, {}\n",
                src_offset,
                dst_stick_id,
                sticks_read,
                id_per_dim[0],
                id_per_dim[1],
                id_per_dim[2],
                id_per_dim[3]);
#endif
            src_offset += stick_size_offset;
            dst_stick_id++;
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
        dfb_out0.pop_front(num_read_per_barrier);
    }
}
