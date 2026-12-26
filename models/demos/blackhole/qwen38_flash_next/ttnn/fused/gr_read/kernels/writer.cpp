// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Writes whole tiles from up to three CBs into TILE tensors: stream s writes its tiles to pages first + t * stride.
// Compile-time args: 0 num_streams, 1-3 cb per stream, 4.. three TensorAccessorArgs sets, chained (unused slots
// repeat a used tensor's).
// Runtime args: per stream 5 (addr, count, first, stride, batch).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "gr_stamps.h"
#include "gr_rows.h"

#ifdef GR_LIVE_ROWS
// Verify rows (GR_LIVE_ROWS valid rows of the 32-row tile): the rows past them are overwritten with zeros in the L1
// tile before it is written, so the output page keeps the 32-row contract (dead rows exact zeros) although the program
// computed only the live rows. GR_LIVE_ZERO_CB is a CB of a core-local zero tile (>= 1024 B). A BF16 tile: face 0 =
// rows 0..15 of columns 0..15 (32 B a row) at byte 0, face 1 at byte 512, faces 2 and 3 (rows 16..31) at 1024.
FORCE_INLINE void zero_dead_rows(uint32_t tile_addr) {
    constexpr uint32_t face = 512, live = GR_LIVE_ROWS * 32;
    const Noc noc;
    DataflowBuffer zero(GR_LIVE_ZERO_CB);
    UnicastEndpoint self;
    const uint32_t x = my_x[noc.get_noc_id()], y = my_y[noc.get_noc_id()];
    noc.async_write(zero, self, face - live, {}, {.noc_x = x, .noc_y = y, .addr = tile_addr + live});
    noc.async_write(zero, self, face - live, {}, {.noc_x = x, .noc_y = y, .addr = tile_addr + face + live});
    noc.async_write(zero, self, 2 * face, {}, {.noc_x = x, .noc_y = y, .addr = tile_addr + 2 * face});
    noc.async_write_barrier();
}
#endif

constexpr uint32_t num_streams = get_compile_time_arg_val(0);
constexpr uint32_t accessor_args_base = 4;
constexpr uint32_t stream_runtime_args = 5;

template <typename Args>
FORCE_INLINE void write_stream(const Args& args, uint32_t cb_id, uint32_t first_arg) {
    const uint32_t addr = get_arg_val<uint32_t>(first_arg);
    const uint32_t count = get_arg_val<uint32_t>(first_arg + 1);
    const uint32_t first = get_arg_val<uint32_t>(first_arg + 2);
    const uint32_t stride = get_arg_val<uint32_t>(first_arg + 3);
    const uint32_t batch = get_arg_val<uint32_t>(first_arg + 4);
    const auto accessor = TensorAccessor(args, addr);
    const uint32_t tile_bytes = get_tile_size(cb_id);
    const Noc noc;
    DataflowBuffer stream_cb(cb_id);
    for (uint32_t done = 0; done < count; done += batch) {
        stream_cb.wait_front(batch);
#ifdef GR_LIVE_ROWS
        for (uint32_t t = 0; t < batch; ++t) {
            zero_dead_rows(stream_cb.get_read_ptr() + t * tile_bytes);
        }
#endif
        GRS_MARK();
#ifdef GR_ZERO_OUT
        for (uint32_t t = 0; t < batch; ++t) {
            gr_rows::zero_pad_rows(stream_cb.get_read_ptr() + t * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
#endif
        for (uint32_t t = 0; t < batch; ++t) {
            noc.async_write(
                stream_cb,
                accessor,
                tile_bytes,
                {.offset_bytes = t * tile_bytes},
                {.page_id = first + (done + t) * stride});
        }
        noc.async_write_barrier();
        stream_cb.pop_front(batch);
    }
}

void kernel_main() {
    GRS_BEGIN();
    constexpr auto args0 = TensorAccessorArgs<accessor_args_base>();
    constexpr auto args1 = TensorAccessorArgs<args0.next_compile_time_args_offset()>();
    constexpr auto args2 = TensorAccessorArgs<args1.next_compile_time_args_offset()>();
    {
        write_stream(args0, get_compile_time_arg_val(1), 0);
        if constexpr (num_streams > 1) {
            write_stream(args1, get_compile_time_arg_val(2), stream_runtime_args);
        }
        if constexpr (num_streams > 2) {
            write_stream(args2, get_compile_time_arg_val(3), 2 * stream_runtime_args);
        }
    }
    GRS_MARK();
    GRS_FLUSH();
}
