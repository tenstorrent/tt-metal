// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Streams whole tiles of up to four TILE tensors into one CB each, plus up to three generated constant tiles.
// Stream s reads pages first + o * outer_stride + i * inner_stride for o < outer, i < inner, pushed `batch` at a time.
// Compile-time args: 0 num_streams, 1-4 cb per stream, 5 num_consts, 6-11 (kind, cb) per const, 12 gated stream
//   (0xFF none), 13 gate semaphore id, 14 gate count (the stream is read once the program-local semaphore reached
//   the count; then it is reset: a producer of the same program signals that the stream's pages are complete),
//   15.. four TensorAccessorArgs sets, chained (unused slots repeat a used tensor's).  Const kinds: 1 reduce scaler
//   (row 0 of every face, the CB's format), 2 broadcast column scalar (column 0, bf16 upper half of the bits), 3 zero
//   tile. Tiles are streamed as they are: a one-row operand of a row-broadcast op is stored row-repeated on the host.
// Runtime args: per stream 7 (addr, outer, inner, first, inner_stride, outer_stride, batch), then per const 1 (bits).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/circular_buffer.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "gr_stamps.h"
#include "gr_rows.h"

constexpr uint32_t num_streams = get_compile_time_arg_val(0);
constexpr uint32_t num_consts = get_compile_time_arg_val(5);
constexpr uint32_t gated_stream = get_compile_time_arg_val(12);
constexpr uint32_t gate_semaphore_id = get_compile_time_arg_val(13);
constexpr uint32_t gate_count = get_compile_time_arg_val(14);
constexpr uint32_t accessor_args_base = 15;
constexpr uint32_t stream_runtime_args = 7;
#ifdef GR_ROW0_STREAMS
constexpr uint32_t row0_streams = GR_ROW0_STREAMS;  // bit s: stream s reads row 0 of each tile only (gr_rows.h)
#else
constexpr uint32_t row0_streams = 0;
#endif

template <bool row0 = false, typename Args>
FORCE_INLINE void read_stream(const Args& args, uint32_t cb_id, uint32_t first_arg) {
    const uint32_t addr = get_arg_val<uint32_t>(first_arg);
    const uint32_t outer = get_arg_val<uint32_t>(first_arg + 1);
    const uint32_t inner = get_arg_val<uint32_t>(first_arg + 2);
    const uint32_t first = get_arg_val<uint32_t>(first_arg + 3);
    const uint32_t inner_stride = get_arg_val<uint32_t>(first_arg + 4);
    const uint32_t outer_stride = get_arg_val<uint32_t>(first_arg + 5);
    const uint32_t batch = get_arg_val<uint32_t>(first_arg + 6);
    const auto accessor = TensorAccessor(args, addr);
    const uint32_t tile_bytes = get_tile_size(cb_id);
    const Noc noc;
    DataflowBuffer stream_cb(cb_id);
    uint32_t pending = 0;
    for (uint32_t o = 0; o < outer; ++o) {
        for (uint32_t i = 0; i < inner; ++i) {
            if (pending == 0) {
                stream_cb.reserve_back(batch);
            }
            const uint32_t page = first + o * outer_stride + i * inner_stride;
#ifdef GR_PACKED_RANK_TILES
            if (cb_id == get_compile_time_arg_val(1)) {
                // stream 0 is the packed row-0 partials (gr_fold's packed transport): tile w of rank d sits in row
                // d * links + w % links at byte offset (w / links) * 2 * row bytes
                constexpr uint32_t rank_tiles = GR_PACKED_RANK_TILES;
                constexpr uint32_t links = GR_PACKED_LINKS;
                const uint32_t slot = stream_cb.get_write_ptr() + pending * tile_bytes;
                const uint32_t face = gr_rows::face_bytes(tile_bytes);
                const uint32_t row = gr_rows::row_bytes(tile_bytes);
                const uint32_t w = page % rank_tiles;
                const uint32_t packed_page = (page / rank_tiles) * links + w % links;
                const uint32_t offset = (w / links) * 2 * row;
#ifdef GR_PACKED_L1_CB
                // the rows sit in the transports' scratch L1 (link l's core at GR_PACKED_L1_X/Y l), one per rank
                const uint32_t link = w % links;
                const uint32_t x = link == 0 ? GR_PACKED_L1_X0 : GR_PACKED_L1_X1;
                const uint32_t y = link == 0 ? GR_PACKED_L1_Y0 : GR_PACKED_L1_Y1;
                const uint32_t l1 =
                    get_write_ptr(GR_PACKED_L1_CB) + (page / rank_tiles) * (rank_tiles / links) * 2 * row;
                noc_async_read(get_noc_addr(x, y, l1 + offset), slot, row);
                noc_async_read(get_noc_addr(x, y, l1 + offset + row), slot + face, row);
                (void)packed_page;
#else
                noc_async_read(accessor.get_noc_addr(packed_page, offset), slot, row);
                noc_async_read(accessor.get_noc_addr(packed_page, offset + row), slot + face, row);
#endif
            } else
#endif
                if constexpr (row0) {
                const uint32_t slot = stream_cb.get_write_ptr() + pending * tile_bytes;
                const uint32_t face = gr_rows::face_bytes(tile_bytes);
                noc_async_read(accessor.get_noc_addr(page, 0), slot, gr_rows::row_bytes(tile_bytes));
                noc_async_read(accessor.get_noc_addr(page, face), slot + face, gr_rows::row_bytes(tile_bytes));
            } else {
                noc.async_read(
                    accessor, stream_cb, tile_bytes, {.page_id = page}, {.offset_bytes = pending * tile_bytes});
            }
            if (++pending == batch) {
                noc.async_read_barrier();
                stream_cb.push_back(batch);
                pending = 0;
            }
        }
    }
}

template <uint32_t kind, uint32_t cb_id>
FORCE_INLINE void make_const(uint32_t bits) {
    if constexpr (kind == 1) {
        dataflow_kernel_lib::prepare_reduce_scaler<cb_id, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
            __builtin_bit_cast(float, bits));
    } else if constexpr (kind == 2) {
        generate_bcast_col_scalar(CircularBuffer(cb_id), bits);
    } else if constexpr (kind == 3) {
        dataflow_kernel_lib::prepare_zero_tile<cb_id>();
    }
}

// Before the gated stream is read: wait until the program's producer raised the gate semaphore to gate_count, then
// reset it.  Other streams pass straight through.
FORCE_INLINE void wait_for_gate(uint32_t stream) {
    if constexpr (gated_stream != 0xFF) {
        if (stream == gated_stream) {
            Semaphore<> ready(gate_semaphore_id);
            ready.wait(gate_count);
            ready.set(0);
            GRS_MARK();
        }
    }
}

#ifdef GR_CONSTS_BEFORE_STREAM
constexpr uint32_t consts_before_stream = GR_CONSTS_BEFORE_STREAM;  // the constants follow the earlier streams' reads
#else
constexpr uint32_t consts_before_stream = 0;
#endif

FORCE_INLINE void make_consts() {
    constexpr uint32_t first_const_arg = num_streams * stream_runtime_args;
    if constexpr (num_consts > 0) {
        make_const<get_compile_time_arg_val(6), get_compile_time_arg_val(7)>(get_arg_val<uint32_t>(first_const_arg));
    }
    if constexpr (num_consts > 1) {
        make_const<get_compile_time_arg_val(8), get_compile_time_arg_val(9)>(
            get_arg_val<uint32_t>(first_const_arg + 1));
    }
    if constexpr (num_consts > 2) {
        make_const<get_compile_time_arg_val(10), get_compile_time_arg_val(11)>(
            get_arg_val<uint32_t>(first_const_arg + 2));
    }
}

void kernel_main() {
    GRS_BEGIN();
    if constexpr (consts_before_stream == 0) {
        make_consts();
    }
    // Four accessor arg sets are always present (unused slots repeat a used tensor's): a discarded `if constexpr`
    // branch of a non-template function is still compiled.
    constexpr auto args0 = TensorAccessorArgs<accessor_args_base>();
    constexpr auto args1 = TensorAccessorArgs<args0.next_compile_time_args_offset()>();
    constexpr auto args2 = TensorAccessorArgs<args1.next_compile_time_args_offset()>();
    constexpr auto args3 = TensorAccessorArgs<args2.next_compile_time_args_offset()>();
    {
        wait_for_gate(0);
        GRS_MARK();
        read_stream<(row0_streams & 1) != 0>(args0, get_compile_time_arg_val(1), 0);
        GRS_MARK();
        if constexpr (num_streams > 1) {
            if constexpr (consts_before_stream == 1) {
                make_consts();
            }
            wait_for_gate(1);
            read_stream<(row0_streams & 2) != 0>(args1, get_compile_time_arg_val(2), stream_runtime_args);
            GRS_MARK();
        }
        if constexpr (num_streams > 2) {
            if constexpr (consts_before_stream == 2) {
                make_consts();
            }
            wait_for_gate(2);
            read_stream<(row0_streams & 4) != 0>(args2, get_compile_time_arg_val(3), 2 * stream_runtime_args);
            GRS_MARK();
        }
        if constexpr (num_streams > 3) {
            if constexpr (consts_before_stream == 3) {
                make_consts();
            }
            wait_for_gate(3);
            read_stream<(row0_streams & 8) != 0>(args3, get_compile_time_arg_val(4), 3 * stream_runtime_args);
            GRS_MARK();
        }
    }
    GRS_FLUSH();
}
