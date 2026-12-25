// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 TP4 slot-major scan writer. One item is (value head h, user u), whole head per core. Row j of the item is tile
// row j*B+u throughout: the o row is merged into zeroed whole-head tiles, S(j+1) is drained directly to snapshot Sj+1
// (j<R-1), and SR is drained to the live recurrent state. Every state page is (h*B+u)*16+kt*4+c, exactly Qwen4 P3
// head-major paging. The gated result is written only to that item's slot-major rows; a general tail path writes exact
// zero rows B*R..31 (the two admitted geometries fill all 32 rows).
//
// Compile-time args: 0 R, 1 block_tiles (=4), 2 B; then TensorAccessorArgs of recurrent state and out. All snapshots
// reuse the state's accessor description. Runtime args: state, out, S1..S(R-1) addresses, item count, then (head,lane).
// No packed-prefix tensor and no prefix+pick program exist.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "../../kernels/row_mask.h"

namespace {
constexpr uint32_t cb_outs = 25, cb_outg = 26, cb_orows = 29, cb_obf = 31;
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
constexpr uint32_t lanes = get_compile_time_arg_val(2);
constexpr uint32_t value_heads = 8, head_tiles = 4, block_state_tiles = head_tiles * block_tiles;
constexpr uint32_t head_state_tiles = 16, tile_rows = 32;
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096;
constexpr uint32_t face_bytes = fused_rows::face_bytes, half_row_bytes = fused_rows::half_row_bytes;
static_assert(block_tiles == head_tiles, "one whole value head per item");
static_assert((lanes == 4 && rows == 8) || (lanes == 8 && rows == 4), "TP4 B4/R8 or B8/R4 only");
static_assert(lanes * rows == tile_rows, "the prototype output fills one tile");

// Drain the state after row+1 rows straight to its destination's P3 pages. The same state accessor descriptor serves
// every snapshot because the host requires identical shape, layout and memory config; only the base address differs.
template <typename Accessor>
FORCE_INLINE void drain_state(const Accessor& destination, uint32_t head, uint32_t lane) {
    const Noc noc;
    CircularBuffer(cb_outs).wait_front(block_state_tiles);
    for (uint32_t kt = 0; kt < head_tiles; ++kt) {
        for (uint32_t c = 0; c < block_tiles; ++c) {
            const uint32_t tile = kt * block_tiles + c;
            const uint32_t page = (head * lanes + lane) * head_state_tiles + tile;
            noc.async_write(
                CircularBuffer(cb_outs),
                destination,
                destination.get_aligned_page_size(),
                {.offset_bytes = tile * fp32_tile_bytes},
                {.page_id = page});
        }
    }
    noc.async_write_barrier();
    CircularBuffer(cb_outs).pop_front(block_state_tiles);
}

template <typename Accessor>
void write_tile_row(const Accessor& out, uint32_t page, uint32_t src_l1, uint32_t row) {
    const Noc noc;
    const uint32_t offset = fused_rows::bf16_row_offset(row);
    noc.async_write(
        CoreLocalMem<uint32_t>(src_l1 + offset), out, half_row_bytes, {}, {.page_id = page, .offset_bytes = offset});
    noc.async_write(
        CoreLocalMem<uint32_t>(src_l1 + offset + face_bytes),
        out,
        half_row_bytes,
        {},
        {.page_id = page, .offset_bytes = offset + face_bytes});
}
}  // namespace

void kernel_main() {
    constexpr auto state_args = TensorAccessorArgs<3>();
    constexpr auto out_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    uint32_t arg = 0;
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t out_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t snap_arg0 = arg;
    arg += rows - 1;
    const uint32_t items = get_arg_val<uint32_t>(arg++);
    const auto state = TensorAccessor(state_args, state_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;

    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t head = get_arg_val<uint32_t>(arg++);
        const uint32_t lane = get_arg_val<uint32_t>(arg++);

        CircularBuffer(cb_orows).reserve_back(head_tiles);
        const uint32_t o_rows = CircularBuffer(cb_orows).get_write_ptr();
        fused_rows::fill_words(o_rows, head_tiles * bf16_tile_bytes / 4, 0);

        for (uint32_t j = 0; j < rows; ++j) {
            const uint32_t carrier = j * lanes + lane;
            CircularBuffer(cb_obf).wait_front(block_tiles);
            const uint32_t o_tiles = CircularBuffer(cb_obf).get_read_ptr();
            for (uint32_t c = 0; c < block_tiles; ++c) {
                fused_rows::copy_row_bf16(o_rows + c * bf16_tile_bytes, o_tiles + c * bf16_tile_bytes, carrier);
            }
            CircularBuffer(cb_obf).pop_front(block_tiles);
            if (j + 1 < rows) {
                const auto snap = TensorAccessor(state_args, get_arg_val<uint32_t>(snap_arg0 + j));
                drain_state(snap, head, lane);
            }
        }
        CircularBuffer(cb_orows).push_back(head_tiles);
        drain_state(state, head, lane);  // SR: direct live-state write, no packed prefix and no commit pick

        CircularBuffer(cb_outg).wait_front(head_tiles);
        const uint32_t gated = CircularBuffer(cb_outg).get_read_ptr();
        for (uint32_t c = 0; c < head_tiles; ++c) {
            const uint32_t page = head * head_tiles + c;
            for (uint32_t j = 0; j < rows; ++j) {
                write_tile_row(out, page, gated + c * bf16_tile_bytes, j * lanes + lane);
            }
            if (lane + 1 == lanes) {
                // Kept explicit even though B*R=32 for both admitted geometries: any future narrower admission must
                // zero, rather than preserve stale bytes in, the dead output tail.
                for (uint32_t row = lanes * rows; row < tile_rows; ++row) {
                    write_tile_row(out, page, o_rows + c * bf16_tile_bytes, row);
                }
            }
        }
        noc.async_write_barrier();
        CircularBuffer(cb_outg).pop_front(head_tiles);
    }
}
