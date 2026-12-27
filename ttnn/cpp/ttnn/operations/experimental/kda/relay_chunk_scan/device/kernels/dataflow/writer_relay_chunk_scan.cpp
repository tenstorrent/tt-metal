// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/kda/relay_chunk_scan/device/kernels/correction_core.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/kda/relay_chunk_scan/device/kernels/dataflow/gate_matmul_dataflow.hpp"

constexpr uint32_t cb_chron = get_compile_time_arg_val(0);
constexpr uint32_t cb_norm = get_compile_time_arg_val(1);
constexpr uint32_t columns = get_compile_time_arg_val(2);
constexpr uint32_t num_chunks = get_compile_time_arg_val(3);
// The cores' layout (correction_core.hpp).
constexpr uint32_t cores_per_head = get_compile_time_arg_val(4);
constexpr uint32_t heads_per_column = get_compile_time_arg_val(5);
constexpr uint32_t core_chunks = get_compile_time_arg_val(6);
constexpr uint32_t first_row = get_compile_time_arg_val(7);
// The normalized outputs are token-major [B, T, H*V]: head h's tiles of chunk c at tile row (h / heads) * num_chunks +
// c, from tile column (h % heads) * columns.
constexpr uint32_t heads = get_compile_time_arg_val(8);
constexpr auto output_args = TensorAccessorArgs<9>();
#ifndef KDA_RAW_OUTPUT_TILES
// The output gate's operands (gate_matmul_dataflow.hpp): this kernel moves x of the core's chunks, on NoC 1.
using Gate = kda_gate::Operands<output_args.next_compile_time_args_offset()>;
#endif

// Every correction core of a head moves x of its chunks for its matmul (in the group of the head batch's cores at its
// place), then writes its chunk outputs.
void kernel_main() {
    // Every core takes the same args (common, per device): its head and share follow from its place in the grid.
    const auto self = kda_relay::correction_core<heads_per_column, first_row, cores_per_head>();
    const uint32_t head = self.head;
    const uint32_t place = self.place;
    const uint32_t first_chunk = place * core_chunks;
#ifndef KDA_RAW_OUTPUT_TILES
    Gate::move_x((head / heads) * cores_per_head + place, (head / heads) * num_chunks + first_chunk);
#endif

    // The reader's chunk count.
    cb_wait_front(cb_chron, 1);
    const uint32_t chunks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_chron))[0];
    cb_pop_front(cb_chron, 1);

    const auto output = TensorAccessor(output_args, get_common_arg_val<uint32_t>(0));
    const uint32_t out_tile = get_tile_size(cb_norm);
    for (uint32_t c = 0; c < chunks; ++c) {
        cb_wait_front(cb_norm, columns);
#ifdef KDA_RAW_OUTPUT_TILES
        // Each head owns a contiguous [local_rows, V] output. The correction produces just the live columns.
        const uint32_t page = (head * num_chunks + first_chunk + c) * columns;
#else
        const uint32_t page = (((head / heads) * num_chunks + first_chunk + c) * heads + head % heads) * columns;
#endif
        for (uint32_t j = 0; j < columns; ++j) {
            noc_async_write_page(page + j, output, get_read_ptr(cb_norm) + j * out_tile);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_norm, columns);
    }
#ifdef KDA_RAW_OUTPUT_TILES
    if (chunks < core_chunks) {
        // Raw rows feed a separate full-width gate. The compute core is finished with this output CB.
        const uint32_t zero_tile = get_read_ptr(cb_norm);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t i = 0; i < out_tile; i += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, zero_tile + i, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        const uint32_t base = (head * num_chunks + first_chunk) * columns;
        for (uint32_t j = chunks * columns; j < core_chunks * columns; ++j) {
            noc_async_write_page(base + j, output, zero_tile);
        }
    }
#endif
    noc_async_write_barrier();
}
