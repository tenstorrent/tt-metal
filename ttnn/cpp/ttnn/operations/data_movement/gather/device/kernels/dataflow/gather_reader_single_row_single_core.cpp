// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "gather_common.hpp"

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include <cstdint>

/*
To improve performance of both reader and writer kernels the work has been split so that they both prepare input and
save output data.

Reader:
    * Reads input index tensor data from DRAM and writes it to an SRAM scratchpad.
    * Performs calculation on indexes to get the correct value from input tensor indexes.
    * Writes values to the output SRAM dataflow buffer.

Writer:
    * Reads input tensor values from DRAM to SRAM.
    * Write output values from SRAM to DRAM.

--- Algorithm description ---

This sorting kernel implements gather operation functionality.

The algorithm Gathers values along an axis specified by dim from input tensor based on value indexes stored inside input
index tensor and writes them to output tensor. Input tensor and input index tensor must have the same number of
dimensions. It is also required that input_index_tensor.size(d) <= input_tensor.size(d) for all dimensions d != dim.
Output_tensor will have the same shape as index.

### Overview:
1. **Tile Initialization**:
    - Computation is performed always on dim = -1 - the tensors are transposed to have the last dimension as the
      dimension of interest.
    - Only the last dimension in the input tensor (the one that computation is done on) can be different in size than in
the input_index_tensor.
    - Wt_input represents the number of tiles in the last dimension of the input tensor.
    - Wt_index represents the number of tiles in the last dimension of the input index tensor.
    - A full row of tiles of input tensor (size `Wt_input`) is read from DRAM into SRAM.
    - One tile in the output buffer is reserved for each tile in the input index tensor.

2. **Computation mechanism**:
    - Tiles from Wt_index are read from SRAM one by one.
    - For each index tile the one output tile is reserved in the output buffer.
    - Algorithm iterates over the values in the index tile (`global_index`) - these values represents the indexes of the
values in the input tensor that should be gathered.
    - The values are read regardless of the datatype. The datatype of the tile determines read/write mechanism
automatically.

3. **Index mapping**:
    - Global index values (`global_index`) needs to be mapped to the corresponding indices in the input tensor tiles of
size `Wt_input`.
    - Mapping:
        - Determine the tile index (`tile_idx`) by dividing the global index by the constant `TILE_WIDTH`. This
identifies which tile the global index belongs to.
        - Compute the position within the local tile (`index_in_local_tile`) by taking the remainder of the global index
divided by `TILE_WIDTH`. This gives the offset within the tile.
        - Determine the row (`which_row`) and column (`which_col`) within the local tile:
           - `which_row` is calculated by dividing `index_in_local_tile` by `face_size`.
           - `which_col` is calculated by taking the remainder of `index_in_local_tile` divided by `face_size`.
        - Combine the above components to compute the final local index (`local_index`):
            - Multiply `tile_idx` by `TILE_HW` to account for the offset of the tile in the global space.
            - Add the row offset within the tile, calculated as `which_row * (face_size * face_size)`.
            - Add the depth offset within the tile, calculated as `k * face_size`.
            - Add the column offset within the tile, calculated as `which_col`.
            - Add the face offset, calculated as `i * (TILE_WIDTH * face_size)`.
        - This results in the final `local_index`, which is used to access the appropriate value within the local tile.

4. **Multicore Calculation**:
    - Multicore parallelism is enabled by assigning each row of tiles (`Wt_index`) to a separate core.
    - If the number of rows (`Ht`) exceeds the number of available cores, the workload is distributed such that some
cores process multiple rows.
    - This ensures efficient utilization of all cores and minimizes idle time during computation.

5. **Final Steps**:
    - Once the appropriate value is read from input tensor dataflow buffer they are placed in the output dataflow
buffer in SRAM.
    - The output data is then written back to DRAM.

### Example:
- Input: A 64x128 matrix, represented as 2x4 tiles: T_in0, T_in1, T_in2, T_in3
                                                    T_in4, T_in5, T_in6, T_in7
    - Wt_input = 4
- Input index tensor: 64x64 matrix, represented as 2x4 tiles: T_idx0, T_idx1
                                                              T_idx2, T_idx3
    - Wt_index = 2
- Output: A 64x64 matrix, represented as 2x4 tiles: T_out0, T_out1
                                                    T_out2, T_out3
    - Wt_index = 2 (the same as index)
- Dim: -1
0. Distributing workload across cores:
   - Core 0 processes T_in0, T_in1, T_in2, T_in3 / T_idx0, T_idx1 / T_out0, T_out1
   - Core 1 processes T_in4, T_in5, T_in6, T_in7 / T_idx2, T_idx3 / T_out2, T_out3
Calculation of each row:
  1. **Reading data**:
      - Reading whole Wt_input row: T_in0, T_in1, T_in2, T_in3.
      - Reading one tile at a time of index tensor: T_idx,
      - Reserving one tile in output tensor: T_out.
  2. **Gathering data**:
      - For each tile in index tensor:
        - Read the index values from the index tensor tile.
        - For each index value, calculate the corresponding local index in the input tensor tile.
        - Read the value from the input tensor tile using the calculated local index.
        - Write the gathered value to the output tensor tile at the reserved location.
  3. **Data Saving**:
      - Output tiles are saved from SRAM to DRAM.
 */
void kernel_main() {
    // Runtime args
    const uint32_t core_loop_count = get_arg(args::core_loop_count);
    const uint32_t tile_width = get_arg(args::tile_width);
    const uint32_t tile_height = get_arg(args::tile_height);
    const uint32_t core_id = get_arg(args::core_id);

    // Compile time args
    constexpr bool input_index_tensor_is_dram = get_arg(args::input_index_tensor_is_dram);
    constexpr uint32_t Ht = get_arg(args::Ht);
    constexpr uint32_t Wt_input = get_arg(args::Wt_input);
    constexpr uint32_t Wt_index = get_arg(args::Wt_index);
    constexpr uint32_t total_number_of_cores = get_arg(args::total_number_of_cores);
    constexpr uint32_t compute_with_storage_grid_size_x = get_arg(args::compute_with_storage_grid_size_x);
    constexpr uint32_t compute_with_storage_grid_size_y = get_arg(args::compute_with_storage_grid_size_y);
    constexpr uint32_t input_index_tensor_data_format_size = get_arg(args::input_index_tensor_data_format_size);

    constexpr uint32_t one_tile = 1;
    const uint32_t tile_width_mask = tile_width - 1;

    // Index tensor config
    constexpr uint32_t input_index_tensor_tile_size_bytes =
        input_index_tensor_data_format_size * get_tile_hw(dfb::input_tensor);
    const auto input_index_tensor_dram = TensorAccessor(tensor::input_index_tensor);

    // Dataformats size
    constexpr uint32_t input_tensor_data_format_size =
        get_tile_size(dfb::input_tensor) / get_tile_hw(dfb::input_tensor);
    constexpr uint32_t output_tensor_data_format_size =
        get_tile_size(dfb::output_tensor) / get_tile_hw(dfb::input_tensor);

    Noc noc;
    // Holds one index tile. Only this kernel touches the index tile, so the index tile needs no dataflow buffer.
    Scratchpad<volatile type_from_data_format_size_t<input_index_tensor_data_format_size>> input_index_scratch(
        scratch::input_index_tensor);
    DataflowBuffer input_dfb(dfb::input_tensor);
    DataflowBuffer output_dfb(dfb::output_tensor);

    for (uint32_t core_loop = 0; core_loop < core_loop_count; core_loop++) {
        // Calculate tile h coordinate
        const uint32_t h = core_loop * total_number_of_cores + core_id;

        for (uint32_t w = 0; w < Wt_index; w++) {
            // Read index data
            noc.async_read(
                input_index_tensor_dram,
                input_index_scratch,
                input_index_tensor_tile_size_bytes,
                {.page_id = h * Wt_index + w},
                {.offset_bytes = 0});
            noc.async_read_barrier();

            input_dfb.wait_front(Wt_input);
            output_dfb.reserve_back(one_tile);

            const uint32_t input_tensor_l1_read_addr = input_dfb.get_read_ptr();
            const uint32_t output_tensor_l1_write_addr = output_dfb.get_write_ptr();

            // On Quasar the NoC wrote the index tile without going through the cache of this core. The lock makes
            // the reads of the index tile see the data that the NoC wrote. The lock does nothing on Wormhole and
            // Blackhole.
            const auto input_index_lock = input_index_scratch.scoped_lock(0, input_index_scratch.size());

            uint32_t count = 0;
            constexpr uint32_t tile_faces = 2;
            constexpr uint32_t face_size = 16;
            constexpr uint32_t FACE_SIZE_MASK = face_size - 1;
            for (uint32_t i = 0; i < tile_faces; ++i) {
                for (uint32_t j = 0; j < tile_faces; ++j) {
                    for (uint32_t k = 0; k < face_size; ++k) {
                        for (uint32_t l = 0; l < face_size; l++) {
                            // Read global index
                            const uint32_t global_index = input_index_scratch[count];

                            // Calculate local index
                            const uint32_t tile_idx = global_index >> __builtin_ctz(tile_width);
                            const uint32_t index_in_local_tile = global_index & tile_width_mask;
                            const uint32_t which_row = index_in_local_tile >> __builtin_ctz(face_size);
                            const uint32_t which_col = index_in_local_tile & FACE_SIZE_MASK;
                            /* Equivalent to:
                            const uint32_t tile_idx = global_index / tile_width;
                            const uint32_t index_in_local_tile = global_index % tile_width;
                            const uint32_t which_row = index_in_local_tile / face_size;
                            const uint32_t which_col = index_in_local_tile % face_size;

                            Division is replaced with bit shift,
                            Modulo replaced with bitwise AND with mask.
                            */
                            const uint16_t local_index = tile_idx * (tile_width * tile_height) +
                                                         which_row * (face_size * face_size) + k * face_size +
                                                         which_col + i * (tile_width * face_size);

                            // Read value
                            const uint32_t value = get_value_from_tile(
                                input_tensor_l1_read_addr, local_index, input_tensor_data_format_size);

                            // Write value to output
                            write_value_to_tile(
                                output_tensor_l1_write_addr, count, output_tensor_data_format_size, value);
                            count++;
                        }  // l loop
                    }  // k loop
                }  // j loop
            }  // i loop
            output_dfb.push_back(one_tile);
        }  // Wt loop
        input_dfb.pop_front(Wt_input);
    }  // core_loop_count loop
}
