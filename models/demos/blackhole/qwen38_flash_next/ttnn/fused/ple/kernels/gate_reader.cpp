// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// PLE gate reader, one core: the key and query global norms (bf16 TILE [1,1,4,2560], global_tiles tiles each) into
// CBs 0 / 1, the scale tile (fp32, every element 2560^-0.5, the chain's scalar-filled operand) into CB 5, the value
// row (bf16 TILE [1,1,1,640], local_tiles tiles; row 0 valid) repeated over the four branch rows into CB 9 (the
// chain's ttnn.repeat: rows 0-3 = row 0, the rest 0 -- each tile a NoC copy of the bf16 zero tile, then row 0's two
// face rows (32 bytes each) copied into rows 0-3 by the RISC), and the reduce scaler tile into CB 3 (waited on and
// ignored by the accurate fold).
// Compile-time args: 0 global_tiles (the builder's GLOBAL_TILES, 80), 1 local_tiles (LOCAL_TILES, 20), then
// TensorAccessorArgs(key), (query), (value), (scale tile), (zero tile).
// Runtime args: the five buffer addresses in that order, 5 the first key tile (the lane's global_tiles block), 6 the
// first value tile (the lane's local_tiles block), 7 the first query tile; the 1-row form passes 0, 0, 0 (the
// key/query pair form 0, 0, global_tiles: both norms in one [1,2,4,2560] tensor).
// Define PRODUCTS_IN: the key slot is the all-gathered fp32 products [1,1,4,2560] (products_compute.cpp), read into
// CB 2; the query slot is unused.  With global_tiles = the devices they are each device's dot products
// (dots_compute.cpp).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

constexpr uint32_t global_tiles = get_compile_time_arg_val(0);
constexpr uint32_t local_tiles = get_compile_time_arg_val(1);
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096, bf16_face_bytes = 512, bf16_face_row_bytes = 32;
constexpr uint32_t cb_key = 0, cb_query = 1, cb_products = 2, cb_scaler = 3, cb_scale = 5, cb_value = 9;
constexpr uint32_t norm_batch =
    global_tiles < 8 ? global_tiles : 8;  // gate_compute.cpp's product batch; divides global_tiles
constexpr uint32_t norm_batches = global_tiles / norm_batch;
static_assert(global_tiles % norm_batch == 0 && norm_batches <= 15, "transaction ids 1 .. 15");

void kernel_main() {
    constexpr auto key_args = TensorAccessorArgs<2>();
    constexpr auto query_args = TensorAccessorArgs<key_args.next_compile_time_args_offset()>();
    constexpr auto value_args = TensorAccessorArgs<query_args.next_compile_time_args_offset()>();
    constexpr auto scale_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    constexpr auto zero_args = TensorAccessorArgs<scale_args.next_compile_time_args_offset()>();
    const auto key = TensorAccessor(key_args, get_arg_val<uint32_t>(0));
    const auto query = TensorAccessor(query_args, get_arg_val<uint32_t>(1));
    const auto value = TensorAccessor(value_args, get_arg_val<uint32_t>(2));
    const auto scale = TensorAccessor(scale_args, get_arg_val<uint32_t>(3));
    const auto zero = TensorAccessor(zero_args, get_arg_val<uint32_t>(4));
    const uint32_t first_key_tile = get_arg_val<uint32_t>(5);
    const uint32_t first_value_tile = get_arg_val<uint32_t>(6);
    const uint32_t first_query_tile = get_arg_val<uint32_t>(7);
    const Noc noc;
    DataflowBuffer key_dfb(cb_key), query_dfb(cb_query), scale_dfb(cb_scale), value_dfb(cb_value);
#ifdef PRODUCTS_IN
    // the products (fp32, computed per device by products_compute.cpp and all-gathered) in place of the norms: all 80
    // reads in flight, batch b on transaction id 1 + b, each batch pushed into CB 2 as it lands
    DataflowBuffer products_dfb(cb_products);
    products_dfb.reserve_back(global_tiles);
    const uint32_t products_base = products_dfb.get_write_ptr();
    for (uint32_t b = 0; b < norm_batches; ++b) {
        noc_async_read_set_trid(1 + b);
        for (uint32_t t = b * norm_batch; t < (b + 1) * norm_batch; ++t) {
            noc_async_read(
                key.get_noc_addr(first_key_tile + t, 0), products_base + t * fp32_tile_bytes, fp32_tile_bytes);
        }
    }
    noc_async_read_set_trid(0);
    scale_dfb.reserve_back(1);
    noc.async_read(scale, scale_dfb, fp32_tile_bytes, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    for (uint32_t b = 0; b < norm_batches; ++b) {
        noc_async_read_barrier_with_trid(1 + b);
        products_dfb.push_back(norm_batch);
    }
#else
    // every key and query read in flight at once, batch b on transaction id 1 + b; each batch pushed as it lands, so
    // the products start on the first
    key_dfb.reserve_back(global_tiles);
    query_dfb.reserve_back(global_tiles);
    const uint32_t key_base = key_dfb.get_write_ptr(), query_base = query_dfb.get_write_ptr();
    for (uint32_t b = 0; b < norm_batches; ++b) {
        noc_async_read_set_trid(1 + b);
        for (uint32_t t = b * norm_batch; t < (b + 1) * norm_batch; ++t) {
            noc_async_read(key.get_noc_addr(first_key_tile + t, 0), key_base + t * bf16_tile_bytes, bf16_tile_bytes);
            noc_async_read(
                query.get_noc_addr(first_query_tile + t, 0), query_base + t * bf16_tile_bytes, bf16_tile_bytes);
        }
    }
    noc_async_read_set_trid(0);
    scale_dfb.reserve_back(1);
    noc.async_read(scale, scale_dfb, fp32_tile_bytes, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    for (uint32_t b = 0; b < norm_batches; ++b) {
        noc_async_read_barrier_with_trid(1 + b);
        key_dfb.push_back(norm_batch);
        query_dfb.push_back(norm_batch);
    }
#endif
    // value branches: zero tiles first, then row 0 of each value tile (face 0 and face 1 rows, 32 bytes each)
    value_dfb.reserve_back(local_tiles);
    const uint32_t value_base = value_dfb.get_write_ptr();
    {
        for (uint32_t t = 0; t < local_tiles; ++t) {
            noc.async_read(
                zero,
                value_dfb,
                bf16_tile_bytes,
                {.page_id = 0, .offset_bytes = 0},
                {.offset_bytes = t * bf16_tile_bytes});
        }
        noc.async_read_barrier();
        scale_dfb.push_back(1);
    }
    // row 0 of value tile t into row 0 of its zeroed tile (the zero copies have landed), then duplicated into rows
    // 1-3 on the RISC
    {
        for (uint32_t t = 0; t < local_tiles; ++t) {
            noc.async_read(
                value,
                value_dfb,
                bf16_face_row_bytes,
                {.page_id = first_value_tile + t, .offset_bytes = 0},
                {.offset_bytes = t * bf16_tile_bytes});
            noc.async_read(
                value,
                value_dfb,
                bf16_face_row_bytes,
                {.page_id = first_value_tile + t, .offset_bytes = bf16_face_bytes},
                {.offset_bytes = t * bf16_tile_bytes + bf16_face_bytes});
        }
        noc.async_read_barrier();
        CoreLocalMem<volatile uint32_t> value_words(value_base);
        for (uint32_t t = 0; t < local_tiles; ++t) {
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t row0 = (t * bf16_tile_bytes + face * bf16_face_bytes) / 4;  // 8 words per bf16 face row
                for (uint32_t r = 1; r < 4; ++r) {
                    for (uint32_t w = 0; w < 8; ++w) {
                        value_words[row0 + r * 8 + w] = value_words[row0 + w];
                    }
                }
            }
        }
        value_dfb.push_back(local_tiles);
    }
    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);
}
