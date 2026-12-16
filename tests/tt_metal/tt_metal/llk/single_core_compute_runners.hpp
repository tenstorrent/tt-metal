// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared single-node program runners for the id-free (2.0) compute-API golden tests. Each runner builds a
// one-node Metal 2.0 program (single_node_dfb::run) that streams tiles through a compute kernel (selected by
// path) and returns the raw device output; the caller validates it against a host-computed golden.
//
// DFB accessor convention for the compute kernels driven by these runners:
//   dfb::in0 -- first input (A), dfb::in1 -- second input (B), dfb::out -- output.
// Positional compile-time args are passed as compile_time_varargs (get_compile_time_arg_val(i)).

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/tile.hpp>
#include "single_node_dfb_program.hpp"

namespace tt::tt_metal::unit_tests::llk::single_core {

using std::vector;

namespace detail {

inline single_node_dfb::Input input(
    const vector<std::uint32_t>& data,
    tt::DataFormat format,
    std::uint32_t num_tiles,
    const char* accessor,
    std::uint32_t num_entries,
    std::optional<Tile> tile = std::nullopt) {
    return {
        .data = data,
        .format = format,
        .num_tiles = num_tiles,
        .accessor = accessor,
        .num_entries = num_entries,
        .tile = tile,
    };
}

inline single_node_dfb::Output output(
    tt::DataFormat format, std::uint32_t num_tiles, std::uint32_t num_entries, std::optional<Tile> tile = std::nullopt) {
    return {.format = format, .num_tiles = num_tiles, .accessor = "out", .num_entries = num_entries, .tile = tile};
}

}  // namespace detail

// Run a single-input datacopy-style kernel (in0 -> out). The unpacker reads input_fmt, the packer writes
// output_fmt, so a format mismatch performs an implicit typecast. fp32_dest_acc_en selects Dest 32-bit mode.
// cb_depth_tiles must be >= any block size the kernel keeps resident (a 1-entry DFB deadlocks wait_front(BLOCK)).
inline vector<std::uint32_t> run_unary(
    distributed::MeshDevice& mesh_device,
    tt::DataFormat input_fmt,
    tt::DataFormat output_fmt,
    const vector<std::uint32_t>& src_vec,
    std::uint32_t num_tiles,
    bool fp32_dest_acc_en,
    const std::string& compute_kernel,
    std::uint32_t cb_depth_tiles = 1) {
    return single_node_dfb::run(
        mesh_device,
        {
            .name = "llk_run_unary",
            .inputs = {detail::input(src_vec, input_fmt, num_tiles, "in0", cb_depth_tiles)},
            .output = detail::output(output_fmt, num_tiles, cb_depth_tiles),
            .compute_kernel = compute_kernel,
            .hw_config = ComputeHardwareConfig{.enable_32_bit_dest = fp32_dest_acc_en},
            .compile_time_varargs = {num_tiles},
        });
}

// Like run_unary, but advertises an explicit (possibly partial / tiny) tile geometry on both DFBs and sizes
// every buffer/entry by tile.get_tile_size(fmt) instead of the full-tile tt::tile_size. This is what exercises
// the per-tile L1 stride for sub-32x32 tiles: the reader/writer stream at the DFB entry size, and the compute
// kernel derives geometry (incl. block floats' shared-exponent section) from the DFB tile dims.
inline vector<std::uint32_t> run_unary_tiled(
    distributed::MeshDevice& mesh_device,
    tt::DataFormat input_fmt,
    tt::DataFormat output_fmt,
    const tt::tt_metal::Tile& tile,
    const vector<std::uint32_t>& src_vec,
    std::uint32_t num_tiles,
    bool fp32_dest_acc_en,
    const std::string& compute_kernel,
    std::uint32_t cb_depth_tiles) {
    return single_node_dfb::run(
        mesh_device,
        {
            .name = "llk_run_unary_tiled",
            .inputs = {detail::input(src_vec, input_fmt, num_tiles, "in0", cb_depth_tiles, tile)},
            .output = detail::output(output_fmt, num_tiles, cb_depth_tiles, tile),
            .compute_kernel = compute_kernel,
            .hw_config = ComputeHardwareConfig{.enable_32_bit_dest = fp32_dest_acc_en},
            .compile_time_varargs = {num_tiles},
        });
}

// Run a two-input kernel: in0, in1 -> out. All tiles Float16_b.
// out_tiles defaults to num_tiles (elementwise N->N); reducing ops that collapse the block to fewer outputs
// must pass out_tiles explicitly or the writer waits on tiles that never come and deadlocks. cb_depth_tiles must
// be >= any resident block size. compute_defines are passed as -D defines to the compute kernel.
// extra_compile_args are appended after num_tiles as get_compile_time_arg_val(1..N) -- fused kernels read a mode
// enum (e.g. BroadcastType, or PoolType/ReduceDim) from them so one kernel covers a whole family.
inline vector<std::uint32_t> run_binary(
    distributed::MeshDevice& mesh_device,
    const vector<std::uint32_t>& src0_vec,
    const vector<std::uint32_t>& src1_vec,
    std::uint32_t num_tiles,
    const std::string& compute_kernel,
    const std::map<std::string, std::string>& compute_defines = {},
    std::uint32_t cb_depth_tiles = 1,
    std::uint32_t out_tiles = 0,
    const vector<std::uint32_t>& extra_compile_args = {}) {
    if (out_tiles == 0) {
        out_tiles = num_tiles;
    }
    const tt::DataFormat fmt = tt::DataFormat::Float16_b;
    vector<std::uint32_t> compile_args = {num_tiles};
    compile_args.insert(compile_args.end(), extra_compile_args.begin(), extra_compile_args.end());
    KernelSpec::CompilerOptions::Defines defines;
    for (const auto& [name, value] : compute_defines) {
        defines.insert({name, value});
    }
    return single_node_dfb::run(
        mesh_device,
        {
            .name = "llk_run_binary",
            .inputs =
                {detail::input(src0_vec, fmt, num_tiles, "in0", cb_depth_tiles),
                 detail::input(src1_vec, fmt, num_tiles, "in1", cb_depth_tiles)},
            .output = detail::output(fmt, out_tiles, cb_depth_tiles),
            .compute_kernel = compute_kernel,
            .compile_time_varargs = compile_args,
            .defines = defines,
        });
}

// Run a single-tile matmul: in0 -> SrcB, in1 -> SrcA -> out. All tiles Float16_b. 7 matmul compile args all 1:
// block_tile_dim, dst_tile_rows, dst_tile_cols, block_cnt, in0_block_tile_cnt, in1_block_tile_cnt,
// out_block_tile_cnt.
inline vector<std::uint32_t> run_matmul_single(
    distributed::MeshDevice& mesh_device,
    const vector<std::uint32_t>& src0_vec,
    const vector<std::uint32_t>& src1_vec,
    const std::string& compute_kernel) {
    const tt::DataFormat fmt = tt::DataFormat::Float16_b;
    return single_node_dfb::run(
        mesh_device,
        {
            .name = "llk_run_matmul_single",
            .inputs = {detail::input(src0_vec, fmt, 1, "in0", 1), detail::input(src1_vec, fmt, 1, "in1", 1)},
            .output = detail::output(fmt, 1, 1),
            .compute_kernel = compute_kernel,
            .compile_time_varargs = {1, 1, 1, 1, 1, 1, 1},
        });
}

// Run a block matmul: A (rt_dim x kt_dim) -> in0 -> SrcB, B (kt_dim x ct_dim) -> in1 -> SrcA, C (rt_dim x ct_dim)
// -> out. DFBs hold the whole block resident. Compile args = {ct_dim, rt_dim, kt_dim}.
inline vector<std::uint32_t> run_matmul_block(
    distributed::MeshDevice& mesh_device,
    const vector<std::uint32_t>& src0_vec,  // in0 (A) block: rt_dim*kt_dim tiles
    const vector<std::uint32_t>& src1_vec,  // in1 (B) block: kt_dim*ct_dim tiles
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim,
    const std::string& compute_kernel) {
    const tt::DataFormat fmt = tt::DataFormat::Float16_b;
    const std::uint32_t in0_tiles = rt_dim * kt_dim;  // A block
    const std::uint32_t in1_tiles = kt_dim * ct_dim;  // B block
    const std::uint32_t out_tiles = rt_dim * ct_dim;  // C block
    return single_node_dfb::run(
        mesh_device,
        {
            .name = "llk_run_matmul_block",
            .inputs =
                {detail::input(src0_vec, fmt, in0_tiles, "in0", in0_tiles),
                 detail::input(src1_vec, fmt, in1_tiles, "in1", in1_tiles)},
            .output = detail::output(fmt, out_tiles, out_tiles),
            .compute_kernel = compute_kernel,
            .compile_time_varargs = {ct_dim, rt_dim, kt_dim},
        });
}

}  // namespace tt::tt_metal::unit_tests::llk::single_core
