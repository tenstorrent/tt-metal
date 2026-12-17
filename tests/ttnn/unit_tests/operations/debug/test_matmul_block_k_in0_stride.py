# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""matmul_block_k with an in0 K stride (in0_k_stride) and a row stride of in0 (row_tiles) larger than 1.

The in0 block holds row_tiles rows of tiles interleaved by K: tile (r, k) sits at index k * row_tiles + r, the layout
the flat routed expert's down projection reads. One matmul_block_k per row r starts at in0_tile_index = r and walks K
with in0_k_stride = row_tiles. The row MOP (Blackhole) and the default path must read the same in0 tiles.

The plain call also runs ckernel:: qualified, and the block_keys ids run the same K steps as matmul_block calls that name
their block keys (block_rt, block_ct, block_kt, the input formats), which the init and call templates key their forms by.
"""

import pytest
import torch
import ttnn

from tt_py_test_utils_common.utility_functions import comp_pcc

READER = r"""
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_arg_val<uint32_t>(1);
    const uint32_t a_pages = get_arg_val<uint32_t>(2);
    const uint32_t b_pages = get_arg_val<uint32_t>(3);
    constexpr auto a_args = TensorAccessorArgs<0>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto a = TensorAccessor(a_args, a_addr);
    const auto b = TensorAccessor(b_args, b_addr);
    Noc noc;
    DataflowBuffer dfb_a(0);
    DataflowBuffer dfb_b(1);
    const uint32_t a_bytes = get_local_cb_interface(0).fifo_page_size;
    const uint32_t b_bytes = get_local_cb_interface(1).fifo_page_size;
    for (uint32_t i = 0; i < a_pages; ++i) {
        dfb_a.reserve_back(1);
        noc.async_read(a, dfb_a, a_bytes, {.page_id = i}, {.offset_bytes = 0});
        noc.async_read_barrier();
        dfb_a.push_back(1);
    }
    for (uint32_t i = 0; i < b_pages; ++i) {
        dfb_b.reserve_back(1);
        noc.async_read(b, dfb_b, b_bytes, {.page_id = i}, {.offset_bytes = 0});
        noc.async_read_barrier();
        dfb_b.push_back(1);
    }
}
"""

WRITER = r"""
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t pages = get_arg_val<uint32_t>(1);
    constexpr auto dst_args = TensorAccessorArgs<0>();
    const auto s = TensorAccessor(dst_args, dst_addr);
    Noc noc;
    DataflowBuffer dfb(16);
    const uint32_t bytes = get_local_cb_interface(16).fifo_page_size;
    for (uint32_t i = 0; i < pages; ++i) {
        dfb.wait_front(1);
        noc.async_write(dfb, s, bytes, {}, {.page_id = i});
        noc.async_writes_flushed();
        dfb.pop_front(1);
    }
    noc.async_write_barrier();
}
"""

COMPUTE = r"""
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t row_tiles = get_compile_time_arg_val(0);   // reuse rows of in0, also its K stride
    constexpr uint32_t columns = get_compile_time_arg_val(1);     // output tiles per row, ct_dim
    constexpr uint32_t k_steps = get_compile_time_arg_val(2);
    constexpr uint32_t row_mop = get_compile_time_arg_val(3);
    constexpr uint32_t in0_k_stride = get_compile_time_arg_val(4);
    // matmul_block_k without template arguments (1), the same ckernel:: qualified (2), matmul_block with block keys (3)
    constexpr uint32_t call = get_compile_time_arg_val(5);
    CircularBuffer in0(0);
    CircularBuffer in1(1);
    CircularBuffer out(16);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
#define BLOCK_KEYS                                                                                                 \
    false /*row_mop*/, 0 /*unpack_auto_ttsync*/, k_steps /*kt_per_section*/, DataFormat::Float16_b /*out_format*/, \
        0 /*in1_order*/, DataFormat::Float16_b /*in0_format*/, DataFormat::Float16_b /*in1_format*/,               \
        MATMUL_REUSE_DIR_AUTO /*reuse_dir*/, false /*row_end_fold*/, 0 /*stream_z*/, 1 /*block_rt*/,               \
        columns /*block_ct*/, k_steps /*block_kt*/
    if constexpr (call == 3) {
        matmul_block_init<BLOCK_KEYS>(0, 1, false, columns, 1, k_steps);
    } else if constexpr (call != 0) {
        matmul_block_init(0, 1, false, columns, 1, k_steps);
    } else {
        matmul_block_init<row_mop != 0>(0, 1, false, columns, 1, k_steps);
    }
    in0.wait_front(row_tiles * k_steps);
    in1.wait_front(columns * k_steps);
    out.reserve_back(row_tiles * columns);
    for (uint32_t r = 0; r < row_tiles; ++r) {
        tile_regs_acquire();
        if constexpr (call == 1) {
            matmul_block_k(0, 1, r, 0, 0, false, columns, 1, k_steps, k_steps, columns, in0_k_stride);
        } else if constexpr (call == 2) {
            ckernel::matmul_block_k(0, 1, r, 0, 0, false, columns, 1, k_steps, k_steps, columns, in0_k_stride);
        } else if constexpr (call == 3) {
            for (uint32_t k = 0; k < k_steps; ++k) {
                matmul_block<BLOCK_KEYS>(0, 1, r + k * in0_k_stride, k * columns, 0, false, columns, 1, k_steps);
            }
        } else {
            matmul_block_k<row_mop != 0>(0, 1, r, 0, 0, false, columns, 1, k_steps, k_steps, columns, in0_k_stride);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < columns; ++c) {
            pack_tile(c, 16);
        }
        tile_regs_release();
    }
    out.push_back(row_tiles * columns);
}
"""


def _cb(cores, index, pages):
    return ttnn.CBDescriptor(
        total_size=pages * 2048,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.bfloat16, page_size=2048)],
    )


def _run(device, row_mop, call, row_tiles, columns, k_steps, in0_k_stride):
    core = ttnn.CoreCoord(0, 0)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    torch.manual_seed(0)
    # tile (r, k) of in0 at k * row_tiles + r; tile (k, c) of in1 at k * columns + c
    a_tiles = torch.randn(row_tiles * k_steps, 32, 32) * 0.25
    b_tiles = torch.randn(k_steps * columns, 32, 32) * 0.25
    a = ttnn.from_torch(a_tiles.reshape(-1, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(b_tiles.reshape(-1, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.from_torch(
        torch.zeros(row_tiles * columns * 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    a_pages, b_pages, o_pages = a_tiles.shape[0], b_tiles.shape[0], row_tiles * columns
    reader_rt = ttnn.RuntimeArgs()
    reader_rt[0][0] = [a.buffer_address(), b.buffer_address(), a_pages, b_pages]
    writer_rt = ttnn.RuntimeArgs()
    writer_rt[0][0] = [out.buffer_address(), o_pages]
    program = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=READER,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores,
                compile_time_args=ttnn.TensorAccessorArgs(a).get_compile_time_args()
                + ttnn.TensorAccessorArgs(b).get_compile_time_args(),
                runtime_args=reader_rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=WRITER,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores,
                compile_time_args=ttnn.TensorAccessorArgs(out).get_compile_time_args(),
                runtime_args=writer_rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=COMPUTE,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores,
                compile_time_args=[row_tiles, columns, k_steps, int(row_mop), in0_k_stride, call],
                runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False),
            ),
        ],
        semaphores=[],
        cbs=[_cb(cores, 0, a_pages), _cb(cores, 1, b_pages), _cb(cores, 16, o_pages)],
    )
    result = ttnn.to_torch(ttnn.generic_op([a, b, out], program)).float().reshape(row_tiles * columns, 32, 32)
    a_f = a_tiles.to(torch.bfloat16).float()
    b_f = b_tiles.to(torch.bfloat16).float()
    expected = torch.zeros(row_tiles * columns, 32, 32)
    for r in range(row_tiles):
        for c in range(columns):
            for k in range(k_steps):
                expected[r * columns + c] += a_f[k * in0_k_stride + r] @ b_f[k * columns + c]
    return expected, result


@pytest.mark.parametrize(
    "row_mop,call",
    [(False, 0), (True, 0), (False, 1), (False, 2), (False, 3)],
    ids=["default", "row_mop", "plain_call", "qualified_call", "block_keys"],
)
@pytest.mark.parametrize(
    "row_tiles,columns,k_steps",
    [(1, 4, 4), (2, 4, 4), (3, 2, 4), (4, 3, 8)],
    ids=lambda v: str(v),
)
def test_matmul_block_k_in0_k_stride(device, row_mop, call, row_tiles, columns, k_steps):
    if device.arch() != ttnn.device.Arch.BLACKHOLE:
        pytest.skip("Blackhole only")
    # in0_k_stride equals row_tiles: the interleaved layout; 1 row degenerates to the unit stride
    expected, result = _run(device, row_mop, call, row_tiles, columns, k_steps, in0_k_stride=row_tiles)
    ok, pcc = comp_pcc(expected, result, 0.999)
    assert ok, pcc
