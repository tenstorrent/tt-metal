# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The kernels, circular buffers and semaphores of the routed expert FFN program (op.py), from a plan (plan.py).

Port of the descriptor half of UnifiedRoutedExpertFfnProgramFactory::create_descriptor (ttnn
experimental/deepseek_prefill/unified_routed_expert_ffn/device/unified_routed_expert_ffn_program_factory.cpp, ttnn main +
PR #67196), table-addressed weights only. Same CB indices and sizes, semaphore ids, compile-time / named compile-time
args, defines, per-core runtime args and kernel order (reader, writer, compute) as the C++.

The buffer addresses are the kernels' common runtime args (reader: x, counts, idx table, region offsets, gate/up
source, up source, down source, weight_pages, gate biases, up biases, down biases, x_row_index; writer: output, region
offsets, gate/up source, up source, down source, weight_pages): the caller fills them per call
(op.py reader_common_args / writer_common_args), so the descriptors here hold placeholders of the right length.
"""

import os
from pathlib import Path

import ttnn

from . import plan as P

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
READER_KERNEL = KERNEL_DIR / "dataflow" / "unified_routed_expert_ffn_reader.cpp"
WRITER_KERNEL = KERNEL_DIR / "dataflow" / "unified_routed_expert_ffn_writer.cpp"
COMPUTE_KERNEL = KERNEL_DIR / "compute" / "fused_swiglu.cpp"

# tensor_accessor::ArgConfig::IsDram: TensorAccessorArgs::create_dram_interleaved()'s compile-time args are
# [IsDram, aligned page size 0] (no buffer). The table-addressed weight roles use it: only the bank base address of each
# source is read through the accessor.
_DRAM_INTERLEAVED_NO_BUFFER = [2, 0]


def _accessor(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def build(p, device, t, writer_mcasts_in1):
    """(kernels, cbs, semaphores) of plan p. t: the call's tensors and scalars (op.py _Tensors): x, counts, idx, start,
    pages, gate_bias, up_bias, down_bias (expert 0's: the bias accessors), x_row_index, out (spec only: its accessor
    and row count), x_rows, x_row_index_len, counts_entries, idx_entries, the k strides, the three sources' allocation
    per bank, bias dtype, has_zero_row / zero_output_row, min / max active tokens, weights dtype, tile transposed."""
    GRID_X, GRID_Y, NGX, NGY, NG = p.GRID_X, p.GRID_Y, p.NGX, p.NGY, p.NG
    E = t.experts_per_chip
    cores = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(NGX * GRID_X - 1, NGY * GRID_Y - 1))]
    )

    # -------------------------------- semaphores (ids in creation order, as the C++ add_semaphore)
    sems = []

    def add_semaphore():
        sid = len(sems)
        sems.append(ttnn.SemaphoreDescriptor(sid, ttnn.CoreType.WORKER, cores, 0))
        return sid

    in1_ready_sem_id = add_semaphore()
    in1_valid_sem_id = add_semaphore()
    in0_ready_sem_id = add_semaphore()
    in0_valid_sem_id = add_semaphore()
    act_ready_sem_id = add_semaphore()
    act_valid_sem_id = add_semaphore()
    counts_valid_sem_id = add_semaphore()
    mcast_go_sem_id = add_semaphore() if writer_mcasts_in1 else 0
    mcast_done_sem_id = add_semaphore() if writer_mcasts_in1 else 0
    down_go_sem_id = add_semaphore() if p.split_down else 0
    down_done_sem_id = add_semaphore() if p.split_down else 0
    up_go_sem_id = add_semaphore() if p.up_mode == 2 else 0
    up_done_sem_id = add_semaphore() if p.up_mode == 2 else 0

    # -------------------------------- circular buffers (C++ creation order)
    cbs = []

    def make_cb(idx, dtype, tiles, page):
        cbs.append(
            ttnn.CBDescriptor(
                total_size=tiles * page,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)],
            )
        )

    bf16, bf8, u32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.uint32
    make_cb(P.CB_IN0_X, bf8, p.gu_in0_block_num_tiles * 2, p.in0_x_tile_size)
    make_cb(P.CB_X_RM, bf16, p.gu_in0_block_num_tiles, P.TILE_BYTES_BF16)
    make_cb(P.CB_X_TILIZED, bf8, p.gu_in0_block_num_tiles, p.in0_x_tile_size)
    make_cb(P.CB_IN1_GATE, t.weights_dtype, p.gu_in1_block_num_tiles * 2, p.weight_tile_size)
    make_cb(P.CB_IN1_UP, t.weights_dtype, p.gu_in1_block_num_tiles * 2, p.weight_tile_size)
    make_cb(P.CB_IN1_DOWN, t.weights_dtype, p.d_in1_block_num_tiles * 2, p.weight_tile_size)
    make_cb(P.CB_GATE_INT, bf8, p.gu_out_block_num_tiles, p.intermed_tile_size)
    make_cb(P.CB_ACTIVATED, bf8, p.gu_out_block_num_tiles, p.intermed_tile_size)
    make_cb(P.CB_PARTIALS_GU, bf16, p.gu_out_block_num_tiles, p.partials_gu_tile_size)
    make_cb(P.CB_PARTIALS_UP, bf16, p.gu_out_block_num_tiles, p.partials_gu_tile_size)
    make_cb(P.CB_PARTIALS_D, bf16, p.d_out_block_num_tiles, p.partials_d_tile_size)
    make_cb(P.CB_OUT, bf16, p.cb_out_tiles, p.out_tile_size)
    make_cb(P.CB_IN0_DOWN_FULL, bf8, p.d_in0_block_num_tiles * 2, p.intermed_tile_size)
    counts_scratch_bytes = max(t.counts_page_bytes, t.counts_entries * 4)
    idx_scratch_bytes = max(t.idx_page_bytes, t.idx_entries * 4)
    make_cb(P.CB_COUNTS_SCRATCH, u32, 1, counts_scratch_bytes)
    make_cb(P.CB_IDX_SCRATCH, u32, 1, idx_scratch_bytes)
    start_scratch_bytes = max(t.start_page_bytes, t.counts_entries * 4)
    make_cb(P.CB_START_SCRATCH_READER, u32, 1, start_scratch_bytes)
    make_cb(P.CB_GATE_BIAS, t.bias_dtype, p.bias_slots * p.per_core_N_gu, t.bias_tile_bytes)
    make_cb(P.CB_UP_BIAS, t.bias_dtype, p.bias_slots * p.per_core_N_gu, t.bias_tile_bytes)
    make_cb(P.CB_DOWN_BIAS, t.bias_dtype, p.bias_slots * p.per_core_N_d, t.bias_tile_bytes)
    if t.has_zero_row:
        make_cb(P.CB_ZERO_ROW, bf16, 1, p.rm_out_row_bytes)
    make_cb(P.CB_PAGES_READER, u32, 2, p.pages_scratch_bytes)
    make_cb(P.CB_PAGES_WRITER, u32, 1, p.pages_scratch_bytes)
    make_cb(P.CB_X_ROW_IDX, u32, 1, p.per_core_M * P.TILE * 4)

    # -------------------------------- reader compile-time args
    reader_ct = [
        P.CB_IN0_X,
        P.CB_IN1_GATE,
        P.CB_IN1_UP,
        P.CB_IN1_DOWN,
        P.CB_IN0_DOWN_FULL,
        P.CB_COUNTS_SCRATCH,
        P.CB_IDX_SCRATCH,
        E,
        p.per_core_M,
        p.per_core_N_gu,
        p.per_core_N_d,
        p.K_gate_tiles,
        p.K_down_tiles,
        p.in0_block_w_gu,
        p.in0_block_w_d,
        p.N_gate_tiles_full,
        p.N_down_tiles_full,
        p.M_tiles_full,
        p.num_chunks,
        p.chunk_M_tiles,
        P.CB_ACTIVATED,
        GRID_X,
        p.K_down_tiles_padded,
        int(p.reader_reads_up),
        int(p.reader_mcasts_up),
        P.CB_START_SCRATCH_READER,
        1,  # x_is_row_major
        P.CB_X_RM,
        P.TILE,
        P.BF16_DATUM_BYTES,
        p.down_split_k,  # 30
        int(writer_mcasts_in1),  # 31
        t.min_active_tokens,  # 32
        t.max_active_tokens,  # 33
        p.gu_shard_w,  # 34
        p.d_shard_w,  # 35
        1,  # 36 x_indexed
        P.CB_X_ROW_IDX,  # 37
        t.x_rows,  # 38 x_buffer->num_pages()
        t.x_row_index_len,  # 39
    ]
    reader_ct += _accessor(t.x)
    reader_ct += _DRAM_INTERLEAVED_NO_BUFFER  # gate
    reader_ct += _DRAM_INTERLEAVED_NO_BUFFER  # up
    reader_ct += _DRAM_INTERLEAVED_NO_BUFFER  # down
    reader_ct += _accessor(t.counts)
    reader_ct += _accessor(t.idx)
    reader_ct += _accessor(t.start)
    # WEIGHT_PAGES block
    reader_ct += [t.gate_up_k_stride, t.down_k_stride, P.CB_PAGES_READER, t.gu_bank_bytes, t.up_bank_bytes]
    reader_ct += [t.d_bank_bytes]
    reader_ct += _accessor(t.pages)
    # FUSE_BIAS block
    reader_ct += [P.CB_GATE_BIAS, P.CB_UP_BIAS, P.CB_DOWN_BIAS]
    reader_ct += _accessor(t.gate_bias) + _accessor(t.up_bias) + _accessor(t.down_bias)
    # x_row_index accessor, last
    reader_ct += _accessor(t.x_row_index)
    reader_defines = [("WEIGHT_PAGES", "1"), ("FUSE_BIAS", "1")]

    # -------------------------------- writer compile-time args
    writer_ct = [
        P.CB_OUT,  # 0
        p.per_core_M,  # 1
        p.per_core_N_gu,  # 2
        p.per_core_N_d,  # 3
        p.d_out_subblock_h,  # 4
        p.d_out_subblock_w,  # 5
        p.N_gate_tiles_full,  # 6
        p.N_down_tiles_full,  # 7
        p.num_chunks,  # 8
        p.chunk_M_tiles,  # 9
        P.CB_COUNTS_SCRATCH,  # 10
        P.CB_IDX_SCRATCH,  # 11
        E,  # 12
        p.M_tiles_full,  # 13
        t.dst_M_tiles,  # 14
        P.CB_START_SCRATCH_READER,  # 15
        P.CB_IN1_UP,  # 16
        p.in0_block_w_gu,  # 17
        p.K_gate_tiles,  # 18
        int(p.up_mode == 2),  # 19 writer_split_up
        P.CB_IN1_DOWN,  # 20
        p.in0_block_w_d,  # 21
        p.K_down_tiles,  # 22
        p.d_num_blocks,  # 23
        p.d_in1_block_num_tiles,  # 24
        p.down_split_k,  # 25
        P.CB_IN1_GATE,  # 26
        int(writer_mcasts_in1),  # 27
        t.min_active_tokens,  # 28
        t.max_active_tokens,  # 29
        p.gu_shard_w,  # 30
        p.d_shard_w,  # 31
        p.d_out_subblock_w_tail,  # 32
        1,  # 33 output_row_major
        t.zero_output_row,  # 34
        P.CB_ZERO_ROW,  # 35
    ]
    writer_ct += _accessor(t.out)
    writer_ct += _accessor(t.start)
    writer_ct += _DRAM_INTERLEAVED_NO_BUFFER  # up
    writer_ct += _DRAM_INTERLEAVED_NO_BUFFER  # down
    writer_ct += [t.gate_up_k_stride, t.down_k_stride, P.CB_PAGES_WRITER, t.gu_bank_bytes, t.up_bank_bytes]
    writer_ct += [t.d_bank_bytes]
    writer_ct += _accessor(t.pages)
    writer_defines = [("WEIGHT_PAGES", "1")]

    # -------------------------------- compute compile-time args
    compute_ct = [
        # gate
        p.in0_block_w_gu,
        p.gu_in0_num_subblocks,
        p.gu_in0_block_num_tiles,
        p.gu_in0_subblock_num_tiles,
        p.gu_in1_num_subblocks,
        p.gu_in1_block_num_tiles,
        p.gu_in1_block_w,
        p.gu_num_blocks,
        # up
        p.in0_block_w_gu,
        p.gu_in0_num_subblocks,
        p.gu_in0_block_num_tiles,
        p.gu_in0_subblock_num_tiles,
        p.gu_in1_num_subblocks,
        p.gu_in1_block_num_tiles,
        p.gu_in1_block_w,
        p.gu_num_blocks,
        # down
        p.in0_block_w_d,
        p.d_in0_num_subblocks,
        p.d_in0_block_num_tiles,
        p.d_in0_subblock_num_tiles,
        p.d_in1_num_subblocks,
        p.d_in1_block_num_tiles,
        p.d_in1_block_w,
        p.d_num_blocks,
        # gate/up out subblock
        p.gu_out_subblock_h,
        p.gu_out_subblock_w,
        p.gu_out_block_num_tiles,
        # down out subblock
        p.d_out_subblock_h,
        p.d_out_subblock_w,
        p.d_out_subblock_w_tail,
        p.d_out_block_num_tiles,
        # chunk loop control
        p.num_chunks,
        E,
        p.chunk_M_tiles,
        1,  # x_is_row_major
        p.K_down_tiles,
        t.min_active_tokens,
        t.max_active_tokens,
    ]
    compute_named = [
        ("cb_x_rm", P.CB_X_RM),
        ("cb_x_tilized", P.CB_X_TILIZED),
        ("cb_in0_x", P.CB_IN0_X),
        ("cb_in1_gate", P.CB_IN1_GATE),
        ("cb_in1_up", P.CB_IN1_UP),
        ("cb_in1_down", P.CB_IN1_DOWN),
        ("cb_gate_intermed", P.CB_GATE_INT),
        ("cb_up_intermed", P.CB_UP_INT),
        ("cb_activated", P.CB_ACTIVATED),
        ("cb_in0_down_full", P.CB_IN0_DOWN_FULL),
        ("cb_mm_partials_gu", P.CB_PARTIALS_GU),
        ("cb_mm_partials_up", P.CB_PARTIALS_UP),
        ("cb_mm_partials_d", P.CB_PARTIALS_D),
        ("cb_out", P.CB_OUT),
        ("cb_counts_scratch", P.CB_COUNTS_SCRATCH),
        ("cb_idx_scratch", P.CB_IDX_SCRATCH),
        ("m_tiles_full", p.M_tiles_full),
        ("cb_gate_bias", P.CB_GATE_BIAS),
        ("cb_up_bias", P.CB_UP_BIAS),
        ("cb_down_bias", P.CB_DOWN_BIAS),
    ]
    compute_defines = [
        ("PACKER_L1_ACC", "1"),
        ("FP32_DEST_ACC_EN", "1" if P.FP32_DEST_ACC_EN else "0"),
        ("SWIGLU_OAI", "1"),
        ("FUSE_BIAS", "1"),
        ("OUT_ROW_MAJOR", "1"),
    ]
    if t.weights_tile_transposed:
        compute_defines.append(("WEIGHTS_TILE_TRANSPOSED", "1"))
    compute_defines.append(("GU_FULL_M", "1"))

    # -------------------------------- per-core runtime args
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    reader_group_rt = writer_group_rt = 0

    def noc(x, y):
        c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        return c.x, c.y

    grid_first = noc(0, 0)
    grid_last = noc(NGX * GRID_X - 1, NGY * GRID_Y - 1)
    idx = 0
    for y in range(NGY * GRID_Y):
        for x in range(NGX * GRID_X):
            group = (y // GRID_Y) * NGX + x // GRID_X
            x0 = x // GRID_X * GRID_X
            y0 = y // GRID_Y * GRID_Y
            gy = y % GRID_Y
            gx = x % GRID_X
            my_mt, my_nt_gu, my_nt_d = gy, gx, gx

            in1_sender_row = gx % GRID_Y
            in0_sender_col = (gy + 1) % GRID_X
            assert not (
                gy == in1_sender_row and gx == in0_sender_col
            ), f"sender placement collision at ({gx}, {gy}): a core must not own both the weight and x DRAM read"
            is_in1_sender = gy == in1_sender_row
            in1_sender_nx, in1_sender_ny = noc(x0 + gx, y0 + in1_sender_row)
            in1_mcast_nx_start, in1_mcast_ny_start = noc(x0 + gx, y0)
            in1_mcast_nx_end, in1_mcast_ny_end = noc(x0 + gx, y0 + GRID_Y - 1)
            in1_num_receivers = GRID_Y - 1

            is_in0_sender = gx == in0_sender_col
            in0_sender_nx, in0_sender_ny = noc(x0 + in0_sender_col, y0 + gy)
            in0_mcast_nx_start, in0_mcast_ny_start = noc(x0, y0 + gy)
            in0_mcast_nx_end, in0_mcast_ny_end = noc(x0 + GRID_X - 1, y0 + gy)
            in0_num_receivers = GRID_X - 1

            reader_args = [
                my_mt,
                my_nt_gu,
                my_nt_d,
                int(is_in1_sender),
                in1_ready_sem_id,
                in1_valid_sem_id,
                in1_num_receivers,
                in1_mcast_nx_start,
                in1_mcast_ny_start,
                in1_mcast_nx_end,
                in1_mcast_ny_end,
                in1_sender_nx,
                in1_sender_ny,
                int(is_in0_sender),
                in0_ready_sem_id,
                in0_valid_sem_id,
                in0_num_receivers,
                in0_mcast_nx_start,
                in0_mcast_ny_start,
                in0_mcast_nx_end,
                in0_mcast_ny_end,
                in0_sender_nx,
                in0_sender_ny,
                act_ready_sem_id,
                act_valid_sem_id,
                up_go_sem_id,
                up_done_sem_id,
                # COUNTS_BCAST (7)
                int(idx == 0),
                grid_first[0],
                grid_first[1],
                grid_last[0],
                grid_last[1],
                counts_valid_sem_id,
                NG * GRID_X * GRID_Y - 1,
                # DOWN_SPLIT, IN1_WRITER_MCAST sems
                down_go_sem_id,
                down_done_sem_id,
                mcast_go_sem_id,
                mcast_done_sem_id,
            ]
            for gxi in range(GRID_X):
                reader_args += list(noc(x0 + gxi, y0 + gy))
            reader_group_rt = len(reader_args)  # EXPERT_GROUP_RT
            reader_args.append(group)
            reader_rt[x][y] = reader_args

            writer_args = [my_mt, my_nt_d, my_nt_gu, int(is_in1_sender), up_go_sem_id, up_done_sem_id]
            writer_args += [down_go_sem_id, down_done_sem_id]
            writer_args += [in1_mcast_nx_start, in1_mcast_ny_start, in1_mcast_nx_end, in1_mcast_ny_end]
            writer_args += [in1_num_receivers, in1_ready_sem_id, in1_valid_sem_id, mcast_go_sem_id, mcast_done_sem_id]
            writer_group_rt = len(writer_args)
            writer_args.append(group)
            writer_rt[x][y] = writer_args

            n_gu_left = p.N_gate_tiles_full - my_nt_gu * p.per_core_N_gu
            n_d_left = p.N_down_tiles_full - my_nt_d * p.per_core_N_d
            valid_n_gu = min(p.per_core_N_gu, n_gu_left if n_gu_left > 0 else 0)
            valid_n_d = min(p.per_core_N_d, n_d_left if n_d_left > 0 else 0)
            compute_rt[x][y] = [
                (valid_n_gu + p.gu_out_subblock_w - 1) // p.gu_out_subblock_w,
                (valid_n_d + p.d_out_subblock_w - 1) // p.d_out_subblock_w,
                gx,
                GRID_X,
                gy,
                group,
            ]
            idx += 1

    if GRID_Y != 8:
        gy_def = ("UNIFIED_RE_GRID_Y", str(GRID_Y))
        reader_defines.append(gy_def)
        writer_defines.append(gy_def)
        compute_defines.append(gy_def)
    if NG > 1:
        reader_defines += [("EXPERT_GROUPS", str(NG)), ("EXPERT_GROUP_RT", str(reader_group_rt))]
        writer_defines += [("EXPERT_GROUPS", str(NG)), ("EXPERT_GROUP_RT", str(writer_group_rt))]
        compute_defines += [("EXPERT_GROUPS", str(NG)), ("EXPERT_GROUP_RT", "5")]
        if os.environ.get("URX_ROW_WEIGHTS", "0") == "1":
            # (default off) group_experts weights each group's load by its grid row (kernels/adaptive_chunk.hpp):
            # the same per-expert work on other groups, so the output is bit-identical
            for defines in (reader_defines, writer_defines, compute_defines):
                defines.append(("URX_ROW_WEIGHTS", "1"))

    # common runtime args: placeholders of the per-call lengths (op.py fills the addresses)
    reader_common_len = 4 + 4 + 3 * E + 1
    writer_common_len = 2 + 4
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(READER_KERNEL),
            core_ranges=cores,
            compile_time_args=reader_ct,
            named_compile_time_args=[("cb_x_tilized", P.CB_X_TILIZED)],
            defines=reader_defines,
            runtime_args=reader_rt,
            common_runtime_args=[0] * reader_common_len,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(WRITER_KERNEL),
            core_ranges=cores,
            compile_time_args=writer_ct,
            defines=writer_defines,
            runtime_args=writer_rt,
            common_runtime_args=[0] * writer_common_len,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(COMPUTE_KERNEL),
            core_ranges=cores,
            compile_time_args=compute_ct,
            named_compile_time_args=compute_named,
            defines=compute_defines,
            runtime_args=compute_rt,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi,
                fp32_dest_acc_en=P.FP32_DEST_ACC_EN,
                dst_full_sync_en=False,
                math_approx_mode=False,
            ),
        ),
    ]
    return kernels, cbs, sems
