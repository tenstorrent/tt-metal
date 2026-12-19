# SPDX-License-Identifier: Apache-2.0
"""Program descriptors for the GDP recurrence inside the fused decode layer."""

import os
from pathlib import Path

import torch

import ttnn

from . import history as history_format

HERE = Path(__file__).resolve().parent
WORKERS = tuple((3, y) for y in range(3, 9))
READY, DONE = 3, 4
BF16, FP32 = ttnn.bfloat16, ttnn.float32


def dram(mesh, ranks, dtype):
    """Each rank contributes [pages, page_width] elements."""
    return ttnn.from_torch(
        torch.cat(ranks, 0).contiguous(),
        dtype=dtype,
        device=mesh,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )


def address(tensor):
    return tensor if isinstance(tensor, int) else tensor.buffer_address()


def worker_coords(mesh, rows, excluded=None):
    if rows == 1 or excluded is None:
        return WORKERS
    size = mesh.compute_with_storage_grid_size()
    free = [(x, y) for y in range(size.y) for x in range(size.x) if not excluded.contains(ttnn.CoreCoord(x, y))]
    assert len(free) >= 6
    # Pick the smallest worker count that attains the optimal number of serial waves.
    max_groups = min(rows, len(free) // 6)
    waves = (rows + max_groups - 1) // max_groups
    groups = (rows + waves - 1) // waves
    return tuple(free[: groups * 6])


def source_rounding(path, round_sources):
    """Opt-in Blackhole packer precision trial, independent of the serving schedule."""
    mode = os.environ.get("NEMO_GDP_PACK_ROUND", "off")
    if mode not in ("off", "decode", "prompt", "both"):
        raise ValueError("NEMO_GDP_PACK_ROUND must be off, decode, prompt or both")
    if mode not in (path, "both"):
        return []
    if round_sources:
        raise ValueError("Select one of GDP packer rounding and SFPU source rounding")
    return [("NEMO_GDP_PACK_ROUND", "1")]


def tp_decode():
    """Use unscaled binary16 for the four decode Wo partials only."""
    mode = os.environ.get("NEMO_GDP_TP", "0")
    if mode not in ("0", "1"):
        raise ValueError("NEMO_GDP_TP must be 0 or 1")
    return mode == "1"


def tp_prompt():
    """Encode all four GDP helper Wo contributions before the prompt exchange."""
    mode = os.environ.get("NEMO_GDP_PROMPT_TP", "0")
    if mode not in ("0", "1"):
        raise ValueError("NEMO_GDP_PROMPT_TP must be 0 or 1")
    return mode == "1"


def wide_gate(path):
    """Extra precision only between the gated readout and the fused output projection."""
    mode = os.environ.get("NEMO_GDP_WIDE_GATE", "off")
    if mode not in ("off", "decode", "prompt", "both"):
        raise ValueError("NEMO_GDP_WIDE_GATE must be off, decode, prompt or both")
    return mode in (path, "both")


def stage(
    mesh,
    packed,
    history,
    state,
    projected,
    result,
    rows=1,
    source_xy=(0, 1),
    *,
    compact=False,
    head_waves=False,
    both_gates=False,
    paired_conv=False,
    round_sources=False,
    short_rows=False,
    excluded=None,
    routing=(),
    collectors=(),
    reverse_noc=False,
    early_qk=0,
    wide=False,
):
    """Return (kernels, cbs, semaphores) for merging with a projection program."""
    assert 1 <= rows <= 16
    if wide or history_format.enabled():
        assert compact
    if early_qk:
        assert rows == 1 and compact and not (head_waves or both_gates or paired_conv or collectors)
    workers = [ttnn.CoreCoord(*xy) for xy in worker_coords(mesh, rows, excluded if compact else None)]
    groups = len(workers) // 6
    if collectors:
        assert compact and rows == 16 and groups == 8 and len(collectors) in (12, 32) and not head_waves
    grid = (
        ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in workers])
        if excluded is not None and compact and rows > 1
        else ttnn.CoreRangeSet([ttnn.CoreRange(workers[0], workers[-1])])
    )
    source = ttnn.CoreCoord(*source_xy)
    all_cores = grid.merge(ttnn.CoreRangeSet([ttnn.CoreRange(source, source)]))
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in (READY, DONE)]
    phys = mesh.worker_core_from_logical_core(source)

    def cb(ids, pages, dtype=FP32):
        size = 4096 if dtype == FP32 else 2048
        return ttnn.CBDescriptor(
            total_size=pages * size,
            core_ranges=grid,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size) for i in ids
            ],
        )

    cbs = [
        cb([20], 3, BF16),
        history_format.storage(cb([21], 4, BF16)),
        history_format.storage(cb([22], 8 if head_waves or paired_conv else 5 if early_qk else 4, BF16)),
        cb([23], 2 if paired_conv else 1),
        cb([24, 39], 10 if compact else 26),
        cb([25], 12 if both_gates else 6, BF16),
        cb([26], 2 if compact and not both_gates else 4),
        cb([27], 16 if both_gates else 8),
        cb([28, 29, 30], 16),
        cb([31], 4),
        cb([32], 8 if paired_conv else 4),
        cb([33], 2),
        cb([34], 1),
        cb([35], 1),
        cb([36], 1, BF16),
        cb([37], 4 if compact else 2),
        cb([38], 2, FP32 if wide else BF16),
    ]

    if both_gates:
        assert compact and rows == 16 and groups == 8 and not head_waves
        cbs.append(cb([58, 59, 60], 16))
    if paired_conv:
        assert both_gates
        cbs.append(cb([61], 4))
    if routing:
        assert len(routing) == 2 and all(tuple(t.shape) == (1, 32) for t in routing)
        cbs.extend([cb([40], 1, BF16), cb([41], 1, BF16)])

    def kernel(name, config, tensors, extras=()):
        cta = [rows]
        for tensor in tensors:
            cta.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(workers):
            group, head = divmod(i, 6)
            first = rows * group // groups
            count = rows * (group + 1) // groups - first
            values = [head, *[address(t) for t in tensors], *extras]
            values.extend([first, count] if compact else [])
            values.extend(address(t) for t in routing)
            if collectors and name == "writer":
                values.extend(collectors if len(collectors) == 32 else collectors[2 * head : 2 * head + 2])
            rt[c.x][c.y] = values
        if compact:
            name = "compact_" + name
        return ttnn.KernelDescriptor(
            kernel_source=str(HERE / (name + ".cpp")),
            core_ranges=grid,
            compile_time_args=cta,
            runtime_args=rt,
            config=config,
            defines=([("DYNAMIC_STATE", "1")] if routing else [])
            + (history_format.flags("decode") if name in ("compact_reader", "compact_compute") else [])
            + ([("NEMO_ROUND_SOURCES", "1")] if round_sources and name == "compact_compute" else [])
            + (source_rounding("decode", round_sources) if name == "compact_compute" else [])
            + ([("NEMO_GDP_WIDE_GATE", "1")] if wide and name != "compact_reader" else [])
            + ([("NEMO_SHORT_ROWS", "1")] if short_rows and name == "compact_compute" else [])
            + ([("NEMO_BOTH_GATES", "1")] if both_gates else [])
            + ([("NEMO_PAIRED_CONV", "1")] if paired_conv else []),
        )

    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for idx in (24, 26, 27, 29, *([59] if both_gates else [])):
        modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
    vector = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(
        ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None
    )
    compute.unpack_to_dest_mode = vector(modes) if vector else modes
    if reverse_noc:
        # Only change recurrence workers. W1 and W2 stay on NoC0.
        assert compact and rows == 16 and groups == 8 and not head_waves
        reader = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1)
        writer = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)
    else:
        reader = ttnn.ReaderConfigDescriptor()
        writer = ttnn.WriterConfigDescriptor()
    kernels = [
        kernel("reader", reader, [packed, history, state], [address(projected), phys.x, phys.y]),
        kernel("compute", compute, []),
        kernel("writer", writer, [state], [address(result), phys.x, phys.y]),
    ]
    return kernels, cbs, sems
