# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""expert_mask: which of a chip's local experts some dispatched token selected, as a device tensor.

tt/moe.py's dense routed path runs every local expert on every dispatched row, and the combine drops the outputs of
the experts no token selected. With MoEConfig.active_experts the expert matmuls of a decode step and of a speculative
verify step (ttnn.matmul_active_groups) skip those experts: they take this mask, one uint16 flag per local expert,
read on the device at every launch, so a traced step follows its own routing.

active_mask(): one small program on one core per chip. It reads the dispatch metadata (each dispatched token's top-k
expert ids) and the chip's first expert id (local_expert_base()) and sets flag e when some token selected expert
base + e: the condition under which all_to_all_combine_untilize reads that expert's output.
"""

import ttnn
from models.demos.qwen38_flash_next.tt.fused import program as fp

NAME = "expert_mask"
KERNEL = fp.kernel_source(NAME, "mask.cpp")
CB = {"cb_meta": 0, "cb_mask": 1}
# Bytes read into the scratch per dispatched token (its top-k uint16 ids) and for the expert-base row: the DRAM
# alignment. Blackhole reads DRAM in units of it into equally aligned L1 (a tensor page shorter than it is padded to
# it in DRAM): 32-byte reads at 32-byte strides returned wrong ids on the device.
META_STRIDE = 64
BASE_WIDTH = 8  # uint32 values of the per-chip expert-base row (one 32 B page; element 0 is read)
MASK_WIDTH = 32  # uint16 flags in the mask row (one 64 B page): at most this many local experts


def local_expert_base(mesh, experts_per_device):
    """Per chip, its first expert's id (row-major device order, as tt/moe.py places the experts): uint32 ROW_MAJOR
    [1, 1, 1, BASE_WIDTH], the id in element 0."""
    import torch

    nd = mesh.get_num_devices()
    base = (torch.arange(nd, dtype=torch.int32) * experts_per_device).reshape(nd, 1, 1, 1).repeat(1, 1, 1, BASE_WIDTH)
    return ttnn.from_torch(
        base,
        device=mesh,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )


def _shape(t):
    return tuple(int(v) for v in t.shape)


def supports(metadata, base, experts):
    """Whether active_mask takes these operands: the dispatch metadata (uint16 ROW_MAJOR [1, a, b, top_k], interleaved),
    the per-chip expert base of local_expert_base() and at most MASK_WIDTH local experts."""
    shape = _shape(metadata)
    return (
        len(shape) == 4
        and shape[0] == 1
        and metadata.dtype == ttnn.uint16
        and metadata.layout == ttnn.ROW_MAJOR_LAYOUT
        and not metadata.is_sharded()
        and shape[-1] * 2 <= META_STRIDE
        and base.dtype == ttnn.uint32
        and base.layout == ttnn.ROW_MAJOR_LAYOUT
        and _shape(base) == (1, 1, 1, BASE_WIDTH)
        and 1 <= experts <= MASK_WIDTH
    )


def mask_reference(ids, base, experts):
    """The flags active_mask writes, on the host: ids [tokens, top_k] (ints), base the chip's first expert id ->
    [MASK_WIDTH] of 0 / 1."""
    flags = [0] * MASK_WIDTH
    for row in ids:
        for e in row:
            if 0 <= int(e) - base < experts:
                flags[int(e) - base] = 1
    return flags


def active_mask(metadata, base, experts, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """uint16 ROW_MAJOR [1, 1, 1, MASK_WIDTH] per chip: flag e is 1 when some dispatched token selected the chip's
    local expert e (see the module docstring), 0 for the other experts and for e >= experts."""
    if not supports(metadata, base, experts):
        raise ValueError(
            f"expert_mask: unsupported operands {list(metadata.shape)} {metadata.dtype} {metadata.layout}, "
            f"{list(base.shape)} {base.dtype}, {experts} local experts"
        )
    mesh = metadata.device()
    shape = _shape(metadata)
    tokens = shape[1] * shape[2]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, MASK_WIDTH]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config
    )
    core = ttnn.CoreCoord(0, 0)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    named = {
        **CB,
        "tokens": tokens,
        "top_k": shape[-1],
        "meta_stride": META_STRIDE,
        "experts": experts,
        "width": MASK_WIDTH,
        "base_bytes": META_STRIDE,
    }
    kernel = fp.reader_kernel(
        KERNEL,
        cores,
        fp.accessor_args(metadata) + fp.accessor_args(base) + fp.accessor_args(out),
        [(core, [metadata.buffer_address(), base.buffer_address(), out.buffer_address()])],
        named=named,
    )
    cbs = [
        fp.scratch_cb_descriptor(CB["cb_meta"], ttnn.uint16, (tokens + 1) * META_STRIDE, cores),
        fp.scratch_cb_descriptor(CB["cb_mask"], ttnn.uint16, MASK_WIDTH * 2, cores),
    ]
    fp.run([metadata, base, out], [kernel], cbs)
    out.update_tensor_topology(metadata.tensor_topology())  # generic_op leaves the allocation's default placement
    return out
