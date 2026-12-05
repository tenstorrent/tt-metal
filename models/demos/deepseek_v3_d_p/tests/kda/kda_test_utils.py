# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""KDA test helpers: convolution-tail layouts, qkv inputs and references, device setup, and repeated-run collection.

Accuracy assertions live in ``models/demos/deepseek_v3_d_p/tests/measure/accuracy.py``."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F

import ttnn


def encode_tail(rows: torch.Tensor, page_channels: int | None) -> torch.Tensor:
    """``[..., K-1, W]`` history rows as a qkv_causal_conv1d_silu convolution tail.

    ``page_channels=None`` is token-paged, the rows themselves. Otherwise channel-paged ``[..., W / P, (K-1) * P]`` with
    ``P = page_channels``: page ``c`` holds the K-1 rows of channels ``[P c, P c + P)``, row after row.
    """
    if page_channels is None:
        return rows
    *lead, history_rows, width = rows.shape
    pages = width // page_channels
    return (
        rows.reshape(*lead, history_rows, pages, page_channels)
        .transpose(-3, -2)
        .reshape(*lead, pages, history_rows * page_channels)
    )


def decode_tail(tail: torch.Tensor, page_channels: int | None) -> torch.Tensor:
    """Inverse of :func:`encode_tail`: a convolution tail in the stated layout as ``[..., K-1, W]`` rows."""
    if page_channels is None:
        return tail
    *lead, pages, page = tail.shape
    history_rows = page // page_channels
    return (
        tail.reshape(*lead, pages, history_rows, page_channels)
        .transpose(-3, -2)
        .reshape(*lead, history_rows, pages * page_channels)
    )


def collect_accuracy_and_determinism_results(
    device: ttnn.Device,
    run: Callable[[], Sequence[ttnn.Tensor]],
    *,
    count: int = 3,
) -> tuple[tuple[ttnn.Tensor, ...], tuple[torch.Tensor, ...], torch.Tensor]:
    """Run repeatedly, retaining only first outputs and one device-side mismatch marker."""
    if count <= 1:
        raise ValueError("count must be greater than one")

    reference_outputs = tuple(run())
    if not reference_outputs:
        raise ValueError("run must return at least one output")
    mismatch_scratch = tuple(
        ttnn.empty(
            output.shape,
            dtype=ttnn.bfloat16,
            layout=output.layout,
            device=device,
            memory_config=output.memory_config(),
        )
        for output in reference_outputs
    )
    mismatch_marker = None
    for _ in range(1, count):
        outputs = tuple(run())
        if len(outputs) != len(reference_outputs):
            for output in outputs:
                ttnn.deallocate(output)
            raise ValueError("run returned a different number of outputs")
        for reference, output, scratch in zip(reference_outputs, outputs, mismatch_scratch, strict=True):
            if (
                output.shape != reference.shape
                or output.dtype != reference.dtype
                or output.layout != reference.layout
                or output.memory_config() != reference.memory_config()
            ):
                for repeat_output in outputs:
                    ttnn.deallocate(repeat_output)
                raise ValueError("run returned output with different metadata")
            ttnn.ne(reference, output, dtype=ttnn.bfloat16, output_tensor=scratch)
            current_mismatch = ttnn.max(scratch)
            ttnn.deallocate(output)
            if mismatch_marker is None:
                mismatch_marker = current_mismatch
            else:
                updated_marker = ttnn.maximum(mismatch_marker, current_mismatch)
                ttnn.deallocate(mismatch_marker)
                ttnn.deallocate(current_mismatch)
                mismatch_marker = updated_marker

    assert mismatch_marker is not None
    reference_outputs_host = tuple(ttnn.to_torch(output).clone() for output in reference_outputs)
    mismatch_marker_host = ttnn.to_torch(mismatch_marker).clone()
    for scratch in mismatch_scratch:
        ttnn.deallocate(scratch)
    ttnn.deallocate(mismatch_marker)
    return reference_outputs, reference_outputs_host, mismatch_marker_host


def height_sharded_memory_config(
    device: ttnn.Device, leading: int, matrix_height: int, matrix_width: int
) -> ttnn.MemoryConfig:
    cores = ttnn.num_cores_to_corerangeset(leading, device.compute_with_storage_grid_size(), row_wise=True)
    return ttnn.create_sharded_memory_config(
        (leading, matrix_height, matrix_width),
        core_grid=cores,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def qkv_host_inputs(
    *,
    sequence: int = 64,
    widths: tuple[int, int, int] = (512, 512, 512),
    batch: int = 1,
    history_rows: int = 3,
    seed: int = 223,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
    generator = torch.Generator().manual_seed(seed)
    channels = sum(widths)
    inputs = torch.randn(batch, sequence, channels, generator=generator, dtype=torch.bfloat16)
    history = torch.randn(batch, history_rows, channels, generator=generator, dtype=torch.bfloat16)
    taps = tuple(torch.randn(1, 1, channels, generator=generator, dtype=torch.bfloat16) for _ in range(4))
    return inputs, history, taps


def qkv_to_device(
    tensor: torch.Tensor,
    device: ttnn.Device,
    *,
    dtype: ttnn.DataType = ttnn.bfloat16,
    layout: ttnn.Layout,
    memory_config: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
) -> ttnn.Tensor:
    return ttnn.from_torch(tensor, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def qkv_device_inputs(
    device: ttnn.Device,
    *,
    sequence: int = 64,
    widths: tuple[int, int, int] = (512, 512, 512),
    batch: int = 1,
    history_rows: int = 3,
    seed: int = 223,
    page_channels: int | None = None,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]],
    tuple[ttnn.Tensor, ttnn.Tensor, tuple[ttnn.Tensor, ...]],
]:
    host = qkv_host_inputs(
        sequence=sequence,
        widths=widths,
        batch=batch,
        history_rows=history_rows,
        seed=seed,
    )
    inputs, history, taps = host
    return host, (
        qkv_to_device(inputs, device, layout=ttnn.ROW_MAJOR_LAYOUT),
        qkv_to_device(encode_tail(history, page_channels), device, layout=ttnn.ROW_MAJOR_LAYOUT),
        tuple(qkv_to_device(tap, device, layout=ttnn.TILE_LAYOUT) for tap in taps),
    )


def qkv_reference(
    inputs: torch.Tensor,
    history: torch.Tensor,
    taps: tuple[torch.Tensor, ...],
    widths: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    window = torch.cat((history, inputs), dim=1)
    convolved = sum(window[:, tap : tap + inputs.shape[1]] * taps[tap] for tap in range(4))
    return F.silu(convolved).split(widths, dim=-1)


def make_actual_start(device: ttnn.MeshDevice, actual_start: int = 0) -> ttnn.Tensor:
    """Allocate caller-owned start metadata before any trace capture."""
    return ttnn.from_torch(
        torch.tensor([actual_start], dtype=torch.int64),
        device=device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(device),
    )
