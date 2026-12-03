# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""KDA test helpers: convolution-tail layouts, qkv inputs and references, device setup, and the op runtime contract.

Accuracy assertions live in ``models/demos/deepseek_v3_d_p/tests/measure/accuracy.py``."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal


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


def assert_runtime_contract(
    inputs: Sequence[ttnn.Tensor],
    run: Callable[[], list[ttnn.Tensor]],
    *,
    dtypes: Sequence[ttnn.DataType],
    shapes: Sequence[tuple[int, ...]],
    expected_memory_config: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
) -> list[ttnn.Tensor]:
    """Check the outputs' dtype, layout, memory config and shape, that no output aliases an input or another output,
    and that the inputs are unchanged. Values are the accuracy test's."""
    snapshots = tuple(ttnn.to_torch(tensor).clone() for tensor in inputs)
    first = run()
    assert len(first) == len(dtypes)
    input_addresses = {tensor.buffer_address() for tensor in inputs}
    output_addresses = set()
    for output, dtype, shape in zip(first, dtypes, shapes, strict=True):
        assert output.dtype == dtype
        assert output.layout == ttnn.TILE_LAYOUT
        assert output.memory_config() == expected_memory_config
        assert tuple(output.shape) == shape
        assert output.buffer_address() not in input_addresses
        output_addresses.add(output.buffer_address())
    assert len(output_addresses) == len(first)
    for index, (snapshot, tensor) in enumerate(zip(snapshots, inputs, strict=True)):
        assert_equal(snapshot, ttnn.to_torch(tensor), name=f"input {index} immutability", bitwise=True)
    return first
