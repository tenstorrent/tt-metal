#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    dump_tensors [--tensor-id=<id>]... [--address=<address>]... [--arg-name=<name>]... [--all-tensors] [--all-values] [--include-padding] [--tensor-dump-directory=<dir>] [--max-tensor-values=<count>]

Options:
    --tensor-id=<id>                Dump the tensor with this id, as Op Params shows it. Repeatable.
    --address=<address>             Dump the tensors whose memory holds this address, e.g. one seen in a
                                    kernel's arguments; of a sharded one, the shards on cores that hold it.
                                    Repeatable.
    --arg-name=<name>               Dump the tensors a kernel arg with this name points at, as Name shows
                                    them, e.g. cache.metadata_addr. A name up to a dot or a bracket, e.g.
                                    cache, takes all of the args it starts. Repeatable.
    --all-tensors                   Dump every device tensor the Inspector holds, one row each.
    --all-values                    Show all of a row's values and their addresses, not the first 8.
    --include-padding               Show whole tiles and shards as stored, also past the tensor's edge.
    --tensor-dump-directory=<dir>   Write the values of rows the table shows only some of, and the raw pages
                                    of types that are not decoded, to files in this directory.
    --max-tensor-values=<count>     --all-values shows the first 8 of a row with more values. [default: 1024]

Description:
    Values of device tensors, read from device memory. The Inspector records every device tensor ttnn creates, while its
    memory is allocated. Without a filter: all rows of the running ops' tensors (in their Op Params or named kernel
    args), on the devices the op is still running on (hung, or waiting for one that hung). --all-tensors: every tensor,
    one row each: the first device and, if sharded, the shard with the first values (with --loc, every row on those
    cores). --tensor-id, --arg-name: all of a tensor's rows; --address: the rows that hold it. A tensor that cannot be
    read fails its check; without a filter, or if added by --all-tensors, it warns.

    Used by: the running op and the tensor's role ("op 58 MatmulDeviceOperation, input 1"), or the kernel arg holding
    its address. Name: kernel args, of any program ttnn launched that still exists, whose value is where the tensor
    starts, if it is older than the program's last launch; it can be a coincidence (a size, or an L1 address equal to a
    DRAM tensor's). Made by: the newest of the Inspector's last 8192 ops that returned the tensor or the one it views (a
    reshape of an op's result is a view); none if written from the host. Id: ttnn's id when it made it, not a later one.

    Interleaved: a row per device. Sharded: a row per device and shard; Loc is the shard's core (DRAM: its bank's
    endpoint for NOC0), Shard its number in the tensor, row-major. Memory: buffer, memory layout and page layout (the
    tile if not 32x32). Shape: the tensor's. Shard Shape: that of the row's shard, cut off at the tensor's edge; 2D, its
    dimensions but the last folded into rows. Both are without padding unless --include-padding. Addresses: where each
    value shown is, with the DRAM bank's offset, after the core (noc0) on an interleaved row; of a block float, its byte
    ("lo"/"hi" half for BFLOAT4_B) and its shared exponent's. Files hold the values (little-endian, for numpy.fromfile),
    or the raw pages of types that are not decoded (FP8, MX). BFLOAT16 and block floats are shown and written as
    float32. DRAM is read through each bank's endpoint for the NOC in use (--noc-id).

Owner:
    fmarkovicTT
"""

from array import array
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, prod
import os
from typing import NamedTuple

from rich.markup import escape

from inspector_data import run as get_inspector_data
from metal_device_id_mapping import run as get_metal_device_id_mapping
from kernel_args_provider import run as get_kernel_args_provider
from dispatcher_data import run as get_dispatcher_data
from operation_provider import BLOCK_TYPES_TO_CHECK, run as get_operation_provider
from run_checks import run as get_run_checks
from tensor_decoder import (
    BLOCK_FLOAT_BITS,
    block_float_offsets,
    box_positions,
    decode_values,
    element_size,
    shard_box,
    unpack_block_float,
    untilize,
    untranspose_tiles,
)
from triage import (
    ScriptConfig,
    ScriptPriority,
    collection_serializer,
    log_check_device,
    log_warning,
    log_warning_device,
    run_script,
    triage_field,
    triage_singleton,
)
from ttexalens.context import Context, NocId
from ttexalens.coordinate import OnChipCoordinate
from ttexalens.device import Device
from ttexalens.tt_exalens_lib import read_from_device
from ttexalens.umd_device import TimeoutDeviceRegisterError
from triage_session import get_triage_session
import utils

script_config = ScriptConfig(
    # After the scripts that read the cores: a read that times out marks its device broken, and they would skip it.
    priority=ScriptPriority.LOW,
    # Not operation_provider: a dump by --tensor-id or --address works without it, and Used by is best effort.
    depends=["run_checks", "inspector_data", "metal_device_id_mapping"],
)

PREVIEW_VALUES = 8
# TensorRecord.viewOf of a tensor that is not a view (all ones, as rpc.capnp sets it).
NOT_A_VIEW = 2**64 - 1


def text_serializer(text: str | None) -> str:
    """For text that is not Rich markup, such as a path a user gave."""
    return "N/A" if text is None else escape(text)


def values_serializer(values: list | None) -> str:
    """Comma separated, like other list columns; 9 digits keep float32 values exact."""
    if values is None:
        return "N/A"
    return ", ".join(f"{v:.9g}" if isinstance(v, float) else str(v) for v in values)


@dataclass
class TensorRow:
    location: OnChipCoordinate | None = triage_field("Loc")
    tensor_id: int = triage_field("Id")
    names: list[str] = triage_field("Name", collection_serializer("\n"))  # escaped when made
    used_by: list[str] = triage_field("Used by", collection_serializer("\n"))
    made_by: str | None = triage_field("Made by")  # escaped when made
    data_type: str = triage_field("Type")
    memory: str = triage_field("Memory")
    shard: int | None = triage_field("Shard")
    shape: list[int] = triage_field("Shape")
    shard_shape: list[int] | None = triage_field("Shard Shape")
    count: int | None = triage_field("Count")
    values: list | None = triage_field("Values", values_serializer)
    addresses: list[str] = triage_field("Addresses")
    file: str | None = triage_field("File", text_serializer)
    address: int = 0  # where the row starts, which names its file; not shown: Addresses starts with it


class _Options(NamedTuple):
    dump_dir: str | None
    max_tensor_values: int
    all_values: bool
    include_padding: bool


class _Page(NamedTuple):
    region: int
    in_region: int  # its position in the region
    slot: int  # its position among its core's pages
    address: int
    host_page: int  # its position among the tensor's pages, row-major over the physical shape


class _RowPages(NamedTuple):
    shard: int | None  # the shard's number in the tensor
    pages: list[_Page]  # row-major
    box: list[int] | None  # the shard's extent in pages; None if interleaved or not known


def _group_by_core(record, metal_device_id: int, device: Device) -> list[tuple[OnChipCoordinate | None, list]]:
    """The regions on one device (its own entry if any, else the shared list), one group per core of a sharded tensor
    with the core's location, or a single group (None) if interleaved."""
    regions = next((chip.regions for chip in record.chipRegions if chip.chipId == metal_device_id), record.regions)
    groups: dict[tuple[int, int] | None, list] = {}
    for region in regions:
        groups.setdefault((region.shardCore.x, region.shardCore.y) if region.hasShardCore else None, []).append(region)
    return [(None if key is None else _shard_location(group[0], device), group) for key, group in groups.items()]


def _shard_location(region, device: Device) -> OnChipCoordinate:
    """The core a shard is on: a worker core, or for DRAM the bank's endpoint for NOC0."""
    if region.isDram:
        return OnChipCoordinate(int(region.coreX), int(region.coreY), "noc0", device, "dram")
    return OnChipCoordinate(int(region.coreX), int(region.coreY), "logical", device, "tensix")


def _plan_pages(record, regions: list, below: int | None = None) -> dict[int, _Page]:
    """Where each page of the regions is, keyed by tensor page index; only pages below `below` if given. Nothing is
    read."""
    aligned_page_size = int(record.alignedPageSize)
    pages: dict[int, _Page] = {}
    for r, region in enumerate(regions):
        start, stride = int(region.hostPageStart), int(region.hostPageStride)
        count = int(region.numPages)
        if below is not None:
            count = min(count, max(0, ceil((below - start) / stride))) if stride else min(count, int(start < below))
        for i in range(count):
            address = int(region.address) + i * aligned_page_size
            pages[start + i * stride] = _Page(r, i, int(region.devicePage) + i, address, start + i * stride)
    return pages


def _interleaved_pages_needed(record, options: _Options) -> int | None:
    """How many first pages of an interleaved tensor a row reads: None for all of them."""
    element_bytes = element_size(str(record.dataType))
    if options.dump_dir is not None:
        return None
    if element_bytes is None:
        return 1  # nothing is decoded: only where it starts is shown
    count = prod(int(v) for v in (record.paddedShape if options.include_padding else record.logicalShape))
    if options.all_values and count <= options.max_tensor_values:
        return None
    return _preview_pages(record, _RowPages(None, [], None), False, count, element_bytes, options.include_padding)


def _shard_number(record, first_page: int, shard_shape: list[int]) -> int:
    """The number, row-major over the tensor, of the shard that starts at this tensor page. The tensor's dimensions
    before the shard's first one fold into it."""
    page_height = int(record.tileShape[0]) if record.layout == "TILE" else 1
    pages_per_row = int(record.numPages) * page_height // int(record.physicalShape[0])
    padded = [int(v) for v in record.paddedShape]
    # The tensor in pages, without the first of the shard's dimensions: a number needs no limit there.
    tensor = [*padded[:-2], padded[-2] // page_height if len(padded) >= 2 else 1, pages_per_row]
    tensor = tensor[len(tensor) - len(shard_shape) + 1 :]
    number, shards_before = 0, 1
    for extent, shard_extent in zip(reversed(tensor), reversed(shard_shape)):
        first_page, index = divmod(first_page, extent)
        number += index // shard_extent * shards_before
        shards_before *= ceil(extent / shard_extent)
    return number + first_page // shard_shape[0] * shards_before


def _row_pages(record, is_shard: bool, pages: dict[int, _Page], include_padding: bool) -> list[_RowPages]:
    """The rows of a core's pages: one per shard, or one in tensor order if interleaved or of unknown shard shape. With
    include_padding, a shard's row has all the pages its memory has room for, also those past the tensor's edge."""
    shard_shape = [int(v) for v in record.shardShapeInPages]
    if not is_shard or not shard_shape:
        return [_RowPages(None, [pages[host_page] for host_page in sorted(pages)], None)]
    pages_per_shard = prod(shard_shape)
    by_shard: dict[int, dict[int, _Page]] = {}
    for page in pages.values():
        shard, position = divmod(page.slot, pages_per_shard)
        by_shard.setdefault(shard, {})[position] = page
    rows = []
    for shard, held in sorted(by_shard.items()):
        box = shard_box(held, shard_shape)
        positions = box_positions(box, shard_shape)
        if sorted(positions) != sorted(held):
            raise ValueError(f"Shard {shard} of the core does not hold its pages in a box at its start")
        if include_padding:  # the regions list only the tensor's pages; a shard's pages follow each other in memory
            first, step = held[0], int(record.alignedPageSize)
            box, positions = shard_shape, list(range(pages_per_shard))
            held = {
                i: first._replace(in_region=first.in_region + i, address=first.address + i * step) for i in positions
            }
        number = _shard_number(record, held[0].host_page, shard_shape)
        rows.append(_RowPages(number, [held[position] for position in positions], box))
    return rows


def _location(region, device: Device) -> tuple[OnChipCoordinate, NocId | None]:
    """Where to read a region, and over which NOC: None for the one tt-exalens reads over (--noc-id)."""
    location = _shard_location(region, device)
    # A bank has an endpoint per NOC; on Blackhole a NOC must not use the other's (SYS-1419).
    if region.isDram and location.context.noc_id == NocId.NOC1:
        return OnChipCoordinate(int(region.noc1CoreX), int(region.noc1CoreY), "noc0", device, "dram"), NocId.NOC1
    return location, NocId.NOC0 if region.isDram else None


def _read_pages(record, regions: list, pages: list[_Page], device: Device) -> bytes:
    """Read pages and join them in their order. A region is read in one call, from its first to its last page wanted."""
    page_size = int(record.pageSize)
    aligned_page_size = int(record.alignedPageSize)
    wanted: dict[int, list[int]] = {}
    for page in pages:
        wanted.setdefault(page.region, []).append(page.in_region)
    read: dict[tuple[int, int], bytes] = {}
    for r, indices in wanted.items():
        first, last = min(indices), max(indices)
        location, noc = _location(regions[r], device)
        # The last page's alignment padding may be outside the buffer.
        num_bytes = (last - first) * aligned_page_size + page_size
        address = int(regions[r].address) + first * aligned_page_size
        region_bytes = read_from_device(location, address, num_bytes=num_bytes, noc_id=noc)
        for index in indices:
            offset = (index - first) * aligned_page_size
            read[(r, index)] = region_bytes[offset : offset + page_size]
    return b"".join(read[(page.region, page.in_region)] for page in pages)


def _page_shape(record, element_bytes: int | None) -> tuple[int, int]:
    """Rows and columns of values in a page: a tile, or a row segment (not known if not decoded)."""
    if record.layout == "TILE":
        return int(record.tileShape[0]), int(record.tileShape[1])
    return 1, int(record.pageSize) // element_bytes if element_bytes else 0


def _real_part(record, row: _RowPages, is_shard: bool, height: int, width: int) -> tuple[list[int], int]:
    """
    Which rows of a row's row-major values, height x width as stored, are not padding, and how many of their first
    columns are not. The tensor's matrices (its last two dimensions) follow each other every padded_shape[-2] rows, as
    in tt-metal; a shard's pages tell where in the tensor its rows and columns are.
    """
    logical = [int(v) for v in record.logicalShape]
    padded = [int(v) for v in record.paddedShape]
    logical_height, logical_width = (logical[-2] if len(logical) >= 2 else 1), (logical[-1] if logical else 1)
    padded_height = padded[-2] if len(padded) >= 2 else 1
    if not is_shard:
        return [i for i in range(height) if i % padded_height < logical_height], min(width, logical_width)
    if not row.box:
        return list(range(height)), width  # pages of an unknown shard shape: their padding cannot be told
    page_height, page_width = _page_shape(record, element_size(str(record.dataType)))
    pages_per_row = int(record.physicalShape[1]) // page_width
    # The tensor's row of each row of pages, from the page that starts it.
    page_rows = [
        row.pages[r * row.box[-1]].host_page // pages_per_row * page_height for r in range(-(-height // page_height))
    ]
    rows = [
        i for i in range(height) if (page_rows[i // page_height] + i % page_height) % padded_height < logical_height
    ]
    first_column = row.pages[0].host_page % pages_per_row * page_width
    return rows, max(0, min(width, logical_width - first_column))


def _row_shape(record, row: _RowPages, is_shard: bool, include_padding: bool) -> list[int] | None:
    """The shape of a row's values, without padding unless include_padding. None if not known."""
    if not is_shard:
        return [int(v) for v in (record.paddedShape if include_padding else record.logicalShape)]
    # All dimensions but the last fold into rows, as tt-metal folds tensors to 2D; unknown shards are stacked.
    page_height, page_width = _page_shape(record, element_size(str(record.dataType)))
    if not page_width:
        return None
    page_rows, page_columns = (prod(row.box[:-1]), row.box[-1]) if row.box else (len(row.pages), 1)
    height, width = page_rows * page_height, page_columns * page_width
    if include_padding:
        return [height, width]
    rows, columns = _real_part(record, row, True, height, width)
    return [len(rows), columns]


def _preview_pages(
    record, row: _RowPages, is_shard: bool, count: int, element_bytes: int, include_padding: bool
) -> int:
    """How many of a row's first pages hold its first PREVIEW_VALUES values: at least one."""
    wanted = min(PREVIEW_VALUES, count)
    logical = [int(v) for v in record.logicalShape]
    padded = [int(v) for v in record.paddedShape]
    height, width = (logical[-2] if len(logical) >= 2 else 1), (logical[-1] if logical else 1)
    # A tile is at least 16 values wide; a shard's rows are whole tiles wide, as are a tensor's with its padding.
    if wanted == 0 or record.layout == "TILE" and (is_shard or include_padding or width >= wanted):
        return 1
    if is_shard:
        page_columns = row.box[-1] if row.box else 1
        width = page_columns * _page_shape(record, element_bytes)[1]
        columns = width if include_padding else _real_part(record, row, True, 1, width)[1]
        return ceil(wanted / columns) * page_columns if columns else len(row.pages)
    # Interleaved: the physical row that holds the last value wanted.
    padded_height = padded[-2] if len(padded) >= 2 else 1
    matrix, rest = divmod(wanted - 1, height * width)
    physical_row = matrix * padded_height + rest // width
    if record.layout != "TILE":
        return physical_row + 1  # a page is one row
    tile_height, tile_width = (int(v) for v in record.tileShape)
    return (physical_row // tile_height + 1) * (int(record.physicalShape[1]) // tile_width)


def _to_row_major(record, data: bytes, element_bytes: int, page_columns: int) -> bytes:
    """Row-major bytes of whole rows of pages, page_columns pages to a row: TILE pages are untilized."""
    if record.layout != "TILE":
        return data  # a page is one row, or a part of one followed by the next part
    tile_shape = (int(record.tileShape[0]), int(record.tileShape[1]))
    face_shape = (int(record.faceShape[0]), int(record.faceShape[1]))
    if record.transposeWithinFace or record.transposeOfFaces:
        transposed = (bool(record.transposeWithinFace), bool(record.transposeOfFaces))
        data = untranspose_tiles(data, element_bytes, tile_shape, face_shape, *transposed)
    return untilize(data, element_bytes, page_columns, tile_shape, face_shape)


def _select(data: bytes, element_bytes: int, width: int, rows: list[int], columns: int) -> bytes:
    """The first `columns` values of each of `rows`, of row-major data `width` values wide."""
    row_bytes, kept = width * element_bytes, columns * element_bytes
    return b"".join(data[i * row_bytes : i * row_bytes + kept] for i in rows)


def _read_values(
    record,
    row: _RowPages,
    pages: list[_Page],
    regions: list,
    device: Device,
    element_bytes: int,
    is_shard: bool,
    include_padding: bool,
) -> tuple[array, array]:
    """
    The values of a row's first pages (its first page, or whole rows of pages), row-major and without padding unless
    include_padding; and where each is, as its position among the pages' values as stored.
    """
    data_type = str(record.dataType)
    page_height, page_width = _page_shape(record, element_bytes)
    data = _read_pages(record, regions, pages, device)
    if data_type in BLOCK_FLOAT_BITS:
        data = unpack_block_float(data, data_type, int(record.pageSize), page_height * page_width)
    # The positions go through the same steps as the values.
    positions = array("I", range(len(data) // element_bytes)).tobytes()
    if is_shard:
        page_columns = row.box[-1] if row.box else 1
    else:
        page_columns = int(record.physicalShape[1]) // page_width
    page_columns = min(page_columns, len(pages))  # only the first page may be read
    width = page_columns * page_width
    data = _to_row_major(record, data, element_bytes, page_columns)
    positions = _to_row_major(record, positions, 4, page_columns)
    if not include_padding:
        rows, columns = _real_part(record, row, is_shard, len(positions) // (4 * width), width)
        data = _select(data, element_bytes, width, rows, columns)
        positions = _select(positions, 4, width, rows, columns)
    return decode_values(data, data_type), array("I", positions)


def _addresses(record, regions: list, pages: list[_Page], positions, device: Device, is_shard: bool) -> list[str]:
    """Where each value is, from its position among the pages' values as stored (see _read_values)."""
    data_type = str(record.dataType)
    element_bytes = element_size(data_type)
    page_height, page_width = _page_shape(record, element_bytes)
    page_values = page_height * page_width
    cores: dict[int, str] = {}
    addresses = []
    for position in positions:
        page = pages[position // page_values]
        k = position % page_values
        if data_type in BLOCK_FLOAT_BITS:
            value, half, exponent = block_float_offsets(k, data_type, int(record.pageSize), page_values)
            part = "" if half is None else (" lo", " hi")[half]
            address = f"{page.address + value:#x}{part} (exp {page.address + exponent:#x})"
        else:
            address = f"{page.address + k * element_bytes:#x}"
        if not is_shard:  # its core, which Loc does not give
            if page.region not in cores:
                cores[page.region] = _shard_location(regions[page.region], device).to_str("noc0")
            address = f"{cores[page.region]}:{address}"
        addresses.append(address)
    return addresses


def _memory(record) -> str:
    """Buffer, memory layout and page layout, with the tile if not 32x32: e.g. L1 HEIGHT_SHARDED TILE 32x16."""
    layout = str(record.layout)
    tile = [int(v) for v in record.tileShape]
    if layout == "TILE" and tile != [32, 32]:
        layout += f" {tile[0]}x{tile[1]}"
    return f"{record.bufferType} {record.memoryLayout} {layout}"


def _write_file(dump_dir: str, device: Device, row: TensorRow, data: bytes) -> str | None:
    """Write a row's data to a file in dump_dir; its path, or None (with a warning) if it cannot be written."""
    core_part = "" if row.location is None else f"_core{row.location.to_str('logical').replace(',', '-')}"
    shard_part = "" if row.shard is None else f"_shard{row.shard}"
    path = os.path.join(dump_dir, f"tensor{row.tensor_id}_{row.address:#x}_dev{device.id}{core_part}{shard_part}.bin")
    path = utils.safe_path(path) or path
    try:
        with open(path, "wb") as f:
            f.write(data)
    except OSError as e:
        log_warning_device(device, f"Cannot write {escape(path)}: {escape(str(e))}")
        return None
    return path


def _row(
    record,
    location: OnChipCoordinate | None,
    row_pages: _RowPages,
    regions: list,
    device: Device,
    options: _Options,
) -> TensorRow:
    """The row of a whole interleaved tensor, or of one shard. Reads only the pages it shows or writes."""
    data_type = str(record.dataType)
    is_shard = location is not None
    row_shape = _row_shape(record, row_pages, is_shard, options.include_padding)
    start = row_pages.pages[0].address
    core = "" if is_shard else f"{_shard_location(regions[row_pages.pages[0].region], device).to_str('noc0')}:"
    row = TensorRow(
        location=location,
        tensor_id=int(record.tensorId),
        names=[],
        used_by=[],
        made_by=None,
        data_type=data_type,
        memory=_memory(record),
        shard=row_pages.shard,
        shape=[int(v) for v in (record.paddedShape if options.include_padding else record.logicalShape)],
        shard_shape=row_shape if is_shard else None,
        count=prod(row_shape) if row_shape is not None else None,
        values=None,
        addresses=[f"{core}{start:#x}"],
        file=None,
        address=start,
    )

    element_bytes = element_size(data_type)
    if element_bytes is None or row.count is None:
        # Not decodable: the raw pages, if files are written.
        if options.dump_dir is not None:
            row.file = _write_file(options.dump_dir, device, row, _read_pages(record, regions, row_pages.pages, device))
        return row

    # Every value is read only if it is shown or written; otherwise the pages that hold the first ones.
    show_all = options.all_values and row.count <= options.max_tensor_values
    complete = show_all or options.dump_dir is not None
    pages = row_pages.pages
    if not complete:
        pages = pages[: _preview_pages(record, row_pages, is_shard, row.count, element_bytes, options.include_padding)]
    reading = (regions, device, element_bytes, is_shard, options.include_padding)
    values, positions = _read_values(record, row_pages, pages, *reading)
    if len(values) < min(PREVIEW_VALUES, row.count) and len(pages) < len(row_pages.pages):
        pages = row_pages.pages  # padding took the first pages' room
        values, positions = _read_values(record, row_pages, pages, *reading)
    if complete and len(values) != row.count:
        raise ValueError(f"Decoded {len(values)} values; the shape holds {row.count}")
    shown = len(values) if show_all else min(PREVIEW_VALUES, len(values))
    # "..." marks the values cut off, as in dump_running_operations' core lists.
    more = ["..."] if shown < row.count else []
    row.values = values[:shown].tolist() + more
    row.addresses = _addresses(record, regions, pages, positions[:shown], device, is_shard) + more
    if options.dump_dir is not None and shown < row.count:
        row.file = _write_file(options.dump_dir, device, row, values.tobytes())
    return row


def _dump_tensor(
    device: Device,
    record,
    metal_device_id: int,
    locations: list[str],
    addresses: list[int],
    options: _Options,
    first_row_only: bool,
    warn: bool,
) -> list[TensorRow]:
    """
    The rows of one tensor on one device, which holds it. Of a sharded one, only those on `locations` and the shards
    that hold one of `addresses`, if given (in L1, an address is on every core). With `first_row_only`, only the
    row that holds the first page; with `warn`, a failure is only a warning.
    """
    wanted = {OnChipCoordinate.create(location, device) for location in locations}
    rows: list[TensorRow] = []
    for location, regions in _group_by_core(record, metal_device_id, device):
        if location is not None and wanted and location not in wanted:
            continue
        where = "" if location is None else f" on {location.to_user_str()}"
        try:
            below = None if location is not None else _interleaved_pages_needed(record, options)
            planned = _plan_pages(record, regions, below)
            row_pages = _row_pages(record, location is not None, planned, options.include_padding)
        except Exception as e:
            _log_failure(device, record, where, e, warn)
            continue
        for one in row_pages:
            if location is not None and addresses and not _pages_hold(record, regions, one.pages, addresses):
                continue
            if first_row_only and one.pages[0] != planned.get(0):
                continue
            try:
                rows.append(_row(record, location, one, regions, device, options))
            except TimeoutDeviceRegisterError:
                raise
            except Exception as e:
                _log_failure(device, record, where if one.shard is None else f"{where}, shard {one.shard}", e, warn)
    return rows


def _log_failure(device: Device, record, where: str, error: Exception, warn: bool) -> None:
    message = f"Failed to dump tensor {int(record.tensorId)}{where}: {escape(str(error))}"
    if warn:
        log_warning_device(device, message)
    else:
        log_check_device(device, False, message)


def _holds(record, region, start: int, end: int, address: int) -> bool:
    """Whether the memory from start to end, in a region, holds the address: with the bank offset, or as a kernel
    sees it (the buffer's address, the same in every bank; 0 for a per-core allocated tensor)."""
    part = int(region.address) - int(region.devicePage) * int(record.alignedPageSize)  # the tensor's part of the bank
    base = int(record.address)
    return start <= address < end or (base != 0 and base + start - part <= address < base + end - part)


def _pages_hold(record, regions: list, pages: list, addresses: list[int]) -> bool:
    """Whether the pages, of one core, hold one of the addresses."""
    size = int(record.alignedPageSize)
    return any(_holds(record, regions[p.region], p.address, p.address + size, a) for p in pages for a in addresses)


def holds_address(record, address: int, include_padding: bool) -> bool:
    """Whether the tensor's memory holds the address, on any of its banks or cores: with include_padding, also the part
    of a shard past the tensor's edge."""
    size = int(record.alignedPageSize)
    shard_pages = prod(int(v) for v in record.shardShapeInPages) if include_padding else 1  # 1 if not sharded
    regions = [*record.regions, *(region for chip in record.chipRegions for region in chip.regions)]
    for region in regions:
        start = int(region.address) - int(region.devicePage) * size
        pages = ceil((int(region.devicePage) + int(region.numPages)) / shard_pages) * shard_pages
        if _holds(record, region, start, start + pages * size, address):
            return True
    return False


def _parse_number(option: str, text: str, example: str) -> int:
    try:
        return int(text, 0)
    except ValueError:
        raise ValueError(f"{option} expects a number like {example}, got '{text}'") from None


def _op_label(op_id: int, name: str | None, trace_id: int | None) -> str:
    label = f"op {op_id} {escape(name or 'N/A')}"
    return label if trace_id is None else f"{label} (trace id: {trace_id})"


def _address_index(records: list) -> dict[int, list[tuple]]:
    """
    Start address, as a kernel gets it -> (tensor, chip, regions, on all cores) of each tensor that starts there: the
    buffer's address (chip None, no regions); or, per chip (None if all are the same), a per-core allocated tensor's
    start, the regions of its cores that start there, and whether those are all of its cores there.
    """
    index: dict[int, list[tuple]] = {}
    for record in records:
        if int(record.address) != 0:
            index.setdefault(int(record.address), []).append((record, None, [], True))
            continue
        aligned_page_size = int(record.alignedPageSize)
        per_chip: list[tuple[int | None, list]] = [(None, list(record.regions))] if len(record.regions) else []
        per_chip += [(int(chip.chipId), list(chip.regions)) for chip in record.chipRegions]
        for chip_id, regions in per_chip:
            by_start: dict[int, list] = {}
            for region in regions:
                if region.hasShardCore and not region.isDram:
                    start = int(region.address) - int(region.devicePage) * aligned_page_size
                    by_start.setdefault(start, []).append(region)
            for start, start_regions in by_start.items():
                index.setdefault(start, []).append((record, chip_id, start_regions, len(by_start) == 1))
    return index


def _meant_by_arg(
    candidates: list[tuple],
    chip: int | None,
    recorded: int | None,
    mesh_id: int | None,
    here: Callable[[list], bool],
) -> list:
    """
    The `candidates` (from _address_index) an arg means: on `chip` and `mesh_id` if given, among the first `recorded` (a
    newer one may be in a freed one's memory); per-core allocated, if it starts there on the kernel's core (`here`), else all.
    """
    on_core, everywhere = [], []
    for record, chip_id, regions, on_all_cores in candidates:
        if chip is not None and (chip not in record.chipIds or chip_id not in (None, chip)):
            continue
        if recorded is not None and int(record.recordNumber) >= recorded:
            continue  # made after the launch: the arg cannot mean it
        if mesh_id is not None and int(record.meshId) != mesh_id:
            continue  # another mesh, which may hand out the same addresses
        if not regions:
            on_core.append(record)  # the same address in every bank
            continue
        try:
            is_here = here(regions)
        except Exception:
            continue  # a core this device does not have
        if is_here:
            on_core.append(record)
        elif on_all_cores:
            everywhere.append(record)
    return on_core or everywhere


@triage_singleton
def _named_arg_cores(args, context: Context) -> dict[int, list]:
    """Op id -> every core (RiscLocation) that runs a kernel of it with named args, on every device: the operation
    provider keeps one core per kernel, and per-core args differ. Its core data is cached: no new reads."""
    dispatcher_data = get_dispatcher_data(args, context)
    cores: dict[int, list] = {}

    def add_if_named(risc_debug) -> None:
        if not dispatcher_data.risc_enabled(risc_debug.risc_location.risc_name):
            return
        try:
            data = dispatcher_data.get_cached_core_data(risc_debug.risc_location)
        except TimeoutDeviceRegisterError:
            raise
        except Exception:
            return  # the operation provider warned of it
        if data.kernel is None or not data.host_assigned_id or data.go_message == "DONE" and not args["--include-done"]:
            return
        kernel = data.kernel
        names = [
            *(arg.name for arg in kernel.compileTimeArgs),
            *kernel.runtimeArgs.names,
            *kernel.commonRuntimeArgs.names,
        ]
        if any(names):
            cores.setdefault(data.host_assigned_id, []).append(risc_debug.risc_location)

    get_run_checks(args, context).run_per_core_check(add_if_named, block_filter=BLOCK_TYPES_TO_CHECK)
    return cores


def _named_by_args(
    args,
    context: Context,
    risc_locations: list,
    index: dict[int, list[tuple]],
    tensors_recorded: int | None,
    mesh_id: int | None,
) -> list[tuple[str, int]]:
    """(arg name, tensor id) of each tensor that starts exactly at a named arg's value, in the kernel on each of
    `risc_locations`, as _meant_by_arg picks them. Not a range: an address does not tell L1 from DRAM."""
    try:
        kernel_args_provider = get_kernel_args_provider(args, context)
        id_mapping = get_metal_device_id_mapping(args, context)
    except Exception:
        return []
    session = get_triage_session()
    found = []
    for risc_location in risc_locations:
        location = risc_location.location
        device = location.device
        if session.is_device_broken(device) or not id_mapping.has_unique_id(device.unique_id):
            continue
        try:
            kernel_args = kernel_args_provider.get_cached_kernel_args(risc_location)
        except TimeoutDeviceRegisterError as e:
            log_warning_device(
                device, f"A read of kernel args timed out ({escape(str(e))}); it is skipped from now on."
            )
            for broken in [device, *(device.remote_devices if device.is_local else [])]:
                session.add_broken_device(broken)
            continue
        except Exception:
            continue  # best effort, like the rest of Used by
        metal_device_id = id_mapping.get_metal_device_id(device.unique_id)

        def here(regions: list) -> bool:
            return any(_shard_location(region, device) == location for region in regions)

        for arg_list in (kernel_args.compile_time_args, kernel_args.common_runtime_args, kernel_args.runtime_args):
            for arg in arg_list or []:
                if not arg.name:
                    continue
                meant = _meant_by_arg(index.get(int(arg.value), []), metal_device_id, tensors_recorded, mesh_id, here)
                found += [(str(arg.name), int(record.tensorId)) for record in meant]
    return found


def _op_uses(
    args, context: Context, records: list
) -> tuple[dict[int, list[str]], dict[int, str], dict[int, set], dict]:
    """Tensor id -> the running ops that use it (as an op tensor, or through a named kernel arg), the op that made it
    last, the running kernels' arg names that point at it, and the devices those ops run on (as Dev shows them). Empty
    if not known."""
    try:
        bundle = get_operation_provider(args, context)
    except Exception as e:
        log_warning(f"Cannot tell which operations use or made the tensors: {escape(str(e))}")
        return {}, {}, {}, {}
    index = _address_index(records)
    used_by: dict[int, list[str]] = {}
    arg_names: dict[int, set] = {}
    running_on: dict[int, set[str]] = {}
    for op_id, op in sorted(bundle.aggregations.items()):
        label = _op_label(op_id, op.operation_name, op.trace_id)
        launch = bundle.runtime_id_to_operation.lookup(op_id)
        op_ids = set()
        for tensor_id, is_output, position in launch.tensors if launch is not None else []:
            op_ids.add(tensor_id)
            running_on.setdefault(tensor_id, set()).update(op.device_labels)
            used_by.setdefault(tensor_id, []).append(f"{label}, {'output' if is_output else 'input'} {position}")
        recorded = launch.tensors_recorded if launch is not None else None
        program = next((p for p in _launched_programs(args, context) if int(p.runtimeId) == op_id), None)
        if recorded is None and program is not None:  # its entry is gone from the Inspector's last ones
            recorded = int(program.tensorsRecorded)
        mesh_id = int(program.meshId) if program is not None and int(program.meshId) >= 0 else None
        cores = _named_arg_cores(args, context).get(op_id, [])
        for arg_name, tensor_id in _named_by_args(args, context, cores, index, recorded, mesh_id):
            arg_names.setdefault(tensor_id, set()).add(arg_name)
            running_on.setdefault(tensor_id, set()).update(op.device_labels)
            if tensor_id in op_ids:
                continue  # listed as one of the op's tensors already, as a Metal 2.0 tensor:: arg is
            entry = f"{label}, arg {escape(arg_name)}"
            if entry not in used_by.setdefault(tensor_id, []):
                used_by[tensor_id].append(entry)

    # The op entries the Inspector keeps: the latest that wrote each tensor.
    made: dict[int, tuple[int, str]] = {}
    for runtime_id, info in sorted(bundle.runtime_id_to_operation.items()):
        for tensor_id, is_output, _ in info.tensors:
            if is_output:
                made[tensor_id] = (runtime_id, _op_label(runtime_id, info.name, info.trace_id))
    # A view shares the memory of the tensor it views, e.g. 14 = 13 reshaped, where an op returned 13: the newest op
    # that returned 13 or any view of it wrote them all.
    root = {int(r.tensorId): int(r.tensorId) if int(r.viewOf) == NOT_A_VIEW else int(r.viewOf) for r in records}
    newest: dict[int, tuple[int, str]] = {}
    for tensor_id, writer in made.items():
        mem = root.get(tensor_id, tensor_id)
        newest[mem] = max(writer, newest.get(mem, writer))
    made_by = {tensor_id: newest[r][1] for tensor_id, r in root.items() if r in newest}
    return used_by, made_by, arg_names, running_on


def _on_cores(core: tuple[int, int], cores: set, core_ranges: list) -> bool:
    if cores:
        return core in cores
    return any(sx <= core[0] <= ex and sy <= core[1] <= ey for (sx, sy), (ex, ey) in core_ranges)


@triage_singleton
def _launched_programs(args, context: Context) -> list:
    try:
        return list(get_inspector_data(args, context).getProgramNamedArgs().programs)
    except Exception as e:
        log_warning(f"Cannot get the named kernel args of the programs: {escape(str(e))}")
        return []


def _program_arg_names(args, context: Context, records: list, names: dict[int, set]) -> None:
    """Add to `names` the kernel args, of every program ttnn launched, that point at each tensor, as _meant_by_arg picks
    them, as of each program's last launch."""
    index = _address_index(records)
    for program in _launched_programs(args, context):
        recorded = int(program.tensorsRecorded)
        mesh_id = int(program.meshId) if int(program.meshId) >= 0 else None
        for kernel in program.kernels:
            core_ranges = [((int(r.start.x), int(r.start.y)), (int(r.end.x), int(r.end.y))) for r in kernel.coreRanges]
            for arg in kernel.args:
                candidates = index.get(int(arg.value))
                if not candidates:
                    continue
                cores = {(int(core.x), int(core.y)) for core in arg.cores}

                def here(regions: list) -> bool:
                    shard_cores = [(int(r.shardCore.x), int(r.shardCore.y)) for r in regions if r.hasShardCore]
                    return any(_on_cores(core, cores, core_ranges) for core in shard_cores)

                for record in _meant_by_arg(candidates, None, recorded, mesh_id, here):
                    names.setdefault(int(record.tensorId), set()).add(str(arg.name))


def _tensors_named(names: dict[int, set[str]], wanted_names: list[str]) -> set[int]:
    """The tensors that the names --arg-name asks for point at; warns of a name that points at none."""
    found: set[int] = set()
    for wanted in wanted_names:
        # The name, or one that starts with it up to a dot or a bracket.
        prefixes = (f"{wanted}.", f"{wanted}[")
        matches = {
            tensor_id
            for tensor_id, tensor_names in names.items()
            if any(name == wanted or name.startswith(prefixes) for name in tensor_names)
        }
        if not matches:
            log_warning(
                f"No device tensor is named {escape(wanted)}: no kernel arg of that name points at a tensor that "
                "still exists."
            )
        found |= matches
    return found


def run(args, context: Context):
    dump_dir: str | None = args["--tensor-dump-directory"] or None
    locations: list[str] = args["--loc"] or []
    tensor_ids = {_parse_number("--tensor-id", tensor_id, "1201") for tensor_id in args["--tensor-id"] or []}
    addresses = [_parse_number("--address", address, "0x16dfc0") for address in args["--address"] or []]

    wanted_names: list[str] = args["--arg-name"] or []
    dump_all = bool(args["--all-tensors"])
    include_padding = bool(args["--include-padding"])

    # Without --tensor-id, --address, --arg-name or --all-tensors: the running ops' tensors, which are found first,
    # as are the names --arg-name asks for. Otherwise the ops are looked at only after the tensors asked for are read,
    # since a timeout there could keep them from being read.
    by_ops = not tensor_ids and not addresses and not wanted_names and not dump_all
    records = list(get_inspector_data(args, context).getTensors().tensors)
    ops_first = by_ops or bool(wanted_names)
    used_by, made_by, names, running_on = _op_uses(args, context, records) if ops_first else ({}, {}, {}, {})
    if by_ops and not used_by:
        return None  # nothing to look up
    if ops_first:
        _program_arg_names(args, context, records, names)
    by_name = _tensors_named(names, wanted_names)
    # Each tensor to dump, the addresses that picked it ([] for all of its rows), and whether a failure is only a warning:
    # for one not asked for, which also gets one row with --all-tensors.
    selected: list[tuple] = []
    for record in records:
        tensor_id = int(record.tensorId)
        if tensor_id in tensor_ids or tensor_id in by_name:
            selected.append((record, [], False))
        elif held := [address for address in addresses if holds_address(record, address, include_padding)]:
            selected.append((record, held, False))
        elif dump_all or by_ops and tensor_id in used_by:
            selected.append((record, [], True))
    if missing := sorted(tensor_ids.difference(int(record.tensorId) for record, _, _ in selected)):
        log_warning(
            f"No device tensor with id {', '.join(map(str, missing))}: it is freed, or on the host, or the id is "
            "one ttnn gave it after it made it."
        )
    if unheld := [hex(a) for a in addresses if not any(a in held for _, held, _ in selected)]:
        log_warning(f"No device tensor holds address {', '.join(unheld)}.")
    if not selected:
        return None
    if dump_dir is not None:
        try:
            os.makedirs(dump_dir, exist_ok=True)
        except OSError as e:
            log_warning(
                f"Cannot write to --tensor-dump-directory={escape(dump_dir)}: {escape(str(e))}. No files are written."
            )
            dump_dir = None
    options = _Options(dump_dir, int(args["--max-tensor-values"]), bool(args["--all-values"]), include_padding)

    run_checks = get_run_checks(args, context)
    id_mapping = get_metal_device_id_mapping(args, context)
    results: list = []
    for record, held, warn in selected:
        first_row_only = dump_all and warn and not locations
        tried: list[Device] = []  # devices that hold this tensor, tried before

        def dump(device: Device) -> list[TensorRow]:
            if by_ops:  # only the devices the op runs on, labeled as Dev shows them
                if not {str(device.id), hex(device.unique_id)} & running_on.get(int(record.tensorId), set()):
                    return []
            elif first_row_only and tried:  # only the first device that holds it, even if it fails there
                return []
            if not id_mapping.has_unique_id(device.unique_id):
                return []
            metal_device_id = id_mapping.get_metal_device_id(device.unique_id)
            if metal_device_id not in record.chipIds:
                return []
            tried.append(device)
            return _dump_tensor(device, record, metal_device_id, locations, held, options, first_row_only, warn)

        # One check per tensor: a read that breaks a device keeps the rows of the tensors read before it.
        results += run_checks.run_per_device_check(dump) or []
    if not ops_first:
        used_by, made_by, names, _ = _op_uses(args, context, records)
        _program_arg_names(args, context, records, names)
    for result in results:
        result.result.names = [escape(name) for name in sorted(names.get(result.result.tensor_id, set()))]
        result.result.used_by = list(used_by.get(result.result.tensor_id, []))
        result.result.made_by = made_by.get(result.result.tensor_id)
    # By device, then tensor, as one check over all tensors would give.
    device_order = {device.id: i for i, device in enumerate(run_checks.devices)}
    results.sort(key=lambda result: device_order.get(result.device_description.device.id, len(device_order)))
    return results or None


if __name__ == "__main__":
    run_script()
