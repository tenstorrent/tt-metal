#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    dump_tensors [--tensor-id=<id>]... [--address=<address>]... [--arg-name=<name>]... [--all-tensors] [--tensor-dump-directory=<dir>] [--max-tensor-values=<count>]

Options:
    --tensor-id=<id>                Dump the tensor with this id, as Op Params shows it. Repeatable.
    --address=<address>             Dump the tensors whose memory holds this address, e.g. one seen in a
                                    kernel's arguments; of a sharded one, the shards on cores that hold it.
                                    Repeatable.
    --arg-name=<name>               Dump the tensors a kernel arg with this name points at, as Name shows
                                    them, e.g. cache.metadata_addr. A name up to a dot or a bracket, e.g.
                                    cache, takes all of the args it starts. Repeatable.
    --all-tensors                   Dump every device tensor the Inspector holds, one row each.
    --tensor-dump-directory=<dir>   Write rows with more values than the table takes, and the raw pages of
                                    types that are not decoded, to files in this directory.
    --max-tensor-values=<count>     Rows with more values than this do not get All Values. [default: 1024]

Description:
    Values of device tensors, read from device memory. The Inspector records every device tensor ttnn
    creates, while its memory is allocated. Without a filter, the running operations' tensors are dumped:
    those in their Op Params and those their kernels get through a named arg, one row each (the first
    device and, for a sharded tensor, the shard with its first values; with --loc, every row on those
    cores). --all-tensors dumps every tensor in the same way. --tensor-id and --arg-name give all of a
    tensor's rows, --address the rows that hold the address.

    Used by is the running operation and the tensor's role in it, e.g. "op 58 MatmulDeviceOperation,
    input 1", or the kernel arg that holds its address. Name is the kernel args, of any program ttnn
    launched that still exists, whose value is where the tensor starts, if the tensor was made before the
    program's last launch. A name can be a coincidence: an arg that holds a size, or an L1 address equal
    to a DRAM tensor's. Made by is the newest operation, among the last 8192 the Inspector holds, that
    returned the tensor, or the tensor it is a view of (a reshape of an op's result is a view of it); a
    tensor written from the host has none. Id is the id ttnn gave the tensor when it made it, as Op
    Params shows it; a new id it gets later is not used.

    An interleaved tensor is one row per device, without padding; a sharded one, a row per device and
    shard, with the padding in its pages. Loc is the shard's core (in DRAM, its bank's endpoint for NOC0)
    and Shard its number on that core. Address is the row's first page, with its DRAM bank's offset.
    Values shows the first values; with -v, All Values shows every value, up to --max-tensor-values.
    With --tensor-dump-directory, larger rows go to files (the values only, little-endian, for
    numpy.fromfile), as do the raw pages of types that are not decoded (block float, FP8, MX). BFLOAT16
    is shown and written as float32. DRAM is read through each bank's endpoint for the NOC in use
    (--noc-id). A tensor that cannot be read fails its check; without a filter, or for the tensors that
    the --all-tensors option adds, it is only a warning.

Owner:
    fmarkovicTT
"""

from dataclasses import dataclass
from math import ceil, prod
import os
from typing import NamedTuple

from rich.markup import escape

from inspector_data import run as get_inspector_data
from metal_device_id_mapping import run as get_metal_device_id_mapping, MetalDeviceIdMapping
from kernel_args_provider import run as get_kernel_args_provider
from operation_provider import run as get_operation_provider
from run_checks import run as get_run_checks
from tensor_decoder import (
    box_positions,
    decode_values,
    element_size,
    encode_values,
    remove_padding,
    shard_box,
    untilize,
    untranspose_tiles,
)
from triage import (
    ScriptConfig,
    ScriptPriority,
    collection_serializer,
    hex_serializer,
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
    shard: int | None = triage_field("Shard")
    address: int = triage_field("Address", hex_serializer)
    data_type: str = triage_field("Type")
    shape: list[int] | None = triage_field("Shape")
    count: int | None = triage_field("Count")
    values: list | None = triage_field("Values", values_serializer)
    file: str | None = triage_field("File", text_serializer)
    padded: bool | None = triage_field("Padded", verbose=1)
    layout: str = triage_field("Layout", verbose=1)
    buffer: str = triage_field("Buffer", verbose=1)
    memory: str = triage_field("Memory", verbose=1)
    num_bytes: int = triage_field("Bytes", verbose=1)
    all_values: list | None = triage_field("All Values", values_serializer, verbose=1)


def _regions_on_device(record, metal_device_id: int) -> list:
    """Regions of one device: its own entry if there is one, else the shared list."""
    for chip in record.chipRegions:
        if chip.chipId == metal_device_id:
            return list(chip.regions)
    return list(record.regions)


class _Page(NamedTuple):
    """Where one page of a tensor is."""

    region: int
    in_region: int  # its position in the region
    slot: int  # its position among its core's pages
    address: int


class _RowPages(NamedTuple):
    """The pages of one row: a whole interleaved tensor, or one shard."""

    shard: int | None  # the shard's number on its core
    pages: list[_Page]  # row-major
    box: list[int] | None  # the shard's extent in pages; None if interleaved or not known


def _group_by_core(regions: list, device: Device) -> list[tuple[OnChipCoordinate | None, list]]:
    """One group per core of a sharded tensor, with the core's location, or a single group (None) if interleaved."""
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
            pages[start + i * stride] = _Page(r, i, int(region.devicePage) + i, address)
    return pages


def _interleaved_pages_needed(record, max_tensor_values: int, complete: bool) -> int | None:
    """How many first pages of an interleaved tensor a row reads: None for all of them."""
    element_bytes = element_size(str(record.dataType))
    if complete:
        return None
    if element_bytes is None:
        return 1  # nothing is decoded: only where it starts is shown
    count = prod(int(v) for v in record.logicalShape)
    if count <= max_tensor_values:
        return None
    if _in_first_tile(record, False, count):
        return 1
    return _preview_pages(record, _RowPages(None, [], None), False, count, element_bytes)


def _row_pages(record, is_shard: bool, pages: dict[int, _Page]) -> list[_RowPages]:
    """The rows of a core's pages: one per shard, or one for an interleaved tensor."""
    shard_shape = [int(v) for v in record.shardShapeInPages]
    if not is_shard or not shard_shape:
        # An interleaved tensor, or shards whose shape is not known: the pages in tensor order.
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
            raise ValueError(f"Shard {shard} does not hold its pages in a box at its start")
        rows.append(_RowPages(shard, [held[position] for position in positions], box))
    return rows


def _location(region, device: Device, noc: NocId) -> tuple[OnChipCoordinate, NocId]:
    """Where to read a region, and over which NOC. DRAM endpoints are in NOC0 coordinates, worker cores logical."""
    if not region.isDram:
        return OnChipCoordinate(int(region.coreX), int(region.coreY), "logical", device, "tensix"), noc
    # A bank has an endpoint per NOC; on Blackhole a NOC must not use the other's (SYS-1419).
    if noc == NocId.NOC1:
        return OnChipCoordinate(int(region.noc1CoreX), int(region.noc1CoreY), "noc0", device, "dram"), NocId.NOC1
    return OnChipCoordinate(int(region.coreX), int(region.coreY), "noc0", device, "dram"), NocId.NOC0


def _read_pages(record, regions: list, pages: list[_Page], device: Device, noc: NocId) -> bytes:
    """Read pages and join them in their order. A region is read in one call, from its first to its last page wanted."""
    page_size = int(record.pageSize)
    aligned_page_size = int(record.alignedPageSize)
    wanted: dict[int, list[int]] = {}
    for page in pages:
        wanted.setdefault(page.region, []).append(page.in_region)
    read: dict[tuple[int, int], bytes] = {}
    for r, indices in wanted.items():
        first, last = min(indices), max(indices)
        location, read_noc = _location(regions[r], device, noc)
        # The last page's alignment padding may be outside the buffer.
        num_bytes = (last - first) * aligned_page_size + page_size
        address = int(regions[r].address) + first * aligned_page_size
        region_bytes = read_from_device(location, address, num_bytes=num_bytes, noc_id=read_noc)
        for index in indices:
            offset = (index - first) * aligned_page_size
            read[(r, index)] = region_bytes[offset : offset + page_size]
    return b"".join(read[(page.region, page.in_region)] for page in pages)


def _row_shape(record, row: _RowPages, is_shard: bool, element_bytes: int | None) -> tuple[list[int] | None, bool]:
    """The shape of a row's values, and whether it may include padding. None if not known."""
    if not is_shard:
        return [int(v) for v in record.logicalShape], False
    # All dimensions but the last fold into rows, as tt-metal folds tensors to 2D; unknown shards are stacked.
    page_rows, page_columns = (prod(row.box[:-1]), row.box[-1]) if row.box else (len(row.pages), 1)
    if record.layout == "TILE":
        tile_height, tile_width = (int(v) for v in record.tileShape)
        return [page_rows * tile_height, page_columns * tile_width], True
    if element_bytes is None:
        return None, True
    return [page_rows, page_columns * (int(record.pageSize) // element_bytes)], True  # a page is one row segment


def _in_first_tile(record, is_shard: bool, count: int) -> bool:
    """Whether a row's first PREVIEW_VALUES values are the start of its first tile's first row."""
    if record.layout != "TILE":
        return False
    logical = [int(v) for v in record.logicalShape]
    # A tile is at least 16 values wide; a shard's rows are whole tiles wide.
    return is_shard or (logical[-1] if logical else 1) >= min(PREVIEW_VALUES, count)


def _preview_pages(record, row: _RowPages, is_shard: bool, count: int, element_bytes: int) -> int:
    """How many of a row's first pages hold its first PREVIEW_VALUES values, when not just the first tile."""
    wanted = min(PREVIEW_VALUES, count)
    if wanted == 0:
        return 0
    is_tile = record.layout == "TILE"
    if is_shard:
        page_columns = row.box[-1] if row.box else 1
        row_values = page_columns * (int(record.pageSize) // element_bytes)
        return ceil(wanted / row_values) * page_columns
    # Interleaved: the physical row that holds the last value wanted.
    logical = [int(v) for v in record.logicalShape]
    padded = [int(v) for v in record.paddedShape]
    height, width = (logical[-2] if len(logical) >= 2 else 1), (logical[-1] if logical else 1)
    padded_height = padded[-2] if len(padded) >= 2 else 1
    matrix, rest = divmod(wanted - 1, height * width)
    physical_row = matrix * padded_height + rest // width
    if not is_tile:
        return physical_row + 1  # a page is one row
    tile_height, tile_width = (int(v) for v in record.tileShape)
    return (physical_row // tile_height + 1) * (int(record.physicalShape[1]) // tile_width)


def _to_row_major(
    record, data: bytes, element_bytes: int, is_shard: bool, box: list[int] | None, complete: bool
) -> bytes:
    """
    Row-major bytes of a row's pages.

    A shard's pages are row-major over box, its extent in pages; without a box they are stacked. Pages that are not
    complete are the first of the row, in whole rows of pages.
    """
    tile_shape = (int(record.tileShape[0]), int(record.tileShape[1]))
    face_shape = (int(record.faceShape[0]), int(record.faceShape[1]))
    physical_height, physical_width = (int(v) for v in record.physicalShape)
    is_tile = record.layout == "TILE"
    if is_tile and (record.transposeWithinFace or record.transposeOfFaces):
        transposed = (bool(record.transposeWithinFace), bool(record.transposeOfFaces))
        data = untranspose_tiles(data, element_bytes, tile_shape, face_shape, *transposed)
    if is_shard:
        return untilize(data, element_bytes, box[-1] if box else 1, tile_shape, face_shape) if is_tile else data
    if is_tile:
        data = untilize(data, element_bytes, physical_width // tile_shape[1], tile_shape, face_shape)
    if complete and len(data) != physical_height * physical_width * element_bytes:
        raise ValueError(f"Read {len(data)} bytes of a tensor that is {physical_height} x {physical_width} on device")
    padded_shape = [int(v) for v in record.paddedShape]
    logical_shape = [int(v) for v in record.logicalShape]
    return remove_padding(data, element_bytes, physical_width, padded_shape, logical_shape)


def _first_tile(record, data: bytes, element_bytes: int) -> bytes:
    """Row-major bytes of one tile."""
    tile_shape = (int(record.tileShape[0]), int(record.tileShape[1]))
    face_shape = (int(record.faceShape[0]), int(record.faceShape[1]))
    if record.transposeWithinFace or record.transposeOfFaces:
        transposed = (bool(record.transposeWithinFace), bool(record.transposeOfFaces))
        data = untranspose_tiles(data, element_bytes, tile_shape, face_shape, *transposed)
    return untilize(data, element_bytes, 1, tile_shape, face_shape)


def _file_path(
    dump_dir: str, record, device: Device, location: OnChipCoordinate | None, shard: int | None, address: int
) -> str:
    core_part = "" if location is None else f"_core{location.to_str('logical').replace(',', '-')}"
    shard_part = "" if shard is None else f"_shard{shard}"
    path = os.path.join(dump_dir, f"tensor{record.tensorId}_{address:#x}_dev{device.id}{core_part}{shard_part}.bin")
    return utils.safe_path(path) or path


def _write_file(device: Device, path: str, data: bytes) -> str | None:
    """Write data to path and return it; on failure warn and return None, so the row is kept."""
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
    noc: NocId,
    dump_dir: str | None,
    max_tensor_values: int,
) -> TensorRow:
    """The row of a whole interleaved tensor, or of one shard. Reads only the pages it shows or writes."""
    data_type = str(record.dataType)
    element_bytes = element_size(data_type)
    is_shard = location is not None
    shape, padded = _row_shape(record, row_pages, is_shard, element_bytes)
    row = TensorRow(
        location=location,
        tensor_id=int(record.tensorId),
        names=[],
        used_by=[],
        made_by=None,
        shard=row_pages.shard,
        address=row_pages.pages[0].address,
        data_type=data_type,
        shape=shape,
        count=prod(shape) if shape is not None else None,
        values=None,
        file=None,
        padded=padded,
        layout=str(record.layout),
        buffer=str(record.bufferType),
        memory=str(record.memoryLayout),
        # An interleaved row may have only the pages it reads planned: it holds all of them.
        num_bytes=(len(row_pages.pages) if is_shard else int(record.numPages)) * int(record.pageSize),
        all_values=None,
    )
    path = None if dump_dir is None else _file_path(dump_dir, record, device, location, row_pages.shard, row.address)

    if element_bytes is None or row.count is None:
        # Not decodable: the raw pages, if files are written.
        if path is not None:
            row.file = _write_file(device, path, _read_pages(record, regions, row_pages.pages, device, noc))
        return row

    # Every value is read only if it is shown or written; otherwise the pages that hold the first ones.
    complete = path is not None or row.count <= max_tensor_values
    if not complete and _in_first_tile(record, is_shard, row.count):
        tile = _first_tile(record, _read_pages(record, regions, row_pages.pages[:1], device, noc), element_bytes)
        values = decode_values(tile[: min(PREVIEW_VALUES, row.count) * element_bytes], data_type)
    else:
        pages = row_pages.pages
        if not complete:
            pages = pages[: _preview_pages(record, row_pages, is_shard, row.count, element_bytes)]
        data = _read_pages(record, regions, pages, device, noc)
        row_major = _to_row_major(record, data, element_bytes, is_shard, row_pages.box, complete)
        values = decode_values(row_major, data_type)
    if complete and len(values) != row.count:
        raise ValueError(f"Decoded {len(values)} values; the shape holds {row.count}")
    # "..." marks the values cut off, as in dump_running_operations' core lists.
    row.values = values[:PREVIEW_VALUES].tolist() + (["..."] if row.count > PREVIEW_VALUES else [])
    if row.count <= max_tensor_values:
        row.all_values = values.tolist()
    elif path is not None:
        row.file = _write_file(device, path, encode_values(values))
    return row


def _dump_tensor(
    device: Device,
    record,
    id_mapping: MetalDeviceIdMapping,
    noc: NocId,
    locations: list[str],
    addresses: list[int],
    dump_dir: str | None,
    max_tensor_values: int,
    first_row_only: bool = False,
    warn: bool = False,
) -> list[TensorRow]:
    """
    The rows of one tensor on one device. Of a sharded one, only those on `locations` if any are given, and only
    the shards that hold one of `addresses` if any are given: in L1, an address is on every core. With
    `first_row_only`, only the row that holds the tensor's first page. A failure is a warning with `warn`, else it
    fails the check.
    """
    if not id_mapping.has_unique_id(device.unique_id):
        return []
    metal_device_id = id_mapping.get_metal_device_id(device.unique_id)
    if metal_device_id not in record.chipIds:
        return []
    wanted = {OnChipCoordinate.create(location, device) for location in locations}
    rows: list[TensorRow] = []
    for location, regions in _group_by_core(_regions_on_device(record, metal_device_id), device):
        if location is not None and wanted and location not in wanted:
            continue
        where = "" if location is None else f" on {location.to_user_str()}"
        try:
            # Of an interleaved tensor, only the pages the row reads.
            below = (
                None if location is not None else _interleaved_pages_needed(record, max_tensor_values, bool(dump_dir))
            )
            planned = _plan_pages(record, regions, below)
            row_pages = _row_pages(record, location is not None, planned)
        except Exception as e:
            _log_failure(device, record, where, e, warn)
            continue
        for one in row_pages:
            if location is not None and addresses and not _pages_hold(record, regions, one.pages, addresses):
                continue
            if first_row_only and one.pages[0] != planned.get(0):
                continue
            try:
                rows.append(_row(record, location, one, regions, device, noc, dump_dir, max_tensor_values))
            except Exception as e:
                _log_failure(device, record, where if one.shard is None else f"{where}, shard {one.shard}", e, warn)
    return rows


def _log_failure(device: Device, record, where: str, error: Exception, warn: bool = False) -> None:
    message = f"Failed to dump tensor {int(record.tensorId)}{where}: {escape(str(error))}"
    if warn:
        log_warning_device(device, message)
    else:
        log_check_device(device, False, message)


def _regions(record) -> list:
    """The regions of every device."""
    return [*record.regions, *(region for chip in record.chipRegions for region in chip.regions)]


def _region_holds(record, region, address: int) -> bool:
    """Whether the memory from the start of the region's bank or core part of the tensor to the region's end holds
    the address: with the bank offset, or as a kernel sees it (the buffer's address, the same in every bank)."""
    aligned_page_size = int(record.alignedPageSize)
    start = int(region.address) - int(region.devicePage) * aligned_page_size
    end = int(region.address) + int(region.numPages) * aligned_page_size
    base = int(record.address)  # 0 for a per-core allocated tensor, whose regions hold each core's own address
    return start <= address < end or (base != 0 and base <= address < base + end - start)


def _pages_hold(record, regions: list, pages: list, addresses: list[int]) -> bool:
    """Whether the pages, of one core, hold one of the addresses, with their bank offset or as a kernel sees them."""
    aligned_page_size = int(record.alignedPageSize)
    base = int(record.address)  # 0 for a per-core allocated tensor
    for page in pages:
        region = regions[page.region]
        # The page's offset from the start of the tensor's part of its bank or core.
        offset = page.address - (int(region.address) - int(region.devicePage) * aligned_page_size)
        for address in addresses:
            if page.address <= address < page.address + aligned_page_size:
                return True
            if base != 0 and base + offset <= address < base + offset + aligned_page_size:
                return True
    return False


def holds_address(record, address: int) -> bool:
    """Whether the tensor's memory holds the address, on any of its banks or cores."""
    return any(_region_holds(record, region, address) for region in _regions(record))


def _parse_number(option: str, text: str, example: str) -> int:
    try:
        return int(text, 0)
    except ValueError:
        raise ValueError(f"{option} expects a number like {example}, got '{text}'") from None


@triage_singleton
def _tensor_records(args, context: Context) -> list:
    """The Inspector's tensors, fetched once per run: it finds every tensor's pages for each request."""
    return list(get_inspector_data(args, context).getTensors().tensors)


def _op_label(op_id: int, name: str | None, trace_id: int | None) -> str:
    label = f"op {op_id} {escape(name or 'N/A')}"
    return label if trace_id is None else f"{label} (trace id: {trace_id})"


def _address_index(records: list) -> dict[int, list[tuple]]:
    """
    Start address -> (tensor, chip, regions, on all cores) of each tensor that starts there, as a kernel gets it: the
    buffer's address, the same in every bank (chip None, regions empty); or, for a per-core allocated tensor, its start
    on each chip (chip None if every chip has the same), with the regions of the cores it starts there on, and
    whether those are all of its cores on that chip.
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


def _named_by_args(
    args,
    context: Context,
    op,
    index: dict[int, list[tuple]],
    timed_out: set,
    tensor_id_counter: int | None,
    mesh_id: int | None,
) -> list[tuple[str, int]]:
    """
    (arg name, tensor id) for each tensor that starts exactly at a named arg's value, in a kernel of the op. Not a
    range: an address does not tell L1 from DRAM. A per-core allocated tensor counts if it starts there on the
    kernel's core, or else on all of its cores. Only tensors older than `tensor_id_counter` (a newer one may sit in
    a freed one's memory) and on `mesh_id` count. `timed_out` holds the devices not to read any more.
    """
    try:
        kernel_args_provider = get_kernel_args_provider(args, context)
        id_mapping = get_metal_device_id_mapping(args, context)
    except Exception:
        return []
    session = get_triage_session()
    found = []
    for kernel in op.kernels.values():
        location = kernel.risc_location.location
        device = location.device
        if device in timed_out or session.is_device_broken(device) or not id_mapping.has_unique_id(device.unique_id):
            continue
        try:
            kernel_args = kernel_args_provider.get_cached_kernel_args(kernel.risc_location)
        except TimeoutDeviceRegisterError as e:
            log_warning_device(device, f"A read of kernel args timed out ({escape(str(e))}); no more are read from it.")
            timed_out.update([device, *(device.remote_devices if device.is_local else [])])
            continue
        except Exception:
            continue  # best effort, like the rest of Used by
        metal_device_id = id_mapping.get_metal_device_id(device.unique_id)
        for arg_list in (kernel_args.compile_time_args, kernel_args.common_runtime_args, kernel_args.runtime_args):
            for arg in arg_list or []:
                if not arg.name:
                    continue
                on_core, everywhere = [], []
                for record, chip_id, regions, on_all_cores in index.get(int(arg.value), []):
                    if metal_device_id not in record.chipIds or chip_id not in (None, metal_device_id):
                        continue
                    if tensor_id_counter is not None and int(record.tensorId) >= tensor_id_counter:
                        continue  # made after the launch: the arg cannot mean it
                    if mesh_id is not None and int(record.meshId) != mesh_id:
                        continue  # another mesh, which may hand out the same addresses
                    if not regions:
                        on_core.append(record)  # the same address in every bank
                        continue
                    try:
                        here = any(_shard_location(region, device) == location for region in regions)
                    except Exception:
                        continue  # a core this device does not have
                    if here:
                        on_core.append(record)
                    elif on_all_cores:
                        everywhere.append(record)
                for record in on_core or everywhere:
                    found.append((str(arg.name), int(record.tensorId)))
    return found


def _op_uses(args, context: Context, records: list) -> tuple[dict[int, list[str]], dict[int, str], dict[int, set]]:
    """
    Tensor id -> the running operations that use it: as one of their tensors, or through a named kernel arg. Tensor
    id -> the operation that made it last. And tensor id -> the names of the running operations' kernel args that
    point at it. Empty if not known.
    """
    try:
        bundle = get_operation_provider(args, context)
    except Exception as e:
        log_warning(f"Cannot tell which operations use or made the tensors: {escape(str(e))}")
        return {}, {}, {}
    index = _address_index(records)
    timed_out: set = set()  # devices not to read kernel args from any more
    used_by: dict[int, list[str]] = {}
    arg_names: dict[int, set] = {}
    for op_id, op in sorted(bundle.aggregations.items()):
        label = _op_label(op_id, op.operation_name, op.trace_id)
        op_ids = set()
        for tensor_id, is_output, position in op.operation_tensors:
            op_ids.add(tensor_id)
            role = f"{'output' if is_output else 'input'} {position}"
            used_by.setdefault(tensor_id, []).append(f"{label}, {role}")
        launch = bundle.runtime_id_to_operation.lookup(op_id)
        counter = launch.tensor_id_counter if launch is not None else None
        program = next((p for p in _launched_programs(args, context) if int(p.runtimeId) == op_id), None)
        if counter is None and program is not None:  # its entry is gone from the Inspector's last ones
            counter = int(program.tensorIdCounter)
        mesh_id = int(program.meshId) if program is not None and int(program.meshId) >= 0 else None
        for arg_name, tensor_id in _named_by_args(args, context, op, index, timed_out, counter, mesh_id):
            arg_names.setdefault(tensor_id, set()).add(arg_name)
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
    # that returned either one wrote it.
    made_by: dict[int, str] = {}
    for record in records:
        tensor_id = int(record.tensorId)
        view_of = int(record.viewOf)
        ops = [made[i] for i in (tensor_id, view_of) if i in made and i != NOT_A_VIEW]
        if ops:
            made_by[tensor_id] = max(ops)[1]
    return used_by, made_by, arg_names


def _on_cores(core: tuple[int, int], cores: set, core_ranges: list) -> bool:
    """Whether a logical core is one of `cores`, or, if there are none, in one of `core_ranges`."""
    if cores:
        return core in cores
    return any(sx <= core[0] <= ex and sy <= core[1] <= ey for (sx, sy), (ex, ey) in core_ranges)


@triage_singleton
def _launched_programs(args, context: Context) -> list:
    """The programs ttnn launched, with their named kernel args, as getProgramNamedArgs gives them."""
    try:
        return list(get_inspector_data(args, context).getProgramNamedArgs().programs)
    except Exception as e:
        log_warning(f"Cannot get the named kernel args of the programs: {escape(str(e))}")
        return []


def _program_arg_names(args, context: Context, records: list) -> dict[int, set]:
    """
    Tensor id -> the names of the kernel args, of every program ttnn launched, that point at it: by the same rules as
    _named_by_args, as of each program's last launch.
    """
    index = _address_index(records)
    names: dict[int, set] = {}
    for program in _launched_programs(args, context):
        mesh_id = int(program.meshId)
        for kernel in program.kernels:
            core_ranges = [((int(r.start.x), int(r.start.y)), (int(r.end.x), int(r.end.y))) for r in kernel.coreRanges]
            for arg in kernel.args:
                candidates = index.get(int(arg.value))
                if not candidates:
                    continue
                counter = int(program.tensorIdCounter)
                cores = {(int(core.x), int(core.y)) for core in arg.cores}
                on_core, everywhere = [], []
                for record, _, regions, on_all_cores in candidates:
                    if int(record.tensorId) >= counter:
                        continue  # made after the launch: the arg cannot mean it
                    if mesh_id >= 0 and int(record.meshId) != mesh_id:
                        continue  # another mesh, which may hand out the same addresses
                    if not regions:
                        on_core.append(record)  # the same address in every bank
                    elif any(
                        _on_cores((int(r.shardCore.x), int(r.shardCore.y)), cores, core_ranges)
                        for r in regions
                        if r.hasShardCore
                    ):
                        on_core.append(record)
                    elif on_all_cores:
                        everywhere.append(record)
                for record in on_core or everywhere:
                    names.setdefault(int(record.tensorId), set()).add(str(arg.name))
    return names


def _tensor_names(*sources: dict[int, set]) -> dict[int, set[str]]:
    """Tensor id -> the names of the args that point at it, from all of the sources."""
    names: dict[int, set[str]] = {}
    for source in sources:
        for tensor_id, tensor_names in source.items():
            names.setdefault(tensor_id, set()).update(tensor_names)
    return names


def _name_column(names: set[str]) -> list[str]:
    """The names to show, sorted."""
    return [escape(name) for name in sorted(names)]


def _matches_arg_name(name: str, wanted: str) -> bool:
    """Whether an arg name is `wanted`, or starts with it up to a dot or a bracket."""
    return name == wanted or name.startswith((f"{wanted}.", f"{wanted}["))


def _tensors_named(names: dict[int, set[str]], wanted_names: list[str]) -> set[int]:
    """The tensors that the names --arg-name asks for point at; warns of a name that points at none."""
    found: set[int] = set()
    for wanted in wanted_names:
        matches = {
            tensor_id
            for tensor_id, tensor_names in names.items()
            if any(_matches_arg_name(name, wanted) for name in tensor_names)
        }
        if not matches:
            log_warning(
                f"No device tensor is named {escape(wanted)}: no kernel arg of that name points at a tensor that "
                "still exists."
            )
        found |= matches
    return found


def first_values(args, context: Context, tensor_ids: set[int]) -> dict[int, list]:
    """
    The first values of each of the tensors, as Values shows them, from the first device that holds it and can be
    read: the tensor's own for an interleaved one, its first shard's for a sharded one. A tensor that cannot be read,
    or whose type is not decoded, is left out.
    """
    if not tensor_ids:
        return {}
    records = [
        record
        for record in _tensor_records(args, context)
        if int(record.tensorId) in tensor_ids and element_size(str(record.dataType)) is not None
    ]
    if not records:
        return {}
    run_checks = get_run_checks(args, context)
    id_mapping = get_metal_device_id_mapping(args, context)
    session = get_triage_session()
    timed_out: set = set()  # devices not to read any more
    result: dict[int, list] = {}
    for device in run_checks.devices:
        if device in timed_out or session.is_device_broken(device) or not id_mapping.has_unique_id(device.unique_id):
            continue
        metal_device_id = id_mapping.get_metal_device_id(device.unique_id)
        for record in records:
            tensor_id = int(record.tensorId)
            if tensor_id in result or metal_device_id not in record.chipIds:
                continue
            try:
                values = _first_values(record, device, metal_device_id, context.noc_id)
            except TimeoutDeviceRegisterError as e:
                # No more reads on it, or on the devices reached through it, but it is not marked broken: these
                # values are extra, and the scripts that read the cores decide.
                log_warning_device(
                    device, f"A read of tensor values timed out ({escape(str(e))}); no more are read from it."
                )
                timed_out.update([device, *(device.remote_devices if device.is_local else [])])
                break
            except Exception:
                continue  # tried on the next device that holds it
            if values is not None:
                result[tensor_id] = values
    return result


def _first_values(record, device: Device, metal_device_id: int, noc: NocId) -> list | None:
    """The first values of the row that holds the tensor's first page."""
    for location, regions in _group_by_core(_regions_on_device(record, metal_device_id), device):
        below = None if location is not None else _interleaved_pages_needed(record, 0, False)
        pages = _plan_pages(record, regions, below)
        if 0 not in pages:
            continue
        for row_pages in _row_pages(record, location is not None, pages):
            if pages[0] in row_pages.pages:
                return _row(record, location, row_pages, regions, device, noc, None, 0).values
    return None


def run(args, context: Context):
    dump_dir: str | None = args["--tensor-dump-directory"] or None
    max_tensor_values = int(args["--max-tensor-values"])
    locations: list[str] = args["--loc"] or []
    tensor_ids = {_parse_number("--tensor-id", tensor_id, "1201") for tensor_id in args["--tensor-id"] or []}
    addresses = [_parse_number("--address", address, "0x16dfc0") for address in args["--address"] or []]

    wanted_names: list[str] = args["--arg-name"] or []
    dump_all = bool(args["--all-tensors"])

    # Without --tensor-id, --address, --arg-name or --all-tensors: the running ops' tensors, which are found first,
    # as are the names --arg-name asks for. Otherwise the ops are looked at only after the tensors asked for are read,
    # since a timeout there could keep them from being read.
    by_ops = not tensor_ids and not addresses and not wanted_names and not dump_all
    records = _tensor_records(args, context)
    ops_first = by_ops or bool(wanted_names)
    used_by, made_by, running_names = _op_uses(args, context, records) if ops_first else ({}, {}, {})
    if by_ops and not used_by:
        return None  # nothing to look up
    names = _tensor_names(_program_arg_names(args, context, records), running_names) if ops_first else {}
    by_name = _tensors_named(names, wanted_names)
    # Each tensor to dump, the addresses that picked it ([] for all of its rows), and whether it gets one row only.
    # A tensor asked for gets all of its rows, also with --all-tensors. The others get one row each, and one that cannot
    # be read is only a warning.
    selected: list[tuple] = []
    for record in records:
        tensor_id = int(record.tensorId)
        if tensor_id in tensor_ids or tensor_id in by_name:
            selected.append((record, [], False))
        elif held := [address for address in addresses if holds_address(record, address)]:
            selected.append((record, held, False))
        elif dump_all or by_ops and tensor_id in used_by:
            selected.append((record, [], True))
    if missing := sorted(tensor_ids.difference(int(record.tensorId) for record, _, _ in selected)):
        log_warning(
            f"No device tensor with id {', '.join(map(str, missing))}: it is freed, or on the host, or the id is "
            "one ttnn gave it after it made it."
        )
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

    run_checks = get_run_checks(args, context)
    id_mapping = get_metal_device_id_mapping(args, context)
    # The NOC tt-exalens reads over unless told otherwise (--noc-id).
    noc = context.noc_id
    results: list = []
    for record, held, one_row in selected:
        tried: list[Device] = []  # devices that hold this tensor, tried before
        first_row_only = one_row and not locations

        def dump(
            device: Device, record=record, held=held, tried=tried, one_row=one_row, first_row_only=first_row_only
        ) -> list[TensorRow]:
            # One row per tensor: the first device that holds it, even if it fails there.
            if first_row_only and tried:
                return []
            if not id_mapping.has_unique_id(device.unique_id):
                return []
            if id_mapping.get_metal_device_id(device.unique_id) not in record.chipIds:
                return []
            tried.append(device)
            return _dump_tensor(
                device,
                record,
                id_mapping,
                noc,
                locations,
                held,
                dump_dir,
                max_tensor_values,
                first_row_only,
                one_row,
            )

        # One check per tensor: a read that breaks a device keeps the rows of the tensors read before it.
        results += run_checks.run_per_device_check(dump) or []
    if not ops_first:
        used_by, made_by, running_names = _op_uses(args, context, records)
        names = _tensor_names(_program_arg_names(args, context, records), running_names)
    for result in results:
        result.result.names = _name_column(names.get(result.result.tensor_id, set()))
        result.result.used_by = list(used_by.get(result.result.tensor_id, []))
        result.result.made_by = made_by.get(result.result.tensor_id)
    # By device, then tensor, as one check over all tensors would give.
    device_order = {device.id: i for i, device in enumerate(run_checks.devices)}
    results.sort(key=lambda result: device_order.get(result.device_description.device.id, len(device_order)))
    return results or None


if __name__ == "__main__":
    run_script()
