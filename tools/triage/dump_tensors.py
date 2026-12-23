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
    Values of device tensors, read from device memory. The Inspector records every device tensor ttnn creates, while its
    memory is allocated. Without a filter: the running ops' tensors (in their Op Params or named kernel args), one row
    each: the first device, and if sharded the shard with the first values (with --loc, every row on those cores).
    --all-tensors: every tensor, the same way. --tensor-id, --arg-name: all of a tensor's rows; --address: the rows that
    hold it. A tensor that cannot be read fails its check; without a filter, or if added by --all-tensors, it warns.

    Used by: the running op and the tensor's role ("op 58 MatmulDeviceOperation, input 1"), or the kernel arg holding
    its address. Name: kernel args, of any program ttnn launched that still exists, whose value is where the tensor
    starts, if it is older than the program's last launch; it can be a coincidence (a size, or an L1 address equal to a
    DRAM tensor's). Made by: the newest of the Inspector's last 8192 ops that returned the tensor or the one it views (a
    reshape of an op's result is a view); none if written from the host. Id: ttnn's id when it made it, not a later one.

    Interleaved: a row per device, without padding. Sharded: a row per device and shard, with padding; Loc is the
    shard's core (DRAM: its bank's endpoint for NOC0), Shard its number there. Address: the first page, with the DRAM
    bank's offset. -v adds All Values. Files hold the values (little-endian, for numpy.fromfile), or the raw pages of
    types that are not decoded (block float, FP8, MX). BFLOAT16 is shown and written as float32. DRAM is read through
    each bank's endpoint for the NOC in use (--noc-id).

Owner:
    fmarkovicTT
"""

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
    box_positions,
    decode_values,
    element_size,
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


class _Page(NamedTuple):
    region: int
    in_region: int  # its position in the region
    slot: int  # its position among its core's pages
    address: int


class _RowPages(NamedTuple):
    shard: int | None  # the shard's number on its core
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
    """The rows of a core's pages: one per shard, or one in tensor order if interleaved or of unknown shard shape."""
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
            raise ValueError(f"Shard {shard} does not hold its pages in a box at its start")
        rows.append(_RowPages(shard, [held[position] for position in positions], box))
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
    if record.layout != "TILE":
        return physical_row + 1  # a page is one row
    tile_height, tile_width = (int(v) for v in record.tileShape)
    return (physical_row // tile_height + 1) * (int(record.physicalShape[1]) // tile_width)


def _to_row_major(
    record, data: bytes, element_bytes: int, is_shard: bool, box: list[int] | None, complete: bool
) -> bytes:
    """Row-major bytes of a row's pages: of a shard, row-major over box (stacked without one); if not complete, the
    row's first pages, in whole rows of pages."""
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

    if element_bytes is None or row.count is None:
        # Not decodable: the raw pages, if files are written.
        if dump_dir is not None:
            row.file = _write_file(dump_dir, device, row, _read_pages(record, regions, row_pages.pages, device))
        return row

    # Every value is read only if it is shown or written; otherwise the pages that hold the first ones.
    complete = dump_dir is not None or row.count <= max_tensor_values
    if not complete and _in_first_tile(record, is_shard, row.count):
        data = _read_pages(record, regions, row_pages.pages[:1], device)
        tile = _to_row_major(record, data, element_bytes, True, None, False)  # one tile, as a one-tile shard
        values = decode_values(tile[: min(PREVIEW_VALUES, row.count) * element_bytes], data_type)
    else:
        pages = row_pages.pages
        if not complete:
            pages = pages[: _preview_pages(record, row_pages, is_shard, row.count, element_bytes)]
        data = _read_pages(record, regions, pages, device)
        row_major = _to_row_major(record, data, element_bytes, is_shard, row_pages.box, complete)
        values = decode_values(row_major, data_type)
    if complete and len(values) != row.count:
        raise ValueError(f"Decoded {len(values)} values; the shape holds {row.count}")
    # "..." marks the values cut off, as in dump_running_operations' core lists.
    row.values = values[:PREVIEW_VALUES].tolist() + (["..."] if row.count > PREVIEW_VALUES else [])
    if row.count <= max_tensor_values:
        row.all_values = values.tolist()
    elif dump_dir is not None:
        row.file = _write_file(dump_dir, device, row, values.tobytes())
    return row


def _dump_tensor(
    device: Device,
    record,
    metal_device_id: int,
    locations: list[str],
    addresses: list[int],
    dump_dir: str | None,
    max_tensor_values: int,
    one_row: bool,
) -> list[TensorRow]:
    """
    The rows of one tensor on one device, which holds it. Of a sharded one, only those on `locations` and the shards
    that hold one of `addresses`, if given (in L1, an address is on every core). With `one_row` and no `locations`,
    only the row that holds the first page; with `one_row`, a failure is only a warning.
    """
    first_row_only = one_row and not locations
    wanted = {OnChipCoordinate.create(location, device) for location in locations}
    rows: list[TensorRow] = []
    for location, regions in _group_by_core(record, metal_device_id, device):
        if location is not None and wanted and location not in wanted:
            continue
        where = "" if location is None else f" on {location.to_user_str()}"
        try:
            below = (
                None if location is not None else _interleaved_pages_needed(record, max_tensor_values, bool(dump_dir))
            )
            planned = _plan_pages(record, regions, below)
            row_pages = _row_pages(record, location is not None, planned)
        except Exception as e:
            _log_failure(device, record, where, e, one_row)
            continue
        for one in row_pages:
            if location is not None and addresses and not _pages_hold(record, regions, one.pages, addresses):
                continue
            if first_row_only and one.pages[0] != planned.get(0):
                continue
            try:
                rows.append(_row(record, location, one, regions, device, dump_dir, max_tensor_values))
            except TimeoutDeviceRegisterError:
                raise
            except Exception as e:
                _log_failure(device, record, where if one.shard is None else f"{where}, shard {one.shard}", e, one_row)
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


def holds_address(record, address: int) -> bool:
    """Whether the tensor's memory holds the address, on any of its banks or cores."""
    size = int(record.alignedPageSize)
    regions = [*record.regions, *(region for chip in record.chipRegions for region in chip.regions)]
    return any(
        _holds(record, r, int(r.address) - int(r.devicePage) * size, int(r.address) + int(r.numPages) * size, address)
        for r in regions
    )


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


def _op_uses(args, context: Context, records: list) -> tuple[dict[int, list[str]], dict[int, str], dict[int, set]]:
    """Tensor id -> the running ops that use it (as an op tensor, or through a named kernel arg), the op that made it
    last, and the running kernels' arg names that point at it. Empty if not known."""
    try:
        bundle = get_operation_provider(args, context)
    except Exception as e:
        log_warning(f"Cannot tell which operations use or made the tensors: {escape(str(e))}")
        return {}, {}, {}
    index = _address_index(records)
    used_by: dict[int, list[str]] = {}
    arg_names: dict[int, set] = {}
    for op_id, op in sorted(bundle.aggregations.items()):
        label = _op_label(op_id, op.operation_name, op.trace_id)
        launch = bundle.runtime_id_to_operation.lookup(op_id)
        op_ids = set()
        for tensor_id, is_output, position in launch.tensors if launch is not None else []:
            op_ids.add(tensor_id)
            used_by.setdefault(tensor_id, []).append(f"{label}, {'output' if is_output else 'input'} {position}")
        recorded = launch.tensors_recorded if launch is not None else None
        program = next((p for p in _launched_programs(args, context) if int(p.runtimeId) == op_id), None)
        if recorded is None and program is not None:  # its entry is gone from the Inspector's last ones
            recorded = int(program.tensorsRecorded)
        mesh_id = int(program.meshId) if program is not None and int(program.meshId) >= 0 else None
        cores = _named_arg_cores(args, context).get(op_id, [])
        for arg_name, tensor_id in _named_by_args(args, context, cores, index, recorded, mesh_id):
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
    # that returned 13 or any view of it wrote them all.
    root = {int(r.tensorId): int(r.tensorId) if int(r.viewOf) == NOT_A_VIEW else int(r.viewOf) for r in records}
    newest: dict[int, tuple[int, str]] = {}
    for tensor_id, writer in made.items():
        mem = root.get(tensor_id, tensor_id)
        newest[mem] = max(writer, newest.get(mem, writer))
    made_by = {tensor_id: newest[r][1] for tensor_id, r in root.items() if r in newest}
    return used_by, made_by, arg_names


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
    records = list(get_inspector_data(args, context).getTensors().tensors)
    ops_first = by_ops or bool(wanted_names)
    used_by, made_by, names = _op_uses(args, context, records) if ops_first else ({}, {}, {})
    if by_ops and not used_by:
        return None  # nothing to look up
    if ops_first:
        _program_arg_names(args, context, records, names)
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

    run_checks = get_run_checks(args, context)
    id_mapping = get_metal_device_id_mapping(args, context)
    results: list = []
    for record, held, one_row in selected:
        tried: list[Device] = []  # devices that hold this tensor, tried before

        def dump(device: Device) -> list[TensorRow]:
            # One row per tensor: the first device that holds it, even if it fails there.
            if one_row and not locations and tried:
                return []
            if not id_mapping.has_unique_id(device.unique_id):
                return []
            metal_device_id = id_mapping.get_metal_device_id(device.unique_id)
            if metal_device_id not in record.chipIds:
                return []
            tried.append(device)
            return _dump_tensor(device, record, metal_device_id, locations, held, dump_dir, max_tensor_values, one_row)

        # One check per tensor: a read that breaks a device keeps the rows of the tensors read before it.
        results += run_checks.run_per_device_check(dump) or []
    if not ops_first:
        used_by, made_by, names = _op_uses(args, context, records)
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
