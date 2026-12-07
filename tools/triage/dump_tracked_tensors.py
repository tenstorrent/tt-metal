#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    dump_tracked_tensors [--tensor-dump-directory=<dir>] [--max-tensor-values=<count>]

Options:
    --tensor-dump-directory=<dir>   Write rows with more values than the table takes, and the raw pages of
                                    types that are not decoded, to files in this directory.
    --max-tensor-values=<count>     Rows with more values than this do not get All Values. [default: 1024]

Description:
    Values of the tensors a model marked with ttnn.experimental.inspector.track_tensor (TrackTensor
    in C++), read from device memory. An interleaved tensor is one row per device, with its padding
    removed. A sharded tensor is one row per device and shard, with the padding inside its pages.
    Loc is the core that holds the shard, for a tensor sharded in DRAM its bank's endpoint for NOC0,
    and --loc keeps only the shards on those cores. Shard is the shard's number on its core, in
    memory order. A shard cut off at the tensor's edge shows only the part that holds data.

    Values shows the first values, row-major, and ends with ... if there are more; All Values (with
    -v) shows every value, unless there are more than --max-tensor-values. Such rows are written to
    a file if --tensor-dump-directory is given: the values only, little-endian, e.g.
    numpy.fromfile(path, dtype="<u4") for UINT32. Without it, only the pages that hold their first
    values are read, for a tiled tensor usually its first tile. BFLOAT16 is shown and written as
    float32. Address is where the row's first page is, and Bytes (with -v) the size of its pages.
    Padded (with -v) says whether Shape and the values may include padding; a shard's may.

    Tracking is meant for small tensors, such as per-core metadata. Every page of a tracked tensor
    is located on every device, even when only its first values are read: about 1 s and 250 MB per
    million pages. A row written to a file takes 5 to 7 times its size in memory while it is decoded.

    Block float, FP8 and microscaling types are not decoded: their rows have no values, and the
    file holds the raw pages. A tensor that cannot be read or decoded fails the check.

    DRAM is read through each bank's endpoint for the NOC in use (--noc-id); with a NOC other than
    NOC1 it is read over NOC0.

Owner:
    fmarkovicTT
"""

from dataclasses import dataclass
from math import ceil, prod
import os
import re
from typing import NamedTuple

from rich.markup import escape

from inspector_data import run as get_inspector_data
from metal_device_id_mapping import run as get_metal_device_id_mapping, MetalDeviceIdMapping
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
    hex_serializer,
    log_check_device,
    log_warning,
    log_warning_device,
    run_script,
    triage_field,
)
from ttexalens.context import Context, NocId
from ttexalens.coordinate import OnChipCoordinate
from ttexalens.device import Device
from ttexalens.tt_exalens_lib import read_from_device
import utils

script_config = ScriptConfig(
    depends=["run_checks", "inspector_data", "metal_device_id_mapping"],
)

PREVIEW_VALUES = 8


def text_serializer(text: str | None) -> str:
    """For text that is not Rich markup: the name a model chose, the path a user gave."""
    return "N/A" if text is None else escape(text)


def values_serializer(values: list | None) -> str:
    """Comma separated, like other list columns; 9 digits keep float32 values exact."""
    if values is None:
        return "N/A"
    return ", ".join(f"{v:.9g}" if isinstance(v, float) else str(v) for v in values)


@dataclass
class TrackedTensorRow:
    location: OnChipCoordinate | None = triage_field("Loc")
    name: str = triage_field("Tensor", text_serializer)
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

    region: int  # index of its region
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


def _plan_pages(record, regions: list) -> dict[int, _Page]:
    """Where each page of the regions is, keyed by tensor page index. Nothing is read."""
    aligned_page_size = int(record.alignedPageSize)
    pages: dict[int, _Page] = {}
    for r, region in enumerate(regions):
        start, stride = int(region.hostPageStart), int(region.hostPageStride)
        for i in range(int(region.numPages)):
            address = int(region.address) + i * aligned_page_size
            pages[start + i * stride] = _Page(r, i, int(region.devicePage) + i, address)
    return pages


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
    safe_name = (re.sub(r"[^A-Za-z0-9._-]+", "_", str(record.name)) or "tensor")[:100]
    core_part = "" if location is None else f"_core{location.to_str('logical').replace(',', '-')}"
    shard_part = "" if shard is None else f"_shard{shard}"
    path = os.path.join(dump_dir, f"{safe_name}_{address:#x}_dev{device.id}{core_part}{shard_part}.bin")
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
) -> TrackedTensorRow:
    """The row of a whole interleaved tensor, or of one shard. Reads only the pages it shows or writes."""
    data_type = str(record.dataType)
    element_bytes = element_size(data_type)
    is_shard = location is not None
    shape, padded = _row_shape(record, row_pages, is_shard, element_bytes)
    row = TrackedTensorRow(
        location=location,
        name=str(record.name),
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
        num_bytes=len(row_pages.pages) * int(record.pageSize),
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
    dump_dir: str | None,
    max_tensor_values: int,
) -> list[TrackedTensorRow]:
    """The rows of one tracked tensor on one device; of a sharded one, only those on `locations` if any are given."""
    if not id_mapping.has_unique_id(device.unique_id):
        return []
    metal_device_id = id_mapping.get_metal_device_id(device.unique_id)
    if metal_device_id not in record.chipIds:
        return []
    wanted = {OnChipCoordinate.create(location, device) for location in locations}
    rows: list[TrackedTensorRow] = []
    for location, regions in _group_by_core(_regions_on_device(record, metal_device_id), device):
        if location is not None and wanted and location not in wanted:
            continue
        where = "" if location is None else f" on {location.to_user_str()}"
        try:
            row_pages = _row_pages(record, location is not None, _plan_pages(record, regions))
        except Exception as e:
            _log_failure(device, record, where, e)
            continue
        for one in row_pages:
            try:
                rows.append(_row(record, location, one, regions, device, noc, dump_dir, max_tensor_values))
            except Exception as e:
                _log_failure(device, record, where if one.shard is None else f"{where}, shard {one.shard}", e)
    return rows


def _log_failure(device: Device, record, where: str, error: Exception) -> None:
    message = f"Failed to dump tracked tensor '{escape(str(record.name))}'{where}: {escape(str(error))}"
    log_check_device(device, False, message)


def run(args, context: Context):
    dump_dir: str | None = args["--tensor-dump-directory"] or None
    max_tensor_values = int(args["--max-tensor-values"])
    locations: list[str] = args["--loc"] or []

    inspector_data = get_inspector_data(args, context)
    records = sorted(
        inspector_data.getTrackedTensors().tensors, key=lambda record: (str(record.name), int(record.address))
    )
    if not records:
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
    for record in records:
        # One check per tensor: a read that breaks a device keeps the rows of the tensors read before it.
        results += (
            run_checks.run_per_device_check(
                lambda device, record=record: _dump_tensor(
                    device, record, id_mapping, noc, locations, dump_dir, max_tensor_values
                )
            )
            or []
        )
    # By device, then tensor, as one check over all tensors would give.
    device_order = {device.id: i for i, device in enumerate(run_checks.devices)}
    results.sort(key=lambda result: device_order.get(result.device_description.device.id, len(device_order)))
    return results or None


if __name__ == "__main__":
    run_script()
