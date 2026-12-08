"""Plan the SP-axis-0 twin of one Kimi-K3 4x4 tensorbin written for SP on mesh axis 1 (TP on axis 0).

On a square mesh the twin holds, for chip (r, c), the bytes chip (c, r) held. Standard library only.

Classes, chosen by the header's placements (and, for routed experts, the name):

    copy              one-chip host tensor (mesh [1, 1]) or [Replicate, Replicate]: the file is unchanged
    tp_reverse        [X, Replicate] -> [Replicate, X]: placements reversed, each chip's record points at the
                      buffer its transposed chip had; buffers are laid out in the writer's first-use order
    expert_transpose  routed experts, [Shard(0), Shard(1)] on both axes (the expert mapper's dims are fixed):
                      the header is unchanged and chip (r, c) takes the buffer of chip (c, r)

Anything else raises `UnrecognizedFile`: the derive must stop rather than guess.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import tbin

MESH = [4, 4]
SOURCE_AXIS_TOKEN = ".mesh4x4.tpaxis0_dtype_"
TARGET_AXIS_TOKEN = ".mesh4x4.tpaxis1_dtype_"
KDA_NAME = re.compile(r"^layer_(\d+)\.kda\.[a-z_0-9]+\.v(\d+)\.[0-9a-f]{16}\.mesh4x4\.tpaxis0_dtype_[A-Z0-9_]+_layout_[A-Z_]+\.tensorbin$")
KDA_SCHEMA_VERSION = 4  # tt/kda/weights.py _CACHE_SCHEMA_VERSION; older versions are not read by the model


class UnrecognizedFile(Exception):
    """The file is outside the classes this transform is proven for."""


@dataclass(frozen=True)
class Plan:
    kind: str  # copy | tp_reverse | expert_transpose
    header: bytes  # the twin's header (without the 8-byte size prefix)
    source_header_size: int
    # (source data offset, target data offset, size) for each distinct buffer, in target order
    segments: tuple[tuple[int, int, int], ...]
    data_size: int  # size of the target's data region

    @property
    def file_size(self) -> int:
        return 8 + len(self.header) + self.data_size

    @property
    def identical(self) -> bool:
        """Whether the twin's bytes equal the source's."""
        return self.kind == "copy"


def target_name(name: str) -> str | None:
    """The twin's file name, or None for a file the target cache does not hold (an obsolete KDA schema version).

    KDA tensorbins carry the mesh and TP axis in their own name (tt/kda/weights.py `_cache_stem`); every other name
    is the same on both axes.
    """
    if ".kda." in name:
        match = KDA_NAME.match(name)
        if match is None:
            raise UnrecognizedFile(f"KDA name of unknown form: {name}")
        if int(match.group(2)) != KDA_SCHEMA_VERSION:
            return None
        return name.replace(SOURCE_AXIS_TOKEN, TARGET_AXIS_TOKEN)
    if "tpaxis" in name or "mesh" in name:
        raise UnrecognizedFile(f"non-KDA name carries a placement token: {name}")
    return name


def _layout(offsets_sizes: list[tuple[int, int]], alignment: int) -> list[int]:
    """Offsets the writer gives distinct buffers in order: each starts on `alignment` after the previous one."""
    out, end = [], 0
    for _, size in offsets_sizes:
        start = (end + alignment - 1) // alignment * alignment
        out.append(start)
        end = start + size
    return out


def _check_source(header: tbin.Header, file_size: int, name: str) -> list[tuple[int, int]]:
    """Require the source to be exactly what the writer model produces for its own placements; return its
    distinct buffers (offset, size) in first-use order."""
    rows, cols = MESH
    if header.mesh_shape != MESH or header.distribution_shape != MESH:
        raise UnrecognizedFile(f"{name}: mesh {header.mesh_shape} / distribution {header.distribution_shape}")
    grid = [(r, c) for r in range(rows) for c in range(cols)]
    if [s.coord for s in header.shards] != grid or header.topology_coords != grid:
        raise UnrecognizedFile(f"{name}: shard or topology coordinates are not the row-major 4x4 grid")
    if len(header.placements) != 2:
        raise UnrecognizedFile(f"{name}: placements {header.placement_names()}")
    # Replica groups: chips that differ only along Replicate axes share one buffer, and only they do.
    sharded = [t == tbin.SHARD for t, _ in header.placements]
    group_of = {}
    for shard in header.shards:
        key = tuple(shard.coord[axis] if sharded[axis] else 0 for axis in range(2))
        buffer = (shard.offset, shard.size)
        if group_of.setdefault(key, buffer) != buffer:
            raise UnrecognizedFile(f"{name}: chips of one replica group point at different buffers")
    buffers = list(group_of.values())  # insertion order is first-use order in row-major iteration
    if len(set(buffers)) != len(buffers):
        raise UnrecognizedFile(f"{name}: two replica groups share a buffer")
    if [b[0] for b in buffers] != _layout(buffers, 64):
        raise UnrecognizedFile(f"{name}: buffer offsets are not the writer's 64-byte-aligned first-use layout")
    data_size = file_size - 8 - header.header_size
    if buffers[-1][0] + buffers[-1][1] != data_size:
        raise UnrecognizedFile(f"{name}: data region is {data_size} bytes, buffers end at {buffers[-1][0] + buffers[-1][1]}")
    return buffers


def plan(header: tbin.Header, file_size: int, name: str) -> Plan:
    """The twin of a source file with this (round-trip-checked) header."""
    data_size = file_size - 8 - header.header_size
    if header.data_alignment != 64:
        raise UnrecognizedFile(f"{name}: header of {header.header_size} bytes does not end on a 64-byte boundary")

    if header.mesh_shape == [1, 1]:
        # A host tensor on one chip, loaded and distributed at run time: no placement to transpose.
        if (
            len(header.shards) != 1
            or header.shards[0].coord != (0, 0)
            or (header.shards[0].offset, header.shards[0].size) != (0, data_size)
            or header.distribution_shape != [1]
            or header.placements != [(tbin.REPLICATE, -1)]
            or header.topology_coords != [(0, 0)]
        ):
            raise UnrecognizedFile(f"{name}: one-chip tensor of unexpected form {header.placement_names()}")
        return Plan("copy", header.raw, header.header_size, ((0, 0, data_size),), data_size)

    buffers = _check_source(header, file_size, name)
    kinds = [t for t, _ in header.placements]
    is_expert = ".routed_expert." in name
    if kinds == [tbin.SHARD, tbin.SHARD]:
        if not is_expert or header.placements != [(tbin.SHARD, 0), (tbin.SHARD, 1)]:
            raise UnrecognizedFile(f"{name}: {header.placement_names()} outside the routed experts")
        new_placements = header.placements
        kind = "expert_transpose"
    elif is_expert:
        raise UnrecognizedFile(f"{name}: routed expert with placements {header.placement_names()}")
    elif kinds == [tbin.SHARD, tbin.REPLICATE]:
        new_placements = header.placements[::-1]
        kind = "tp_reverse"
    elif kinds == [tbin.REPLICATE, tbin.REPLICATE]:
        new_placements = header.placements[::-1]
        kind = "copy"
    else:
        # [Replicate, Shard] in a cache built for TP on axis 0 would be a tensor sharded along SP.
        raise UnrecognizedFile(f"{name}: placements {header.placement_names()}")

    # Chip (r, c) of the twin takes the buffer chip (c, r) had; distinct buffers are written in first-use order.
    by_coord = {s.coord: (s.offset, s.size) for s in header.shards}
    order: list[tuple[int, int]] = []
    for r, c in (s.coord for s in header.shards):
        buffer = by_coord[(c, r)]
        if buffer not in order:
            order.append(buffer)
    assert sorted(order) == sorted(buffers)
    new_offset = dict(zip(order, _layout(order, 64)))
    new_shards = [
        tbin.Shard(s.coord, new_offset[by_coord[(s.coord[1], s.coord[0])]], by_coord[(s.coord[1], s.coord[0])][1])
        for s in header.shards
    ]
    new_header = tbin.emit_header(header, new_shards, new_placements)
    if len(new_header) != header.header_size:
        raise UnrecognizedFile(f"{name}: twin header is {len(new_header)} bytes, source {header.header_size}")
    segments = tuple((src[0], new_offset[src], src[1]) for src in order)
    new_data_size = segments[-1][1] + segments[-1][2]
    if new_data_size != data_size:
        raise UnrecognizedFile(f"{name}: twin data region is {new_data_size} bytes, source {data_size}")
    if kind == "copy" and (new_header != header.raw or any(s != d for s, d, _ in segments)):
        raise UnrecognizedFile(f"{name}: fully replicated tensor whose twin differs")
    if kind == "expert_transpose" and new_header != header.raw:
        raise UnrecognizedFile(f"{name}: routed expert whose twin header differs")
    if kind == "tp_reverse" and (new_header == header.raw or any(s != d for s, d, _ in segments)):
        raise UnrecognizedFile(f"{name}: TP-sharded tensor whose twin keeps its header or moves its buffers")
    return Plan(kind, new_header, header.header_size, segments, new_data_size)


def plan_file(path: str, name: str) -> Plan:
    header, file_size = tbin.read_header(path)
    return plan(header, file_size, name)
