"""Minimal read-only parser for ttnn .tensorbin files (host only, standard library).

Format, as tt-metal defines it (cited from the #66690 head, 751b4afbcff):
  * ttnn/core/tensor/flatbuffer/tensor_file_layout.hpp: [0,8) uint64 header_size; [8, 8+header_size) flatbuffer
    header (zero-padded); [8+header_size, EOF) shard buffers. Shard offsets are relative to the data region.
  * ttnn/core/tensor/flatbuffer/tensor.fbs: root table Tensor {tensor_spec, mesh_shape, shards:[TensorShard],
    tensor_topology}; TensorShard {buffer: union TensorBuffer{InlineFileStorage struct{offset:u64,size:u64}},
    mesh_coordinate: MeshCoordinate{values:[uint32]}}.
  * ttnn/core/tensor/flatbuffer/tensor_topology.fbs: TensorTopology {distribution_shape: MeshShape,
    placements: [MeshMapperPlacement{type: ubyte (0 Replicate, 1 Shard), tensor_dim: int}],
    mesh_coords: [MeshCoordinate]}.
  * Writer: ttnn/core/tensor/flatbuffer/tensor_flatbuffer.cpp to_flatbuffer(); reader: from_flatbuffer() and
    ttnn/core/tensor/serialization.cpp. A shard's data is addressed only through its (offset, size) record; the
    device a shard goes to is its mesh_coordinate.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field


class FormatError(Exception):
    pass


def _u8(b, p):
    return b[p]


def _u16(b, p):
    return struct.unpack_from("<H", b, p)[0]


def _u32(b, p):
    return struct.unpack_from("<I", b, p)[0]


def _i32(b, p):
    return struct.unpack_from("<i", b, p)[0]


def _u64(b, p):
    return struct.unpack_from("<Q", b, p)[0]


class _Table:
    def __init__(self, buf: bytes, pos: int):
        self.b = buf
        self.pos = pos
        vt = pos - _i32(buf, pos)
        if not (0 <= vt < len(buf)):
            raise FormatError(f"vtable out of range at table {pos}")
        self.vt = vt
        self.vt_size = _u16(buf, vt)
        self.nfields = (self.vt_size - 4) // 2

    def field_pos(self, slot: int) -> int | None:
        if slot >= self.nfields:
            return None
        off = _u16(self.b, self.vt + 4 + 2 * slot)
        return None if off == 0 else self.pos + off

    def ref(self, slot: int) -> int | None:
        p = self.field_pos(slot)
        return None if p is None else p + _u32(self.b, p)

    def table(self, slot: int) -> "_Table | None":
        p = self.ref(slot)
        return None if p is None else _Table(self.b, p)

    def vector(self, slot: int) -> tuple[int, int] | None:
        """(element start position, length)."""
        p = self.ref(slot)
        return None if p is None else (p + 4, _u32(self.b, p))

    def scalar(self, slot: int, fmt: str, default):
        p = self.field_pos(slot)
        return default if p is None else struct.unpack_from("<" + fmt, self.b, p)[0]


def _uint_vector(t: _Table | None, slot: int) -> tuple[list[int], int | None]:
    """(values, byte position of the first value in the header) of a [uint32] field."""
    if t is None:
        return [], None
    v = t.vector(slot)
    if v is None:
        return [], None
    start, n = v
    return [_u32(t.b, start + 4 * i) for i in range(n)], start


@dataclass
class Coord:
    values: list[int]
    pos: int  # byte position of values[0] inside the header


@dataclass
class Shard:
    offset: int
    size: int
    coord: Coord


@dataclass
class Header:
    header_size: int
    file_size: int
    mesh_shape: list[int]
    shards: list[Shard]
    has_topology: bool
    dist_shape: list[int] = field(default_factory=list)
    placements: list[tuple[int, int]] = field(default_factory=list)  # (type, tensor_dim)
    placement_pos: list[int] = field(default_factory=list)  # header positions of each placement table
    topo_coords: list[Coord] = field(default_factory=list)


def parse_header(prefix: bytes, file_size: int) -> Header:
    """Parse from a byte prefix that contains at least 8 + header_size bytes. Header positions are relative to the
    start of the flatbuffer (byte 8 of the file)."""
    if len(prefix) < 8:
        raise FormatError("file shorter than 8 bytes")
    header_size = _u64(prefix, 0)
    if 8 + header_size > file_size or 8 + header_size > len(prefix):
        raise FormatError(f"header_size {header_size} exceeds file/prefix")
    b = bytes(prefix[8 : 8 + header_size])
    root = _Table(b, _u32(b, 0))
    if root.nfields < 3:
        raise FormatError("Tensor table has fewer than 3 fields")
    mesh_shape, _ = _uint_vector(root.table(1), 0)
    sv = root.vector(2)
    if sv is None:
        raise FormatError("no shards")
    start, n = sv
    shards = []
    for i in range(n):
        ep = start + 4 * i
        st = _Table(b, ep + _u32(b, ep))
        btype = st.scalar(0, "B", 0)
        if btype != 1:
            raise FormatError(f"shard {i}: buffer type {btype}, only InlineFileStorage (1) is defined")
        sp = st.ref(1)
        off, size = _u64(b, sp), _u64(b, sp + 8)
        cvals, cpos = _uint_vector(st.table(2), 0)
        if cpos is None:
            raise FormatError(f"shard {i}: no mesh_coordinate")
        shards.append(Shard(off, size, Coord(cvals, cpos)))
    h = Header(header_size, file_size, mesh_shape, shards, has_topology=False)
    topo = root.table(3)
    if topo is not None:
        h.has_topology = True
        h.dist_shape, _ = _uint_vector(topo.table(0), 0)
        pv = topo.vector(1)
        if pv is not None:
            ps, pn = pv
            for i in range(pn):
                ep = ps + 4 * i
                pt = _Table(b, ep + _u32(b, ep))
                h.placements.append((pt.scalar(0, "B", 0), pt.scalar(1, "i", 0)))
                h.placement_pos.append(pt.pos)
        cv = topo.vector(2)
        if cv is not None:
            cs, cn = cv
            for i in range(cn):
                ep = cs + 4 * i
                ct = _Table(b, ep + _u32(b, ep))
                vals, vpos = _uint_vector(ct, 0)
                h.topo_coords.append(Coord(vals, vpos))
    return h


def read_header(path: str) -> Header:
    import os

    size = os.path.getsize(path)
    with open(path, "rb") as f:
        first = f.read(8)
        hs = _u64(first, 0) if len(first) == 8 else 0
        if 8 + hs > size:
            raise FormatError(f"{path}: header_size {hs} > file size {size}")
        rest = f.read(hs)
    return parse_header(first + rest, size)
