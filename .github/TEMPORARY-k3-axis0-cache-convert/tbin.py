"""Read and re-emit the header of a TTNN .tensorbin file. Standard library only.

File layout (ttnn/core/tensor/flatbuffer/tensor_file_layout.hpp):
    [0, 8)                 header_size, little-endian uint64
    [8, 8 + header_size)   flatbuffer `ttnn.flatbuffer.Tensor`, zero-padded
    [8 + header_size, EOF) data region; every shard record holds (offset, size) relative to its start

The header is decoded with the schema below (tensor.fbs, tensor_topology.fbs, tensor_spec.fbs, mesh_shape.fbs,
mesh_coordinate.fbs) and re-emitted by `emit_header`, which replays the calls `ttnn::to_flatbuffer(Tensor)` makes
on a FlatBufferBuilder. The TensorSpec, which the writer serializes first and which therefore occupies the tail of
the flatbuffer, is carried over as bytes; only what follows it (shards, mesh shape, topology, root) is rebuilt.
`Header.check_roundtrip` requires the re-emitted header to equal the file's own bytes before anything is derived.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

REPLICATE = 0
SHARD = 1

# name -> ordered fields: (field name, kind). Kinds: u8/u16/u32/i32/bool scalars, "vec_u32", ("table", T),
# ("vec_table", T), ("union", {type value: table name}) preceded by its u8 "<name>_type" field, ("struct16",).
SCHEMA = {
    "Tensor": [
        ("tensor_spec", ("table", "TensorSpec")),
        ("mesh_shape", ("table", "MeshShape")),
        ("shards", ("vec_table", "TensorShard")),
        ("tensor_topology", ("table", "TensorTopology")),
    ],
    "TensorShard": [
        ("buffer_type", "u8"),
        ("buffer", ("struct16",)),
        ("mesh_coordinate", ("table", "MeshCoordinate")),
    ],
    "MeshShape": [("dimensions", "vec_u32")],
    "MeshCoordinate": [("values", "vec_u32")],
    "TensorTopology": [
        ("distribution_shape", ("table", "MeshShape")),
        ("placements", ("vec_table", "MeshMapperPlacement")),
        ("mesh_coords", ("vec_table", "MeshCoordinate")),
    ],
    "MeshMapperPlacement": [("type", "u8"), ("tensor_dim", "i32")],
    "TensorSpec": [("shape", "vec_u32"), ("tensor_layout", ("table", "TensorLayout"))],
    "TensorLayout": [
        ("data_type", "u8"),
        ("page_config_type", "u8"),
        ("page_config", ("union", {1: "RowMajorPageConfig", 2: "TilePageConfig"})),
        ("memory_config", ("table", "MemoryConfig")),
        ("alignment", "vec_u32"),
    ],
    "RowMajorPageConfig": [],
    "TilePageConfig": [("tile", ("table", "Tile"))],
    "Tile": [
        ("tile_shape_h", "u32"),
        ("tile_shape_w", "u32"),
        ("transpose_tile", "bool"),
        ("face_shape_h", "u32"),
        ("face_shape_w", "u32"),
    ],
    "MemoryConfig": [
        ("memory_layout", "u16"),
        ("buffer_type", "u16"),
        ("shard_spec", ("unsupported",)),
        ("nd_shard_spec", ("unsupported",)),
        ("created_with_nd_shard_spec", "bool"),
        ("per_core_allocation", "bool"),
        ("range_lockstep_allocation", "bool"),
    ],
}
_SCALAR = {"u8": "<B", "bool": "<B", "u16": "<H", "u32": "<I", "i32": "<i"}
DATA_TYPES = {0: "BFLOAT16", 1: "FLOAT32", 2: "UINT32", 3: "BFLOAT8_B", 4: "BFLOAT4_B"}


class FormatError(Exception):
    """The file does not have the structure this tool models."""


class _Reader:
    """Schema-driven flatbuffer walk that records every table position and the vtable it uses."""

    def __init__(self, buf: bytes):
        self.buf = buf
        self.tables: list[tuple[int, int, str]] = []  # (table position, vtable position, table name)

    def u16(self, pos: int) -> int:
        return struct.unpack_from("<H", self.buf, pos)[0]

    def u32(self, pos: int) -> int:
        return struct.unpack_from("<I", self.buf, pos)[0]

    def indirect(self, pos: int) -> int:
        return pos + self.u32(pos)

    def vec_u32(self, pos: int) -> list[int]:
        count = self.u32(pos)
        return list(struct.unpack_from(f"<{count}I", self.buf, pos + 4))

    def table(self, pos: int, name: str) -> dict:
        vtable = pos - struct.unpack_from("<i", self.buf, pos)[0]
        vtable_size = self.u16(vtable)
        self.tables.append((pos, vtable, name))
        fields = SCHEMA[name]
        if vtable_size > 4 + 2 * len(fields):
            raise FormatError(f"{name} vtable has {(vtable_size - 4) // 2} slots, schema knows {len(fields)}")
        out: dict = {"_pos": pos}
        for index, (field_name, kind) in enumerate(fields):
            slot = 4 + 2 * index
            rel = self.u16(vtable + slot) if slot < vtable_size else 0
            if rel == 0:
                out[field_name] = None
                continue
            at = pos + rel
            if isinstance(kind, str) and kind in _SCALAR:
                out[field_name] = struct.unpack_from(_SCALAR[kind], self.buf, at)[0]
            elif kind == "vec_u32":
                out[field_name] = self.vec_u32(self.indirect(at))
            elif kind[0] == "table":
                out[field_name] = self.table(self.indirect(at), kind[1])
            elif kind[0] == "vec_table":
                vec = self.indirect(at)
                out[field_name] = [self.table(self.indirect(vec + 4 + 4 * i), kind[1]) for i in range(self.u32(vec))]
            elif kind[0] == "union":
                type_value = out[fields[index - 1][0]]
                out[field_name] = self.table(self.indirect(at), kind[1][type_value])
            elif kind[0] == "struct16":
                target = self.indirect(at)
                out[field_name] = struct.unpack_from("<QQ", self.buf, target)
                out["_buffer_pos"] = target
            else:
                raise FormatError(f"{name}.{field_name} is present but not modelled")
        return out


@dataclass(frozen=True)
class Shard:
    coord: tuple[int, ...]
    offset: int
    size: int


@dataclass
class Header:
    raw: bytes  # the header_size bytes after the size prefix, padding included
    flatbuffer_size: int  # raw without its zero padding, as re-emitted
    spec_tail: bytes  # the TensorSpec's bytes: the tail of the flatbuffer
    spec_vtables: list[bytes]  # every distinct vtable inside spec_tail, for the builder's deduplication
    spec_root: int  # TensorSpec table position, as an offset from the end of the flatbuffer
    spec_minalign: int
    shape: list[int]
    data_type: int
    mesh_shape: list[int]
    shards: list[Shard]  # in file order
    distribution_shape: list[int]
    placements: list[tuple[int, int]]  # (type, tensor_dim)
    topology_coords: list[tuple[int, ...]]
    data_alignment: int = field(default=8)  # 8: header padded to 8 bytes; 64: padded so data starts on 64

    @property
    def header_size(self) -> int:
        return len(self.raw)

    def placement_names(self) -> str:
        return "[" + ", ".join("Replicate" if t == REPLICATE else f"Shard({d})" for t, d in self.placements) + "]"

    def check_roundtrip(self) -> None:
        emitted = emit_header(self, self.shards, self.placements)
        if emitted != self.raw:
            raise FormatError(
                f"re-emitted header differs from the file's own ({len(emitted)} vs {len(self.raw)} bytes"
                f", first difference at {_first_difference(emitted, self.raw)})"
            )


def _first_difference(a: bytes, b: bytes) -> int:
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return min(len(a), len(b))


def parse_header(raw: bytes) -> Header:
    """Decode the `header_size` bytes that follow the size prefix."""
    reader = _Reader(raw)
    root = reader.indirect(0)
    tensor = reader.table(root, "Tensor")
    for name in ("tensor_spec", "mesh_shape", "shards", "tensor_topology"):
        if tensor[name] is None:
            raise FormatError(f"Tensor.{name} is absent")
    spec = tensor["tensor_spec"]
    layout = spec["tensor_layout"]
    topology = tensor["tensor_topology"]

    # The flatbuffer ends where the TensorSpec's last-placed bytes end; zero padding follows. The writer creates the
    # spec first, so the spec owns the tail, and the first thing created after it is shard 0's coordinate vector.
    shards = tensor["shards"]
    if not shards:
        raise FormatError("no shards")
    spec_names = {"TensorSpec", "TensorLayout", "RowMajorPageConfig", "TilePageConfig", "Tile", "MemoryConfig"}
    spec_positions = [p for p, _, n in reader.tables if n in spec_names]
    spec_vtable_positions = sorted({v for p, v, n in reader.tables if n in spec_names})
    other_positions = [p for p, _, n in reader.tables if n not in spec_names]
    spec_start = min(spec_positions + spec_vtable_positions)
    if max(other_positions) >= spec_start:
        raise FormatError("a non-spec table lies inside the TensorSpec tail")
    header = Header(
        raw=raw,
        flatbuffer_size=0,
        spec_tail=b"",
        spec_vtables=[],
        spec_root=0,
        spec_minalign=0,
        shape=spec["shape"] or [],
        data_type=layout["data_type"] or 0,
        mesh_shape=tensor["mesh_shape"]["dimensions"],
        shards=[
            Shard(tuple(s["mesh_coordinate"]["values"]), s["buffer"][0], s["buffer"][1]) for s in shards
        ],
        distribution_shape=topology["distribution_shape"]["dimensions"],
        placements=[(p["type"] or 0, p["tensor_dim"] or 0) for p in topology["placements"] or []],
        topology_coords=[tuple(c["values"]) for c in topology["mesh_coords"] or []],
    )
    for shard in shards:
        if shard["buffer_type"] != 1:
            raise FormatError("shard buffer is not InlineFileStorage")

    # Where the TensorSpec tail starts and where the flatbuffer ends (zero padding follows) are not marked in the
    # file. The tail starts somewhere between the end of the first object created after the spec (shard 0's
    # coordinate vector) and the first spec byte the walk found; the flatbuffer ends at or after the last non-zero
    # byte. Take the first choice whose replay reproduces the file. Choices that differ by a multiple of 8 bytes of
    # zeros at the end replay identically for any shard and placement list, because the builder aligns to at most 8
    # relative to the end, so the first match is as good as any.
    if (8 + len(raw)) % 64 == 0:
        header.data_alignment = 64
    elif len(raw) % 8 == 0:
        header.data_alignment = 8
    else:
        raise FormatError(f"header size {len(raw)} is not aligned")
    first_coord_vec_end = _first_coord_vector_end(reader, shards[0])
    if any(v < first_coord_vec_end for v in spec_vtable_positions):
        raise FormatError("a TensorSpec vtable lies outside the spec tail")
    header.spec_vtables = [raw[v : v + reader.u16(v)] for v in spec_vtable_positions]
    stripped = len(raw.rstrip(b"\0"))
    for end in range((stripped + 3) // 4 * 4, len(raw) + 1, 4):
        for tail_start in range(spec_start, first_coord_vec_end - 1, -4):
            for minalign in (4, 8):
                header.flatbuffer_size = end
                header.spec_tail = raw[tail_start:end]
                header.spec_root = end - spec["_pos"]
                header.spec_minalign = minalign
                if emit_header(header, header.shards, header.placements) == raw:
                    return header
    raise FormatError("no builder replay reproduces this header")


def decode_fields(raw: bytes) -> dict:
    """Every decoded field of a header as plain values (no positions): the TensorSpec tree, mesh shape, shard
    records, distribution shape, placements and topology coordinates. For field-level comparison of two headers."""
    reader = _Reader(raw)
    tensor = reader.table(reader.indirect(0), "Tensor")

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if not k.startswith("_")}
        if isinstance(value, (list, tuple)):
            return [strip(v) for v in value]
        return value

    return strip(tensor)


def read_raw_header(path: str) -> bytes:
    with open(path, "rb") as handle:
        (header_size,) = struct.unpack("<Q", handle.read(8))
        if header_size > 1 << 24:
            raise FormatError(f"implausible header size {header_size}")
        return handle.read(header_size)


def _first_coord_vector_end(reader: _Reader, shard0: dict) -> int:
    """End of shard 0's coordinate vector, the first object the writer creates after the TensorSpec."""
    pos = shard0["mesh_coordinate"]["_pos"]
    vtable = pos - struct.unpack_from("<i", reader.buf, pos)[0]
    vec = reader.indirect(pos + reader.u16(vtable + 4))
    return vec + 4 + 4 * reader.u32(vec)


class _Builder:
    """The subset of flatbuffers::FlatBufferBuilder the tensor writer uses, byte for byte.

    Bytes are produced back to front; `self.buf` holds them in file order (newest first). Offsets are distances from
    the end of the buffer, as in the C++ builder (`GetSize()`).
    """

    def __init__(self, tail: bytes, vtables: list[bytes], minalign: int):
        self.buf = bytearray(tail)
        self.minalign = minalign
        # C++ keeps offsets of the vtables written so far and compares bytes; keeping the bytes is equivalent as
        # long as each maps to one offset, which deduplication itself guarantees.
        self.vtables: dict[bytes, int] = {}
        for vt in vtables:
            index = tail.find(vt)
            # Positions are recovered by the caller's walk; find() is only used to map bytes to an offset.
            if index < 0:
                raise FormatError("spec vtable not in spec tail")
            self.vtables.setdefault(bytes(vt), len(tail) - index)
        self._fields: list[tuple[int, int]] = []
        self._max_voffset = 0

    def size(self) -> int:
        return len(self.buf)

    def _prepend(self, data: bytes) -> None:
        self.buf[0:0] = data

    def _fill(self, count: int) -> None:
        self._prepend(b"\0" * count)

    def align(self, elem_size: int) -> None:
        self.minalign = max(self.minalign, elem_size)
        self._fill((-self.size()) % elem_size)

    def pre_align(self, length: int, alignment: int) -> None:
        if length == 0:
            return
        self.minalign = max(self.minalign, alignment)
        self._fill((-(self.size() + length)) % alignment)

    def push(self, fmt: str, value: int) -> int:
        self.align(struct.calcsize(fmt))
        self._prepend(struct.pack(fmt, value))
        return self.size()

    def refer_to(self, offset: int) -> int:
        self.align(4)
        return self.size() - offset + 4

    # -- tables ---------------------------------------------------------------------------------------------------
    def start_table(self) -> int:
        self._fields = []
        self._max_voffset = 0
        return self.size()

    def add_scalar(self, voffset: int, fmt: str, value: int, default: int) -> None:
        if value == default:
            return
        self._track(voffset, self.push(fmt, value))

    def add_offset(self, voffset: int, offset: int) -> None:
        if offset == 0:
            return
        self._track(voffset, self.push("<I", self.refer_to(offset)))

    def _track(self, voffset: int, offset: int) -> None:
        self._fields.append((voffset, offset))
        self._max_voffset = max(self._max_voffset, voffset)

    def end_table(self, start: int) -> int:
        table_loc = self.push("<i", 0)
        vtable_size = max(self._max_voffset + 2, 4)
        vtable = bytearray(vtable_size)
        struct.pack_into("<HH", vtable, 0, vtable_size, table_loc - start)
        for voffset, offset in self._fields:
            struct.pack_into("<H", vtable, voffset, table_loc - offset)
        vtable = bytes(vtable)
        self._prepend(vtable)
        vt_use = self.size()
        existing = self.vtables.get(vtable)
        if existing is not None:
            del self.buf[: self.size() - table_loc]
            vt_use = existing
        else:
            self.vtables[vtable] = vt_use
        position = self.size() - table_loc
        struct.pack_into("<i", self.buf, position, vt_use - table_loc)
        return table_loc

    # -- vectors and structs --------------------------------------------------------------------------------------
    def vector_u32(self, values: list[int] | tuple[int, ...]) -> int:
        self.pre_align(4 * len(values), 4)  # StartVector: PreAlign<uoffset_t>
        self.pre_align(4 * len(values), 4)  # and the element alignment
        self._prepend(struct.pack(f"<{len(values)}I", *values))
        return self.push("<I", len(values))

    def vector_offsets(self, offsets: list[int]) -> int:
        self.pre_align(4 * len(offsets), 4)
        self.pre_align(4 * len(offsets), 4)
        for offset in reversed(offsets):
            self.push("<I", self.refer_to(offset))
        return self.push("<I", len(offsets))

    def struct16(self, first: int, second: int) -> int:
        self.align(8)
        self._prepend(struct.pack("<QQ", first, second))
        return self.size()

    def finish(self, root: int) -> bytes:
        self.pre_align(4, self.minalign)
        self.push("<I", self.refer_to(root))
        return bytes(self.buf)


def _mesh_coordinate(builder: _Builder, coord: tuple[int, ...]) -> int:
    values = builder.vector_u32(coord)
    start = builder.start_table()
    builder.add_offset(4, values)
    return builder.end_table(start)


def emit_header(header: Header, shards: list[Shard], placements: list[tuple[int, int]]) -> bytes:
    """The header bytes `ttnn::to_flatbuffer(Tensor)` + `write_tensor_contents` produce for this spec with the given
    shard records and placements; mesh shape, distribution shape and topology coordinates are the header's own."""
    builder = _Builder(header.spec_tail, header.spec_vtables, header.spec_minalign)
    spec_offset = header.spec_root

    shard_offsets = []
    for shard in shards:
        coord = _mesh_coordinate(builder, shard.coord)
        storage = builder.struct16(shard.offset, shard.size)
        # CreateTensorShard: fields are added largest first: mesh_coordinate, buffer, buffer_type.
        start = builder.start_table()
        builder.add_offset(8, coord)
        builder.add_offset(6, storage)
        builder.add_scalar(4, "<B", 1, 0)
        shard_offsets.append(builder.end_table(start))
    shards_vector = builder.vector_offsets(shard_offsets)

    mesh_shape = _mesh_coordinate(builder, tuple(header.mesh_shape))  # MeshShape has MeshCoordinate's layout

    distribution_shape = _mesh_coordinate(builder, tuple(header.distribution_shape))
    placement_offsets = []
    for placement_type, tensor_dim in placements:
        # CreateMeshMapperPlacement: tensor_dim (int) is added before type (ubyte); defaults are omitted.
        start = builder.start_table()
        builder.add_scalar(6, "<i", tensor_dim, 0)
        builder.add_scalar(4, "<B", placement_type, 0)
        placement_offsets.append(builder.end_table(start))
    placements_vector = builder.vector_offsets(placement_offsets)
    coords_vector = builder.vector_offsets([_mesh_coordinate(builder, c) for c in header.topology_coords])
    start = builder.start_table()
    builder.add_offset(8, coords_vector)
    builder.add_offset(6, placements_vector)
    builder.add_offset(4, distribution_shape)
    topology = builder.end_table(start)

    start = builder.start_table()
    builder.add_offset(10, topology)
    builder.add_offset(8, shards_vector)
    builder.add_offset(6, mesh_shape)
    builder.add_offset(4, spec_offset)
    root = builder.end_table(start)
    flatbuffer = builder.finish(root)

    if header.data_alignment == 8:
        padded = (len(flatbuffer) + 7) // 8 * 8
    else:
        padded = (8 + len(flatbuffer) + 63) // 64 * 64 - 8
    return flatbuffer + b"\0" * (padded - len(flatbuffer))


def read_header(path: str) -> tuple[Header, int]:
    """(header, file size). Reads only the header."""
    import os

    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise FormatError("file shorter than its size prefix")
        (header_size,) = struct.unpack("<Q", prefix)
        if header_size > 1 << 24:
            raise FormatError(f"implausible header size {header_size}")
        raw = handle.read(header_size)
        if len(raw) != header_size:
            raise FormatError("file shorter than its header")
        size = os.fstat(handle.fileno()).st_size
    return parse_header(raw), size


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:]:
        header, size = read_header(path)
        data_size = size - 8 - header.header_size
        distinct = sorted({(s.offset, s.size) for s in header.shards})
        print(path.rsplit("/", 1)[-1])
        print(
            f"  size={size} header={header.header_size} fb={header.flatbuffer_size} align={header.data_alignment}"
            f" spec_tail={len(header.spec_tail)} minalign={header.spec_minalign} data={data_size}"
        )
        print(
            f"  shape={header.shape} dtype={DATA_TYPES.get(header.data_type, header.data_type)}"
            f" mesh={header.mesh_shape} dist={header.distribution_shape} placements={header.placement_names()}"
        )
        print(f"  shards={len(header.shards)} distinct_buffers={len(distinct)} topo_coords={len(header.topology_coords)}")
        for shard in header.shards[:20]:
            print(f"    {shard.coord} off={shard.offset} size={shard.size}")
