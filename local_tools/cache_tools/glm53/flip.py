"""Derive one flipped-axis (tpaxis1) tensorbin from its default-axis (tpaxis0) twin on a square 2D mesh.

Host-only, standard library; never imports ttnn and never opens a device.

Model (see tbin.py for the format citations). A 4x4 tensorbin describes, for each device coordinate (r, c), the bytes
that device holds, plus the per-mesh-axis placements that label how those bytes compose to a global tensor. Swapping
which mesh axis carries TP (tpaxis0 -> tpaxis1) on a square mesh gives device (r, c) the bytes device (c, r) held.
The placements label follows the mapper that produced the file:
  * TP-axis-indexed mappers (mesh_shard_dims(dim, tp_axis) and the like; default placements [X, Replicate]) put X on
    the TP axis, so the flipped label is [Replicate, X].
  * Routed experts use ExpertMapping.get_weights_mesh_mapper (dims=(0, 1), independent of the axis;
    models/demos/deepseek_v3_d_p/tt/moe/init_helpers.py:512) and reorder experts on the host instead, so the label
    [Shard(0), Shard(1)] is unchanged.
  * Host tensors with a single shard (mesh_shape [1, 1]) hold no per-device data and are copied unchanged.
Anything else raises UnrecognizedFile.

Serialization follows the writer (ttnn/core/tensor/flatbuffer/tensor_flatbuffer.cpp to_flatbuffer): distribution
coordinates in row-major order; coordinates that differ only along Replicate axes share one buffer
(topology_check.cpp replica_group_key), written once at the next kTensorDataAlignment(64)-aligned offset in order of
first use; gaps zero-filled. The flipped header is the source header with (1) the placements sub-block rebuilt by
emulating the flatbuffer builder calls the writer makes for the reversed list (validated per file by reproducing the
source's own block from the source list; the block must keep its size) and (2) each shard's InlineFileStorage
offset set to the re-laid offset. The source file is first checked to be exactly what that writer model produces from
its own placements, so a file written under different rules fails instead of being transformed wrongly.
"""

from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass

from tbin import FormatError, Header, _Table, _i32, _u16, _u32, _u64, parse_header

ALIGN = 64
REPLICATE, SHARD = 0, 1
ROUTED_EXPERT_PLACEMENTS = [(SHARD, 0), (SHARD, 1)]
N = 4  # square mesh side
CHUNK = 64 << 20


class UnrecognizedFile(Exception):
    pass


def _align(x: int) -> int:
    return (x + ALIGN - 1) // ALIGN * ALIGN


def _group_key(placements, coord) -> int:
    key = 0
    for dim, (ptype, _) in enumerate(placements):
        if ptype == SHARD:
            key = key * N + coord[dim]
    return key


def _layout(placements, shard_size: int):
    """Writer model: per row-major coord, (buffer index, offset); and the list of buffer offsets."""
    groups: dict[int, int] = {}
    buffers: list[int] = []
    per_coord = []
    nxt = 0
    for r in range(N):
        for c in range(N):
            k = _group_key(placements, (r, c))
            if k not in groups:
                off = _align(nxt)
                nxt = off + shard_size
                buffers.append(off)
                groups[k] = len(buffers) - 1
            per_coord.append(buffers[groups[k]])
    return per_coord, nxt


@dataclass
class Plan:
    kind: str  # "copy" | "tp_reverse" | "expert_transpose"
    header: bytes  # full file prefix [0, 8 + header_size) of the output
    # (dst_offset_in_data, src_offset_in_data, size) for each distinct output buffer, in file order
    copies: list[tuple[int, int, int]]
    data_size: int
    file_size: int


def _rowmajor(coords) -> bool:
    return [list(c.values) for c in coords] == [[r, c] for r in range(N) for c in range(N)]


def _placement_object_end(b: bytes, tpos: int) -> int:
    """End (high address) of a MeshMapperPlacement table object: table pos + the vtable's table_object_size."""
    vt = tpos - _i32(b, tpos)
    return tpos + _u16(b, vt + 2)


def _emit_placements(b: bytes, hi: int, placements) -> tuple[int, bytes, list[bytes]]:
    """Emulate the C++ FlatBufferBuilder (flatbuffers flatbuffer_builder.h StartTable/AddElement/EndTable, and
    CreateVector of offsets) for: one CreateMeshMapperPlacement(type, tensor_dim) per placement in list order (the
    generated builder adds tensor_dim then type, each omitted when equal to its default 0), then CreateVector of their
    offsets - the calls TensorTopology's to_flatbuffer makes. The builder writes downward from `hi`, the low end of
    everything created before. Positions are absolute in the flatbuffer; that equals the builder's end-relative
    alignment because the finished buffer length is a multiple of its minalign (8 here). Returns (low end, bytes of
    [low, hi), new vtables)."""
    buf = bytearray(b)
    cur = hi

    def align(n):
        nonlocal cur
        while cur % n:
            cur -= 1
            buf[cur] = 0

    def push(data: bytes):
        nonlocal cur
        cur -= len(data)
        buf[cur:cur + len(data)] = data

    vtables: list[bytes] = []
    table_pos = []
    for ptype, dim in placements:
        start = cur
        fields = []  # (voffset id, absolute pos)
        if dim != 0:
            align(4); push(struct.pack("<i", dim)); fields.append((6, cur))
        if ptype != 0:
            align(1); push(struct.pack("<B", ptype)); fields.append((4, cur))
        align(4); push(b"\0\0\0\0")
        tpos = cur
        max_vo = max([fid for fid, _ in fields], default=0)
        vt_size = max(max_vo + 2, 4)
        vt = bytearray(vt_size)
        struct.pack_into("<H", vt, 0, vt_size)
        struct.pack_into("<H", vt, 2, start - tpos)
        for fid, pos in fields:
            struct.pack_into("<H", vt, fid, pos - tpos)
        vt = bytes(vt)
        # Dedup: the builder reuses an identical earlier vtable. Earlier ones in this block are known; for those
        # created before the block, refuse to guess when the same bytes occur anywhere above it.
        if vt in vtables or _occurs_2aligned(b, hi, vt):
            raise UnrecognizedFile(f"placement vtable {vt.hex()} may be deduplicated by the builder")
        vtables.append(vt)
        push(vt)
        struct.pack_into("<i", buf, tpos, tpos - cur)
        table_pos.append(tpos)
    # CreateVector(offsets): StartVector -> PreAlign to 4; push elements last to first; push length.
    align(4)
    for tpos in reversed(table_pos):
        align(4)
        push(struct.pack("<I", tpos - (cur - 4)))
    push(struct.pack("<I", len(table_pos)))
    return cur, bytes(buf[cur:hi]), vtables


def _occurs_2aligned(b: bytes, lo: int, pat: bytes) -> bool:
    i = b.find(pat, lo)
    while i != -1:
        if i % 2 == 0:
            return True
        i = b.find(pat, i + 1)
    return False


def _reverse_placements(hdr: bytearray, h: Header) -> None:
    """Rewrite the placements sub-block for the reversed list, as the builder would have written it."""
    b = bytes(hdr[8:])
    root = _Table(b, _u32(b, 0))
    start, n = root.table(3).vector(1)
    if n != 2:
        raise UnrecognizedFile(f"placements vector of length {n}")
    vec_lo = start - 4
    hi = _placement_object_end(b, h.placement_pos[0])
    # Validate the emulator on the source: it must reproduce the source's own block from the source list.
    lo_src, blk_src, _ = _emit_placements(b, hi, h.placements)
    if lo_src != vec_lo or blk_src != b[vec_lo:hi]:
        raise UnrecognizedFile("builder emulation does not reproduce the source placements block")
    lo_new, blk_new, _ = _emit_placements(b, hi, list(reversed(h.placements)))
    if lo_new != vec_lo:
        raise UnrecognizedFile("reversed placements block has a different size; header would shift")
    hdr[8 + vec_lo : 8 + hi] = blk_new


def _struct_pos(b: bytes, i: int, h: Header) -> int:
    """Header position of shard i's InlineFileStorage struct."""
    root = _Table(b, _u32(b, 0))
    start, _ = root.vector(2)
    ep = start + 4 * i
    st = _Table(b, ep + _u32(b, ep))
    return st.ref(1)


def plan(prefix: bytes, file_size: int, name: str) -> Plan:
    try:
        h = parse_header(prefix, file_size)
    except FormatError as e:
        raise UnrecognizedFile(f"{name}: {e}") from e
    hs = h.header_size
    hdr = bytearray(prefix[: 8 + hs])
    data_size = file_size - 8 - hs
    if (8 + hs) % ALIGN:
        raise UnrecognizedFile(f"{name}: data region starts at {8 + hs}, not {ALIGN}-aligned")
    if not h.has_topology:
        raise UnrecognizedFile(f"{name}: no tensor_topology")

    # (a) single-shard host tensor
    if h.mesh_shape == [1, 1]:
        if len(h.shards) != 1 or any(p[0] != REPLICATE for p in h.placements):
            raise UnrecognizedFile(f"{name}: mesh [1,1] but {len(h.shards)} shards / placements {h.placements}")
        s = h.shards[0]
        if s.offset != 0 or s.size != data_size:
            raise UnrecognizedFile(f"{name}: single shard does not span the data region")
        return Plan("copy", bytes(hdr), [(0, 0, data_size)], data_size, file_size)

    # 4x4 checks
    if h.mesh_shape != [N, N] or h.dist_shape != [N, N] or len(h.placements) != 2:
        raise UnrecognizedFile(f"{name}: mesh {h.mesh_shape} dist {h.dist_shape} placements {h.placements}")
    if len(h.shards) != N * N or not _rowmajor([s.coord for s in h.shards]) or not _rowmajor(h.topo_coords):
        raise UnrecognizedFile(f"{name}: shards/topology coordinates are not the 16 row-major coordinates")
    sizes = {s.size for s in h.shards}
    if len(sizes) != 1:
        raise UnrecognizedFile(f"{name}: unequal shard sizes {sizes}")
    size = sizes.pop()
    src_pl = h.placements
    # Self-consistency: the source is exactly what the writer model produces from its own placements.
    src_offs, src_end = _layout(src_pl, size)
    if [s.offset for s in h.shards] != src_offs or src_end != data_size:
        raise UnrecognizedFile(f"{name}: source layout differs from the writer model for placements {src_pl}")

    if src_pl == ROUTED_EXPERT_PLACEMENTS:
        kind, dst_pl = "expert_transpose", src_pl
    elif src_pl[1] == (REPLICATE, -1) and src_pl[0] in [(REPLICATE, -1)] + [(SHARD, d) for d in range(-4, 4)]:
        kind, dst_pl = "tp_reverse", [src_pl[1], src_pl[0]]
    else:
        raise UnrecognizedFile(f"{name}: placements {src_pl} not a recognized class")

    dst_offs, dst_end = _layout(dst_pl, size)
    if dst_end != data_size:
        raise UnrecognizedFile(f"{name}: flipped data size {dst_end} != {data_size}")
    # Output buffer for coord (r, c) holds the source bytes of coord (c, r); one copy per distinct output offset.
    copies = {}
    for r in range(N):
        for c in range(N):
            d = dst_offs[r * N + c]
            s = src_offs[c * N + r]
            if d in copies:
                if copies[d][0] != s:
                    # Replica group members must already share one source buffer.
                    raise UnrecognizedFile(f"{name}: replica group at dst {d} maps to distinct source buffers")
                continue
            copies[d] = (s, size)
    copy_list = sorted((d, s, n) for d, (s, n) in copies.items())

    if kind == "tp_reverse" and src_pl[0] != src_pl[1]:
        _reverse_placements(hdr, h)
    b = bytes(hdr[8:])
    for i in range(N * N):
        sp = _struct_pos(b, i, h)
        struct.pack_into("<Q", hdr, 8 + sp, dst_offs[i])
    # Re-parse to confirm the rewritten header says what we intend.
    h2 = parse_header(bytes(hdr), file_size)
    if h2.placements != dst_pl or [s.offset for s in h2.shards] != dst_offs or [s.size for s in h2.shards] != [size] * 16:
        raise UnrecognizedFile(f"{name}: rewritten header does not parse back to the intended tensor")
    return Plan(kind, bytes(hdr), copy_list, data_size, file_size)


def read_prefix(path: str) -> tuple[bytes, int]:
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        first = f.read(8)
        if len(first) < 8:
            raise UnrecognizedFile(f"{path}: shorter than 8 bytes")
        hs = _u64(first, 0)
        if 8 + hs > size or hs > (1 << 24):
            raise UnrecognizedFile(f"{path}: header_size {hs} invalid for size {size}")
        return first + f.read(hs), size


def derive_file(src: str, dst: str) -> tuple[str, int, str]:
    """Write dst (atomically, via a temp sibling) from src. Returns (kind, size, sha256 of dst)."""
    prefix, size = read_prefix(src)
    p = plan(prefix, size, os.path.basename(src))
    base = 8 + (len(p.header) - 8)
    tmp = f"{dst}.tmp.{os.getpid()}"
    sha = hashlib.sha256()
    fd_in = os.open(src, os.O_RDONLY)
    try:
        with open(tmp, "wb") as out:
            out.write(p.header)
            sha.update(p.header)
            pos = 0
            for d, s, n in p.copies:
                if d < pos:
                    raise UnrecognizedFile("overlapping output buffers")
                if d > pos:
                    z = bytes(d - pos)
                    out.write(z)
                    sha.update(z)
                done = 0
                while done < n:
                    k = min(CHUNK, n - done)
                    buf = os.pread(fd_in, k, base + s + done)
                    if len(buf) != k:
                        raise UnrecognizedFile(f"{src}: short read")
                    out.write(buf)
                    sha.update(buf)
                    done += k
                pos = d + n
            if pos != p.data_size:
                z = bytes(p.data_size - pos)
                out.write(z)
                sha.update(z)
        if os.path.getsize(tmp) != p.file_size:
            raise UnrecognizedFile(f"{dst}: wrote {os.path.getsize(tmp)} bytes, expected {p.file_size}")
        os.chmod(tmp, 0o664)
        os.rename(tmp, dst)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    finally:
        os.close(fd_in)
    return p.kind, p.file_size, sha.hexdigest()
