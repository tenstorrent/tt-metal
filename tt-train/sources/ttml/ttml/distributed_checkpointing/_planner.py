# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Plans: which bytes each device file holds on save, and which bytes each destination shard reads on load.

Both plans are pure functions of labels, shapes and transforms, so the resharding math is tested without a device.

Save: every key's label gives one box per device; devices that hold the same box form a replica group, and one of
them, elected by a hash of the key, writes it. A file per device collects the chunks its device owns, largest first,
at offsets fixed before any byte moves. Before that, a label that shards a dim the tensor does not have is refused at
save instead of producing a checkpoint every load rejects; any other label's unique boxes tile the global shape.

Load: every destination shard's box is taken to canonical coordinates through the destination transform, back to
the checkpoint's device layout through the inverse of the saved transform, and intersected with the saved chunks.
Each overlap is one read: a sub-box of a chunk copied into a sub-box of the destination shard. When the saved and
destination layouts are the same (same transform and global shape) the boxes meet in device coordinates directly,
so a same-topology resume reads every shard whole, padding rows included, each chunk found by its box without a
lookup or an intersection. Destination padding rows that no chunk covers are fills, which load as zeros. The reads
and fills must tile every destination shard exactly: the saved chunks are checked to tile their global shape once per
key, after which a shard's reads cannot overlap and only their total volume is left to check.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import product
from math import prod
from types import MappingProxyType
from typing import Callable, Iterable, Mapping

from ._boxes import Box, boxes_tile, grid_cell_size
from ._errors import (
    CheckpointError,
    CoverageError,
    DtypeMismatchError,
    RoleMismatchError,
    ShapeMismatchError,
    TopologyError,
)
from ._index import FORMAT, VERSION, ChunkRecord, Entry, Index, _gc_paused
from ._layouts import Identity, Pad, Transform
from ._safetensors import ITEMSIZE, build_header
from ._topology import (
    Chunk,
    Label,
    chunk_boxes,
    global_shape as label_global_shape,
    replica_groups,
)


@dataclass(frozen=True)
class TensorInfo:
    """What the planner needs to know about one live tensor."""

    key: str
    role: str
    dtype: str  # safetensors dtype name
    layout: str  # TILE | ROW_MAJOR, recorded only
    label: Label
    local_shape: tuple[int, ...]
    transform: Transform
    live_keys: tuple[str, ...] = ()
    param_ref: str | None = None
    state_path: tuple[str, ...] = ()
    tp_split: tuple[int, ...] = field(kw_only=True)  # recorded in the index entry; see ``Entry.tp_split``

    @property
    def itemsize(self) -> int:
        return ITEMSIZE[self.dtype]

    @property
    def local_nbytes(self) -> int:
        return prod(self.local_shape) * self.itemsize

    @property
    def global_shape(self) -> tuple[int, ...]:
        return label_global_shape(self.label, self.local_shape)

    @property
    def canonical_shape(self) -> tuple[int, ...]:
        return self.transform.canonical_shape(self.global_shape)


# --- save -----------------------------------------------------------------------------------------------------------


@dataclass
class WriteItem:
    key: str
    chunk: Chunk  # the owner's chunk
    file: int
    nbytes: int
    data_offset: int = 0


@dataclass
class FilePlan:
    index: int
    coord: tuple[int, ...]
    path: str
    items: list[WriteItem] = field(default_factory=list)
    header: bytes = b""
    data_bytes: int = 0


@dataclass
class SavePlan:
    infos: dict[str, TensorInfo]
    files: list[FilePlan]
    # Per key, one item per unique box this process writes, in distribution order: every box on one process; on a
    # rank of a multi-rank save, the boxes elected to it, and none for a key other ranks write in full.
    items: dict[str, list[WriteItem]]

    @property
    def bytes_written(self) -> int:
        return sum(f.data_bytes for f in self.files)

    def entries(self, crc32: dict[tuple[str, int], int]) -> dict[str, Entry]:
        """The index entries this plan produces; ``crc32[(key, file)]`` is the checksum of the chunk of ``key`` written
        to file ``file``."""
        entries: dict[str, Entry] = {}
        for key, info in self.infos.items():
            if not self.items.get(key):
                continue  # another rank writes every chunk of this key
            chunks = [
                ChunkRecord(
                    box=item.chunk.box,
                    file=item.file,
                    data_offset=item.data_offset,
                    nbytes=item.nbytes,
                    crc32=crc32[(key, item.file)],
                )
                for item in self.items[key]
            ]
            entries[key] = Entry(
                key=key,
                role=info.role,
                dtype=info.dtype,
                layout=info.layout,
                global_shape=info.global_shape,
                canonical_shape=info.canonical_shape,
                transform=info.transform,
                label=info.label,
                live_keys=info.live_keys or (key,),
                chunks=chunks,
                param_ref=info.param_ref,
                state_path=info.state_path,
                tp_split=info.tp_split,
            )
        return entries


@lru_cache(maxsize=4096)
def _replica_layout(
    label: Label, local_shape: tuple[int, ...]
) -> tuple[Mapping[tuple[int, ...], tuple[Chunk, ...]], CheckpointError | None]:
    """The replica groups a label gives a tensor of ``local_shape``, read-only so the cached value cannot be changed
    through it, and the error that is wrong with the label (``None`` when nothing is). The error is returned rather
    than raised so that a failure is cached too; callers raise it with the key prefixed.

    A key's groups depend only on its label and shape, which do not change during training, and most keys of a model
    share a handful of them; caching here makes every save after the first, and every key after the first of each
    kind, skip the enumeration."""
    rank = len(local_shape)
    for axis, placement in enumerate(label.placements):
        if placement.kind == "shard" and not 0 <= placement.dim < rank:
            return MappingProxyType({}), TopologyError(
                f"distribution axis {axis} shards dim {placement.dim}, out of range for a rank-{rank} tensor"
            )
    groups = {group: tuple(chunks) for group, chunks in replica_groups(chunk_boxes(label, local_shape)).items()}
    return MappingProxyType(groups), None


def _checked_groups(info: TensorInfo) -> Mapping[tuple[int, ...], tuple[Chunk, ...]]:
    """The replica groups of a live tensor, after checking that every shard dim of its label lies within the tensor's
    rank (a ``TopologyError`` otherwise). With the dims in range, the unique boxes (one per replica group) tile the
    global shape by construction, which the topology tests check over random labels. Cached per label and shape
    (``_replica_layout``).
    """
    groups, problem = _replica_layout(info.label, tuple(info.local_shape))
    if problem is not None:
        raise type(problem)(f"{info.key}: {problem}")
    return groups


def _by_key(infos: Iterable[TensorInfo], verb: str) -> dict[str, TensorInfo]:
    """``infos`` by key; two tensors under one key would leave one of them silently not ``verb``."""
    by_key: dict[str, TensorInfo] = {}
    for info in infos:
        if info.key in by_key:
            raise CheckpointError(f"{info.key}: two live tensors have this key; only one of them would be {verb}")
        by_key[info.key] = info
    return by_key


def create_save_plan(
    infos: Iterable[TensorInfo],
    file_for_coord: Callable[[tuple[int, ...]], str],
    owner_of: Callable[[str, list[Chunk]], Chunk | None],
) -> SavePlan:
    """One file per mesh coordinate that writes something; each key's unique boxes assigned to their elected owners.

    ``owner_of(key, replica group)`` returns the group's chunk this process writes, or ``None`` when another process
    writes it, so the election of the writers is the caller's. Every file's safetensors metadata names the format
    (``ttml.format``); which device wrote it is in the index and the file's name.

    Planning pauses the cyclic garbage collector (``_index._gc_paused``): it allocates an object per chunk and
    per file entry, none of which form cycles, and the collections they would trigger rescan all of them.
    """
    with _gc_paused():
        infos = _by_key(infos, "saved")
        owned: dict[str, list[Chunk]] = {}
        for key, info in infos.items():
            info.canonical_shape  # validates the transform against the global shape (raises LayoutError)
            chosen: list[Chunk] = []
            for group in _checked_groups(info).values():
                own = owner_of(key, group)
                if own is not None:
                    chosen.append(own)
            owned[key] = chosen
        coords = sorted({own.mesh_coord for chunks in owned.values() for own in chunks})
        files = [FilePlan(i, c, file_for_coord(c)) for i, c in enumerate(coords)]
        file_of = {c: i for i, c in enumerate(coords)}
        items: dict[str, list[WriteItem]] = {}
        for key, chunks in owned.items():
            nbytes = infos[key].local_nbytes
            per_key = [WriteItem(key, own, file_of[own.mesh_coord], nbytes) for own in chunks]
            for item in per_key:
                files[item.file].items.append(item)
            items[key] = per_key
        dtype_of = {key: info.dtype for key, info in infos.items()}
        for plan in files:
            plan.items.sort(key=lambda it: (-it.nbytes, it.key))
            tensors = [(it.key, dtype_of[it.key], it.chunk.box.sizes, it.nbytes) for it in plan.items]
            plan.header, offsets, plan.data_bytes = build_header(tensors, {"ttml.format": f"{FORMAT}/{VERSION}"})
            for it in plan.items:
                it.data_offset = offsets[it.key][0]
        return SavePlan(infos, files, items)


# --- load -----------------------------------------------------------------------------------------------------------


@dataclass
class ReadItem:
    """Copy ``src`` (a box local to chunk ``chunk`` of the entry) into ``dst`` (a box local to the destination shard)."""

    key: str
    file: int
    chunk: int
    src: Box
    dst: Box
    group: tuple[int, ...]


@dataclass
class FillItem:
    """Zeros for ``dst`` (a box local to the destination shard): padding rows no saved chunk covers."""

    key: str
    dst: Box
    group: tuple[int, ...]


@dataclass
class KeyPlan:
    key: str
    entry: Entry
    info: TensorInfo
    boxes: dict[tuple[int, ...], Box]  # destination box per replica group (global coordinates)
    reads: list[ReadItem]
    fills: list[FillItem]
    fast_path: bool  # every destination shard is exactly one saved chunk


@dataclass
class LoadPlan:
    keys: dict[str, KeyPlan]
    missing: list[str]
    unexpected: list[str]

    @property
    def fast_path_keys(self) -> list[str]:
        return [k for k, p in self.keys.items() if p.fast_path]


def check_chunk_coverage(entry: Entry) -> list[Box]:
    """Verify that ``entry``'s saved chunks tile its global shape exactly, returning their boxes."""
    boxes = [c.box for c in entry.chunks]
    if not boxes_tile(boxes, Box.whole(entry.global_shape)):
        raise CoverageError(
            f"{entry.key}: the checkpoint's {len(boxes)} chunks do not tile its global shape "
            f"{list(entry.global_shape)}; the index is inconsistent"
        )
    return boxes


class _ChunkLookup:
    """The saved chunks of one entry, checked to tile its global shape, and found by the boxes they overlap.

    Chunks that are cells of one grid (every writer here produces such) are found by cell arithmetic; anything else
    is scanned.
    """

    def __init__(self, entry: Entry) -> None:
        self.chunks = entry.chunks
        boxes = check_chunk_coverage(entry)
        self.cell = grid_cell_size(boxes, (0,) * len(entry.global_shape))
        self.by_cell = (
            {tuple(o // s for o, s in zip(c.box.offsets, self.cell)): i for i, c in enumerate(entry.chunks)}
            if self.cell is not None
            else None
        )

    def overlapping(self, box: Box) -> list[int]:
        """Indices of the chunks that may overlap ``box`` (a superset when the chunks are not a grid)."""
        if self.by_cell is None:
            return list(range(len(self.chunks)))
        ranges = [range(o // s, (o + n - 1) // s + 1) for o, n, s in zip(box.offsets, box.sizes, self.cell)]
        found = []
        for cell in product(*ranges):
            index = self.by_cell.get(cell)
            if index is not None:
                found.append(index)
        return found


def _whole_chunk_reads(entry: Entry, info: TensorInfo, boxes: Mapping[tuple[int, ...], Box]) -> list[ReadItem] | None:
    """The reads of a same-layout load whose destination shards are all saved chunks: each shard reads the chunk with
    its box, whole. ``None`` when some shard is not a saved chunk, or the saved boxes repeat or do not add up to the
    global volume; the general path then plans the key, and refuses an inconsistent index.

    This path builds no chunk lookup, so it skips the lookup's tiling check. Distinct saved boxes whose volumes add up
    to the global shape's, every destination box among them, make the destination boxes of the whole world (every
    rank's, in a multi-rank load) the saved boxes exactly, so the saved chunks tile."""
    saved = {c.box: i for i, c in enumerate(entry.chunks)}
    if len(saved) != len(entry.chunks) or sum(c.box.volume for c in entry.chunks) != prod(entry.global_shape):
        return None
    reads = []
    for group, dbox in boxes.items():
        ci = saved.get(dbox)
        if ci is None:
            return None
        whole = Box((0,) * dbox.ndim, dbox.sizes)
        reads.append(ReadItem(info.key, entry.chunks[ci].file, ci, whole, whole, group))
    return reads


@dataclass(frozen=True)
class _Layout:
    """The reads and fills of a key's destination shards, without the key: each read as the position of the saved
    chunk it copies from, the box it copies and where it goes. Keys whose saved chunk boxes, transforms and
    destination shards agree share one, whatever files their chunks are in."""

    reads: tuple[tuple[int, Box, Box, tuple[int, ...]], ...]  # (chunk, src, dst, group)
    fills: tuple[tuple[Box, tuple[int, ...]], ...]  # (dst, group)


def _legacy_pad_transform(entry: Entry, info: TensorInfo) -> Pad | None:
    """Compatibility transform for checkpoints saved before a model declared ``logical_extent``:
    an ``Identity`` entry whose dim-*d* extent equals the tile-padded size ``round_up(logical, 32 * k)``
    of the destination's ``Pad`` transform (covering both parameters and their optimizer state), where ``k`` is
    ``entry.tp_split[d]`` for a TP-sharded tensor or a replicated axis size of ``entry.label`` for a replicated
    tensor (such as DeepSeek's replicated ``tok_emb`` padded to ``32 * tp_size``)."""
    if not isinstance(entry.transform, Identity) or not isinstance(info.transform, Pad):
        return None
    dim = info.transform.dim
    dest_canonical = info.transform.canonical_shape(info.global_shape)
    saved = tuple(entry.canonical_shape)
    if len(saved) != len(dest_canonical) or len(entry.tp_split) != len(saved):
        return None
    if any(saved[i] != dest_canonical[i] for i in range(len(saved)) if i != dim):
        return None
    if saved[dim] <= info.transform.logical:
        return None
    tp_shards = entry.tp_split[dim]
    if tp_shards <= 0:
        return None
    if tp_shards > 1:
        candidate_tp: tuple[int, ...] = (tp_shards,)
    elif len(entry.label.dist_shape) == 1:
        if entry.label.placements[0].kind == "replicate":
            rep = entry.label.dist_shape[0]
            candidate_tp = tuple(k for k in range(1, rep + 1) if rep % k == 0)
        else:
            candidate_tp = (1,)
    else:
        candidate_tp = tuple(
            sorted(
                {
                    1,
                    *(
                        n
                        for p, n in zip(entry.label.placements, entry.label.dist_shape)
                        if p.kind == "replicate" and n > 0
                    ),
                }
            )
        )
    if not any(saved[dim] == ((info.transform.logical + 32 * k - 1) // (32 * k)) * (32 * k) for k in candidate_tp):
        return None
    return Pad(dim, info.transform.logical, saved[dim])


def _plan_layout(
    entry: Entry, info: TensorInfo, boxes: Mapping[tuple[int, ...], Box], same_layout: bool, dest_global
) -> _Layout:
    """The general path of ``plan_key``: every destination shard through the transforms, intersected with the
    saved chunks found by the lookup. Raises ``CoverageError`` naming ``info.key`` when the reads and fills do not
    tile a shard."""
    reads: list[tuple[int, Box, Box, tuple[int, ...]]] = []
    fills: list[tuple[Box, tuple[int, ...]]] = []
    lookup = _ChunkLookup(entry)
    for group, dbox in boxes.items():
        group_reads: list[tuple[int, Box, Box, tuple[int, ...]]] = []
        group_fills: list[tuple[Box, tuple[int, ...]]] = []
        if same_layout:
            pieces = [(dbox, dbox)]
        else:
            pieces = []
            for d_piece, c_piece in info.transform.to_canonical(dbox):
                for c_sub, s_sub in entry.transform.from_canonical(c_piece):
                    pieces.append((d_piece.corresponding(c_sub, c_piece), s_sub))
            for pad_box in info.transform.padding_boxes(dest_global):
                overlap = pad_box.intersect(dbox)
                if overlap is not None:
                    group_fills.append((overlap.relative_to(dbox), group))
        for d_piece, s_piece in pieces:
            for ci in lookup.overlapping(s_piece):
                chunk = entry.chunks[ci]
                overlap = s_piece.intersect(chunk.box)
                if overlap is None:
                    continue
                d_overlap = d_piece.corresponding(overlap, s_piece)
                group_reads.append((ci, overlap.relative_to(chunk.box), d_overlap.relative_to(dbox), group))
        # The saved chunks tile their global shape (checked by the lookup) and a transform's pieces partition the
        # box they map (tested with the transforms), so the reads cannot overlap. Every read and fill lies inside the
        # shard by construction (relative_to raises otherwise), which leaves the total volume to check.
        covered = sum(dst.volume for _, _, dst, _ in group_reads) + sum(dst.volume for dst, _ in group_fills)
        if covered != prod(dbox.sizes):
            raise CoverageError(
                f"{info.key}: the saved chunks do not tile destination shard {dbox} (group {group}); "
                f"{covered} of {prod(dbox.sizes)} elements covered"
            )
        reads.extend(group_reads)
        fills.extend(group_fills)
    return _Layout(tuple(reads), tuple(fills))


def plan_key(
    entry: Entry,
    info: TensorInfo,
    local_coords: set[tuple[int, ...]] | None = None,
    layouts: dict | None = None,
) -> KeyPlan:
    """The reads and fills that build every destination shard of one key from the saved chunks.

    With ``local_coords`` (a multi-rank world), only the replica groups with a coordinate this rank holds are
    planned; the other ranks plan theirs. ``layouts`` caches the reads of each layout (``_Layout``) across the keys
    of one load: a model's keys come in a handful of layouts (every expert's weights and moments share one, say), so
    a reshard plans each layout once and every other key of it only looks up its chunks' files.
    """
    if entry.dtype != info.dtype:
        raise DtypeMismatchError(f"{info.key}: checkpoint holds {entry.dtype} but the live tensor is {info.dtype}")
    dest_global = info.global_shape
    dest_canonical = info.transform.canonical_shape(dest_global)
    legacy_pad = _legacy_pad_transform(entry, info)
    effective_entry = replace(entry, transform=legacy_pad) if legacy_pad is not None else entry
    src_canonical = effective_entry.transform.canonical_shape(entry.global_shape)
    if tuple(src_canonical) != tuple(dest_canonical):
        raise ShapeMismatchError(
            f"{info.key}: canonical shape {list(entry.canonical_shape)} in the checkpoint vs {list(dest_canonical)} in the "
            f"model (global {list(dest_global)} through {info.transform.to_json()}); a different model configuration, "
            f"or a missing layout declaration"
        )
    same_layout = (
        legacy_pad is None and entry.transform == info.transform and tuple(entry.global_shape) == tuple(dest_global)
    )
    groups = _checked_groups(info)
    if local_coords is not None:
        groups = {g: cs for g, cs in groups.items() if any(c.mesh_coord in local_coords for c in cs)}
    boxes = {group: chunks[0].box for group, chunks in groups.items()}
    if same_layout:
        whole = _whole_chunk_reads(entry, info, boxes)
        if whole is not None:
            return KeyPlan(info.key, entry, info, boxes, whole, [], True)
    # Everything the reads depend on except the key and its chunks' files.
    layout_key = (
        tuple(c.box for c in entry.chunks),
        tuple(entry.global_shape),
        effective_entry.transform,
        info.transform,
        same_layout,
        info.label,
        tuple(info.local_shape),
        tuple(boxes),
    )
    layout = layouts.get(layout_key) if layouts is not None else None
    if layout is None:
        layout = _plan_layout(effective_entry, info, boxes, same_layout, dest_global)
        if layouts is not None:
            layouts[layout_key] = layout
    chunks = entry.chunks
    reads = [ReadItem(info.key, chunks[ci].file, ci, src, dst, group) for ci, src, dst, group in layout.reads]
    fills = [FillItem(info.key, dst, group) for dst, group in layout.fills]
    return KeyPlan(info.key, entry, info, boxes, reads, fills, False)


def create_load_plan(
    index: Index,
    infos: Iterable[TensorInfo],
    roles: Iterable[str] | None = None,
    local_coords: set[tuple[int, ...]] | None = None,
) -> LoadPlan:
    """A ``KeyPlan`` per live tensor. Live names resolve through the entries' recorded live keys.

    What is restored is decided by ``infos``: every live tensor passed is planned. The plan lists the live tensors
    without an entry (``missing``) and the entries without a live tensor (``unexpected``); ``load`` judges them under
    ``strict``, over the union of the ranks for the unexpected ones. ``roles`` only scopes the unexpected-key report:
    entries whose role is not in it ("param", "buffer", "optimizer_state") are not reported as unexpected, so a model
    alone loads from a checkpoint that also holds optimizer state. ``None`` means every role. A live tensor that
    resolves to an entry of another role is a ``RoleMismatchError``.

    Planning pauses the cyclic garbage collector, as ``create_save_plan`` does: a reshard allocates several boxes
    and a read item per read.
    """
    with _gc_paused():
        infos = list(_by_key(infos, "loaded").values())
        live_map = index.live_key_map()
        wanted = None if roles is None else set(roles)
        plans: dict[str, KeyPlan] = {}
        missing: list[str] = []
        used: set[str] = set()
        layouts: dict = {}  # the reads of each layout, shared by the keys of this load (plan_key)
        for info in infos:
            entry_key = live_map.get(info.key)
            if entry_key is None:
                for live in info.live_keys:
                    entry_key = live_map.get(live)
                    if entry_key is not None:
                        break
            if entry_key is None:
                missing.append(info.key)
                continue
            entry = index.entries[entry_key]
            if entry.role != info.role:
                raise RoleMismatchError(
                    f"{info.key}: resolves to checkpoint entry {entry_key!r}, a {entry.role!r}, but the live tensor "
                    f"is a {info.role!r}"
                )
            used.add(entry_key)
            plans[info.key] = plan_key(entry, info, local_coords, layouts)
        return LoadPlan(plans, missing, unexpected_keys(index, used, wanted))


def unexpected_keys(index: Index, used: set[str], wanted: set[str] | None) -> list[str]:
    """The entries of the wanted roles no live tensor claimed. A multi-rank load judges this over the union of
    the ranks' claims."""
    return [key for key, entry in index.entries.items() if key not in used and (wanted is None or entry.role in wanted)]
