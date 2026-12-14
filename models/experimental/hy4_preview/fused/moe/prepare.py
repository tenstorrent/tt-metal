# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Routed-expert weight streams of the streamed decode MoE (fused/moe/layout.py) from the checkpoint, on disk.

    python -m models.experimental.hy4_preview.fused.moe.prepare --layers 1 2 3 4 5 --split tp32 --out <dir>

writes, per layer and chip, ``<out>/layer<L>/<split>/chip<cc>.{gate_up,down}.tensorbin`` (host BFP4 tensors,
[1, 1, rows, 256]: one [rows, 32] shard per DRAM bank) and ``manifest.json`` with the time and the bytes.
Splits: tp<N> (chip c holds intermediate channels [c, c + 1) * 2048 / N of every expert), ep (chip c holds the
8 whole experts [8 c, 8 c + 8)) and tp<N>g<G> ("N chips per group": the N * G chips are G groups of N; group g owns
the routed experts [256 g / G, 256 (g + 1) / G) and nobody else holds them; a chip holds 1 / N of each expert of
its group: chip c is slice c // G of group c % G, i.e. on a mesh of N rows x G columns, chips row-major, a group is
a mesh column and the slice is the mesh row. tp8g4 is the 8x4 Galaxy's. The shared expert, 64 pairs like any
expert, lives on ONE group at the same 1 / N (GROUP_SHARED), as the two entries behind that group's experts; the
other groups' files carry two zero entries there, never read, so that all chips' streams have one shape (a mesh
tensor has one shape for all its shards)).

Host only. Run it with TT_METAL_MOCK_CLUSTER_DESC_PATH set (ttnn's host tensor conversion creates the device
context, which opens the board otherwise): every function that packs a stream (``host_stream``: the conversions and
the source check) refuses to start without it (``assert_host_only``).

A layer whose JSON files hold a model record of ANOTHER checkpoint than the one asked for is never converted over:
prepare_layer and prepare_shared_layer raise ModelRecordError before they write anything (the command line exits 2).
A conversion removes the layer's JSON files of its format before its first tensor file and writes them last, so an
interrupted conversion leaves a layer that no reader takes for complete.

Container format 1 (``FORMAT``; what a reader other than fused/moe has to know). A layer of a split is the
directory ``<out>/layer<L>/<split>/``: per chip (row-major on the mesh) two host tensors, ``chip<cc>.gate_up`` and
``chip<cc>.down``, and ``manifest.json``, whose "stamp" (``container_stamp``) names everything below; a loader
compares it with what it is about to read (``check_stamp``) and refuses another container.
  values    BFP4 tiles (576 B) of the BF16 checkpoint's weights (``SOURCE``), rounded once, on the host
            (layout.bfp4_round); the tiles are tiles of W^T, the orientation ttnn.linear holds a weight in
            (gate | up: [hidden k, channel n]; down: [channel k, hidden n])
  shape     [1, 1, rows, 256]: 8 shards [rows, 32], one per DRAM bank; the same bytes of every entry in every bank
  entry     one expert's share on the chip, at byte offset ``entry * stride`` in each bank's shard, both files:
            P pairs of gate / up tile columns (32 intermediate channels each) and the same channels of down
  order     gate_up: bank > entry > item t > K tile > (gate tile, up tile), piece g = pair * S + q (K range q of S)
            in bank g % 8 as item g // 8;  down: bank > entry > output tile column (24 a bank) > K tile (layout.py)
  entries   MoE layer, tp<N> (every chip the channels [c, c + 1) * 2048 / N of every entry): 0 .. 255 the routed
            experts by their id; 256, 257 the shared expert.
            MoE layer, tp<N>g<G> (chip c: group c % G, slice c // G: the channels [s, s + 1) * 2048 / N):
            0 .. 256 / G - 1 the group's routed experts, local id e = routed expert g * 256 / G + e; the next two
            the shared expert on the chips of group ``shared_group`` and ZEROS on every other chip.
            Layer 0 (the dense FFN, tp32 only): 18 entries, slice j of 9 slices of 2048 channels as 2 j, 2 j + 1.
  shared    the shared expert (and a dense slice) is TWO entries, two BFP4 terms: q1 = BFP4(w) and q2 =
            BFP4(w - q1), the value the device computes with is q1 + q2 (layout.two_terms). They are not routed
            experts: fused/moe runs them as always-on plain slots (no clamp, weight 1). A reader that keeps its
            own shared expert reads the routed entries only and skips the entries from ``routed_entries`` on.

Container format 2 (``--order shared``; tp<N>g<G> with N = 8 only): the same entries and values in the SHARED order
(layout.py order "shared"), the form a second reader takes per-expert views of (the prefill stack's routed-expert op,
models/demos/deepseek_v3_d_p/tt/hy4/shared_experts.py). Files ``chip<cc>.gate_up.shared`` ([1, 1, entries * 12288,
256]: per entry the rows of gate^T, then of up^T) and, with ``--kinds gate_up down``, ``chip<cc>.down.shared``
([1, 1, entries * 256, 6144]: per entry the rows of down^T), and ``manifest.shared.json``. They are created on the
device DRAM-INTERLEAVED (load_shared): for the 8 tile columns of gate_up those are the bytes of a format-1 stream
with the tiles of every (bank, entry) block permuted (gate K-major, then up K-major), which fused/moe reads with the
define HY4_GATE_UP_SHARED. A layer's format-1 files stay beside them (the down stream of a layer that shares only
gate | up is the format-1 one). ``files.shared.json`` (``shared_files_path``) holds the sizes and sha256 of the
layer's format-2 files, as files.json does for format 1.

The model record (both formats; hy4_specs/hy4_backbone_decode_spec.md 3.4). The container stamp says what the files
hold, not which checkpoint they were converted from: a layer of the preview and the same layer of tencent/Hy4 have
equal stamps and equal sizes. So beside "stamp", manifest.json / files.json (format 1) and manifest.shared.json /
files.shared.json (format 2) carry "model": the checkpoint's identity (``checkpoint.CheckpointInfo.stamp()``: family,
name, Hub revision, fingerprint of the embedding) and "source", a sampled hash of each checkpoint tensor the files
are made of (``source_hashes``). The loaders (``check_stamp``, ``load_shared``, layer_mlp/program.py load_streams)
take ``model=``:
  "backbone"   (the default) the record must name the run's checkpoint, $HY4_HF_MODEL (``checkpoint()``); a process
               without HY4_HF_MODEL raises, it never skips the check
  a dict       the record must name that identity (the preview's MTP layer: fused/mtp/weights.py model_record)
  None         no record is checked: the caller's own stamp covers the files (fused/dfly2/weights.py, whose drafter
               stamp names its backbone)
A missing record is refused (files from before the record: fused/model/convert.py --adopt-model writes it after a
source check), so is a record of another name or fingerprint; the revisions are compared when both are known. The
"source" hashes are compared by ``convert.py --verify --source`` only, never at load. container_stamp() itself does
not change: the drafter's stamp on disk embeds it (fused/dfly2/weights.py layout_stamp), and the files' bytes are the
same; trees from before the record ignore the key (stamp_difference compares the wanted stamp's keys only).

BFP8 (a diagnostic, off by default: ``--dtype bfloat8_b``, format 2 only). The same entries, order and shapes with the
values rounded once to BFP8 (1,088 B tiles) instead of BFP4; the shared expert's two BFP4 terms are stored as BFP8
(exact). The stamp's "dtype" is "bfloat8_b" (and its "rounding" and "entry_bytes_per_bank" follow), so a BFP4 reader
(``load_shared`` with the default dtype) refuses these files and a BFP8 reader refuses BFP4 ones. Only the prefill
stack's sliced routed experts on the stock op read them (fused/moe/shared.py HY4_SHARED_BFP8_LAYERS); the decode
program and the prefill ``unit`` program read BFP4 only. Keep them in a directory of their own. They carry the model
record as the BFP4 files do.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import torch

import ttnn

from . import layout as L

DEFAULT_OUT = os.environ.get("HY4_MOE_STREAMS", "generated/hy4_preview/moe_streams")
MOCK_ENV = "TT_METAL_MOCK_CLUSTER_DESC_PATH"


def assert_host_only() -> None:
    """Refuse to pack a stream without the simulated cluster: ttnn's host BFP4 conversion creates the device context,
    and without $TT_METAL_MOCK_CLUSTER_DESC_PATH that opens the board. Raised explicitly (python -O keeps it)."""
    if not os.environ.get(MOCK_ENV):
        raise AssertionError(
            f"host only: set {MOCK_ENV} (ttnn's host BFP4 conversion opens the board without it); nothing was read "
            f"or written"
        )


# A layer stored under another layer's number (the preview's MTP layer as layer 78, fused/mtp/weights.py) reads its
# tensors under other names: ``renamed`` sets the map every checkpoint read of this module goes through.
_RENAME = None


@contextmanager
def renamed(mapping):
    """Inside: every tensor name this module reads from the checkpoint is ``mapping(name)``."""
    global _RENAME
    before, _RENAME = _RENAME, mapping
    try:
        yield
    finally:
        _RENAME = before


def source_name(name: str) -> str:
    """The checkpoint's name of a tensor this module asks for by its layer name (``renamed``)."""
    return _RENAME(name) if _RENAME is not None else name


def _checkpoint_root() -> Path:
    return Path(os.environ["HY4_HF_MODEL"])


def _weight_map(root: Path) -> dict:
    return json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]


def checkpoint_tensors(names):
    """Tensors by name from the BF16 checkpoint in $HY4_HF_MODEL, as stored (BF16)."""
    import safetensors

    root = _checkpoint_root()
    weight_map = _weight_map(root)
    out = []
    for name in names:
        name = source_name(name)
        with safetensors.safe_open(str(root / weight_map[name]), framework="pt") as f:
            out.append(f.get_tensor(name))
    return out


def checkpoint_slice(name, *index):
    """Part of a checkpoint tensor (``index``: one slice a leading dimension), read by slice from $HY4_HF_MODEL: an
    expert of a [256, ..] tensor without reading the other 255. Returns (tensor, full shape, dtype string)."""
    import safetensors

    root = _checkpoint_root()
    name = source_name(name)
    with safetensors.safe_open(str(root / _weight_map(root)[name]), framework="pt") as f:
        part = f.get_slice(name)
        shape = [int(v) for v in part.get_shape()]
        return (part[index] if index else part[:]), shape, part.get_dtype()


def _terms(gate_up, down, terms):
    """Entries as `terms` BFP4 terms each (layout.two_terms), fp32."""
    if terms == 1:
        return gate_up, down
    return L.two_terms(gate_up.float()), L.two_terms(down.float())


def layer_experts(layer, shared=False, shared_terms=2):
    """(gate_up_proj [256, 4096, 6144], down_proj [256, 6144, 2048]) of a layer, BF16. shared: the shared expert
    appended from entry 256 on (the streamed program runs it as one more, always-on, plain union slot), as
    shared_terms BFP4 terms (2: entries 256 and 257, the accuracy of BFP8)."""
    prefix = f"model.layers.{layer}.mlp."
    gate_up, down = checkpoint_tensors([prefix + "experts.gate_up_proj", prefix + "experts.down_proj"])
    if shared:
        g, u, d = checkpoint_tensors([prefix + f"shared_experts.{n}_proj.weight" for n in ("gate", "up", "down")])
        sg, sd = _terms(torch.cat((g, u), dim=0)[None], d[None], shared_terms)
        gate_up = torch.cat((gate_up, sg.to(gate_up.dtype)), dim=0)
        down = torch.cat((down, sd.to(down.dtype)), dim=0)
    return gate_up, down


def dense_experts(layer=0, terms=2):
    """The dense FFN of layer 0 as 9 slices of 2048 intermediate channels in the experts' form, each as `terms`
    BFP4 terms: (gate_up [9 terms, 4096, 6144], down [9 terms, 6144, 2048])."""
    prefix = f"model.layers.{layer}.mlp."
    g, u, d = checkpoint_tensors([prefix + f"{n}_proj.weight" for n in ("gate", "up", "down")])
    I = L.INTERMEDIATE
    n = g.shape[0] // I
    gate_up = torch.cat((g.reshape(n, I, -1), u.reshape(n, I, -1)), dim=1)
    down = d.reshape(d.shape[0], n, I).permute(1, 0, 2).contiguous()
    return _terms(gate_up, down, terms)


GROUP_SHARED = 3  # tp<N>g<G>: the group whose chips hold the shared expert (not the root chip's column 0)
FORMAT = 1  # the container's format number: any change of the files' bytes, or of what an entry is, is a new number
SOURCE = "bf16"  # what the values are converted from: the BF16 checkpoint in $HY4_HF_MODEL (the only source here)
DTYPE = "bfloat4_b"  # the values' block format (the default container); format 2 also has "bfloat8_b" (the docstring)
SHARED_DTYPES = {"bfloat4_b": ttnn.bfloat4_b, "bfloat8_b": ttnn.bfloat8_b}
TILE_BYTES = {"bfloat4_b": 576, "bfloat8_b": 1088}
SHARED_TERMS = 2  # BFP4 terms of the shared expert and of a dense slice (layout.two_terms)
ROUTED = 256


def split_groups(split):
    """tp<N>g<G> -> (N, G); None for the other splits."""
    if split.startswith("tp") and "g" in split:
        n, g = split[2:].split("g")
        return int(n), int(g)
    return None


def chip_group(split, chip):
    """tp<N>g<G>: (group, slice) of chip ``chip`` (row-major on a mesh of N rows x G columns: column, row)."""
    _, groups = split_groups(split)
    return chip % groups, chip // groups


def group_experts(split, group, routed=256):
    """tp<N>g<G>: (expert_base, expert_count) of a group among ``routed`` routed experts."""
    _, groups = split_groups(split)
    assert routed % groups == 0
    return group * (routed // groups), routed // groups


def chip_union(split, chip, indices, weights, routed=256, shared_group=GROUP_SHARED):
    """tp<N>g<G>: what chip ``chip`` runs for the rows' picks (indices, weights [T, K]): (local ids of its stream
    entries, weights [T, U], n_plain): its group's part of the union (layout.union_of, the hub's mirror), and on
    the shared expert's group one plain slot more (entry ``expert_count``, weight 1). An empty list is a chip with
    nothing to do: its partial is zero."""
    group, _ = chip_group(split, chip)
    base, count = group_experts(split, group, routed)
    ids, w = L.union_of(indices, weights, expert_base=base, expert_count=count)
    if group != shared_group:
        return ids, w, 0
    return ids + [count], torch.cat((w, torch.ones(w.shape[0], 1)), dim=1), 1


def split_share(split):
    if split == "ep":
        return L.ep_share()
    groups = split_groups(split)
    return L.tp_share(groups[0] if groups else int(split[2:]))


def split_chips(split):
    if split == "ep":
        return 32
    groups = split_groups(split)
    return groups[0] * groups[1] if groups else int(split[2:])


def chip_weights(gate_up, down, split, chip, experts=None, routed=256, shared_group=GROUP_SHARED):
    """The chip's share (gate, up [E, I_c, 6144], down [E, 6144, I_c]) as fp32. experts: only these (global ids,
    for a tensor-parallel split).
    tp<N>g<G>: the chip's slice of its group's ``routed`` / G experts (local ids 0 ..), then the entries behind the
    routed ones (the shared expert's terms): the chip's slice of them on group ``shared_group``, zeros elsewhere."""
    I = L.INTERMEDIATE
    if split == "ep":
        sel = slice(8 * chip, 8 * chip + 8)
        return gate_up[sel, :I].float(), gate_up[sel, I:].float(), down[sel].float()
    if split_groups(split):
        assert experts is None
        n, _ = split_groups(split)
        I = gate_up.shape[1] // 2
        group, part = chip_group(split, chip)
        base, count = group_experts(split, group, routed)
        c0, c1 = part * I // n, (part + 1) * I // n
        # (the slice first: the copies are of the chip's share only)
        own = lambda w, cut: torch.cat((cut(w[base : base + count]), cut(w[routed:])), dim=0).float()
        gate = own(gate_up, lambda w: w[:, c0:c1])
        up = own(gate_up, lambda w: w[:, I + c0 : I + c1])
        dn = own(down, lambda w: w[:, :, c0:c1])
        if group != shared_group:
            for w in (gate, up, dn):
                w[count:] = 0.0
        return gate, up, dn
    # (a tensor-parallel chip's channels: the same slice of every entry, the shared expert and the dense FFN's
    # entries included)
    n = int(split[2:])
    c0, c1 = chip * I // n, (chip + 1) * I // n
    e = slice(None) if experts is None else experts
    return gate_up[e, c0:c1].float(), gate_up[e, I + c0 : I + c1].float(), down[e][:, :, c0:c1].float()


FORMAT_SHARED = 2  # the container in the shared order (the module docstring)


def shared_stamp(split, kinds=("gate_up",), shared_group=GROUP_SHARED, source=SOURCE, dtype=DTYPE) -> dict:
    """container_stamp of a layer's files in the shared order (format 2): the entries of format 1, another order.
    dtype "bfloat8_b": the BFP8 container (the module docstring); the default stamp is unchanged."""
    assert dtype in SHARED_DTYPES, dtype
    groups = split_groups(split)
    assert groups and groups[0] == L.BANKS, "the shared order is the 1/8 slice of a grouped split"
    stamp = container_stamp(split, shared_group=shared_group, source=source)
    stamp["format"] = FORMAT_SHARED
    stamp["kinds"] = list(kinds)
    stamp["placement"] = "DRAM interleaved"
    stamp["order"] = {
        "gate_up": "entry > (gate, up) > K tile row > tile column (= bank)",
        "down": "entry > K tile row > output tile column (bank = column % 8)",
    }
    if dtype != DTYPE:
        stamp["dtype"] = dtype
        stamp["rounding"] = "host, once: BFP8 of the source value"
        scale = TILE_BYTES[dtype] // 64, TILE_BYTES[DTYPE] // 64  # (exact: 17 / 9 of a BFP4 tile's bytes)
        stamp["entry_bytes_per_bank"] = {k: v * scale[0] // scale[1] for k, v in stamp["entry_bytes_per_bank"].items()}
    return stamp


def shared_paths(out, layer, split, chip):
    d = Path(out) / f"layer{layer}" / split
    return {k: d / f"chip{chip:02d}.{k}.shared.tensorbin" for k in ("gate_up", "down")}


def shared_manifest_path(out, layer, split) -> Path:
    return Path(out) / f"layer{layer}" / split / "manifest.shared.json"


def shared_files_path(out, layer, split) -> Path:
    """files.shared.json: the sizes and sha256 of a layer's format-2 files (written by prepare_shared_layer, or by
    fused/model/convert.py --order shared --adopt-model for files from before it)."""
    return Path(out) / f"layer{layer}" / split / "files.shared.json"


def file_sha256(path, chunk=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                return h.hexdigest()
            h.update(block)


def shared_file_names(split, kinds, chips=None) -> list:
    chips = split_chips(split) if chips is None else chips
    return [shared_paths(".", 0, split, chip)[kind].name for chip in range(chips) for kind in kinds]


def shared_files_record(out, layer, split, kinds, threads=16) -> dict:
    """{file name: [size, sha256]} of a layer's format-2 files of ``kinds``."""
    d = Path(out) / f"layer{layer}" / split
    names = shared_file_names(split, kinds)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        digests = list(pool.map(lambda n: file_sha256(d / n), names))
    return {n: [(d / n).stat().st_size, s] for n, s in zip(names, digests)}


def write_json(path: Path, record: dict) -> None:
    """Write a JSON file by rename: a reader never sees half a file, and a file that is a hard link of another
    directory's (the preview's weight sets are) is replaced here only, the other directory keeps its own."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(path)


def refuse_other_checkpoint(paths, model) -> None:
    """Spec 3.4 item 5 at the writer: raise ModelRecordError when one of a layer's JSON files (``paths``) holds a
    record that names another checkpoint than ``model``'s (``model_identity``), before anything is written: files of
    another checkpoint are never converted over. A file without a record, a missing or unreadable file, and
    model=None pass (none of them names another checkpoint)."""
    want = model_identity(model)
    if want is None:
        return
    for path in map(Path, paths):
        try:
            have = json.loads(path.read_text()).get(RECORD) if path.is_file() else None
        except ValueError:
            have = None
        diff = model_difference(have, want) if have else {}
        if diff:
            raise ModelRecordError(
                f"{path} holds weights of {have.get('name')} (fingerprint {have.get('fingerprint')}), this run converts "
                f"{want.get('name')} (fingerprint {want.get('fingerprint')}), (on disk, wanted): {diff}; nothing is "
                f"written: give another --out (another checkpoint's files are not converted over)"
            )


def _unlink(paths) -> None:
    """Remove a layer's JSON files before its first tensor file is rewritten: until they are written again at the end,
    no reader (convert.state / shared_state, the loaders) takes the layer for complete."""
    for path in paths:
        Path(path).unlink(missing_ok=True)


def prepare_shared_layer(out, layer, split="tp8g4", kinds=("gate_up",), model="backbone", dtype=DTYPE):
    """A MoE layer's files in the shared order (format 2), next to its format-1 files. ``model``: the record written
    beside the stamp (module docstring; "backbone": the run's checkpoint, None: none). Writes manifest.shared.json
    and files.shared.json. Refuses (ModelRecordError, nothing written) a layer whose JSON files name another
    checkpoint. dtype: the block format (module docstring: BFP8)."""
    assert_host_only()
    share = split_share(split)
    t0 = time.time()
    json_paths = (shared_files_path(out, layer, split), shared_manifest_path(out, layer, split))
    refuse_other_checkpoint(json_paths, model)
    record = model_record(model, layer)
    gate_up, down = layer_experts(layer, shared=True)
    _unlink(json_paths)
    nbytes = 0
    for chip in range(split_chips(split)):
        gate, up, dn = chip_weights(gate_up, down, split, chip)
        paths = shared_paths(out, layer, split, chip)
        paths["gate_up"].parent.mkdir(parents=True, exist_ok=True)
        streams = {
            "gate_up": lambda: L.gate_up_stream(gate, up, share, order="shared"),
            "down": lambda: L.down_stream(dn, share, order="shared"),
        }
        for kind in kinds:
            # (the default container: host_stream's own BFP4, the call as before)
            stream = streams[kind]()
            packed = host_stream(stream) if dtype == DTYPE else host_stream(stream, SHARED_DTYPES[dtype])
            ttnn.dump_tensor(str(paths[kind]), packed)
            nbytes += paths[kind].stat().st_size
    info = {
        "layer": layer,
        "split": split,
        "entries": int(gate.shape[0]),
        "chips": split_chips(split),
        "seconds_total": round(time.time() - t0, 1),
        "bytes": nbytes,
        "bytes_per_chip": nbytes // split_chips(split),
        "stamp": shared_stamp(split, kinds=kinds, dtype=dtype),
    }
    if record is not None:
        info[RECORD] = record
    files = {
        "layer": layer,
        "split": split,
        "complete": True,
        "kinds": list(kinds),
        "bytes": nbytes,
        "files": shared_files_record(out, layer, split, kinds),
        "stamp": info["stamp"],
    }
    if record is not None:
        files[RECORD] = record
    # (both JSON files were removed before the first tensor file; files.shared.json first, manifest.shared.json
    # last: a layer whose manifest.shared.json is there was written whole by this conversion)
    write_json(shared_files_path(out, layer, split), files)
    write_json(shared_manifest_path(out, layer, split), info)
    return info


def check_shared_stamp(
    out, layer, split="tp8g4", kinds=("gate_up",), shared_group=GROUP_SHARED, model="backbone", dtype=DTYPE
):
    """Refuse a layer's shared-order files unless they are the container this run reads (stamp, its dtype included:
    a BFP8 layer is never read as BFP4, nor the reverse; the kinds asked for among the file's) and, by ``model``
    (module docstring), converted from the run's checkpoint. Returns the manifest."""
    path = shared_manifest_path(out, layer, split)
    info = json.loads(path.read_text()) if path.is_file() else {}
    have = info.get("stamp")
    want = shared_stamp(split, kinds=kinds, shared_group=shared_group, dtype=dtype)
    diff = stamp_difference(have, {k: v for k, v in want.items() if k != "kinds"})
    assert not diff, f"{path.parent} holds another shared-order container than this run reads: {diff}"
    assert set(kinds) <= set(have["kinds"]), (kinds, have["kinds"])
    check_model(info.get(RECORD), model, path, order="shared")
    return info


def load_shared(
    mesh_device,
    out,
    layer,
    split="tp8g4",
    kinds=("gate_up",),
    shared_group=GROUP_SHARED,
    model="backbone",
    dtype=DTYPE,
):
    """{kind: mesh tensor} of a layer's shared-order files, one shard a chip, DRAM INTERLEAVED (the files' stamp and
    model record checked first: check_shared_stamp). The gate_up tensor is what both readers take: fused/moe as its
    gate | up stream (define HY4_GATE_UP_SHARED), the prefill stack through per-expert views. dtype: the container's
    block format (module docstring: BFP8)."""
    check_shared_stamp(out, layer, split, kinds=kinds, shared_group=shared_group, model=model, dtype=dtype)
    chips = mesh_device.get_num_devices()
    tensors = {}
    for kind in kinds:
        shards = [ttnn.load_tensor(str(shared_paths(out, layer, split, chip)[kind])) for chip in range(chips)]
        assert all(s.dtype == SHARED_DTYPES[dtype] for s in shards), (out, layer, kind, shards[0].dtype, dtype)
        host = ttnn.from_host_shards(shards, mesh_device.shape)
        tensors[kind] = ttnn.to_device(host, mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return tensors


def container_stamp(split, dense=False, shared_group=GROUP_SHARED, source=SOURCE) -> dict:
    """What a layer's files of ``split`` hold (the container format in this module's docstring), as plain values:
    prepare_layer writes it into manifest.json, check_stamp compares it before a layer's streams are loaded.
    dense: the layer is the dense FFN. shared_group: the group that holds the shared expert (a grouped split)."""
    share, groups = split_share(split), split_groups(split)
    assert not (dense and (groups or split == "ep")), "the dense FFN is stored as tp32"
    if dense:
        routed, plain, group = 0, 9 * SHARED_TERMS, None
    elif split == "ep":
        routed, plain, group = 8, 0, None
    elif groups:
        routed, plain, group = ROUTED // groups[1], SHARED_TERMS, int(shared_group)
    else:
        routed, plain, group = ROUTED, SHARED_TERMS, None
    return {
        "format": FORMAT,
        "split": split,
        "kind": "dense" if dense else "moe",
        "chips": split_chips(split),
        "P": share.P,
        "S": share.S,
        "entries": routed + plain,
        "routed_entries": routed,
        "shared_entries": [] if dense else list(range(routed, routed + plain)),
        "shared_terms": 0 if dense or split == "ep" else SHARED_TERMS,
        "shared_group": group,
        "dense_slices": 9 if dense else 0,
        "dense_terms": SHARED_TERMS if dense else 0,
        "dtype": "bfloat4_b",
        "source": source,
        "rounding": "host, once: BFP4 of the source value",
        "tiles": "of W^T",
        "order": {
            "gate_up": "bank > entry > item > K tile > (gate, up)",
            "down": "bank > entry > output tile column > K tile",
        },
        "entry_bytes_per_bank": {"gate_up": share.gate_up_stride, "down": share.down_stride},
    }


def manifest_path(out, layer, split) -> Path:
    return Path(out) / f"layer{layer}" / split / "manifest.json"


def read_stamp(out, layer, split):
    """The stamp a layer's files were written with; None for files from before the container had one."""
    path = manifest_path(out, layer, split)
    return json.loads(path.read_text()).get("stamp") if path.is_file() else None


def stamp_difference(have, want) -> dict:
    """{field: (on disk, wanted)} of every field that differs; {} when the files are what the reader expects."""
    if have is None:
        return {"stamp": (None, "format %d" % want["format"])}
    return {k: (have.get(k), want[k]) for k in want if have.get(k) != want[k]}


def check_stamp(out, layer, split, dense=False, shared_group=GROUP_SHARED, source=SOURCE, model="backbone") -> dict:
    """Refuse a layer's files unless they are the container this run reads: the split, its share (P, S), the
    entries and which of them are routed, the shared expert's group and terms, the format, the dtype, the order
    and the source. Equal file sizes do not say so: with another shared group the shared expert's plain slot
    would read the zero entries and the shared expert would drop out of the layer's output without an error.
    Then the model record (``model``, module docstring): files of another checkpoint have the same stamp."""
    want = container_stamp(split, dense=dense, shared_group=shared_group, source=source)
    have = read_stamp(out, layer, split)
    where = manifest_path(out, layer, split)
    assert have is not None, (
        f"{where} has no container stamp: these files are from before the format had one. "
        f"fused/model/convert.py --stamp checks them against their manifest and writes it"
    )
    diff = stamp_difference(have, want)
    assert not diff, f"{where.parent} holds another expert container than this run reads, (on disk, wanted): {diff}"
    check_model(read_model(out, layer, split), model, where)
    return have


# ---------------------------------------------------------------------------------------------------------------
# The model record (module docstring)
# ---------------------------------------------------------------------------------------------------------------
RECORD = "model"  # the record's key in manifest.json, files.json, manifest.shared.json and files.shared.json
IDENTITY = ("family", "name", "revision", "fingerprint")  # checkpoint.CheckpointInfo.stamp()'s fields
SAMPLE_ROWS = 64  # rows of a tensor a source hash covers at each of three places (start, middle, end)


class ModelRecordError(AssertionError):
    """Expert files whose model record is missing or names another checkpoint. An AssertionError, as the stamp's
    refusals are, so that a caller that handles a refused container handles this one too; raised explicitly (not
    by ``assert``), so that python -O does not drop it."""


def model_identity(model):
    """The identity ``model`` asks the files' record for (module docstring): "backbone" -> the run's checkpoint;
    a dict -> its IDENTITY fields; None -> None (no check)."""
    if model is None:
        return None
    if isinstance(model, str):
        assert model == "backbone", f"model={model!r}: 'backbone', a record (dict) or None"
        from models.experimental.hy4_preview import checkpoint as CK

        try:
            return CK.checkpoint().stamp()
        except CK.NoCheckpointError as e:
            raise CK.NoCheckpointError(
                f"{e}: expert files are checked against the run's checkpoint (model='backbone'); set "
                f"{CK.ROOT_ENV}, or pass model=None where the caller's own stamp covers the files"
            ) from None
    return {k: model.get(k) for k in IDENTITY}


def model_difference(have, want) -> dict:
    """{field: (record on disk, wanted)} of the identity fields that differ: name and fingerprint always, revision
    when both sides know one. {} when the record is the wanted checkpoint's."""
    diff = {k: (have.get(k), want.get(k)) for k in ("name", "fingerprint") if have.get(k) != want.get(k)}
    if have.get("revision") and want.get("revision") and have["revision"] != want["revision"]:
        diff["revision"] = (have["revision"], want["revision"])
    return diff


ADOPT_HINT = {
    "paired": "python -m models.experimental.hy4_preview.fused.model.convert --adopt-model",
    "shared": "python -m models.experimental.hy4_preview.fused.model.convert --order shared --adopt-model",
}


def check_model(have, model, where, order="paired") -> None:
    """Refuse a record (``have``: the "model" value of a layer's JSON, None when absent) that is not the checkpoint
    ``model`` asks for (``model_identity``)."""
    want = model_identity(model)
    if want is None:
        return
    if not have:
        raise ModelRecordError(
            f"{where} has no model record: the files do not say which checkpoint they were converted from. Adopt "
            f"them after their source check: {ADOPT_HINT[order]} (the preview's MTP layer: python -m "
            f"models.experimental.hy4_preview.fused.mtp.weights --adopt-model, "
            f"fused/serve/agentx/prepare_mtp_shared.py --adopt-model)"
        )
    diff = model_difference(have, want)
    if diff:
        raise ModelRecordError(
            f"{where} holds weights of {have.get('name')} (fingerprint {have.get('fingerprint')}, revision "
            f"{have.get('revision')}), this run's checkpoint is {want.get('name')} (fingerprint "
            f"{want.get('fingerprint')}, revision {want.get('revision')}); (on disk, wanted): {diff}"
        )


def read_model(out, layer, split):
    """The model record of a layer's format-1 files (manifest.json); None without one."""
    path = manifest_path(out, layer, split)
    return json.loads(path.read_text()).get(RECORD) if path.is_file() else None


def source_tensor_names(layer, dense=False, shared=True) -> list:
    """The checkpoint tensors (layer names, before ``renamed``) a layer's expert files are made of."""
    prefix = f"model.layers.{layer}.mlp."
    if dense:
        return [prefix + f"{n}_proj.weight" for n in ("gate", "up", "down")]
    names = [prefix + "experts.gate_up_proj", prefix + "experts.down_proj"]
    return names + ([prefix + f"shared_experts.{n}_proj.weight" for n in ("gate", "up", "down")] if shared else [])


def _sample_slices(shape) -> list:
    """Where a source hash reads a tensor: SAMPLE_ROWS rows of the first index's start, middle and end (3-D: rows of
    dimension 1 of three experts; 2-D: three row blocks)."""
    if len(shape) >= 3:
        rows = slice(0, min(SAMPLE_ROWS, shape[1]))
        return [(slice(i, i + 1), rows) for i in sorted({0, shape[0] // 2, shape[0] - 1})]
    n = min(SAMPLE_ROWS, shape[0])
    return [(slice(a, a + n),) for a in sorted({0, max(0, shape[0] // 2 - n // 2), shape[0] - n})]


def source_hash(name) -> str:
    """A sampled hash of a checkpoint tensor's bytes (by slice; a few MB): its name as read, dtype, shape and
    SAMPLE_ROWS rows at three places."""
    _, shape, dtype = checkpoint_slice(name, slice(0, 0))
    h = hashlib.sha256(f"{source_name(name)} {dtype} {shape}".encode())
    for index in _sample_slices(shape):
        part, _, _ = checkpoint_slice(name, *index)
        h.update(part.contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:32]


def source_hashes(layer, dense=False, shared=True) -> dict:
    """{checkpoint tensor name: source_hash} of a layer's expert tensors."""
    return {source_name(n): source_hash(n) for n in source_tensor_names(layer, dense, shared)}


def model_record(model, layer, dense=False, how="conversion", **extra):
    """The record written beside a layer's stamp (module docstring): ``model_identity(model)``, the source hashes and
    how it was written ("conversion" | "adoption"); None for model=None."""
    identity = model_identity(model)
    if identity is None:
        return None
    return {**identity, "source": source_hashes(layer, dense), "written": how, **extra}


# ---------------------------------------------------------------------------------------------------------------
# The source check (spec 3.4 item 6): an entry of a chip's file derived again from the checkpoint, alone
# ---------------------------------------------------------------------------------------------------------------
def source_samples(layer, split, dense=False, shared_group=GROUP_SHARED) -> list:
    """(chip, entry) pairs the source check derives again for a layer: two routed entries on chips of different
    groups (tp<N>g<G>) or different chips (tp<N>), the shared expert's two entries on a chip that holds it (and,
    grouped, one of the zero entries of another group); dense: the two terms of a slice on each of two chips.
    The pairs move with the layer, so that a whole set covers many chips and entries."""
    groups = split_groups(split)
    if dense:
        chips = split_chips(split)
        a, b = layer % chips, (layer * 5 + chips // 2) % chips
        b = b if b != a else (a + 1) % chips
        j, k = (layer * 7) % 9, (layer * 7 + 4) % 9
        return [(a, 2 * j), (a, 2 * j + 1), (b, 2 * k), (b, 2 * k + 1)]
    assert split != "ep", "the source check knows the tensor-parallel splits (no ep set exists)"
    if groups:
        n, g = groups
        count = ROUTED // g
        a = shared_group + g * (layer % n)  # a chip of the shared expert's group
        other = (shared_group + 1 + layer % (g - 1)) % g
        b = other + g * ((layer * 3 + 1) % n)  # a chip of another group
        return [(a, (layer * 7) % count), (b, (layer * 13 + 5) % count), (a, count), (a, count + 1), (b, count)]
    chips = split_chips(split)
    a, b = layer % chips, (layer * 5 + chips // 2) % chips
    b = b if b != a else (a + 1) % chips
    return [(a, (layer * 7) % ROUTED), (b, (layer * 13 + 5) % ROUTED), (a, ROUTED), (a, ROUTED + 1)]


def _runs(ids):
    """Consecutive runs of sorted ids: [(first, last + 1)]."""
    runs = []
    for i in sorted(ids):
        if runs and runs[-1][1] == i:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1])
    return [tuple(r) for r in runs]


def source_entries(layer, split, chip, entries, dense=False, shared_group=GROUP_SHARED):
    """(gate, up [E, c, 6144], down [E, 6144, c]) fp32 of a chip's ``entries`` as prepare_layer derives them
    (layer_experts / dense_experts, then chip_weights), reading only what those entries need from $HY4_HF_MODEL:
    a routed expert's channels of the chip by slice, the shared expert (its two BFP4 terms are computed on the whole
    expert, then cast to the routed tensors' dtype, as layer_experts does), a dense slice's rows (its two terms on
    the slices asked for together, as dense_experts does on all nine)."""
    I = L.INTERMEDIATE
    entries = [int(e) for e in entries]
    groups = split_groups(split)
    prefix = f"model.layers.{layer}.mlp."
    if dense:
        assert not groups and split != "ep", "the dense FFN is stored as tp32"
        n = split_chips(split)
        c0, c1 = chip * I // n, (chip + 1) * I // n
        slices = sorted({e // 2 for e in entries})
        g = [checkpoint_slice(prefix + "gate_proj.weight", slice(j * I, (j + 1) * I))[0] for j in slices]
        u = [checkpoint_slice(prefix + "up_proj.weight", slice(j * I, (j + 1) * I))[0] for j in slices]
        d = [checkpoint_slice(prefix + "down_proj.weight", slice(None), slice(j * I, (j + 1) * I))[0] for j in slices]
        gate_up, down = _terms(torch.cat((torch.stack(g), torch.stack(u)), dim=1), torch.stack(d), SHARED_TERMS)
        at = [2 * slices.index(e // 2) + e % 2 for e in entries]
        return gate_up[at, c0:c1].float(), gate_up[at, I + c0 : I + c1].float(), down[at][:, :, c0:c1].float()
    if groups:
        n, _ = groups
        group, part = chip_group(split, chip)
        base, count = group_experts(split, group)
        c0, c1 = part * I // n, (part + 1) * I // n
        holds_shared = group == shared_group
    else:
        n = split_chips(split)
        base, count = 0, ROUTED
        c0, c1 = chip * I // n, (chip + 1) * I // n
        holds_shared = True
    routed = [base + e for e in entries if e < count]
    got, dtype = {}, None
    for a, b in _runs(routed):
        gu, _, _ = checkpoint_slice(prefix + "experts.gate_up_proj", slice(a, b), slice(c0, c1))
        up, _, _ = checkpoint_slice(prefix + "experts.gate_up_proj", slice(a, b), slice(I + c0, I + c1))
        dn, _, _ = checkpoint_slice(prefix + "experts.down_proj", slice(a, b), slice(None), slice(c0, c1))
        dtype = gu.dtype
        for k, x in enumerate(range(a, b)):
            got[x] = (gu[k], up[k], dn[k])
    terms = None
    if holds_shared and any(e >= count for e in entries):
        if dtype is None:  # (the routed tensors' dtype: layer_experts casts the two terms to it)
            dtype = checkpoint_slice(prefix + "experts.gate_up_proj", slice(0, 1), slice(0, 1))[0].dtype
        sg, su, sd = checkpoint_tensors([prefix + f"shared_experts.{k}_proj.weight" for k in ("gate", "up", "down")])
        sgu, sdn = _terms(torch.cat((sg, su), dim=0)[None], sd[None], SHARED_TERMS)
        sgu, sdn = sgu.to(dtype), sdn.to(dtype)
        terms = [(sgu[t, c0:c1], sgu[t, I + c0 : I + c1], sdn[t][:, c0:c1]) for t in range(SHARED_TERMS)]
    gate, up, down = [], [], []
    for e in entries:
        if e < count:
            w = got[base + e]
        elif terms is not None:
            w = terms[e - count]
        else:  # (a group without the shared expert: zero entries)
            w = (torch.zeros(c1 - c0, L.HIDDEN), torch.zeros(c1 - c0, L.HIDDEN), torch.zeros(L.HIDDEN, c1 - c0))
        gate.append(w[0].float())
        up.append(w[1].float())
        down.append(w[2].float())
    return torch.stack(gate), torch.stack(up), torch.stack(down)


def entry_bytes(stamp, kind) -> int:
    """Bytes of one entry in a chip's file of ``kind`` (both formats: an entry is a contiguous block of tile rows)."""
    return L.BANKS * int(stamp["entry_bytes_per_bank"][kind])


def _stream_bytes(gate, up, down, split, kind, order) -> bytes:
    """The payload (tile bytes, no header) of the stream of ``kind`` made of these entries, through ttnn's BFP4
    packing as prepare_layer writes it (a temporary file under $TMPDIR, removed at once: one entry, 1.8 MB, or in
    the whole-chip fallback one chip's stream, at most 117 MB; never in the directory checked, where only JSON files
    are written)."""
    share = split_share(split)
    stream = L.gate_up_stream(gate, up, share, order=order) if kind == "gate_up" else L.down_stream(down, share, order)
    payload = stream.shape[0] * stream.shape[1] // (L.TILE * L.TILE) * L.BFP4_TILE_BYTES
    with tempfile.TemporaryDirectory(prefix="hy4_source_check_") as tmp:
        path = Path(tmp) / "entries.tensorbin"
        ttnn.dump_tensor(str(path), host_stream(stream))
        data = path.read_bytes()
    assert len(data) > payload, (len(data), payload)
    return data[len(data) - payload :]


def _file_header(path, payload) -> int:
    size = Path(path).stat().st_size
    header = size - payload
    assert 0 <= header < 4096, f"{path}: {size} B, the stamp's entries take {payload} B"
    return header


def _read_at(path, offset, nbytes) -> bytes:
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read(nbytes)


def source_check(out, layer, split, order="paired", kinds=None, dense=False, shared_group=GROUP_SHARED, samples=None):
    """Spec 3.4 item 6: the sampled entries of a layer's files (``source_samples``, or ``samples``) derived again from
    $HY4_HF_MODEL (``source_entries``) and compared byte for byte with the files (format 1: ``order`` "paired",
    both kinds; format 2: "shared", ``kinds`` of its stamp). When a chip's entry differs, the whole chip is derived
    (every entry, as prepare_layer does) and its files compared: equal there, the chip passes ("whole chip"). Reads
    nothing but the files' sampled entries and the checkpoint's slices. Returns {"ok", "checked": [[chip, entry,
    kind]], "whole_chip": [chip], "failed": [message]}."""
    assert_host_only()  # (before anything is read: the derivation packs through ttnn)
    stamp = container_stamp(split, dense=dense, shared_group=shared_group)
    kinds = list(kinds or ("gate_up", "down"))
    count = stamp["entries"]
    samples = samples or source_samples(layer, split, dense=dense, shared_group=shared_group)
    paths = lambda chip: (
        dict(zip(("gate_up", "down"), stream_paths(out, layer, split, chip)))
        if order == "paired"
        else shared_paths(out, layer, split, chip)
    )
    by_chip = {}
    for chip, entry in samples:
        assert 0 <= entry < count, (chip, entry, count)
        by_chip.setdefault(int(chip), []).append(int(entry))
    report = {"ok": True, "checked": [], "whole_chip": [], "failed": []}
    for chip, entries in sorted(by_chip.items()):
        differ = []
        for entry in entries:
            gate, up, down = source_entries(layer, split, chip, [entry], dense=dense, shared_group=shared_group)
            for kind in kinds:
                nbytes = entry_bytes(stamp, kind)
                path = paths(chip)[kind]
                on_disk = _read_at(path, _file_header(path, count * nbytes) + entry * nbytes, nbytes)
                report["checked"].append([chip, entry, kind])
                if _stream_bytes(gate, up, down, split, kind, order) != on_disk:
                    differ.append((entry, kind))
        if not differ:
            continue
        # The entry alone differs: derive the whole chip as prepare_layer does, before calling the files wrong.
        gate, up, down = source_entries(layer, split, chip, range(count), dense=dense, shared_group=shared_group)
        bad = []
        for kind in kinds:
            nbytes = entry_bytes(stamp, kind)
            path = paths(chip)[kind]
            derived = _stream_bytes(gate, up, down, split, kind, order)
            on_disk = _read_at(path, _file_header(path, count * nbytes), count * nbytes)
            bad += [
                (e, kind)
                for e in range(count)
                if derived[e * nbytes : (e + 1) * nbytes] != on_disk[e * nbytes : (e + 1) * nbytes]
            ]
        if bad:
            report["ok"] = False
            report["failed"].append(
                f"layer {layer} [{split}, {order}] chip {chip}: entries (entry, kind) {bad[:8]}"
                f"{' ..' if len(bad) > 8 else ''} ({len(bad)}) differ from the checkpoint {_checkpoint_root()}"
            )
        else:
            report["whole_chip"].append(chip)
    return report


def host_stream(stream, dtype=ttnn.bfloat4_b):
    assert_host_only()
    return ttnn.from_torch(stream[None, None], dtype=dtype, layout=ttnn.TILE_LAYOUT)


def stream_paths(out, layer, split, chip):
    d = Path(out) / f"layer{layer}" / split
    return d / f"chip{chip:02d}.gate_up.tensorbin", d / f"chip{chip:02d}.down.tensorbin"


def load_streams(device, out, layer, split, chip, dense=False, shared_group=GROUP_SHARED, model="backbone"):
    """The chip's two DRAM stream tensors from disk (the files' stamp and model record checked first:
    check_stamp)."""
    check_stamp(out, layer, split, dense=dense, shared_group=shared_group, model=model)
    tensors = []
    for path in stream_paths(out, layer, split, chip):
        host = ttnn.load_tensor(str(path))
        tensors.append(ttnn.to_device(host, device, memory_config=L.stream_memory_config(host.shape[-2])))
    return tensors


def prepare_layer(out, layer, split, dense=False, model="backbone"):
    """dense: the layer is a dense FFN (layer 0), stored as 9 entries. MoE layers of a tensor-parallel split get
    the shared expert as entry 256. ``model``: the record written into manifest.json beside the stamp (module
    docstring; "backbone": the run's checkpoint, None: none, the caller's own stamp covers the files). Refuses
    (ModelRecordError, nothing written) a layer whose manifest.json or files.json names another checkpoint; removes
    both before the first tensor file (files.json is fused/model/convert.py's, written after this returns)."""
    assert_host_only()
    share = split_share(split)
    assert not (dense and split_groups(split)), "the dense FFN of layer 0 is stored as tp32 (layer_mlp/PLAN.md 15.3)"
    t0 = time.time()
    json_paths = (manifest_path(out, layer, split), Path(out) / f"layer{layer}" / split / "files.json")
    refuse_other_checkpoint(json_paths, model)
    record = model_record(model, layer, dense=dense)
    gate_up, down = dense_experts(layer) if dense else layer_experts(layer, shared=split != "ep")
    t_load = time.time() - t0
    _unlink(json_paths)
    nbytes = 0
    for chip in range(split_chips(split)):
        gate, up, dn = chip_weights(gate_up, down, split, chip)
        p_gu, p_dn = stream_paths(out, layer, split, chip)
        p_gu.parent.mkdir(parents=True, exist_ok=True)
        ttnn.dump_tensor(str(p_gu), host_stream(L.gate_up_stream(gate, up, share)))
        ttnn.dump_tensor(str(p_dn), host_stream(L.down_stream(dn, share)))
        nbytes += p_gu.stat().st_size + p_dn.stat().st_size
    info = {
        "layer": layer,
        "split": split,
        "entries": gate_up.shape[0],
        "chips": split_chips(split),
        "seconds_total": round(time.time() - t0, 1),
        "seconds_checkpoint_read": round(t_load, 1),
        "bytes": nbytes,
        "bytes_per_chip": nbytes // split_chips(split),
    }
    if split_groups(split):
        info["shared_group"] = GROUP_SHARED
        info["entries"] = int(gate.shape[0])  # per chip: the group's experts and the shared expert's two terms
    info["stamp"] = container_stamp(split, dense=dense)
    assert info["stamp"]["entries"] == int(gate.shape[0]), (info["stamp"]["entries"], gate.shape)
    if record is not None:
        info[RECORD] = record
    write_json(manifest_path(out, layer, split), info)
    return info


def main(argv=None) -> int:
    """The command line (module docstring). Exit status 0; 2 when a layer holds a record of another checkpoint (the
    run stops there, that layer untouched)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--split", default="tp32")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--order", default="paired", choices=L.ORDERS)
    ap.add_argument("--kinds", nargs="+", default=["gate_up"], choices=["gate_up", "down"])
    ap.add_argument("--dtype", default=DTYPE, choices=sorted(SHARED_DTYPES), help="--order shared only (docstring)")
    args = ap.parse_args(argv)
    assert args.dtype == DTYPE or args.order == "shared", "--dtype bfloat8_b: the shared order (format 2) only"
    assert_host_only()
    for layer in args.layers:
        try:
            if args.order == "shared":
                info = prepare_shared_layer(args.out, layer, args.split, kinds=tuple(args.kinds), dtype=args.dtype)
            else:
                info = prepare_layer(args.out, layer, args.split, dense=layer == 0)
        except ModelRecordError as e:
            print(f"HY4_MK5 prepare: layer {layer}: {e}; the run stops", flush=True)
            return 2
        print("HY4_MK5 prepared", json.dumps(info), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
