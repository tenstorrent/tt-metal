# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode weights of all 78 layers as the fused layers read them, on disk, with a manifest that finds a broken
layer before the board does. Host only (CPU), restartable per layer.

    TT_METAL_MOCK_CLUSTER_DESC_PATH=... nice -n 10 python -m models.experimental.hy4_preview.fused.model.convert \
        --layers 6-77 [--verify]

Per layer: fused/moe/prepare.py prepare_layer(out, layer, "tp32") writes the 32 chips' two expert streams (1/32 of
every routed expert and of the shared expert, BFP4; layer 0: the dense FFN) under <out>/layer<L>/tp32/, then this
module writes <out>/layer<L>/tp32/files.json: {"layer", "split", "complete": true, "seconds", "stamp", "files":
{name: [size, sha256]}}. A layer is complete when its files.json says so, its files have the recorded sizes AND its
container stamp (fused/moe/prepare.py container_stamp, in manifest.json and in files.json) is the one this tree
writes: the format number, the split and its share, the entries, the shared expert's group and terms, the source.
A complete layer is skipped (--verify also re-hashes every file and reports the layers that differ). A layer that
was interrupted has no files.json and is converted again; so is one whose stamp differs (sizes alone do not tell
a container from another: another shared group has the same sizes).
--stamp: files converted before the container had a stamp get it without a new conversion, after their recorded
manifest (split, chips, entries, bytes per chip, shared group) is checked against the stamp; without --stamp such
a layer is "unstamped" and is converted again.
--split tp8g4 writes the "8 chips per group" layout of the MoE layers (fused/moe/prepare.py, layer_mlp/PLAN.md
section 15) under <out>/layer<L>/tp8g4/ in the same way; layer 0 (the dense FFN) has no such form and is skipped.

The attention projections are not converted here: AttnLayer.set_weights builds a layer's three streams from the
checkpoint when the layer is loaded (about 2 s a layer), in its own unit layout, which is not the layout
fused/projections/prepare.py writes.

The model record (fused/moe/prepare.py docstring; hy4_specs/hy4_backbone_decode_spec.md 3.4): a conversion writes
it into manifest.json and files.json (the checkpoint $HY4_HF_MODEL names itself: name, revision, fingerprint, and a
sampled hash of each source tensor). A layer whose manifest.json or files.json names ANOTHER checkpoint stops the run
before anything is written: it is never converted over (another checkpoint's files are not "a stamp that differs").
A complete layer without a record is skipped as before and reported; the loaders refuse it until it is adopted:
--adopt-model: complete layers without a record get it, after the source check (prepare.source_check: two routed
    entries on chips of different groups, the shared expert's two entries and a zero entry are derived again from
    $HY4_HF_MODEL, an expert read by slice, and compared byte for byte with the files; an entry that differs alone is
    tried as the whole chip before the files are called wrong). Every JSON file it rewrites is first copied beside
    itself as <name>.pre_adopt (an existing copy is kept: it is the older one); JSON files only are written, by
    rename (a JSON file that is a hard link of another directory's is replaced here only). A layer that fails the
    check gets nothing.
    Hard-linked twins: the preview's sets under /mnt/data/zni/hy4/kernel/weights/{moe,moe_shared,moe_mtp,
    moe_mtp_shared} share every file (tensor and JSON: link count 2) with the serving volume's copy,
    /mnt/data/zni/hy4/tis-volume/volume_id_hy4_preview-Hy4-preview-v0.26.1/tt_metal_cache/cache_Hy4-preview/
    BH-Galaxy/weights/<the same names>. Adopting one directory leaves the other's JSON without a record (and without
    .pre_adopt): the released image (a tree from before the record) is unaffected, but a tree with the record check
    started on that volume refuses its expert files until the same adoption is also run with --out there (the
    tensor files are the same inodes, so the source check is the same).
--verify --source: --verify, and for each complete layer: its record names $HY4_HF_MODEL, the record's source hashes
    are the checkpoint's now, and the source check of --adopt-model passes.
--order shared: the same for format 2 (prepare.py --order shared: chip<cc>.<kind>.shared.tensorbin and
    manifest.shared.json; split tp8g4): the state of each layer, --verify (against files.shared.json),
    --adopt-model (writes files.shared.json, sizes and sha256 of the files, and the record into both JSON files).
    It never converts: a missing or incomplete layer is reported.
Layer 78 (the preview's MTP layer, stored under model.mtp_layers.0.*) is not this tool's for --adopt-model and
--verify --source: its names are mapped by python -m models.experimental.hy4_preview.fused.mtp.weights
(--adopt-model, --verify-source) and fused/serve/agentx/prepare_mtp_shared.py (the same two flags).
Exit status: 0 when every layer asked for is what the mode checks or writes, 1 otherwise (--verify included), 2 when
a layer asked for holds a record of another checkpoint than $HY4_HF_MODEL (a conversion or adoption stops before
anything is written; --verify, with or without --source, reports it).
Every mode that packs streams (a conversion, --adopt-model, --verify --source) refuses to start without
TT_METAL_MOCK_CLUSTER_DESC_PATH (ttnn's host conversion opens the board without it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SPLIT = "tp32"
CHIPS = 32
SHARED_SPLIT = "tp8g4"  # format 2 (the shared order) exists for the 1/8 slice of a grouped split only
PRE_ADOPT = ".pre_adopt"  # suffix of the copy --adopt-model keeps of each JSON file it rewrites


def layer_dir(out, layer, split=SPLIT) -> Path:
    return Path(out) / f"layer{layer}" / split


def expected_files():
    return [f"chip{chip:02d}.{kind}.tensorbin" for chip in range(CHIPS) for kind in ("gate_up", "down")]


def sha256(path, chunk=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                return h.hexdigest()
            h.update(block)


def hash_files(directory: Path, threads: int) -> dict:
    names = expected_files()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        digests = list(pool.map(lambda n: sha256(directory / n), names))
    return {n: [(directory / n).stat().st_size, d] for n, d in zip(names, digests)}


def expected_stamp(layer, split=SPLIT) -> dict:
    """The container stamp this tree writes and reads for a layer (layer 0 is the dense FFN)."""
    from models.experimental.hy4_preview.fused.moe import prepare

    return prepare.container_stamp(split, dense=layer == 0)


def stamp_from_manifest(out, layer, split=SPLIT) -> dict:
    """The stamp of a layer converted before the container had one, from what its conversion recorded
    (manifest.json): the split, the chips, the entries a chip holds, the bytes a chip holds (which fix P for that
    many entries) and, for a grouped split, the shared expert's group. Raises when the record says another
    container than this tree's; what a record cannot say (the order inside a bank, the rounding) is the code's that
    wrote the files, unchanged since (re-converting a layer and comparing the checksums shows it)."""
    from models.experimental.hy4_preview.fused.moe import prepare

    want = expected_stamp(layer, split)
    info = json.loads(prepare.manifest_path(out, layer, split).read_text())
    share = prepare.split_share(split)
    payload = want["entries"] * share.expert_bytes
    recorded = {
        "split": (info["split"], want["split"]),
        "chips": (info["chips"], want["chips"]),
        "entries": (info["entries"], want["entries"]),
        "bytes_per_chip": (info["bytes_per_chip"] - info["bytes_per_chip"] % 4096, payload),  # (two file headers)
        "shared_group": (info.get("shared_group"), want["shared_group"]),
    }
    bad = {k: v for k, v in recorded.items() if v[0] != v[1]}
    assert not bad, f"layer {layer} [{split}]: its manifest records another container, (recorded, wanted): {bad}"
    return want


def state(out, layer, rehash=False, threads=8, split=SPLIT):
    """("complete" | "missing" | "unstamped" | "broken: ...", manifest or None) of a layer on disk."""
    d = layer_dir(out, layer, split)
    path = d / "files.json"
    if not path.is_file():
        return "missing", None
    manifest = json.loads(path.read_text())
    if not manifest.get("complete") or sorted(manifest["files"]) != sorted(expected_files()):
        return "broken: manifest", manifest
    for name, (size, _) in manifest["files"].items():
        p = d / name
        if not p.is_file() or p.stat().st_size != size:
            return f"broken: {name}", manifest
    from models.experimental.hy4_preview.fused.moe import prepare

    want, on_disk = expected_stamp(layer, split), prepare.read_stamp(out, layer, split)
    if on_disk is None and "stamp" not in manifest:
        return "unstamped", manifest
    for have in (on_disk, manifest.get("stamp")):
        diff = prepare.stamp_difference(have, want)
        if diff:
            return f"broken: stamp {diff}", manifest
    if rehash:
        now = hash_files(d, threads)
        bad = [n for n in now if now[n][1] != manifest["files"][n][1]]
        if bad:
            return f"broken: checksum of {bad[:3]}", manifest
    return "complete", manifest


def parse_layers(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def _paired_paths(out, layer, split):
    """(manifest.json, files.json) of a layer's format-1 files."""
    from models.experimental.hy4_preview.fused.moe import prepare

    return prepare.manifest_path(out, layer, split), layer_dir(out, layer, split) / "files.json"


def _shared_json_paths(out, layer, split):
    """(manifest.shared.json, files.shared.json) of a layer's format-2 files."""
    from models.experimental.hy4_preview.fused.moe import prepare

    return prepare.shared_manifest_path(out, layer, split), prepare.shared_files_path(out, layer, split)


def _json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def records(out, layer, split=SPLIT, order="paired") -> dict:
    """{path: model record or None} of the layer's JSON files that exist (both formats)."""
    paths = _paired_paths(out, layer, split) if order == "paired" else _shared_json_paths(out, layer, split)
    from models.experimental.hy4_preview.fused.moe import prepare

    return {p: _json(p).get(prepare.RECORD) for p in paths if p.is_file()}


def foreign_records(out, layer, split=SPLIT, order="paired", model="backbone") -> dict:
    """{path: (on disk, wanted)} of the layer's records that name another checkpoint than ``model``'s."""
    from models.experimental.hy4_preview.fused.moe import prepare

    found, want = {}, None
    for path, record in records(out, layer, split, order).items():
        if not record:
            continue
        want = want or prepare.model_identity(model)  # (only a record needs the run's checkpoint)
        diff = prepare.model_difference(record, want)
        if diff:
            found[str(path)] = diff
    return found


def _sizes_fit(d: Path, names, stamp) -> str | None:
    """None when every file of ``names`` in ``d`` exists and is a header and the stamp's entries; else the first
    one that is not."""
    from models.experimental.hy4_preview.fused.moe import prepare

    headers = set()
    for name in names:
        path = d / name
        if not path.is_file():
            return f"{name} missing"
        kind = "gate_up" if ".gate_up." in name else "down"
        payload = stamp["entries"] * prepare.entry_bytes(stamp, kind)
        header = path.stat().st_size - payload
        if not 0 <= header < 4096:
            return f"{name}: {path.stat().st_size} B, the stamp's entries take {payload} B"
        headers.add(header)
    return None if len(headers) <= 1 else f"headers of {sorted(headers)} B"


def shared_state(out, layer, split=SHARED_SPLIT, rehash=False, threads=8):
    """("complete" | "missing" | "broken: ..." | "unverified: ...", manifest.shared.json or None) of a layer's
    format-2 files. Complete: the stamp is the shared order's of its kinds, every file of those kinds is there with
    the size of its entries, and, when files.shared.json exists, its names and sizes (with ``rehash`` its sha256)
    are the files'. ``rehash`` without files.shared.json: "unverified" (no checksums to verify against)."""
    from models.experimental.hy4_preview.fused.moe import prepare

    mpath, fpath = _shared_json_paths(out, layer, split)
    info = _json(mpath)
    if info is None:
        return "missing", None
    have = info.get("stamp")
    if have is None or "kinds" not in have:
        return "broken: no shared-order stamp", info
    diff = prepare.stamp_difference(have, prepare.shared_stamp(split, kinds=tuple(have["kinds"])))
    if diff:
        return f"broken: stamp {diff}", info
    names = prepare.shared_file_names(split, have["kinds"])
    bad = _sizes_fit(layer_dir(out, layer, split), names, have)
    if bad:
        return f"broken: {bad}", info
    files = _json(fpath)
    if files is None:
        return ("unverified: no files.shared.json (--adopt-model writes it)" if rehash else "complete"), info
    if not files.get("complete") or sorted(files.get("files", {})) != sorted(names):
        return "broken: files.shared.json", info
    if prepare.stamp_difference(files.get("stamp"), have):
        return "broken: files.shared.json's stamp", info
    d = layer_dir(out, layer, split)
    for name, (size, _) in files["files"].items():
        if (d / name).stat().st_size != size:
            return f"broken: {name}", info
    if rehash:
        now = prepare.shared_files_record(out, layer, split, have["kinds"], threads=threads)
        bad = [n for n in now if now[n][1] != files["files"][n][1]]
        if bad:
            return f"broken: checksum of {bad[:3]}", info
    return "complete", info


def verify_source(out, layer, split=SPLIT, order="paired", dense=None, model="backbone", samples=None) -> list:
    """The problems --verify --source finds in a complete layer: its record (manifest and files JSON, equal) does
    not name ``model``'s checkpoint; the record's source hashes are not the checkpoint's now; the source check
    (prepare.source_check) fails. [] when none."""
    from models.experimental.hy4_preview.fused.moe import prepare

    prepare.assert_host_only()  # (the source check packs through ttnn)
    dense = (layer == 0) if dense is None else dense
    found = records(out, layer, split, order)
    manifest = (_paired_paths if order == "paired" else _shared_json_paths)(out, layer, split)[0]
    record = found.get(manifest)
    problems = []
    if any(r != record for r in found.values()):
        problems.append(f"the JSON files hold different records: { {str(p): bool(r) for p, r in found.items()} }")
    try:
        prepare.check_model(record, model, manifest, order=order)
    except prepare.ModelRecordError as e:
        return problems + [str(e)]
    want = prepare.source_hashes(layer, dense=dense)
    if (record or {}).get("source") != want:
        have = (record or {}).get("source") or {}
        problems.append(
            "source hashes differ from the checkpoint's: "
            f"{sorted(n for n in set(have) | set(want) if have.get(n) != want.get(n))}"
        )
    kinds = None
    if order == "shared":
        kinds = _json(manifest)["stamp"]["kinds"]
    report = prepare.source_check(out, layer, split, order=order, kinds=kinds, dense=dense, samples=samples)
    return problems + report["failed"]


def adopt_layer(
    out,
    layer,
    split=SPLIT,
    order="paired",
    model="backbone",
    dense=None,
    make_files_json=False,
    threads=16,
    samples=None,
):
    """Write the model record into a complete layer that has none, after the source check (module docstring).
    order "paired": format 1 (manifest.json, files.json); ``make_files_json``: a layer whose files and stamped
    manifest.json are complete but that has no files.json gets one (sizes and sha256; the preview's MTP layer).
    order "shared": format 2 (manifest.shared.json; files.shared.json is written). Returns (status, message):
    "adopted", "already" (a record of this checkpoint is there), "refused" (not complete, or a record of another
    checkpoint) or "failed" (the source check). Nothing is written unless the status is "adopted"."""
    from models.experimental.hy4_preview.fused.moe import prepare

    prepare.assert_host_only()  # (the source check packs through ttnn)
    dense = (layer == 0) if dense is None else dense
    d = layer_dir(out, layer, split)
    if order == "paired":
        mpath, fpath = _paired_paths(out, layer, split)
        found, _ = state(out, layer, split=split)
        if found == "missing" and make_files_json and mpath.is_file():
            stamp = prepare.read_stamp(out, layer, split)
            diff = prepare.stamp_difference(stamp, prepare.container_stamp(split, dense=dense))
            if diff:
                return "refused", f"manifest.json holds another container: {diff}"
            bad = _sizes_fit(d, expected_files(), stamp)
            if bad:
                return "refused", f"not complete: {bad}"
        elif found != "complete":
            return "refused", f"not complete: {found}"
        kinds = ("gate_up", "down")
    else:
        mpath, fpath = _shared_json_paths(out, layer, split)
        found, info = shared_state(out, layer, split)
        if found != "complete":
            return "refused", f"not complete: {found}"
        kinds = tuple(info["stamp"]["kinds"])
    foreign = foreign_records(out, layer, split, order, model)
    if foreign:
        return "refused", f"a record of another checkpoint than this run's, (on disk, wanted): {foreign}"
    have = records(out, layer, split, order)
    if have.get(mpath) and have.get(fpath):
        return "already", f"its record names {have[mpath].get('name')}"
    t0 = time.time()
    report = prepare.source_check(out, layer, split, order=order, kinds=kinds, dense=dense, samples=samples)
    if not report["ok"]:
        return "failed", "; ".join(report["failed"])
    record = prepare.model_record(
        model,
        layer,
        dense=dense,
        how="adoption",
        checked=[[c, e] for c, e, k in report["checked"] if k == kinds[0]],
        whole_chip=report["whole_chip"],
    )
    for path in (mpath, fpath):
        backup = path.with_name(path.name + PRE_ADOPT)
        if path.is_file() and not backup.exists():
            shutil.copy2(path, backup)
    info = _json(mpath)
    if order == "paired":
        files = _json(fpath)
        if files is None:
            hashed = hash_files(d, threads)
            files = {
                "layer": layer,
                "split": split,
                "complete": True,
                "entries": info["stamp"]["entries"],
                "bytes": sum(size for size, _ in hashed.values()),
                "seconds": round(time.time() - t0, 1),
                "adopted": True,
                "files": hashed,
                "stamp": info["stamp"],
            }
        files[prepare.RECORD] = record
    else:
        hashed = prepare.shared_files_record(out, layer, split, kinds, threads=threads)
        files = {
            "layer": layer,
            "split": split,
            "complete": True,
            "kinds": list(kinds),
            "bytes": sum(size for size, _ in hashed.values()),
            "adopted": True,
            "files": hashed,
            "stamp": info["stamp"],
            prepare.RECORD: record,
        }
    info[prepare.RECORD] = record
    # (the files JSON first: a manifest with a record is the last thing an adoption writes)
    prepare.write_json(fpath, files)
    prepare.write_json(mpath, info)
    # what a loader will check
    if order == "paired":
        prepare.check_stamp(out, layer, split, dense=dense, model=model)
        assert state(out, layer, split=split)[0] == "complete", state(out, layer, split=split)[0]
    else:
        prepare.check_shared_stamp(out, layer, split, kinds=kinds, model=model)
        assert shared_state(out, layer, split)[0] == "complete", shared_state(out, layer, split)[0]
    whole = f", whole chip {report['whole_chip']}" if report["whole_chip"] else ""
    return "adopted", (
        f"{record['name']} @ {record['revision']}: {len(report['checked'])} entry files equal{whole}, "
        f"{round(time.time() - t0, 1)} s"
    )


def _adopt_run(args, layers, split, order) -> int:
    tag = f" [{split}{', shared order' if order == 'shared' else ''}]"
    count = {}
    for layer in layers:
        status, message = adopt_layer(args.out, layer, split, order=order, threads=args.threads)
        count[status] = count.get(status, 0) + 1
        print(f"HY4_MK11 convert adopt-model{tag} layer {layer}: {status}: {message}", flush=True)
    bad = sum(v for k, v in count.items() if k not in ("adopted", "already"))
    print(f"HY4_MK11 convert adopt-model{tag}: {count} of {len(layers)} layers", flush=True)
    return 1 if bad else 0


def _record_summary(out, layers, split, order) -> str:
    """How many layers carry a record of the run's checkpoint, of another, none (no checkpoint: not compared)."""
    from models.experimental.hy4_preview import checkpoint as CK
    from models.experimental.hy4_preview.fused.moe import prepare

    ck = CK.checkpoint_or_none()
    count = {}
    for layer in layers:
        manifest = (_paired_paths if order == "paired" else _shared_json_paths)(out, layer, split)[0]
        record = (_json(manifest) or {}).get(prepare.RECORD)
        if not record:
            key = "none"
        elif ck is None:
            key = "not compared (no HY4_HF_MODEL)"
        else:
            key = "other checkpoint" if prepare.model_difference(record, ck.stamp()) else f"{ck.name}"
        count[key] = count.get(key, 0) + 1
    return f"model records {count}"


def _verify_run(args, layers, split, order) -> int:
    from models.experimental.hy4_preview import checkpoint as CK

    tag = "" if split == SPLIT and order == "paired" else f" [{split}{', shared order' if order == 'shared' else ''}]"
    # Layers whose record names another checkpoint than the run's: not what this run reads, whatever their checksums
    # say (exit status 2). Without HY4_HF_MODEL there is no run's checkpoint to compare with (the summary says so).
    foreign = {}
    if CK.checkpoint_or_none() is not None:
        foreign = {layer: f for layer in layers for f in [foreign_records(args.out, layer, split, order)] if f}
    for layer, f in foreign.items():
        print(
            f"HY4_MK11 convert verify{tag} layer {layer}: holds weights of another checkpoint than $HY4_HF_MODEL "
            f"({os.environ.get('HY4_HF_MODEL')}), (on disk, wanted): {f}",
            flush=True,
        )
    if order == "paired":
        report = {layer: state(args.out, layer, rehash=True, threads=args.threads, split=split)[0] for layer in layers}
    else:
        report = {layer: shared_state(args.out, layer, split, rehash=True, threads=args.threads)[0] for layer in layers}
    bad = {k: v for k, v in report.items() if v != "complete"}
    if order == "paired":
        sizes = lambda k: sum(s for s, _ in state(args.out, k, split=split)[1]["files"].values())
    else:
        sizes = lambda k: sum(s for s, _ in _json(_shared_json_paths(args.out, k, split)[1])["files"].values())
    total = sum(sizes(k) for k, v in report.items() if v == "complete")
    print(
        f"HY4_MK11 convert verify{tag}: {len(report) - len(bad)} of {len(report)} layers complete, {total} B; not complete: {bad}; {_record_summary(args.out, layers, split, order)}",
        flush=True,
    )
    if not args.source:
        return 2 if foreign else 1 if bad else 0
    source_bad = {layer: ["a record of another checkpoint"] for layer in foreign}
    for layer in [k for k, v in report.items() if v == "complete" and k not in foreign]:
        problems = verify_source(args.out, layer, split, order=order)
        print(f"HY4_MK11 convert verify --source{tag} layer {layer}: {'; '.join(problems) or 'equal'}", flush=True)
        if problems:
            source_bad[layer] = problems
    print(
        f"HY4_MK11 convert verify --source{tag}: {len(set(report) - set(bad) - set(source_bad))} of {len(report)} "
        f"layers from {os.environ.get('HY4_HF_MODEL')}; not: {sorted(set(bad) | set(source_bad))}",
        flush=True,
    )
    return 2 if foreign else 1 if bad or source_bad else 0


def _stop_on_foreign(args, layers, split, order) -> bool:
    """True (and the records printed) when a layer asked for holds a record of another checkpoint."""
    foreign = {layer: f for layer in layers for f in [foreign_records(args.out, layer, split, order)] if f}
    for layer, f in foreign.items():
        print(
            f"HY4_MK11 convert: layer {layer} [{split}] holds weights of another checkpoint than $HY4_HF_MODEL "
            f"({os.environ.get('HY4_HF_MODEL')}), (on disk, wanted): {f}; nothing is written, the run stops",
            flush=True,
        )
    return bool(foreign)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0-77")
    ap.add_argument("--out", default="generated/hy4_preview/moe_streams")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument(
        "--split",
        default=None,
        help="tp32 (default) or tp8g4 (MoE layers only); --order shared: tp8g4 (the default there)",
    )
    ap.add_argument(
        "--order",
        default="paired",
        choices=["paired", "shared"],
        help="paired: format 1 (default); shared: format 2, never converted here (state, --verify, --adopt-model)",
    )
    ap.add_argument(
        "--verify", action="store_true", help="no conversion: check every layer's files against its manifest"
    )
    ap.add_argument(
        "--source",
        action="store_true",
        help="with --verify: the record names $HY4_HF_MODEL, its source hashes and the sampled entries are its",
    )
    ap.add_argument(
        "--adopt-model",
        action="store_true",
        help="no conversion: write the model record into complete layers without one, after the source check",
    )
    ap.add_argument(
        "--adopt", action="store_true", help="write files.json for layers that were converted before this module"
    )
    ap.add_argument(
        "--stamp", action="store_true", help="write the container stamp of complete layers converted before it existed"
    )
    args = ap.parse_args(argv)
    if args.source and not args.verify:
        ap.error("--source is a part of --verify")
    if args.adopt_model and (args.verify or args.adopt or args.stamp):
        ap.error("--adopt-model goes alone")
    order = args.order
    split = args.split or (SHARED_SPLIT if order == "shared" else SPLIT)
    if order == "shared" and (args.adopt or args.stamp):
        ap.error("--order shared: --verify or --adopt-model (format 2 is never converted or stamped here)")
    layers = parse_layers(args.layers)
    from models.experimental.hy4_preview.fused.mtp.weights import MTP_LAYER

    if (args.source or args.adopt_model) and MTP_LAYER in layers:
        ap.error(
            f"layer {MTP_LAYER} is the preview's MTP layer (model.mtp_layers.0.*): --adopt-model / --verify --source "
            f"of it are python -m models.experimental.hy4_preview.fused.mtp.weights and "
            f"fused/serve/agentx/prepare_mtp_shared.py (--adopt-model, --verify-source)"
        )
    tag = "" if split == SPLIT else f" [{split}]"
    if split != SPLIT or order == "shared":  # (layer 0's dense FFN stays tp32 and has no shared order)
        layers = [layer for layer in layers if layer != 0]
    from models.experimental.hy4_preview.fused.moe import prepare

    # Every mode that packs streams through ttnn (the source check, a conversion) needs the simulated cluster:
    # without it ttnn's host conversion opens the board. Checked before anything is read.
    if args.source or args.adopt_model or (order == "paired" and not args.verify):
        prepare.assert_host_only()
    if args.verify:
        return _verify_run(args, layers, split, order)
    if _stop_on_foreign(args, layers, split, order):
        return 2
    if args.adopt_model:
        return _adopt_run(args, layers, split, order)
    if order == "shared":
        report = {layer: shared_state(args.out, layer, split)[0] for layer in layers}
        for layer, found in report.items():
            print(f"HY4_MK11 convert [{split}, shared order] layer {layer}: {found}", flush=True)
        bad = {k: v for k, v in report.items() if v != "complete"}
        print(
            f"HY4_MK11 convert [{split}, shared order]: {len(report) - len(bad)} of {len(report)} layers complete, "
            f"not converted here (fused/moe/prepare.py --order shared); not complete: {bad}; "
            f"{_record_summary(args.out, layers, split, order)}",
            flush=True,
        )
        return 1 if bad else 0
    import torch

    torch.set_num_threads(args.threads)
    from models.experimental.hy4_preview.fused.moe import prepare

    for layer in layers:
        d = layer_dir(args.out, layer, split)
        found, known = state(args.out, layer, split=split)
        if found == "complete":
            record = prepare.read_model(args.out, layer, split)
            note = "" if record else " (no model record: --adopt-model after its source check)"
            print(f"HY4_MK11 convert{tag} layer {layer}: complete, skipped{note}", flush=True)
            continue
        if found == "unstamped" and args.stamp:
            stamp = stamp_from_manifest(args.out, layer, split)
            for path, record in ((prepare.manifest_path(args.out, layer, split), None), (d / "files.json", known)):
                record = json.loads(path.read_text()) if record is None else record
                record["stamp"] = stamp
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(record, indent=1))
                tmp.replace(path)
            assert state(args.out, layer, split=split)[0] == "complete"
            print(
                f"HY4_MK11 convert{tag} layer {layer}: stamped (format {stamp['format']}, its manifest agrees), not converted",
                flush=True,
            )
            continue
        t0 = time.time()
        old = d / "manifest.json"
        have_all = old.is_file() and all((d / n).is_file() for n in expected_files())
        if args.adopt and have_all:
            info = json.loads(old.read_text())
            if "stamp" not in info:  # (converted before the container had a stamp: from what the conversion recorded)
                info["stamp"] = stamp_from_manifest(args.out, layer, split)
                old.write_text(json.dumps(info, indent=1))
        else:
            (d / "files.json").unlink(missing_ok=True)
            info = prepare.prepare_layer(args.out, layer, split, dense=layer == 0)
        files = hash_files(d, args.threads)
        assert sum(s for s, _ in files.values()) == info["bytes"], (layer, info["bytes"])
        manifest = {
            "layer": layer,
            "split": split,
            "complete": True,
            "entries": info["entries"],
            "bytes": info["bytes"],
            "seconds": round(time.time() - t0, 1),
            "adopted": bool(args.adopt and have_all),
            "files": files,
            "stamp": prepare.read_stamp(args.out, layer, split),
        }
        record = prepare.read_model(args.out, layer, split)
        if record is not None:
            manifest[prepare.RECORD] = record
        assert (
            manifest["stamp"] is not None
        ), f"layer {layer} [{split}]: no container stamp (files from before it: --stamp)"
        tmp = d / "files.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=1))
        tmp.replace(d / "files.json")
        print(
            f"HY4_MK11 convert{tag} layer {layer}: {info['bytes']} B in {len(files)} files, {manifest['seconds']} s{' (adopted)' if manifest['adopted'] else ''}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
