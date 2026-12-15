# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The prepared expert files of the serving form, built at the start when they are missing, BEFORE the device opens.

    python -m models.experimental.hy4_preview.fused.serve.prepare_on_start [--model-args JSON] [--check]

What the build reads (agentx/README.md, "Files the build reads") and what this module makes of each, from the
checkpoint in $HY4_HF_MODEL:
    HY4_MOE_STREAMS          layer 0's dense FFN, <root>/layer0/tp32 (fused/moe/prepare.py prepare_layer, format 1);
                             for a model WITHOUT shared_layers also its MoE layers 1 .. layers - 1 in the paired order,
                             <root>/layer<N>/<mlp_split> (default tp8g4; prepare_layer, format 1: DecodeModel's
                             expert_order "present")
    HY4_SHARED_STREAMS       MoE layers 1 .. layers - 1 in the shared order, <root>/layer<N>/tp8g4, gate | up and down
                             (prepare.py prepare_shared_layer, format 2); only for a model with shared_layers (then
                             EVERY MoE layer is read in this order, the shared ones and the decode side's own:
                             DecodeModel's expert_order "shared"; the paired files are not read)
    HY4_MTP_SHARED_STREAMS   the draft layer, <root>/layer78/tp8g4, format 2 (as agentx/prepare_mtp_shared.py); only
                             for a model with shared_layers and draft_steps, and a checkpoint with an MTP layer
                             (checkpoint.CheckpointInfo.mtp_layers; a checkpoint without one, tencent/Hy4, has no
                             such files: the variable is not looked at, and the model's build refuses draft_steps)
    HY4_DFLY2_WEIGHTS        the DFly2 drafter's conversion (fused/dfly2/weights.py convert: dense, halves, tables and
                             stamp.json; 6.5 GB, about 2 minutes), only for a launch in the DFly2 form (the model's
                             argument ``dfly2``) and a checkpoint with a drafter (shard 245: $HY4_DFLY_SHARD, else
                             the one $HY4_HF_MODEL's index names). The preview without HY4_DFLY_SHARD and the plain
                             form have none: the variable is not looked at.
The model's arguments (layers, shared_layers, draft_steps, dfly2) are the launch's: $HY4_VLLM_MODEL_ARGS, or
BoardEngine.open's. An item whose variable is not set is not looked at (the reader's default applies, as before).

The drafter (``drafter_state``). Complete: stamp.json there and complete, its stamp the one this run reads
(weights.run_stamp of the shard, the drafter's and the backbone's config.json, the revisions, this tree's layout), all
three parts in its record, the tables made of this backbone's embedding (its sampled stamp), every file of the parts
there (the five dense layers complete as fused/moe's containers, the 4 x 32 halves of one size, the three tables).
weights.convert writes stamp.json LAST, so a conversion that stopped has none: "incomplete", converted again in place
(under the root's lock, as the experts). A stamp that names another drafter, backbone, revision, shard or
configuration (or tables of another embedding) is "foreign": never converted over, as the experts' files of another
checkpoint. A stamp that differs only in this tree's format, layout or RoPE pairing is "stale": converted again only
with HY4_PREPARE_EXPERTS=rebuild. A drafter converted at the start is verified at once by its builder (weights.check
of every part, then weights.verify: the full sha256 of shard 245 and of the embedding, what ``weights.py --verify``
does); a complete one is only checked (about a second: the shard's sampled stamp, the embedding's sampled rows, a stat
of every file).

The checkpoint. $HY4_HF_MODEL of the launch, read through checkpoint.py (CheckpointInfo) when its directory has a
config.json: its MTP layer count (above) and its identity, which the files' model record must name (``state``). A
directory without config.json (a stand-in) decides nothing: every item is planned and no record is compared.

Complete. A layer's directory is complete when its manifest (``manifest.json``; ``manifest.shared.json`` in the shared
order) is there, its container stamp is the one this tree reads (prepare.container_stamp / shared_stamp), its
"layer" is the directory's, every tensor file of the 32 chips is there, the files of one kind have one size, and
their sizes add up to the manifest's "bytes". prepare.py writes the manifest after the tensors; here a
layer is also built under a temporary directory in its root (``.hy4-prepare/``), checked complete there, and moved
into place file by file with the manifest LAST (an older manifest is removed first, then the older JSON files of
that container format the new build did not write), so a start that is interrupted anywhere leaves no layer that
reads as complete. Files of another container beside it (format 1 next to format 2) stay.

Stale. A layer whose manifest has another container's stamp, or none, or another layer's number, or (with a
checkpoint) no model record, is NOT built again by default: the start ends with an error that names the root, the
layer and the difference (the files may be another tree's, in a root that several trees share).
HY4_PREPARE_EXPERTS=rebuild builds such layers again in place. Files without a model record (converted by a tree from
before the record) are usually adopted instead (the source check, then the record; no conversion): the error names
the adoption command beside the rebuild.

Foreign. A layer whose model record names another checkpoint than $HY4_HF_MODEL's (fused/moe/prepare.py
model_difference: name and fingerprint, the revision when both know one; the container stamps of the two checkpoints'
files are equal) is never built over, not even with HY4_PREPARE_EXPERTS=rebuild (the tools refuse it too): the start
ends with an error that names the root, the layer and the difference, before the device is opened (the loaders would
refuse the record at the build). The record is compared FIRST, before the stamp and the layer number: another
checkpoint's layer is foreign whatever else differs. A record of the same checkpoint (name and fingerprint) with
another revision is foreign too, with its own message (HY4_HF_REVISION, checkpoint.py hub_revision). install() checks
the installed layer's record once more before it replaces anything.

Building. Each missing layer is one process (``--build``) on the simulated mesh (TT_METAL_MOCK_CLUSTER_DESC_PATH:
ttnn's host conversion would open the board otherwise, and a process cannot hold both), HY4_PREPARE_WORKERS of them
at once (default 3), each in a session of its own: a SIGTERM, SIGINT or SIGHUP to this process, or its end by an
error, ends the process groups of the builders still running and waits for them before the locks are released (a
SIGKILL of this process leaves them to finish their layer, holding the locks); a builder that runs longer than
HY4_PREPARE_LAYER_TIMEOUT_S (default 1800) is ended and the start fails. This process holds a lock file in each root
it writes (``.hy4-prepare.lock``; the builders inherit it, so a root stays locked until they are gone): a second
start waits for the first, at most HY4_PREPARE_LOCK_TIMEOUT_S (default 7200), and then finds the files complete. The
leftovers of an interrupted build are removed, then the free space of each file system and the checkpoint are
checked. Progress: a line a layer with its time ("HY4_PREPARE"), in the server's log.

HY4_PREPARE_EXPERTS=0: nothing is built; a missing, incomplete or stale item is an error that names it and the
commands that make it. Nothing is done on the simulated mesh (the mock loads no expert files) or with a stand-in model
(HY4_VLLM_MODEL), nor for a variable that is not set; each of these says so in a line. When everything is complete
the cost is a stat of every file (about 5,000) and the manifests' reads.

Called, before any process opens the mesh:
    serve_vllm.sh and serve_engine_board.sh (the standalone server, serve_r30.sh's), before they take the Galaxy
        lock: they check and build (serve_engine_board.sh: the roots its caller exported, the model of its
        --engine-arg arguments, the default engine);
    BoardEngine.open: it only checks (``check_only``: a missing layer is the same error as with the switch off; it
        never builds while the Galaxy lock is held);
    the import of generator_vllm_board.py (the class the plugin loads, in vLLM's front process while it checks its
        configuration), only with HY4_PREPARE_ON_IMPORT=1 (the model spec of tt-inference-server sets it). With vLLM's
        default fork the engine process does not import the module again: its worker can rely on the files because
        the front built or checked them before the engine process existed.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import functools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

SWITCH = "HY4_PREPARE_EXPERTS"  # 0: check only, never build; rebuild: also build a stale layer again in place
WORKERS = "HY4_PREPARE_WORKERS"  # processes that build layers at once (default 3)
LAYER_TIMEOUT = "HY4_PREPARE_LAYER_TIMEOUT_S"  # a builder that runs longer is ended (default 1800)
LOCK_TIMEOUT = "HY4_PREPARE_LOCK_TIMEOUT_S"  # the longest wait for another start's lock of a root (default 7200)
ON_IMPORT = "HY4_PREPARE_ON_IMPORT"  # 1: the import of generator_vllm_board.py runs ``ensure``
STOPS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)  # what ends a build through its clean-up (_stoppable)
TREE = Path(__file__).resolve().parents[5]  # (this tt-metal checkout: what the builders import)
MODULE = "models.experimental.hy4_preview.fused.serve.prepare_on_start"
MOCK_DESC = "tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_galaxy.yaml"
TMP = ".hy4-prepare"
LOCK = ".hy4-prepare.lock"
MTP_LAYER = 78  # fused/mtp/weights.py MTP_LAYER (the draft layer's slot; the test checks the two agree)
KINDS = ("gate_up", "down")
CHIPS = 32
# bytes of a layer's tensors (what the runs of record loaded), for the free-space check
BYTES = {
    "dense": 382_230_528,
    "moe": 5_605_711_872,
    "shared": 5_605_711_872,
    "mtp": 5_605_711_872,
    "dfly2": 6_525_997_347,  # (tencent/Hy4's drafter conversion: dense, halves, tables)
}
COMMANDS = {
    "dense": "python -m models.experimental.hy4_preview.fused.moe.prepare --layers 0 --split tp32 --out {root}",
    "moe": "python -m models.experimental.hy4_preview.fused.moe.prepare --layers {layers} --split {split} --out {root}",
    "shared": "python -m models.experimental.hy4_preview.fused.moe.prepare --layers {layers} --split tp8g4 "
    "--order shared --kinds gate_up down --out {root}",
    "mtp": "python models/experimental/hy4_preview/fused/serve/agentx/prepare_mtp_shared.py {root}",
    "dfly2": "python -m models.experimental.hy4_preview.fused.dfly2.weights --out {root} (then the same with --verify)",
}
ENVS = {
    "dense": "HY4_MOE_STREAMS",
    "moe": "HY4_MOE_STREAMS",
    "shared": "HY4_SHARED_STREAMS",
    "mtp": "HY4_MTP_SHARED_STREAMS",
    "dfly2": "HY4_DFLY2_WEIGHTS",
}
KIND_ORDER = ("dense", "moe", "shared", "mtp", "dfly2")
# what the drafter's stamp is made of (weights.run_stamp reads these from the process's environment)
DRAFTER_ENVS = ("HY4_HF_MODEL", "HY4_HF_REVISION", "HY4_DFLY_REVISION", "HY4_DFLY_SHARD", "HY4_ROPE_PAIRING")
# the fields of the drafter's stamp that name checkpoints (another value: "foreign", never converted over); the
# others (format, kind, rope_pairing, layout: this tree's) make it "stale"
DRAFTER_IDENTITY = ("drafter", "backbone", "configuration", "drafter_config")


class PrepareError(RuntimeError):
    pass


@dataclass(frozen=True)
class Item:
    """One layer's directory of one container: kind "dense" (layer 0, tp32, format 1), "moe" (a MoE layer in the
    paired order, ``mlp_split``, format 1), "shared" or "mtp" (tp8g4, format 2); or kind "dfly2": the drafter's
    conversion, the whole of ``root`` (layer 0; ``drafter_state``, ``build_drafter``)."""

    kind: str
    root: str
    layer: int
    mlp_split: str = "tp8g4"  # (kind "moe" only: the model's mlp_split)
    mechanical: bool = False  # (kind "dfly2" only: the model's dfly2_mechanical, weights.run_stamp(mechanical=))

    @property
    def what(self) -> str:
        """The item in a message."""
        return "the drafter's conversion" if self.kind == "dfly2" else f"layer {self.layer}"

    @property
    def split(self) -> str:
        if self.kind == "dense":
            return "tp32"
        return self.mlp_split if self.kind == "moe" else "tp8g4"

    @property
    def shared_order(self) -> bool:
        """Format 2 (prepare.py's shared order: names with ".shared.")."""
        return self.kind in ("shared", "mtp")

    @property
    def marker(self) -> str:
        return "manifest.shared.json" if self.shared_order else "manifest.json"

    def files(self) -> list:
        suffix = "shared.tensorbin" if self.shared_order else "tensorbin"
        return [f"chip{chip:02d}.{kind}.{suffix}" for chip in range(CHIPS) for kind in KINDS]

    def directory(self, root=None) -> Path:
        if self.kind == "dfly2":
            return Path(root or self.root)
        return Path(root or self.root) / f"layer{self.layer}" / self.split

    def sidecar(self, name: str) -> bool:
        """A JSON file of this item's container format (the names of format 2 have ".shared.")."""
        return name.endswith(".json") and (".shared." in name) == self.shared_order

    def stamp(self) -> dict:
        from models.experimental.hy4_preview.fused.moe import prepare

        if self.kind == "dense":
            return prepare.container_stamp("tp32", dense=True)
        if self.kind == "moe":
            return prepare.container_stamp(self.split)
        return prepare.shared_stamp("tp8g4", kinds=KINDS)

    def adoption(self, layers) -> str:
        """The command that gives complete files without a model record their record (after the source check)."""
        from models.experimental.hy4_preview.fused.moe import prepare

        if self.kind == "mtp":
            return f"python {COMMANDS['mtp'].split(' ', 2)[1]} {self.root} --adopt-model"
        hint = prepare.ADOPT_HINT["shared" if self.shared_order else "paired"]
        return f"{hint} --split {self.split} --layers {_dashes(layers)} --out {self.root}"


def checkpoint_info(env=os.environ):
    """The launch's checkpoint (checkpoint.py CheckpointInfo of $HY4_HF_MODEL in ``env``), or None when the variable
    is unset or its directory has no config.json (a stand-in directory). A config.json that is not a checkpoint this
    engine runs is a PrepareError."""
    root = env.get("HY4_HF_MODEL")
    if not root or not (Path(root) / "config.json").is_file():
        return None
    from models.experimental.hy4_preview import checkpoint as CK

    try:
        return CK.checkpoint(root)
    except (CK.CheckpointError, OSError, ValueError) as error:
        raise PrepareError(f"HY4_HF_MODEL={root}: {error}") from error


def plan(args: dict, env=os.environ) -> list:
    """The items a model with these arguments reads (PrefillDecodeModel's: layers 78, no shared layers, no drafts
    by default), for the variables that are set. The draft layer only for a checkpoint with an MTP layer.
    The MoE layers: with shared_layers every one in the shared order (DecodeModel's expert_order "shared" reads the
    shared layers and its own from HY4_SHARED_STREAMS alike); without, every one in the paired order of mlp_split
    from HY4_MOE_STREAMS (expert_order "present")."""
    layers = int(args.get("layers", 78))
    shared = bool(args.get("shared_layers"))
    moe_layers = range(1, min(layers, MTP_LAYER))
    items = []
    if env.get(ENVS["dense"]):
        items.append(Item("dense", env[ENVS["dense"]], 0))
        if not shared:
            split = str(args.get("mlp_split") or "tp8g4")
            items += [Item("moe", env[ENVS["moe"]], n, split) for n in moe_layers]
    if shared and env.get(ENVS["mtp"]) and args.get("draft_steps") is not None:
        ck = checkpoint_info(env)
        if ck is None or ck.mtp_layers > 0:
            items.append(Item("mtp", env[ENVS["mtp"]], MTP_LAYER))
        else:  # (the model's build refuses draft_steps on this checkpoint with its own message)
            log(f"{ENVS['mtp']} not looked at: {ck.name} has no MTP layer")
    if shared and env.get(ENVS["shared"]):
        items += [Item("shared", env[ENVS["shared"]], n) for n in moe_layers]
    if args.get("dfly2") and env.get(ENVS["dfly2"]):  # (the DFly2 form: BoardEngine._built's dfly2="bf16" | "bfp8")
        if drafter_shard(env) is not None:
            items.append(Item("dfly2", env[ENVS["dfly2"]], 0, mechanical=bool(args.get("dfly2_mechanical"))))
        else:  # (the model's build refuses dfly2 without shard 245 with its own message)
            log(
                f"{ENVS['dfly2']} not looked at: no drafter (HY4_DFLY_SHARD unset, {env.get('HY4_HF_MODEL')}'s index "
                "names no shard 245)"
            )
    return items


def drafter_shard(env=os.environ):
    """Shard 245 of the launch (weights.find_shard of ``env``): $HY4_DFLY_SHARD, else the file $HY4_HF_MODEL's index
    names for the drafter; None when neither names one (the preview, a stand-in directory)."""
    from models.experimental.hy4_preview.fused.dfly2 import weights as WT

    if env.get(WT.SHARD_ENV):
        return Path(env[WT.SHARD_ENV])
    index = Path(env.get("HY4_HF_MODEL") or "/nonexistent") / "model.safetensors.index.json"
    try:
        name = json.loads(index.read_text()).get("weight_map", {}).get(WT.PREFIX + "0.input_layernorm.weight")
    except (OSError, ValueError, AttributeError):
        return None
    return index.parent / name if name else None


@contextlib.contextmanager
def _environ(env):
    """os.environ holds ``env``'s DRAFTER_ENVS (set or unset) inside: weights.run_stamp, hub_revision and
    rope_pairing read the process's environment; ``ensure`` checks the one it is handed."""
    if env is os.environ:
        yield
        return
    before = {k: os.environ.get(k) for k in DRAFTER_ENVS}
    try:
        for k in DRAFTER_ENVS:
            if env.get(k) is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = env[k]
        yield
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def drafter_want(env=os.environ, mechanical=False):
    """(the drafter's stamp this run reads, the backbone's embedding stamp): weights.run_stamp of shard 245, its
    config.json and the backbone $HY4_HF_MODEL, as the Drafter of the model's build makes it; and
    weights.embedding_stamp of the backbone (sampled rows, read by slice). A drafter the stamp refuses (the preview's
    backbone without ``mechanical``, no revision, a shard of other tensors) is a PrepareError."""
    from models.experimental.hy4_preview.fused.dfly2 import weights as WT
    from models.experimental.hy4_preview.reference import dfly2 as D

    shard = drafter_shard(env)
    try:
        with _environ(env):
            config = WT.read_config(shard.parent)
            source = WT.Source.from_shard(shard, D.Dfly2Config.from_hf(config))
            want = WT.run_stamp(source, config, mechanical=mechanical)
            return want, WT.embedding_stamp()
    except (AssertionError, OSError, ValueError, KeyError) as error:
        raise PrepareError(
            f"the drafter's stamp of shard 245 {shard} with HY4_HF_MODEL={env.get('HY4_HF_MODEL')}: "
            f"{type(error).__name__}: {error}"
        ) from error


def _brief(diff: dict) -> dict:
    """A stamp difference with nested records narrowed to the fields that differ."""
    out = {}
    for k, (a, b) in diff.items():
        if isinstance(a, dict) and isinstance(b, dict):
            out[k] = _brief({j: (a.get(j), b.get(j)) for j in sorted(set(a) | set(b)) if a.get(j) != b.get(j)})
        else:
            out[k] = (a, b)
    return out


def drafter_state(item: Item, drafter=None) -> str:
    """The drafter's conversion under ``item.root``: "complete", "missing", "incomplete: <why>", "stale: <stamp
    difference in this tree's fields>" or "foreign: <difference in the checkpoints'>" (the module docstring).
    ``drafter``: a function that returns ``drafter_want``'s pair, called only when a complete record is there; None:
    the stamp is not compared (the builder's staged check)."""
    from models.experimental.hy4_preview.fused.dfly2 import weights as WT

    out = Path(item.root)
    path = out / WT.STAMP_FILE
    if not path.is_file():
        present = out.is_dir() and any((out / p).exists() for p in WT.PARTS)
        return f"incomplete: no {WT.STAMP_FILE} (a conversion that did not finish)" if present else "missing"
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        return f"incomplete: {WT.STAMP_FILE} unreadable ({type(error).__name__})"
    if record.get("complete") is not True:
        return "incomplete: the conversion did not finish"
    if drafter is not None:
        want, embedding = drafter()
        diff = WT.difference(record.get("stamp"), want)
        if diff:
            ours = {k: v for k, v in diff.items() if k in DRAFTER_IDENTITY or not isinstance(record.get("stamp"), dict)}
            return f"{'foreign' if ours else 'stale'}: {_brief(diff)}"
        have = WT._sampled(record.get("embedding"))
        if "tables" in record.get("parts", ()) and have != WT._sampled(embedding):
            return f"foreign: tables of another embedding: {(have, WT._sampled(embedding))}"
    missing = sorted(set(WT.PARTS) - set(record.get("parts", ())))
    if missing:
        return f"incomplete: no {', '.join(missing)} in the record (it holds {record.get('parts')})"
    for slot in WT.DRAFT_SLOTS:
        s = state(Item("dense", str(WT.dense_root(out)), slot))
        if s != "complete":
            return f"incomplete: dense layer {slot}: {s}"
    sizes = set()
    for name in WT.HALVES:
        for chip in range(WT.CHIPS):
            try:
                sizes.add(WT.half_path(out, name, chip).stat().st_size)
            except OSError:
                return f"incomplete: no halves/{name}/chip{chip:02d}"
    if len(sizes) != 1:
        return f"incomplete: the halves' files differ in size ({sorted(sizes)})"
    for name in WT.TABLES:
        p = WT.table_path(out, name)
        if not p.is_file() or p.stat().st_size == 0:
            return f"incomplete: no tables/{p.name}"
    return "complete"


def identity(env=os.environ):
    """The model record the files must name (CheckpointInfo.stamp() of the launch's checkpoint), None without one."""
    ck = checkpoint_info(env)
    return None if ck is None else ck.stamp()


def state(item: Item, want=None, drafter=None) -> str:
    """A layer on disk: "complete", "missing", "incomplete: <why>", "stale: <stamp difference>" or "foreign: <model
    record difference>" ("foreign: another revision: ..." when only the revision differs). ``want``: the identity the
    model record must name (``identity``), or a function that returns it (called only when a manifest is there to
    compare with); None, or a function that returns None: not compared. The record is compared before the stamp and
    the layer number: another checkpoint's layer is "foreign" whatever else differs, never "stale" (which
    HY4_PREPARE_EXPERTS=rebuild would build over). Kind "dfly2": ``drafter_state(item, drafter)``."""
    if item.kind == "dfly2":
        return drafter_state(item, drafter)
    d = item.directory()
    marker = d / item.marker
    if not marker.is_file():
        present = d.is_dir() and any((d / name).exists() for name in item.files())
        return "incomplete: no manifest" if present else "missing"
    try:
        info = json.loads(marker.read_text())
    except (OSError, ValueError) as error:
        return f"incomplete: manifest unreadable ({type(error).__name__})"
    from models.experimental.hy4_preview.fused.moe import prepare

    want = want() if callable(want) else want
    record = info.get(prepare.RECORD) if want is not None else None
    if record:  # (the loaders take model="backbone": the record must name the run's checkpoint)
        diff = prepare.model_difference(record, want)
        if diff:
            return f"foreign: {'another revision: ' if set(diff) == {'revision'} else ''}{diff}"
    diff = prepare.stamp_difference(info.get("stamp"), item.stamp())
    if diff:
        return f"stale: {diff}"
    if info.get("layer") != item.layer:  # (another layer's files: not overwritten unless asked, as a stamp)
        return f"stale: {dict(layer=(info.get('layer'), item.layer))}"
    if want is not None and not record:
        return "stale: no model record"
    sizes = {}
    for name in item.files():
        try:
            sizes[name] = (d / name).stat().st_size
        except OSError:
            return f"incomplete: no {name}"
    for kind in KINDS:
        if len({size for name, size in sizes.items() if f".{kind}." in name}) != 1:
            return f"incomplete: the {kind} files differ in size"
    if sum(sizes.values()) != info.get("bytes"):
        return f"incomplete: {sum(sizes.values())} B on disk, the manifest says {info.get('bytes')}"
    return "complete"


def not_complete(items, want=None, drafter=None) -> list:
    return [(item, s) for item in items for s in [state(item, want, drafter)] if s != "complete"]


def describe(found) -> str:
    """The items by variable and root, their layers and states, and the command that makes each."""
    lines = []
    for kind in KIND_ORDER:
        mine = [(item, s) for item, s in found if item.kind == kind]
        if not mine:
            continue
        root, split = mine[0][0].root, mine[0][0].split
        layers = [item.layer for item, _ in mine]
        states = sorted({s.split(":")[0] for _, s in mine})
        if kind == "dfly2":
            lines.append(
                f"{ENVS[kind]}={root}: the drafter's conversion ({mine[0][1]}); made by: {COMMANDS[kind].format(root=root)}"
            )
            continue
        lines.append(
            f"{ENVS[kind]}={root}: layer{'s' if len(layers) > 1 else ''} {_ranges(layers)} ({', '.join(states)}); "
            f"made by: {COMMANDS[kind].format(root=root, layers=' '.join(map(str, layers)), split=split)}"
        )
    return "\n  ".join(lines)


def _dashes(numbers) -> str:
    """Layer numbers as fused/model/convert.py --layers reads them ("1-3,5")."""
    return _ranges(numbers).replace(" .. ", "-").replace(", ", ",")


def _adoptions(stale) -> str:
    """The adoption commands of the layers that are stale only for want of a model record ("" when none is)."""
    groups = {}
    for item, s in stale:
        if s == "stale: no model record":
            groups.setdefault((item.kind, item.root, item.split), []).append(item)
    lines = [items[0].adoption([i.layer for i in items]) for items in groups.values()]
    if not lines:
        return ""
    return (
        "\n  files without a model record (converted before the record existed) are adopted, not converted again: "
        "after their source check the adoption writes the record (JSON files only):\n    " + "\n    ".join(lines)
    )


def _ranges(numbers) -> str:
    out, numbers = [], sorted(numbers)
    for n in numbers:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(str(a) if a == b else f"{a} .. {b}" for a, b in out)


def log(text: str) -> None:
    print(f"HY4_PREPARE {text}", flush=True)


def skipped(env) -> str:
    """Why nothing is looked at ("" when the files are checked)."""
    if env.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        return "the simulated mesh (TT_METAL_MOCK_CLUSTER_DESC_PATH) loads no expert file"
    if env.get("HY4_VLLM_MODEL"):
        return "a stand-in model (HY4_VLLM_MODEL) reads none"
    return ""


def ensure(args: dict | None = None, env=os.environ, build=None, check_only=False) -> list:
    """Make every item the model reads complete (HY4_PREPARE_EXPERTS=0 or check_only: only check; a stale layer only
    with HY4_PREPARE_EXPERTS=rebuild). Returns the items built.
    build: (item, child environment) -> Popen, the builder of one layer (tests replace it)."""
    if args is None:
        args = json.loads(env.get("HY4_VLLM_MODEL_ARGS", "{}") or "{}")
    if skipped(env):
        log(f"nothing checked: {skipped(env)}")
        return []
    items = plan(args, env)
    if not items:
        log(f"nothing checked: none of {', '.join(dict.fromkeys(ENVS.values()))} names a root this model reads")
        return []
    t0 = time.time()
    # (the checkpoint is read when the first manifest is compared, a root with nothing in it needs none; plan() reads
    # it already for a model with draft_steps and HY4_MTP_SHARED_STREAMS set: whether the checkpoint has an MTP layer)
    want = functools.lru_cache(maxsize=None)(lambda: identity(env))
    # (the drafter's stamp: shard 245's sampled stamp, its config.json, the backbone's; read when a record is there)
    mechanical = any(item.mechanical for item in items if item.kind == "dfly2")
    drafter = functools.lru_cache(maxsize=None)(lambda: drafter_want(env, mechanical))
    found = not_complete(items, want, drafter)
    if not found:
        layers = sum(item.kind != "dfly2" for item in items)
        log(
            f"expert files complete: {layers} layer directories"
            + (" and the drafter's conversion" if layers < len(items) else "")
            + f" checked in {time.time() - t0:.1f} s"
        )
        return []
    _refuse(found, args, env, check_only)
    roots = sorted({item.root for item, _ in found})
    locks = []
    with _stoppable():
        try:
            for root in roots:
                locks.append(_lock(root, env))
            found = not_complete(items, want, drafter)  # (another start may have built them while this one waited)
            if found:
                _refuse(found, args, env, check_only)
                for root in roots:
                    shutil.rmtree(Path(root) / TMP, ignore_errors=True)  # (what an interrupted build left)
                _check_space(found)
                _check_checkpoint(env)
                _build_all(found, env, build or functools.partial(_spawn, locks=tuple(locks)))
            bad = not_complete(items, want, drafter)
            if bad:
                raise PrepareError("expert files still not complete after the build:\n  " + describe(bad))
        finally:
            # (every builder is gone here, _build_all: the staging directories of the roots this start locked)
            for root in roots[: len(locks)]:
                shutil.rmtree(Path(root) / TMP, ignore_errors=True)
            for fd in locks:
                os.close(fd)
    layers = sum(item.kind != "dfly2" for item, _ in found)
    what = " and ".join(
        [f"{layers} layer directories"] * bool(layers) + ["the drafter's conversion"] * (layers < len(found))
    )
    built = f"{what} built" if found else "built by another start while this one waited"
    log(f"expert files complete: {built}, {time.time() - t0:.0f} s")
    return [item for item, _ in found]


def _refuse(found, args, env, check_only) -> None:
    """A PrepareError unless this start may build what ``found`` holds: never with check_only or the switch off; a
    stale layer (another container's stamp, none, another layer's, or no model record) only with
    HY4_PREPARE_EXPERTS=rebuild; a foreign layer (another checkpoint's model record) never."""
    switch = env.get(SWITCH, "1")
    foreign = [(item, s) for item, s in found if s.startswith("foreign")]
    other = [(item, s) for item, s in foreign if not s.startswith("foreign: another revision")]
    revision = [(item, s) for item, s in foreign if s.startswith("foreign: another revision")]
    drafter = [(item, s) for item, s in other if item.kind == "dfly2"]
    if drafter:  # (another drafter's, backbone's, revision's or configuration's conversion: never converted over)
        raise PrepareError(
            f"{ENVS['dfly2']} holds a drafter conversion of another checkpoint, revision or configuration than this "
            f"launch reads (shard 245 {drafter_shard(env)}, HY4_HF_MODEL={env.get('HY4_HF_MODEL')}; (on disk, this "
            f"launch)); it is never converted over, not even with {SWITCH}=rebuild: point {ENVS['dfly2']} at another "
            f"directory (an empty or new one is converted at the start), or move these files away:\n  "
            + "\n  ".join(f"{ENVS[item.kind]}={item.root}: {s}" for item, s in drafter)
        )
    if other:  # (another checkpoint's files: never built over, whatever the switch says)
        raise PrepareError(
            f"expert files of another checkpoint than {env.get('HY4_HF_MODEL')} (their model record; the container "
            f"stamps of the two checkpoints' files are equal) are never built over, not even with {SWITCH}=rebuild: "
            f"point the variable at the root of this checkpoint's files:\n  "
            + "\n  ".join(f"{ENVS[item.kind]}={item.root}: {item.what}: {s}" for item, s in other)
        )
    if revision:  # (the same checkpoint by name and fingerprint; the recorded Hub revision differs)
        raise PrepareError(
            f"expert files converted from another revision of {env.get('HY4_HF_MODEL')}'s checkpoint (name and "
            f"fingerprint equal, the recorded revision differs from this launch's: HY4_HF_REVISION, or what the "
            f"checkpoint's directory records) are not built over, not even with {SWITCH}=rebuild: if the files are of "
            f"the checkpoint on disk, set HY4_HF_REVISION to their revision; else point the variable at this "
            f"revision's files:\n  "
            + "\n  ".join(f"{ENVS[item.kind]}={item.root}: {item.what}: {s}" for item, s in revision)
        )
    stale = [(item, s) for item, s in found if s.startswith("stale")]
    stale_lines = "\n  ".join(f"{ENVS[item.kind]}={item.root}: {item.what}: {s}" for item, s in stale)
    stale_lines += _adoptions(stale)
    if check_only or switch == "0":
        why = f"{SWITCH}=0" if switch == "0" else "this call only checks (BoardEngine.open never builds)"
        rest = [(item, s) for item, s in found if not s.startswith("stale")]
        text = f"prepared expert files are missing or incomplete and {why} (not built at the start):"
        if rest:
            roots = " ".join(sorted({f"{ENVS[item.kind]}={item.root}" for item, _ in rest}))
            text += (
                "\n  "
                + describe(rest)
                + f"\n  all of them, before the Galaxy lock is taken: {SWITCH}=1 {roots} python -m {MODULE} "
                + f"--model-args '{json.dumps(args, default=str)}'"
            )
        if stale:
            text += (
                f"\n  stale (another container's stamp, none, another layer's, or no model record; built again in place "
                f"only with {SWITCH}=rebuild, or point the variable at another root):\n  " + stale_lines
            )
        raise PrepareError(
            text
            + '\n  (agentx/README.md, "Files the build reads"; the two tools need TT_METAL_MOCK_CLUSTER_DESC_PATH, '
            "prepare_on_start must run WITHOUT it: it sets it for its builders and checks nothing where it is set)"
        )
    if stale and switch != "rebuild":
        raise PrepareError(
            f"expert files of another container than this tree reads (or with no stamp, of another layer, or with no "
            f"model record) are not built again in place unless {SWITCH}=rebuild; move them away or point the "
            f"variable at another root:\n  " + stale_lines
        )


class _Stop:
    """A stop that arrives while a builder is being started is held until the builder is recorded in ``running``
    (raised there, it would leave a process that _end never sees, running on with the roots' locks)."""

    spawning = False
    signum = None


@contextlib.contextmanager
def _stoppable():
    """While the locks are held and builders may run: a SIGTERM, SIGINT or SIGHUP ends this process through its
    clean-up (SystemExit 128 + signal; the builders are ended and waited for, the locks released). Only in the main
    thread, where Python runs signal handlers; the handlers before are restored afterwards."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def stop(signum, frame):
        for s in STOPS:
            signal.signal(s, signal.SIG_IGN)  # (a second signal must not cut the clean-up short)
        log(f"{signal.Signals(signum).name}: ending the builders")
        if _Stop.spawning:
            _Stop.signum = signum  # (raised by _build_all once the builder is in ``running``)
            return
        raise SystemExit(128 + signum)

    _Stop.spawning, _Stop.signum = False, None
    before = {s: signal.signal(s, stop) for s in STOPS}
    try:
        yield
    finally:
        for s, handler in before.items():
            signal.signal(s, signal.SIG_DFL if handler is None else handler)


def _number(env, name: str, default: float) -> float:
    """A number of the environment: an empty value is the default, any other value that is not a number an error."""
    try:
        return float(env.get(name) or default)
    except ValueError:
        raise PrepareError(f"{name}={env.get(name)!r} is not a number") from None


def _lock(root: str, env=os.environ) -> int:
    path = Path(root) / LOCK
    limit, t0, waiting = _number(env, LOCK_TIMEOUT, 7200), time.time(), False
    try:
        Path(root).mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o664)
    except OSError as error:
        raise PrepareError(f"cannot create the lock file {path}: {error}") from error
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not waiting:
                    log(f"another start is building under {root}: waiting for its lock (at most {limit:.0f} s)")
                    waiting = True
                if time.time() - t0 >= limit:
                    raise PrepareError(
                        f"the lock {path} is still held by another start after {limit:.0f} s ({LOCK_TIMEOUT}): its "
                        f"build may still be running (`fuser {path}` names the processes); not waiting longer"
                    )
                time.sleep(0.5)
            except OSError as error:
                raise PrepareError(
                    f"cannot lock {path}: {error} (a read-only volume, or a file system without locks?)"
                ) from error
    except BaseException:
        os.close(fd)
        raise
    if waiting:
        log(f"the lock of {root} is free after {time.time() - t0:.0f} s")
    return fd


def _check_space(found) -> None:
    """Per file system: the layers to build under every root on it, against its free space."""
    need, roots = {}, {}
    for item, _ in found:
        dev = os.stat(item.root).st_dev
        need[dev] = need.get(dev, 0) + BYTES[item.kind]
        roots.setdefault(dev, set()).add(item.root)
    for dev, nbytes in need.items():
        where = sorted(roots[dev])
        free = shutil.disk_usage(where[0]).free
        if free < nbytes * 1.02:
            raise PrepareError(
                f"not enough space to build the expert files under {', '.join(where)} (one file system): "
                f"{nbytes / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free"
            )


def _check_checkpoint(env) -> None:
    model = env.get("HY4_HF_MODEL")
    if not model or not (Path(model) / "model.safetensors.index.json").is_file():
        raise PrepareError(
            f"the expert files are built from the checkpoint, and HY4_HF_MODEL={model!r} holds none "
            "(no model.safetensors.index.json)"
        )


def mock_descriptor(env=os.environ) -> str:
    """The simulated Galaxy's cluster descriptor: a file of the UMD submodule, of the build or of this tree."""
    bases = [env.get("TT_METAL_HOME"), env.get("TT_METAL_RUNTIME_ROOT"), str(TREE)]
    for base in [b for b in bases if b]:
        path = Path(base) / MOCK_DESC
        if path.is_file():
            return str(path)
    raise PrepareError(f"no simulated cluster descriptor {MOCK_DESC} under {[b for b in bases if b]}")


def child_env(env, workers: int) -> dict:
    out = dict(env)
    out["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = mock_descriptor(env)
    out.setdefault("ARCH_NAME", "blackhole")
    out["PYTHONPATH"] = os.pathsep.join([str(TREE)] + [p for p in [env.get("PYTHONPATH")] if p])
    cores = len(os.sched_getaffinity(0))
    out["OMP_NUM_THREADS"] = str(max(1, cores // workers))
    return out


def _spawn(item: Item, env: dict, locks=()) -> subprocess.Popen:
    """A builder in a session of its own (its process group is what _end stops); it inherits the roots' lock
    descriptors, so a root stays locked until the builder is gone even if this process is killed."""
    cmd = [sys.executable, "-m", MODULE, "--build", item.kind, "--root", item.root, "--layer", str(item.layer)]
    cmd += ["--split", item.mlp_split] + (["--mechanical"] if item.mechanical else [])
    return subprocess.Popen(cmd, env=env, cwd=str(TREE), start_new_session=True, pass_fds=tuple(locks))


def _end(procs, grace_s=30.0) -> None:
    """Stop the builders that still run: SIGTERM to each one's process group, SIGKILL after ``grace_s``; returns when
    they are gone (a process that an ended builder left behind is not looked for: the real builders start none)."""
    procs = [p for p in procs if hasattr(p, "pid")]  # (tests' stand-ins have no process)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for proc in procs:
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, sig)
        deadline = time.time() + grace_s
        for proc in procs:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=max(0.1, deadline - time.time()))
        if all(proc.poll() is not None for proc in procs):
            return


def _build_all(found, env, build) -> None:
    workers = max(1, int(_number(env, WORKERS, 3)))
    limit = _number(env, LAYER_TIMEOUT, 1800)
    todo = sorted((item for item, _ in found), key=lambda i: (i.kind in ("moe", "shared"), i.layer))
    log(
        f"building {len(todo)} layer directories with {workers} processes on the simulated mesh "
        f"(set {SWITCH}=0 to only check):\n  " + describe(found)
    )
    cenv = child_env(env, workers)
    running, failed, done, t0 = {}, [], 0, time.time()
    try:
        while todo or running:
            while todo and len(running) < workers and not failed:
                item = todo.pop(0)
                main = threading.current_thread() is threading.main_thread()
                _Stop.spawning = main  # (a stop now is held until the builder is in ``running``, then raised)
                try:
                    running[item] = (build(item, cenv), time.time())
                finally:
                    if main:
                        _Stop.spawning = False
                if main and _Stop.signum is not None:
                    raise SystemExit(128 + _Stop.signum)
            time.sleep(0.2)
            for item, (proc, start) in list(running.items()):
                rc = proc.poll()
                if rc is None and time.time() - start > limit:
                    _end([proc])
                    rc = f"no end after {limit:.0f} s ({LAYER_TIMEOUT}): ended"
                if rc is None:
                    continue
                del running[item]
                done += 1
                if rc != 0:
                    why = rc if isinstance(rc, str) else f"status {rc}"
                    failed.append((item, why))
                    log(f"{item.what} ({ENVS[item.kind]}) FAILED: {why}")
                else:
                    log(
                        f"{done} of {done + len(todo) + len(running)}: {item.what} ({ENVS[item.kind]}) in "
                        f"{time.time() - start:.0f} s; {time.time() - t0:.0f} s since the build began"
                    )
            if failed and not running:
                break
    finally:
        _end([proc for proc, _ in running.values()])  # (a stop or an error: no builder outlives this call)
    if failed:
        raise PrepareError(
            "building the expert files failed: "
            + ", ".join(f"{item.what} ({ENVS[item.kind]}, {why})" for item, why in failed)
            + " (the layers that finished are kept; the next start builds the rest)"
        )


def install(item: Item, staged: Path) -> None:
    """Move a layer's files from the staging root into place. First the staged layer must be complete (``state``:
    every tensor file, their sizes, the manifest), else a PrepareError and nothing of the installed layer is touched.
    Then the old manifest is removed, the older JSON files of this container format that the new build did not
    write, every other file the tool wrote, the manifest last (each a rename in one filesystem; data synced before
    the manifest appears). An installed layer whose model record names another checkpoint (or revision) than the
    staged one's is never replaced: a PrepareError, nothing touched."""
    from models.experimental.hy4_preview.fused.moe import prepare

    src, dst = item.directory(staged), item.directory()
    staged_state = state(Item(item.kind, str(staged), item.layer, item.mlp_split))
    if staged_state != "complete":
        raise PrepareError(f"the staged layer {src} is not complete ({staged_state}); {dst} is left as it was")
    new, old = (_record(d / item.marker) for d in (src, dst))
    diff = prepare.model_difference(old, new) if old and new else {}
    if diff:
        raise PrepareError(
            f"{dst} holds the files of another checkpoint than the staged layer's ((installed, staged): {diff}); "
            "never built over: it is left as it was"
        )
    names = sorted(p.name for p in src.iterdir() if p.is_file() and p.name != item.marker)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / item.marker).unlink(missing_ok=True)
    for old in dst.iterdir():
        if item.sidecar(old.name) and old.name not in names:
            old.unlink()
    for name in names:
        with open(src / name, "rb") as f:
            os.fsync(f.fileno())
        os.replace(src / name, dst / name)
    os.replace(src / item.marker, dst / item.marker)
    fd = os.open(str(dst), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _record(marker: Path):
    """The model record of a manifest, None when there is none (or no readable manifest)."""
    from models.experimental.hy4_preview.fused.moe import prepare

    try:
        return json.loads(marker.read_text()).get(prepare.RECORD) if marker.is_file() else None
    except (OSError, ValueError):
        return None


def build_drafter(item: Item, embedding=None, source=None) -> dict:
    """The drafter's conversion, in this process (on the simulated mesh): what ``weights.py --out <root>`` and then
    ``--verify`` do, from this process's environment (shard 245: drafter_shard; the backbone $HY4_HF_MODEL).
    weights.convert writes in place and stamp.json last (a conversion that stops leaves none: not complete); then
    every part is checked against the stamp (the tables against the embedding's), the full sha256 of the shard and of
    the embedding recomputed against the record (weights.verify), and the files checked as the start checks them.
    embedding / source: the backbone's embed_tokens and the drafter's tensors (tests; default: read from the files)."""
    from models.experimental.hy4_preview.fused.dfly2 import weights as WT

    t0 = time.time()
    shard = drafter_shard()
    assert shard is not None, "no shard 245: HY4_DFLY_SHARD, or HY4_HF_MODEL with a drafter"
    want, _ = drafter_want(os.environ, item.mechanical)
    if source is None:
        from models.experimental.hy4_preview.reference import dfly2 as D

        source = WT.Source.from_shard(shard, D.Dfly2Config.from_hf(WT.read_config(shard.parent)))
    if embedding is None:
        embedding = WT.read_embedding()
    record = WT.convert(item.root, source, want, embedding, WT.PARTS)
    t1 = time.time()
    emb = WT.embedding_stamp(embedding)
    for part in WT.PARTS:
        WT.check(item.root, want, part, embedding=emb)
    got = WT.verify(item.root, shard, embedding)
    s = drafter_state(item, lambda: (want, emb))
    assert s == "complete", (item, s)
    log(
        f"the drafter -> {item.root}: {sum(record['bytes_written'].values())} B converted in {t1 - t0:.0f} s, "
        f"verified in {time.time() - t1:.0f} s ({', '.join(sorted(got))} equal)"
    )
    return record


def build_one(item: Item) -> dict:
    """One layer, in this process (on the simulated mesh), staged under <root>/.hy4-prepare/ and installed; kind
    "dfly2": ``build_drafter``."""
    assert os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"), "host only: set TT_METAL_MOCK_CLUSTER_DESC_PATH"
    if item.kind == "dfly2":
        import torch

        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
        return build_drafter(item)
    import torch

    from models.experimental.hy4_preview.fused.moe import prepare

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    staged = Path(item.root) / TMP / f"{item.kind}-layer{item.layer}-{os.getpid()}"
    t0 = time.time()
    if item.kind == "dense":
        info = prepare.prepare_layer(str(staged), 0, "tp32", dense=True)
    elif item.kind == "moe":
        info = prepare.prepare_layer(str(staged), item.layer, item.split)
    elif item.kind == "shared":
        info = prepare.prepare_shared_layer(str(staged), item.layer, "tp8g4", kinds=KINDS)
    else:
        from models.experimental.hy4_preview.fused.mtp import weights as MW

        with MW._mapped_names():
            info = prepare.prepare_shared_layer(str(staged), MW.MTP_LAYER, "tp8g4", kinds=KINDS)
    install(item, staged)
    shutil.rmtree(staged, ignore_errors=True)
    assert state(item) == "complete", (item, state(item))
    log(f"layer {item.layer} -> {item.directory()}: {info['bytes']} B, {time.time() - t0:.1f} s")
    return info


def on_import() -> None:
    """The hook of the class the plugin loads: only with HY4_PREPARE_ON_IMPORT=1, ``ensure`` from the launch's
    environment, except inside vLLM's inspection of the model class (a child process whose output vLLM keeps to
    itself; the front's own import of the class follows it and does the work where its lines reach the log). A
    failure (any exception) is printed as one line "HY4_PREPARE error: ..." on stderr before it is raised: vLLM's
    registry catches the exception and reports only that the architecture could not be loaded."""
    if os.environ.get(ON_IMPORT) != "1":
        return
    main = sys.modules.get("__main__")
    if getattr(getattr(main, "__spec__", None), "name", None) == "vllm.model_executor.models.registry":
        return
    try:
        ensure()
    except Exception as error:
        text = str(error) if isinstance(error, PrepareError) else f"{type(error).__name__}: {error}"
        line = re.sub(r"\s*\n\s*", "; ", text)
        print(f"HY4_PREPARE error: {line}", file=sys.stderr, flush=True)
        raise


def _value(text: str):
    """A value of --engine-arg as the standalone server reads it: JSON, else the text."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-args", help="the model's arguments as JSON (default $HY4_VLLM_MODEL_ARGS)")
    ap.add_argument(
        "--engine-arg",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="a model argument as the standalone server takes it (serve_engine_board.sh), over --model-args",
    )
    ap.add_argument("--check", action="store_true", help="only check (as with HY4_PREPARE_EXPERTS=0)")
    ap.add_argument("--build", choices=sorted(BYTES), help=argparse.SUPPRESS)  # (one layer: a builder process)
    ap.add_argument("--root", help=argparse.SUPPRESS)
    ap.add_argument("--layer", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--split", default="tp8g4", help=argparse.SUPPRESS)  # (kind "moe": the model's mlp_split)
    ap.add_argument("--mechanical", action="store_true", help=argparse.SUPPRESS)  # (kind "dfly2": dfly2_mechanical)
    a = ap.parse_args(argv)
    if a.build:
        build_one(Item(a.build, a.root, a.layer, a.split, mechanical=a.mechanical))
        return 0
    env = dict(os.environ, **({SWITCH: "0"} if a.check else {}))
    if skipped(env):
        log(f"nothing checked: {skipped(env)}")
        return 0
    try:
        args = json.loads(a.model_args) if a.model_args else None
        if a.engine_arg:
            if any("=" not in kv for kv in a.engine_arg):
                raise PrepareError(f"--engine-arg takes KEY=VALUE, not {[kv for kv in a.engine_arg if '=' not in kv]}")
            args = {**(args or {}), **{k: _value(v) for k, v in (kv.split("=", 1) for kv in a.engine_arg)}}
        ensure(args, env=env)
    except PrepareError as error:
        print(f"HY4_PREPARE error: {error}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
