# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The prepared expert files of the serving form, built at the start when they are missing, BEFORE the device opens.

    python -m models.experimental.hy4_preview.fused.serve.prepare_on_start [--model-args JSON] [--check]

What the build reads (agentx/README.md, "Files the build reads") and what this module makes of each, from the
checkpoint in $HY4_HF_MODEL:
    HY4_MOE_STREAMS          layer 0's dense FFN, <root>/layer0/tp32 (fused/moe/prepare.py prepare_layer, format 1)
    HY4_SHARED_STREAMS       MoE layers 1 .. layers - 1 in the shared order, <root>/layer<N>/tp8g4, gate | up and down
                             (prepare.py prepare_shared_layer, format 2); only for a model with shared_layers
    HY4_MTP_SHARED_STREAMS   the draft layer, <root>/layer78/tp8g4, format 2 (as agentx/prepare_mtp_shared.py); only
                             for a model with shared_layers and draft_steps
The model's arguments (layers, shared_layers, draft_steps) are the launch's: $HY4_VLLM_MODEL_ARGS, or BoardEngine.open's.
An item whose variable is not set is not looked at (the reader's default applies, as before).

Complete. A layer's directory is complete when its manifest (``manifest.json``; ``manifest.shared.json`` in the shared
order) is there, its container stamp is the one this tree reads (prepare.container_stamp / shared_stamp), every
tensor file of the 32 chips is there, the files of one kind have one size, and their sizes add up to the manifest's
"bytes". prepare.py writes the manifest after the tensors; here a layer is also built under a temporary directory
in its root (``.hy4-prepare/``) and moved into place file by file with the manifest LAST (an older manifest is
removed first), so a start that is interrupted anywhere leaves no layer that reads as complete. A layer with another
container's stamp is built again; files of another container beside it (format 1 next to format 2) stay.

Building. Each missing layer is one process (``--build``) on the simulated mesh (TT_METAL_MOCK_CLUSTER_DESC_PATH:
ttnn's host conversion would open the board otherwise, and a process cannot hold both), HY4_PREPARE_WORKERS of them
at once (default 3). The builder holds a lock file in each root it writes (``.hy4-prepare.lock``): a second start
waits for the first and then finds the files complete. The free space of each root and the checkpoint are checked
first. Progress: a line a layer with its time ("HY4_PREPARE"), in the server's log.

HY4_PREPARE_EXPERTS=0: nothing is built; a missing or incomplete item is an error that names it and the commands
that make it. Nothing is done on the simulated mesh (the mock loads no expert files) or with a stand-in model
(HY4_VLLM_MODEL). When everything is complete the cost is a stat of every file (about 5,000) and the manifests' reads.

Called (before any process opens the mesh) by serve_vllm.sh before it takes the Galaxy lock, by the import of
generator_vllm_board.py (the class the plugin loads: vLLM's front imports it while it checks its configuration, the
engine process again before the plugin's worker opens the mesh), and by BoardEngine.open (the standalone server).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

SWITCH = "HY4_PREPARE_EXPERTS"  # 0: check only, never build
WORKERS = "HY4_PREPARE_WORKERS"  # processes that build layers at once (default 3)
TREE = Path(__file__).resolve().parents[5]  # (this tt-metal checkout: what the builders import)
MODULE = "models.experimental.hy4_preview.fused.serve.prepare_on_start"
MOCK_DESC = "tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_galaxy.yaml"
TMP = ".hy4-prepare"
LOCK = ".hy4-prepare.lock"
MTP_LAYER = 78  # fused/mtp/weights.py MTP_LAYER (the draft layer's slot; the test checks the two agree)
KINDS = ("gate_up", "down")
CHIPS = 32
# bytes of a layer's tensors (what the runs of record loaded), for the free-space check
BYTES = {"dense": 382_230_528, "shared": 5_605_711_872, "mtp": 5_605_711_872}
COMMANDS = {
    "dense": "python -m models.experimental.hy4_preview.fused.moe.prepare --layers 0 --split tp32 --out {root}",
    "shared": "python -m models.experimental.hy4_preview.fused.moe.prepare --layers {layers} --split tp8g4 "
    "--order shared --kinds gate_up down --out {root}",
    "mtp": "python models/experimental/hy4_preview/fused/serve/agentx/prepare_mtp_shared.py {root}",
}
ENVS = {"dense": "HY4_MOE_STREAMS", "shared": "HY4_SHARED_STREAMS", "mtp": "HY4_MTP_SHARED_STREAMS"}


class PrepareError(RuntimeError):
    pass


@dataclass(frozen=True)
class Item:
    """One layer's directory of one container: kind "dense" (layer 0, tp32, format 1), "shared" or "mtp" (tp8g4,
    format 2)."""

    kind: str
    root: str
    layer: int

    @property
    def split(self) -> str:
        return "tp32" if self.kind == "dense" else "tp8g4"

    @property
    def marker(self) -> str:
        return "manifest.json" if self.kind == "dense" else "manifest.shared.json"

    def files(self) -> list:
        suffix = "tensorbin" if self.kind == "dense" else "shared.tensorbin"
        return [f"chip{chip:02d}.{kind}.{suffix}" for chip in range(CHIPS) for kind in KINDS]

    def directory(self, root=None) -> Path:
        return Path(root or self.root) / f"layer{self.layer}" / self.split

    def stamp(self) -> dict:
        from models.experimental.hy4_preview.fused.moe import prepare

        if self.kind == "dense":
            return prepare.container_stamp("tp32", dense=True)
        return prepare.shared_stamp("tp8g4", kinds=KINDS)


def plan(args: dict, env=os.environ) -> list:
    """The items a model with these arguments reads (PrefillDecodeModel's: layers 78, no shared layers, no drafts
    by default), for the variables that are set."""
    layers = int(args.get("layers", 78))
    shared = bool(args.get("shared_layers"))
    items = []
    if env.get(ENVS["dense"]):
        items.append(Item("dense", env[ENVS["dense"]], 0))
    if shared and env.get(ENVS["mtp"]) and args.get("draft_steps") is not None:
        items.append(Item("mtp", env[ENVS["mtp"]], MTP_LAYER))
    if shared and env.get(ENVS["shared"]):
        items += [Item("shared", env[ENVS["shared"]], n) for n in range(1, min(layers, MTP_LAYER))]
    return items


def state(item: Item) -> str:
    """A layer on disk: "complete", "missing", "incomplete: <why>" or "stale: <stamp difference>"."""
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

    diff = prepare.stamp_difference(info.get("stamp"), item.stamp())
    if diff:
        return f"stale: {diff}"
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


def not_complete(items) -> list:
    return [(item, s) for item in items for s in [state(item)] if s != "complete"]


def describe(found) -> str:
    """The items by variable and root, their layers and states, and the command that makes each."""
    lines = []
    for kind in ("dense", "shared", "mtp"):
        mine = [(item, s) for item, s in found if item.kind == kind]
        if not mine:
            continue
        root = mine[0][0].root
        layers = [item.layer for item, _ in mine]
        states = sorted({s.split(":")[0] for _, s in mine})
        lines.append(
            f"{ENVS[kind]}={root}: layer{'s' if len(layers) > 1 else ''} {_ranges(layers)} ({', '.join(states)}); "
            f"made by: {COMMANDS[kind].format(root=root, layers=' '.join(map(str, layers)))}"
        )
    return "\n  ".join(lines)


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


def ensure(args: dict | None = None, env=os.environ, build=None) -> list:
    """Make every item the model reads complete (HY4_PREPARE_EXPERTS=0: only check). Returns the items built.
    build: (item, child environment) -> Popen, the builder of one layer (tests replace it)."""
    if args is None:
        args = json.loads(env.get("HY4_VLLM_MODEL_ARGS", "{}") or "{}")
    if env.get("TT_METAL_MOCK_CLUSTER_DESC_PATH") or env.get("HY4_VLLM_MODEL"):
        return []  # (the simulated mesh loads no expert file; a stand-in model reads none)
    items = plan(args, env)
    t0 = time.time()
    found = not_complete(items)
    if not found:
        if items:
            log(f"expert files complete: {len(items)} layer directories checked in {time.time() - t0:.1f} s")
        return []
    if env.get(SWITCH, "1") == "0":
        raise PrepareError(
            f"prepared expert files are missing or incomplete and {SWITCH}=0 (not built at the start):\n  "
            + describe(found)
            + '\n  (agentx/README.md, "Files the build reads"; the tools need TT_METAL_MOCK_CLUSTER_DESC_PATH)'
        )
    roots = sorted({item.root for item, _ in found})
    locks = []
    try:
        for root in roots:
            locks.append(_lock(root))
        found = not_complete(items)  # (another start may have built them while this one waited)
        if found:
            _check_space(found)
            _check_checkpoint(env)
            for root in roots:
                shutil.rmtree(Path(root) / TMP, ignore_errors=True)  # (what an interrupted build left)
            _build_all(found, env, build or _spawn)
            for root in roots:
                shutil.rmtree(Path(root) / TMP, ignore_errors=True)
        bad = not_complete(items)
        if bad:
            raise PrepareError("expert files still not complete after the build:\n  " + describe(bad))
    finally:
        for fd in locks:
            os.close(fd)
    built = f"{len(found)} layer directories built" if found else "built by another start while this one waited"
    log(f"expert files complete: {built}, {time.time() - t0:.0f} s")
    return [item for item, _ in found]


def _lock(root: str) -> int:
    Path(root).mkdir(parents=True, exist_ok=True)
    fd = os.open(str(Path(root) / LOCK), os.O_RDWR | os.O_CREAT, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log(f"another start is building under {root}: waiting for its lock")
        t0 = time.time()
        fcntl.flock(fd, fcntl.LOCK_EX)
        log(f"the lock of {root} is free after {time.time() - t0:.0f} s")
    return fd


def _check_space(found) -> None:
    need = {}
    for item, _ in found:
        need[item.root] = need.get(item.root, 0) + BYTES[item.kind]
    for root, nbytes in need.items():
        free = shutil.disk_usage(root).free
        if free < nbytes * 1.02:
            raise PrepareError(
                f"not enough space to build the expert files under {root}: {nbytes / 1e9:.1f} GB needed, "
                f"{free / 1e9:.1f} GB free"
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


def _spawn(item: Item, env: dict) -> subprocess.Popen:
    cmd = [sys.executable, "-m", MODULE, "--build", item.kind, "--root", item.root, "--layer", str(item.layer)]
    return subprocess.Popen(cmd, env=env, cwd=str(TREE))


def _build_all(found, env, build) -> None:
    workers = max(1, int(env.get(WORKERS, "3")))
    todo = sorted((item for item, _ in found), key=lambda i: (i.kind == "shared", i.layer))
    log(
        f"building {len(todo)} layer directories with {workers} processes on the simulated mesh "
        f"(set {SWITCH}=0 to only check):\n  " + describe(found)
    )
    cenv = child_env(env, workers)
    running, failed, done, t0 = {}, [], 0, time.time()
    while todo or running:
        while todo and len(running) < workers and not failed:
            item = todo.pop(0)
            running[item] = (build(item, cenv), time.time())
        time.sleep(0.2)
        for item, (proc, start) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del running[item]
            done += 1
            if rc != 0:
                failed.append((item, rc))
                log(f"layer {item.layer} ({ENVS[item.kind]}) FAILED with status {rc}")
            else:
                log(
                    f"{done} of {done + len(todo) + len(running)}: layer {item.layer} ({ENVS[item.kind]}) in "
                    f"{time.time() - start:.0f} s; {time.time() - t0:.0f} s since the build began"
                )
        if failed and not running:
            break
    if failed:
        raise PrepareError(
            "building the expert files failed: "
            + ", ".join(f"layer {item.layer} ({ENVS[item.kind]}, status {rc})" for item, rc in failed)
            + " (the layers that finished are kept; the next start builds the rest)"
        )


def install(item: Item, staged: Path) -> None:
    """Move a layer's files from the staging root into place: the old manifest removed first, the tensors, the
    manifest last (each a rename in one filesystem; data synced before the manifest appears)."""
    src, dst = item.directory(staged), item.directory()
    dst.mkdir(parents=True, exist_ok=True)
    (dst / item.marker).unlink(missing_ok=True)
    for name in item.files():
        with open(src / name, "rb") as f:
            os.fsync(f.fileno())
        os.replace(src / name, dst / name)
    os.replace(src / item.marker, dst / item.marker)
    fd = os.open(str(dst), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def build_one(item: Item) -> dict:
    """One layer, in this process (on the simulated mesh), staged under <root>/.hy4-prepare/ and installed."""
    assert os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"), "host only: set TT_METAL_MOCK_CLUSTER_DESC_PATH"
    import torch

    from models.experimental.hy4_preview.fused.moe import prepare

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    staged = Path(item.root) / TMP / f"{item.kind}-layer{item.layer}-{os.getpid()}"
    t0 = time.time()
    if item.kind == "dense":
        info = prepare.prepare_layer(str(staged), 0, "tp32", dense=True)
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
    """The hook of the class the plugin loads: ``ensure`` from the launch's environment, except inside vLLM's
    inspection of the model class (a child process whose output vLLM keeps to itself; the front's own import of the
    class follows it and does the work where its lines reach the log)."""
    main = sys.modules.get("__main__")
    if getattr(getattr(main, "__spec__", None), "name", None) == "vllm.model_executor.models.registry":
        return
    ensure()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-args", help="the model's arguments as JSON (default $HY4_VLLM_MODEL_ARGS)")
    ap.add_argument("--check", action="store_true", help="only check (as with HY4_PREPARE_EXPERTS=0)")
    ap.add_argument("--build", choices=sorted(BYTES), help=argparse.SUPPRESS)  # (one layer: a builder process)
    ap.add_argument("--root", help=argparse.SUPPRESS)
    ap.add_argument("--layer", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.build:
        build_one(Item(a.build, a.root, a.layer))
        return 0
    env = dict(os.environ, **({SWITCH: "0"} if a.check else {}))
    try:
        ensure(json.loads(a.model_args) if a.model_args else None, env=env)
    except PrepareError as error:
        print(f"HY4_PREPARE error: {error}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
