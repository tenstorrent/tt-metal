# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Restartable streaming converter: HF checkpoint -> ``<root>/<unit>/<tensor>/chip<k>.tensorbin`` (no device, no chips.sh).

    nice -n 19 python_env/bin/python -m models.demos.blackhole.qwen4_35b_a3b.convert.run --units all

One unit (``global``, ``layerNN``, ``mtp0``) at a time, one recipe at a time: peak RSS is one layer's tensors (~3 GB for the
experts). A tensor is done when its ``manifest.json`` exists and matches the recipe id (recipe version + the flags it uses +
ckpt_id + config sha) and its files have the recorded sizes; a killed run therefore resumes at the first missing entry
(partial ``*.tmp.tensorbin`` files are overwritten). Resource limits (shared box): nice 19, CPU affinity to ``--cpus``
(default the last 6 cores), torch/OMP threads <= ``--threads``, abort if RSS passes ``--max-rss-gb``.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.convert import store
from models.demos.blackhole.qwen4_35b_a3b.convert.recipes import RECIPES, Ctx, Flags, identity, run_recipe, units

SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"
)
WEIGHTS = Path("/home/ttuser/ssinghal/qwen4_weights")


def limit_resources(threads: int, cpus: str | None) -> None:
    if os.nice(0) < 19:
        os.nice(19 - os.nice(0))
    if cpus:
        lo, _, hi = cpus.partition("-")
        os.sched_setaffinity(0, range(int(lo), int(hi or lo) + 1))
    torch.set_num_threads(threads)


def rss_gb() -> float:
    with open("/proc/self/status") as status:
        return int(next(l for l in status if l.startswith("VmRSS:")).split()[1]) / 2**20


def select_units(cfg, names: str, flags: Flags) -> list[str]:
    every = list(units(cfg, flags))
    if names == "all":
        return every
    picked = []
    for token in names.split(","):
        token = token.strip()
        name = f"layer{int(token):02d}" if token.isdigit() else token
        if name not in every:
            raise SystemExit(
                f"unknown unit {token!r}; units: global, layer00..layer{cfg.num_hidden_layers - 1:02d}, mtp0"
            )
        picked.append(name)
    return picked


def write_index(root: Path, ckpt: Qwen4Checkpoint, flags: Flags) -> dict:
    """``<root>/manifest.json``: summary of every committed tensor entry (the per-tensor manifests are the source of truth)."""

    unit_info, total, replicated = {}, 0, 0
    for unit_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        tensors = {}
        for tensor_dir in sorted(p for p in unit_dir.iterdir() if p.is_dir()):
            entry = store.read_entry(unit_dir, tensor_dir.name)
            if entry:
                tensors[tensor_dir.name] = {
                    k: entry[k]
                    for k in (
                        "recipe",
                        "recipe_version",
                        "dtype",
                        "ttnn_layout",
                        "shape",
                        "replicated",
                        "disk_bytes",
                        "sources",
                    )
                }
                total += entry["disk_bytes"]
        if tensors:
            unit_info[unit_dir.name] = tensors
    index = {
        "format": store.FORMAT,
        "model": ckpt.config.__class__.__name__,
        "ckpt_id": ckpt.ckpt_id,
        "snapshot": str(ckpt.root),
        "config_sha256": ckpt.config.config_sha256,
        "chips": store.CHIPS,
        "flags": flags.__dict__,
        "recipes": {n: r.version for n, r in sorted(RECIPES.items())},
        "disk_bytes": total,
        "units": unit_info,
    }
    store._atomic_json(root / "manifest.json", index)
    return index


def convert(
    ckpt,
    root: Path,
    names: str,
    flags: Flags,
    *,
    verify: bool = False,
    roundtrip: bool = True,
    max_rss_gb: float = 40.0,
    log=print,
) -> list[dict]:
    cfg = ckpt.config
    root.mkdir(parents=True, exist_ok=True)
    plan = units(cfg, flags)
    rows = []
    for unit_name in select_units(cfg, names, flags):
        unit_dir = root / unit_name
        unit_dir.mkdir(exist_ok=True)
        for recipe_name, prefix in plan[unit_name].steps:
            r = RECIPES[recipe_name]
            ctx = Ctx(cfg, ckpt, prefix, flags)
            ident = identity(r, ctx, ckpt.ckpt_id, unit_name)
            if all(store.entry_ok(unit_dir, o, ident, verify=verify) for o in r.outputs):
                rows.append({"unit": unit_name, "recipe": recipe_name, "skipped": True})
                log(f"skip   {unit_name}/{recipe_name} (manifests match)")
                continue
            start = time.time()
            outs = run_recipe(recipe_name, ctx)
            made = time.time() - start
            entries = [store.write_out(unit_dir, o, ident, roundtrip=roundtrip) for o in outs]
            row = {
                "unit": unit_name,
                "recipe": recipe_name,
                "convert_s": round(made, 2),
                "write_s": round(sum(e["secs"] for e in entries), 2),
                "disk_bytes": sum(e["disk_bytes"] for e in entries),
                "tensors": {e["tensor"]: e["disk_bytes"] for e in entries},
                "rss_gb": round(rss_gb(), 2),
                "maxrss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
            }
            rows.append(row)
            log(json.dumps(row))
            del outs
            if row["maxrss_gb"] > max_rss_gb:
                raise SystemExit(f"peak RSS {row['maxrss_gb']} GB exceeds {max_rss_gb} GB: stopping")
        write_index(root, ckpt, flags)
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=os.environ.get("QWEN4_CHECKPOINT", str(SNAPSHOT)))
    p.add_argument("--root", help=f"default {WEIGHTS}/<ckpt_id>")
    p.add_argument("--units", default="all", help="'all' or comma list of: global, layer numbers, mtp0 (e.g. 0,3,mtp0)")
    p.add_argument("--moe-split", default="ep4", choices=("ep4", "ep2tp2", "both"))
    p.add_argument("--hc-dtype", default="bf16", choices=("bf16", "bfp8"))
    p.add_argument("--layout", default="p0")
    p.add_argument("--ring", type=int, default=8)
    p.add_argument("--qsa-order", choices=("chain", "legacy"), default="chain")
    p.add_argument("--verify", action="store_true", help="re-hash existing files when deciding what to skip")
    p.add_argument("--no-roundtrip", action="store_true", help="skip the load-back bit-exact check after each write")
    p.add_argument("--list", action="store_true", help="print the plan and exit")
    p.add_argument(
        "--check",
        action="store_true",
        help="after converting, re-assemble the files and compare with the checkpoint (gate 2)",
    )
    p.add_argument("--check-only", action="store_true", help="only re-assemble + compare what is already under --root")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--cpus", default="10-15", help="CPU affinity range lo-hi ('' = leave alone)")
    p.add_argument("--max-rss-gb", type=float, default=40.0)
    p.add_argument(
        "--allow-other-ckpt", action="store_true", help="convert a snapshot that is not the program's ckpt_id.json"
    )
    args = p.parse_args(argv)

    limit_resources(args.threads, args.cpus or None)
    ckpt = Qwen4Checkpoint(args.checkpoint)
    stamp = Path(os.environ.get("PROGRAM", "/home/ttuser/ssinghal/qwen4_program")) / "ckpt_id.json"
    if stamp.is_file() and not ckpt.matches_stamp(stamp) and not args.allow_other_ckpt:
        raise SystemExit(f"checkpoint {ckpt.ckpt_id} does not match the program stamp {stamp} (use --allow-other-ckpt)")
    flags = Flags(
        layout=args.layout,
        hc_dtype=args.hc_dtype,
        moe_split=args.moe_split,
        ring=args.ring,
        qsa_order=args.qsa_order,
    )
    root = Path(args.root) if args.root else WEIGHTS / ckpt.ckpt_id
    if args.list:
        for name in select_units(ckpt.config, args.units, flags):
            print(name, [r for r, _ in units(ckpt.config, flags)[name].steps])
        return 0
    if not args.check_only:
        rows = convert(
            ckpt,
            root,
            args.units,
            flags,
            verify=args.verify,
            roundtrip=not args.no_roundtrip,
            max_rss_gb=args.max_rss_gb,
        )
    else:
        rows = []
    if args.check or args.check_only:
        from models.demos.blackhole.qwen4_35b_a3b.convert.check import verify_units

        results = verify_units(ckpt, root, args.units, flags)
        bad = [r for r in results if not r[2].ok]
        print(f"check: {len(results) - len(bad)}/{len(results)} comparisons OK")
        if bad:
            return 1
    done = [r for r in rows if not r.get("skipped")]
    print(
        f"done: {len(done)} recipes written, {len(rows) - len(done)} skipped, {sum(r['disk_bytes'] for r in done) / 1e9:.2f} GB, "
        f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB, root {root}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
