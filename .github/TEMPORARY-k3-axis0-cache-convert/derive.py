"""Derive the SP-axis-0 twins of a source cache's tensorbins into a staging directory. Standard library only.

    python3 derive.py <source dir> <staging dir> --manifest <file> [--layers 0-23] [--globals] [--threads 16]

The source is opened read-only. Every file is planned first (header round-trip, class checks); one unrecognized
file stops the run before anything is written. Each twin is written under a temporary name, synced, and linked to
its final name, which fails rather than overwrites. The manifest gets one line per file:
`<sha256 of the written bytes> <size> <kind> <target name> <source name>`.
"""

from __future__ import annotations

import argparse
import grp
import hashlib
import os
import re
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import flip
import tbin

CHUNK = 16 << 20
GROUP = "cache-writers"
GLOBAL_NAMES = re.compile(r"^(embed_weight|norm_weight|attn_res\.output)_dtype_")
LAYER_NAMES = re.compile(r"^(?:layer_|attn_res\.layers\.)(\d+)\.")


def cache_gid() -> int:
    """Group id of cache-writers. K3_CACHE_GID overrides the name lookup, for hosts whose /etc/group lacks the name."""
    if os.environ.get("K3_CACHE_GID"):
        return int(os.environ["K3_CACHE_GID"])
    return grp.getgrnam(GROUP).gr_gid


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def layer_of(name: str) -> int | None:
    """The layer a tensorbin belongs to, or None for a model-level file."""
    match = LAYER_NAMES.match(name)
    if match:
        return int(match.group(1))
    if GLOBAL_NAMES.match(name):
        return None
    raise flip.UnrecognizedFile(f"name of unknown form: {name}")


def select(names: list[str], layers: range | None, with_globals: bool) -> list[str]:
    out = []
    for name in names:
        layer = layer_of(name)
        if (layer is None and with_globals) or (layer is not None and layers is not None and layer in layers):
            out.append(name)
    return out


def write_twin(source_path: str, target_path: str, plan: flip.Plan, gid: int) -> str:
    """Write the twin; returns the sha256 of the bytes written."""
    digest = hashlib.sha256()
    temp_path = f"{target_path}.partial.{os.getpid()}.{threading.get_ident()}"
    source = os.open(source_path, os.O_RDONLY)
    try:
        target = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o664)
        try:
            if os.fstat(target).st_gid != gid:  # chgrp only when needed; the setgid parent already sets it
                os.fchown(target, -1, gid)
            os.fchmod(target, 0o664)
            written = 0

            def emit(data: bytes) -> None:
                nonlocal written
                view = memoryview(data)
                while view:
                    count = os.write(target, view)
                    view = view[count:]
                digest.update(data)
                written += len(data)

            emit(struct.pack("<Q", len(plan.header)))
            emit(plan.header)
            data_start = written
            source_data_start = 8 + plan.source_header_size
            for source_offset, target_offset, size in plan.segments:
                gap = data_start + target_offset - written
                if gap < 0:
                    raise RuntimeError(f"{target_path}: segment overlaps the previous one")
                if gap:
                    emit(b"\0" * gap)
                position, remaining = source_data_start + source_offset, size
                while remaining:
                    data = os.pread(source, min(CHUNK, remaining), position)
                    if not data:
                        raise RuntimeError(f"{source_path}: short read at {position}")
                    emit(data)
                    position += len(data)
                    remaining -= len(data)
            if written != plan.file_size:
                raise RuntimeError(f"{target_path}: wrote {written} bytes, planned {plan.file_size}")
            os.fsync(target)
        finally:
            os.close(target)
        os.link(temp_path, target_path)  # fails if the name exists: never overwrites
    finally:
        os.close(source)
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("staging")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--layers", help="inclusive range A-B")
    parser.add_argument("--globals", action="store_true", dest="with_globals")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    layers = None
    if args.layers:
        first, last = (int(x) for x in args.layers.split("-"))
        layers = range(first, last + 1)
    gid = cache_gid()
    os.umask(0o002)
    if os.path.exists(args.manifest):
        print(f"manifest {args.manifest} exists; refusing to append", file=sys.stderr)
        return 2

    names = sorted(e.name for e in os.scandir(args.source) if e.name.endswith(".tensorbin"))
    selected = select(names, layers, args.with_globals)
    print(f"{stamp()} START source={args.source} staging={args.staging} layers={args.layers} globals={args.with_globals} threads={args.threads} selected={len(selected)}", flush=True)

    # Plan everything before writing anything.
    def plan_one(name: str):
        target = flip.target_name(name)
        if target is None:
            return name, None, None
        return name, target, flip.plan_file(os.path.join(args.source, name), name)

    plans = []
    obsolete = 0
    with ThreadPoolExecutor(args.threads) as pool:
        for name, target, plan in pool.map(plan_one, selected):
            if target is None:
                obsolete += 1
            else:
                plans.append((name, target, plan))
    targets = [t for _, t, _ in plans]
    if len(set(targets)) != len(targets):
        raise flip.UnrecognizedFile("two source files map to one target name")
    total = sum(p.file_size for _, _, p in plans)
    kinds = {}
    for _, _, p in plans:
        kinds[p.kind] = kinds.get(p.kind, 0) + 1
    print(f"{stamp()} PLANNED files={len(plans)} bytes={total} obsolete_skipped={obsolete} kinds={kinds}", flush=True)

    os.makedirs(args.staging, mode=0o2775, exist_ok=True)
    present = {e.name for e in os.scandir(args.staging)}
    clash = present & set(targets)
    if clash:
        print(f"{stamp()} STOP {len(clash)} target names already in staging, e.g. {sorted(clash)[:3]}", flush=True)
        return 2

    done_files = done_bytes = 0
    started = last = time.time()
    lock = threading.Lock()
    # Largest first keeps the threads evenly loaded.
    plans.sort(key=lambda item: -item[2].file_size)
    with open(args.manifest, "x") as manifest, ThreadPoolExecutor(args.threads) as pool:
        futures = {
            pool.submit(write_twin, os.path.join(args.source, name), os.path.join(args.staging, target), plan, gid): (
                name,
                target,
                plan,
            )
            for name, target, plan in plans
        }
        for future in as_completed(futures):
            name, target, plan = futures[future]
            sha = future.result()  # any failure stops the run
            with lock:
                manifest.write(f"{sha} {plan.file_size} {plan.kind} {target} {name}\n")
                done_files += 1
                done_bytes += plan.file_size
                if time.time() - last > 30:
                    last = time.time()
                    manifest.flush()
                    rate = done_bytes / (last - started) / 1e6
                    eta = (total - done_bytes) / max(rate * 1e6, 1)
                    print(f"{stamp()} PROGRESS files={done_files}/{len(plans)} bytes={done_bytes / 1e9:.1f}/{total / 1e9:.1f}GB rate={rate:.0f}MB/s eta={eta:.0f}s", flush=True)
    print(f"{stamp()} END files={done_files} bytes={done_bytes} seconds={time.time() - started:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
