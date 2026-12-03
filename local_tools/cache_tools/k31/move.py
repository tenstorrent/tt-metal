"""Move staged tpaxis1 files into the live tpaxis1 dir without touching existing files, then write layer markers.

usage: move.py STAGING_DIR TPAXIS1_DIR TPAXIS0_DIR LAYERS MANIFEST [--dry-run]
* Every staged file must be in MANIFEST (derive's name/size/sha256/kind) with the same size, and must have a tpaxis0
  twin of that size; anything else aborts before the first move.
* A staged name that already exists in TPAXIS1_DIR aborts before the first move (nothing is overwritten).
* Each move is link(2) + unlink of the staged name: link fails if the target exists, so no existing file is replaced
  even under a race.
* After all files are in place, every selected layer whose tensorbin set now matches tpaxis0's (names mapped, sizes
  equal) gets `.layer_N.complete` (O_EXCL, mode 664), as the generator's mark_layer_cached does; an existing marker
  is left alone.
"""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from derive import LAYER_RE, dst_name, log  # noqa: E402


def main() -> int:
    staging, t1, t0, layers, manifest = sys.argv[1:6]
    dry = "--dry-run" in sys.argv
    lo, hi = (int(x) for x in layers.split("-"))
    os.umask(0o002)
    man = {}
    for line in open(manifest):
        n, size, sha, kind = line.rstrip("\n").split("\t")
        man[n] = (int(size), sha, kind)
    staged = sorted(n for n in os.listdir(staging) if n.endswith(".tensorbin"))
    others = sorted(n for n in os.listdir(staging) if not n.endswith(".tensorbin"))
    t0_sizes = {dst_name(e.name): e.stat().st_size for e in os.scandir(t0) if e.name.endswith(".tensorbin")}
    t1_existing = set(os.listdir(t1))
    problems = []
    if others:
        problems.append(f"non-tensorbin entries in staging (e.g. temp files): {others[:5]}")
    for n in staged:
        size = os.path.getsize(os.path.join(staging, n))
        if n not in man or man[n][0] != size:
            problems.append(f"{n}: not in manifest or size differs")
        if t0_sizes.get(n) != size:
            problems.append(f"{n}: tpaxis0 twin missing or size differs")
        if n in t1_existing:
            problems.append(f"{n}: already exists in tpaxis1")
        m = LAYER_RE.match(n)
        if m and not lo <= int(m.group(1)) <= hi:
            problems.append(f"{n}: outside layers {lo}-{hi}")
    log(f"CHECK staged={len(staged)} manifest={len(man)} problems={len(problems)}")
    for p in problems[:20]:
        log(f"  PROBLEM {p}")
    if problems:
        return 1
    if dry:
        log("DRY-RUN: no changes")
        return 0
    moved = 0
    for n in staged:
        src, dst = os.path.join(staging, n), os.path.join(t1, n)
        os.link(src, dst)  # raises FileExistsError rather than replace
        os.unlink(src)
        moved += 1
        if moved % 1000 == 0:
            log(f"PROGRESS moved={moved}/{len(staged)}")
    log(f"MOVED {moved}")
    # Markers: per layer, the tpaxis1 tensorbin set must equal tpaxis0's (mapped names, sizes).
    t1_sizes = {e.name: e.stat().st_size for e in os.scandir(t1) if e.name.endswith(".tensorbin")}
    by_layer: dict[int, dict[str, int]] = {}
    for n, s in t0_sizes.items():
        m = LAYER_RE.match(n)
        if m:
            by_layer.setdefault(int(m.group(1)), {})[n] = s
    marked, bad = [], []
    for layer in range(lo, hi + 1):
        want = by_layer.get(layer, {})
        have = {n: t1_sizes.get(n) for n in want}
        if not want or any(have[n] != want[n] for n in want):
            bad.append(layer)
            continue
        marker = os.path.join(t1, f".layer_{layer}.complete")
        if os.path.exists(marker):
            continue
        fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o664)
        os.close(fd)
        marked.append(layer)
    log(f"MARKERS written={len(marked)} layers={marked[:3]}..{marked[-3:]} incomplete_layers={bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
