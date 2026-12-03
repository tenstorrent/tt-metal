"""Byte-for-byte compare candidate tensorbins against reference tensorbins, enumerating both sides.

usage: compare.py REF_DIR CAND_DIR LAYERS [--globals a,b] [--cand-axis 0|1] [--workers N] [--report PATH]
Reference names are tpaxis1 names; with --cand-axis 0 the candidate file for a reference name is its tpaxis0 twin
(mutation control: the untransposed default cache). A file pair compares equal only if sizes and every byte match;
the compare stops at the first differing 1 MiB block. Prints a timestamped progress line at least every 30 s.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from derive import LAYER_RE, log, select  # noqa: E402

BLOCK = 1 << 20


def first_diff(a: str, b: str) -> int | None:
    if os.path.getsize(a) != os.path.getsize(b):
        return -1
    with open(a, "rb") as fa, open(b, "rb") as fb:
        pos = 0
        while True:
            x = fa.read(BLOCK)
            y = fb.read(BLOCK)
            if x != y:
                for i in range(min(len(x), len(y))):
                    if x[i] != y[i]:
                        return pos + i
                return pos + min(len(x), len(y))
            if not x:
                return None
            pos += len(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cand")
    ap.add_argument("layers")
    ap.add_argument("--globals", default="")
    ap.add_argument("--cand-axis", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.layers.split("-"))
    g = {x for x in a.globals.split(",") if x}
    ref = dict(select(a.ref, lo, hi, g))

    def cand_name(n: str) -> str:
        return n.replace(".mesh4x4.tpaxis1_", ".mesh4x4.tpaxis0_") if a.cand_axis == 0 else n

    cand_all = dict(select(a.cand, lo, hi, g))
    cand_map = {cand_name(n): n for n in ref}
    missing_in_cand = sorted(n for n in ref if cand_name(n) not in cand_all)
    extra_in_cand = sorted(c for c in cand_all if c not in cand_map)
    log(f"START ref={a.ref} cand={a.cand} layers={lo}-{hi} ref_files={len(ref)} cand_files={len(cand_all)} "
        f"missing_in_cand={len(missing_in_cand)} extra_in_cand={len(extra_in_cand)}")
    lock = threading.Lock()
    res = {"equal": [], "differ": []}
    stop = threading.Event()

    def work(n):
        d = first_diff(os.path.join(a.ref, n), os.path.join(a.cand, cand_name(n)))
        with lock:
            (res["equal"] if d is None else res["differ"]).append((n, d))

    def reporter():
        while not stop.wait(30):
            with lock:
                log(f"PROGRESS equal={len(res['equal'])} differ={len(res['differ'])} of {len(ref) - len(missing_in_cand)}")

    threading.Thread(target=reporter, daemon=True).start()
    todo = sorted((n for n in ref if n not in missing_in_cand), key=lambda n: -ref[n])
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    stop.set()
    with open(a.report, "w") as f:
        for k in ("equal", "differ"):
            for n, d in sorted(res[k]):
                f.write(f"{k}\t{n}\t{d}\n")
        for n in missing_in_cand:
            f.write(f"missing_in_cand\t{n}\t\n")
        for n in extra_in_cand:
            f.write(f"extra_in_cand\t{n}\t\n")
    log(f"END equal={len(res['equal'])} differ={len(res['differ'])} missing_in_cand={len(missing_in_cand)} "
        f"extra_in_cand={len(extra_in_cand)} report={a.report}")
    for n, d in sorted(res["differ"])[:10]:
        log(f"  differ {n} first_diff_byte={d}")
    return 0 if not res["differ"] and not missing_in_cand and not extra_in_cand else 1


if __name__ == "__main__":
    sys.exit(main())
