"""Post-move check of mesh4x4.tpaxis1 against tpaxis0 and the derive manifests; writes the final file list.

usage: verify_final.py TPAXIS0 TPAXIS1 OUT_TSV MANIFEST [MANIFEST...] [--workers N]
1. Names and sizes: tpaxis1's tensorbins equal tpaxis0's with the axis token mapped, enumerated both ways; markers
   .layer_0..92.complete present in both.
2. Every file named in a manifest is read back from tpaxis1 and its sha256 must equal the manifest's (the derive-time
   hash of the bytes written).
3. OUT_TSV: name, size, sha256, source (manifest name) for every tpaxis1 tensorbin covered by a manifest.
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from derive import dst_name, log  # noqa: E402


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(64 << 20):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    workers = 16
    if "--workers" in sys.argv:
        workers = int(sys.argv[sys.argv.index("--workers") + 1])
        args.remove(str(workers))
    t0, t1, out, *manifests = args
    s0 = {dst_name(e.name): e.stat().st_size for e in os.scandir(t0) if e.name.endswith(".tensorbin")}
    s1 = {e.name: e.stat().st_size for e in os.scandir(t1) if e.name.endswith(".tensorbin")}
    m0 = {e.name for e in os.scandir(t0) if e.name.startswith(".layer_")}
    m1 = {e.name for e in os.scandir(t1) if e.name.startswith(".layer_")}
    other1 = sorted(e.name for e in os.scandir(t1) if not e.name.endswith(".tensorbin") and not e.name.startswith(".layer_"))
    only0 = sorted(set(s0) - set(s1))
    only1 = sorted(set(s1) - set(s0))
    size_diff = sorted(n for n in set(s0) & set(s1) if s0[n] != s1[n])
    want_markers = {f".layer_{i}.complete" for i in range(93)}
    log(f"NAMES tpaxis0={len(s0)} tpaxis1={len(s1)} only_in_0={len(only0)} only_in_1={len(only1)} "
        f"size_diff={len(size_diff)} markers0={len(m0)} markers1={len(m1)} markers_missing_1={sorted(want_markers - m1)} "
        f"other_entries_1={other1[:5]}")
    ok = not (only0 or only1 or size_diff or want_markers - m1 or m1 - want_markers or other1)
    man = {}
    for mpath in manifests:
        for line in open(mpath):
            n, size, sha, kind = line.rstrip("\n").split("\t")
            man[n] = (int(size), sha, os.path.basename(mpath))
    todo = sorted(man, key=lambda n: -man[n][0])
    total = sum(man[n][0] for n in todo)
    res = {}
    lock = threading.Lock()
    done = {"bytes": 0}
    stop = threading.Event()
    tstart = time.time()

    def work(n):
        h = sha256(os.path.join(t1, n))
        with lock:
            res[n] = h
            done["bytes"] += man[n][0]

    def reporter():
        while not stop.wait(30):
            with lock:
                el = time.time() - tstart
                log(f"PROGRESS hashed={len(res)}/{len(todo)} {done['bytes'] / 1e9:.0f}/{total / 1e9:.0f}GB "
                    f"rate={done['bytes'] / el / 1e9:.2f}GB/s")

    threading.Thread(target=reporter, daemon=True).start()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, todo))
    stop.set()
    bad = sorted(n for n in todo if res[n] != man[n][1] or s1.get(n) != man[n][0])
    with open(out, "w") as f:
        for n in sorted(todo):
            f.write(f"{n}\t{man[n][0]}\t{res[n]}\t{man[n][2]}\n")
    log(f"HASH files={len(todo)} mismatches={len(bad)} examples={bad[:5]} uncovered_tpaxis1={len(set(s1) - set(man))} out={out}")
    ok = ok and not bad
    log("VERIFY_OK" if ok else "VERIFY_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
