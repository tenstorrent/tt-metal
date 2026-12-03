"""Derive GLM-5.3 SP-axis-0 (4x4) tensorbins for selected layers from the SP-axis-1 (4x4_sp1) cache into a staging
directory. Host-only; resumable. an earlier build copy of an earlier build derive.py: GLM file names carry no axis token, so a
derived file keeps its source name; the obsolete uncentred gate bias (gate.e_score_correction_bias_dtype_*, no reader
since the centred bias replaced it; a generator build does not write it) is excluded.

usage: derive.py SRC_DIR STAGING_DIR LAYERS [--globals NAME,...] [--workers N] [--manifest PATH]
  LAYERS: "0-23" or "24-92". --globals: names of non-layer files to include (e.g. embed_weight,attn_res.output).
A file already present in STAGING_DIR with the expected size is skipped (rename is atomic, so a present file is
complete). Prints a timestamped progress line at least every 30 s. Exits non-zero on the first unrecognized file.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flip import derive_file  # noqa: E402

LAYER_RE = re.compile(r"^(?:layer_|attn_res\.layers\.)(\d+)\.")


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%dT%H:%M:%S"), msg, flush=True)


OBSOLETE = ".gate.e_score_correction_bias_dtype_"


def dst_name(src_name: str) -> str:
    if "tpaxis" in src_name or "_sp1" in src_name:
        raise SystemExit(f"unexpected axis token in name {src_name}")
    return src_name


def select(src_dir: str, lo: int, hi: int, globals_: set[str]) -> list[tuple[str, int]]:
    out = []
    with os.scandir(src_dir) as it:
        for e in it:
            if not e.name.endswith(".tensorbin") or OBSOLETE in e.name:
                continue
            m = LAYER_RE.match(e.name)
            if m:
                if lo <= int(m.group(1)) <= hi:
                    out.append((e.name, e.stat().st_size))
            elif e.name.split("_dtype_")[0] in globals_:
                out.append((e.name, e.stat().st_size))
    return sorted(out)


def mem_avail_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return -1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("staging")
    ap.add_argument("layers")
    ap.add_argument("--globals", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--min-mem-gb", type=float, default=32.0)
    a = ap.parse_args()
    os.umask(0o002)
    lo, hi = (int(x) for x in a.layers.split("-"))
    globals_ = {g for g in a.globals.split(",") if g}
    os.makedirs(a.staging, exist_ok=True)
    files = select(a.src, lo, hi, globals_)
    total_bytes = sum(s for _, s in files)
    log(f"START src={a.src} staging={a.staging} layers={lo}-{hi} globals={sorted(globals_)} files={len(files)} "
        f"bytes={total_bytes} workers={a.workers} pid={os.getpid()} mem_avail_gb={mem_avail_gb():.0f}")

    lock = threading.Lock()
    stats = {"done": 0, "skipped": 0, "bytes": 0}
    kinds: dict[str, int] = {}
    t0 = time.time()
    mf = open(a.manifest, "a")
    stop = threading.Event()

    def work(item):
        name, size = item
        if stop.is_set():
            return
        while mem_avail_gb() < a.min_mem_gb and not stop.is_set():
            log(f"WAIT mem_avail_gb={mem_avail_gb():.0f} < {a.min_mem_gb}")
            time.sleep(30)
        out = os.path.join(a.staging, dst_name(name))
        if os.path.exists(out) and os.path.getsize(out) == size:
            with lock:
                stats["skipped"] += 1
                stats["bytes"] += size
            return
        kind, fsize, sha = derive_file(os.path.join(a.src, name), out)
        with lock:
            stats["done"] += 1
            stats["bytes"] += fsize
            kinds[kind] = kinds.get(kind, 0) + 1
            mf.write(f"{dst_name(name)}\t{fsize}\t{sha}\t{kind}\n")
            mf.flush()

    def reporter():
        while not stop.wait(30):
            with lock:
                el = time.time() - t0
                rate = stats["bytes"] / el / 1e9 if el else 0
                eta = (total_bytes - stats["bytes"]) / 1e9 / rate / 60 if rate else -1
                log(f"PROGRESS derived={stats['done']} skipped={stats['skipped']} of {len(files)} "
                    f"bytes={stats['bytes'] / 1e9:.1f}/{total_bytes / 1e9:.1f}GB rate={rate:.2f}GB/s "
                    f"eta_min={eta:.0f} kinds={kinds} mem_avail_gb={mem_avail_gb():.0f}")

    rep = threading.Thread(target=reporter, daemon=True)
    rep.start()
    rc = 0
    # Big files first so the tail is not one large file on one thread.
    order = sorted(files, key=lambda x: -x[1])
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(work, it) for it in order]
        done, _ = wait(futs, return_when=FIRST_EXCEPTION)
        for f in futs:
            if f.done() and f.exception() is not None:
                stop.set()
                log(f"FAIL {type(f.exception()).__name__}: {f.exception()}")
                rc = 1
                break
        if rc:
            for f in futs:
                f.cancel()
    stop.set()
    mf.close()
    log(f"END rc={rc} derived={stats['done']} skipped={stats['skipped']} of {len(files)} kinds={kinds} "
        f"elapsed_s={time.time() - t0:.0f}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
