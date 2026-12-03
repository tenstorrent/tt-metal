"""Byte-compare two TTNN weight-cache dirs file by file, separating header from payload (an earlier build review r1 F2).

usage: python3 -I compare_cache_payloads.py <reference dir> <candidate dir> [--max-layer N] [--layers a,b,c] [--grep S] [--threads T]

an earlier build copy: adds --layers (only these layer_<i> files; non-layer files skipped) and --grep (substring filter).
an earlier build copy: --with-globals keeps non-layer files under --layers; exit 1 unless every reference file is
header=equal payload=equal and there is no EXTRA.

A .tensorbin is [0,8) uint64 header_size | [8, 8+header_size) flatbuffer header, zero-padded | [8+header_size, EOF)
shard data (ttnn/core/tensor/flatbuffer/tensor_file_layout.hpp). For every reference file (layer_<i> with i <= N, plus
non-layer files) it prints one line:
  FILE <name> ref_hdr=<n> cand_hdr=<n> ref_data=<n> cand_data=<n> header=<equal|differ> payload=<equal|differ|size> \
      [first_payload_diff=<offset>] [diff_bytes_in_first_MiB=<n>]
and candidate-only files as EXTRA. The END line counts each class. Every byte of every data region is compared.
"""

import argparse
import os
import re
import struct
import sys
from concurrent.futures import ThreadPoolExecutor

CHUNK = 64 << 20


def split(path):
    with open(path, "rb") as fh:
        hdr = struct.unpack("<Q", fh.read(8))[0]
        header = fh.read(hdr)
    return hdr, header, os.path.getsize(path) - 8 - hdr


def compare(ref, cand, name):
    rp, cp = os.path.join(ref, name), os.path.join(cand, name)
    if not os.path.exists(cp):
        return "MISSING", f"MISSING {name}"
    rh, rhead, rd = split(rp)
    ch, chead, cd = split(cp)
    header = "equal" if rhead == chead else "differ"
    extra = ""
    if rd != cd:
        payload = "size"
    else:
        payload = "equal"
        with open(rp, "rb") as a, open(cp, "rb") as b:
            a.seek(8 + rh)
            b.seek(8 + ch)
            off = 0
            while True:
                x, y = a.read(CHUNK), b.read(CHUNK)
                if not x and not y:
                    break
                if x != y:
                    i = next(k for k in range(min(len(x), len(y))) if x[k] != y[k])
                    n = sum(1 for k in range(i, min(len(x), len(y), i + (1 << 20))) if x[k] != y[k])
                    payload, extra = "differ", f" first_payload_diff={off + i} diff_bytes_in_first_MiB={n}"
                    break
                off += len(x)
    line = f"FILE {name} ref_hdr={rh} cand_hdr={ch} ref_data={rd} cand_data={cd} header={header} payload={payload}{extra}"
    return f"{header}/{payload}", line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cand")
    ap.add_argument("--max-layer", type=int, default=None)
    ap.add_argument("--layers", default=None)
    ap.add_argument("--grep", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--with-globals", action="store_true")
    a = ap.parse_args()

    def wanted(name):
        m = re.match(r"layer_(\d+)\.", name)
        if not name.endswith(".tensorbin") or (a.grep and a.grep not in name):
            return False
        if a.layers is not None:
            return (m is None and a.with_globals) or (m is not None and int(m[1]) in {int(x) for x in a.layers.split(",")})
        return m is None or a.max_layer is None or int(m[1]) <= a.max_layer

    ref_files = sorted(f for f in os.listdir(a.ref) if wanted(f))
    cand_files = {f for f in os.listdir(a.cand) if wanted(f)}
    counts = {}
    with ThreadPoolExecutor(a.threads) as pool:
        for cls, line in pool.map(lambda n: compare(a.ref, a.cand, n), ref_files):
            counts[cls] = counts.get(cls, 0) + 1
            print(line, flush=True)
    for name in sorted(cand_files - set(ref_files)):
        counts["EXTRA"] = counts.get("EXTRA", 0) + 1
        print(f"EXTRA {name}", flush=True)
    print("END " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())) + f" ref_files={len(ref_files)}", flush=True)
    sys.exit(0 if set(counts) == {"equal/equal"} else 1)


if __name__ == "__main__":
    main()
