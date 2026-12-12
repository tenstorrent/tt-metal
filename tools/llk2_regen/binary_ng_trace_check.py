#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Check one binary_ng compare case's trace-hook output: side A (1.0) compiled the expected kernels.json id, side B
compiled a 2.0 twin under tt_metal/tt-llk/llk2/kernels/binary_ng/ and no binary_ng 1.0 kernel.

usage: binary_ng_trace_check.py <trace dir> <case name>     (prints one line; exit 1 on a mismatch)
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "compare" / "cases"))


def main():
    tdir, name = sys.argv[1], sys.argv[2]
    import binary_ng as cases  # noqa: E402  (imports ttnn; only for the case table)

    _, key, *_ = cases._BY_NAME[name]
    want = cases.ID.get(key) if key else None

    def events(d):
        out = []
        for f in glob.glob(f"{d}/kernels-*.jsonl"):
            for line in open(f):
                e = json.loads(line)
                if e.get("ev") == "kernel" and e.get("op") == "BinaryNgDeviceOperation":
                    out.append(e)
        return out

    # binary_ng_run.sh gives A and B their own trace dirs (<trace>/a, <trace>/b); an older merged dir is read as both.
    split = Path(f"{tdir}/a").is_dir()
    ev_a = events(f"{tdir}/a") if split else events(tdir)
    ev_b = events(f"{tdir}/b") if split else events(tdir)
    v1 = sorted({e["id"] for e in ev_a if not e["llk2"]})
    v2 = sorted({e["source"].rsplit("/", 1)[-1] for e in ev_b if e["llk2"]})
    bad = []
    if want and want not in v1:
        bad.append(f"A did not compile {want}")
    if not v2 or not all("tt_metal/tt-llk/llk2/kernels/binary_ng/" in e["source"] for e in ev_b if e["llk2"]):
        bad.append("B compiled no binary_ng 2.0 twin")
    if split:
        if any(e["llk2"] for e in ev_a):
            bad.append("A compiled a 2.0 kernel")
        b_v1 = sorted({e["source"].rsplit("/", 1)[-1] for e in ev_b if not e["llk2"]})
        if b_v1:
            bad.append(f"B compiled 1.0 binary_ng kernels {b_v1}")
        a_src = {e["source"].rsplit("/", 1)[-1] for e in ev_a if not e["llk2"] and (not want or e["id"] == want)}
        if a_src and not a_src & set(v2):
            bad.append(f"B's twins {v2} are not the twin of A's {sorted(a_src)}")
    print(f"{'OK' if not bad else 'BAD'} trace {name}: 1.0 ids {v1} 2.0 twins {v2} {'; '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
