#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Check one binary_ng compare case's trace-hook output: side A (1.0) compiled the expected kernels.json id, side B
compiled a 2.0 twin under tt_metal/tt-llk/llk2/kernels/binary_ng/, among them the twin (same file name) of the 1.0
source A compiled. (A and B share one trace dir; B's LLK2_SWITCH_MISS lines are checked in the run summary.)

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

    # compare.py kernel runs A and B in one process and the hook reads TT_LLK2_TRACE_DIR once: one dir, both sides.
    # A's kernels are the 1.0 events (TT_LLK2 unset never selects a twin), B's the 2.0 events.
    ev = []
    for f in glob.glob(f"{tdir}/kernels-*.jsonl"):
        for line in open(f):
            e = json.loads(line)
            if e.get("ev") == "kernel" and e.get("op") == "BinaryNgDeviceOperation":
                ev.append(e)
    v1 = sorted({e["id"] for e in ev if not e["llk2"]})
    v2 = sorted({e["source"].rsplit("/", 1)[-1] for e in ev if e["llk2"]})
    bad = []
    if want and want not in v1:
        bad.append(f"A did not compile {want}")
    if not v2 or not all("tt_metal/tt-llk/llk2/kernels/binary_ng/" in e["source"] for e in ev if e["llk2"]):
        bad.append("B compiled no binary_ng 2.0 twin")
    # the twin has the 1.0 source's file name: B must have compiled the twin of what A compiled for this case
    a_src = {e["source"].rsplit("/", 1)[-1] for e in ev if not e["llk2"] and (not want or e["id"] == want)}
    if a_src and not a_src & set(v2):
        bad.append(f"B's twins {v2} are not the twin of A's {sorted(a_src)}")
    print(f"{'OK' if not bad else 'BAD'} trace {name}: 1.0 ids {v1} 2.0 twins {v2} {'; '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
