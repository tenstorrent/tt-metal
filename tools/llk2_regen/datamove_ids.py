#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel-id coverage of a datamove_kernel_run.sh output dir.

usage: datamove_ids.py <run out dir> [--variants variants.json] [--json out.json]

For every case: the 1.0 compute kernels the trace hook logged on side A (TT_LLK2 unset) for the ported sources, the
ids the factory computed for its selection (LLK2_DATAMOVE lines in <case>.log, side B) and whether the two sets agree
(the factory's id must be the kernels.json id), and the 2.0 sources B ran. With --variants: which traced variant ids
were reproduced by which case, and which were not. Exit 1 when a case's sets disagree or a selection kept 1.0.
"""
import argparse
import json
import re
import sys
from pathlib import Path

PORTED = (
    "kernel/compute/tilize_metal2.cpp",
    "tilize/device/kernels/compute/tilize_wh.cpp",
    "untilize/device/kernels/compute/untilize_wh_metal2.cpp",
    "untilize/device/kernels/compute/untilize_metal2.cpp",
    "untilize/codegen/kernels/compute_untilize.cpp",
    "typecast/device/kernels/compute/eltwise_typecast.cpp",
    "permute/device/kernels/compute/transpose_xw_rm_single_tile_size.cpp",
    "kernel/compute/transpose_wh_metal2.cpp",
    "transpose/device/kernels/compute/transpose_wh_metal2.cpp",
)
LINE = re.compile(r"^LLK2_DATAMOVE op=(\S+) id=(\S+) src=(\S+) -> (2\.0|1\.0)(.*)$")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--variants")
    p.add_argument("--json")
    a = p.parse_args()
    out = Path(a.out)
    bad = 0
    seen = {}
    report = {}
    for log in sorted(out.glob("*.log")):
        case = log.stem
        tdir = out / f"trace_{case}"
        if not tdir.is_dir():
            continue
        a_ids, b_src = set(), set()
        for f in tdir.glob("kernels-*.jsonl"):
            for l in f.read_text().splitlines():
                d = json.loads(l)
                if d.get("ev") != "kernel":
                    continue
                if d["llk2"]:
                    b_src.add(d["source"])
                elif d["source"].endswith(PORTED):
                    a_ids.add(d["id"])
        sel2, sel1 = set(), {}
        for l in log.read_text(errors="replace").splitlines():
            m = LINE.match(l.strip())
            if m:
                if m.group(4) == "2.0":
                    sel2.add(m.group(2))
                else:
                    sel1[m.group(2)] = m.group(5).strip()
        ok = a_ids == sel2 | set(sel1) and (not sel1 or "keep10" in case)  # keep10: forms meant to stay 1.0
        bad += not ok
        for i in a_ids:
            seen.setdefault(i, []).append(case)
        report[case] = {
            "ok": ok,
            "a_ids": sorted(a_ids),
            "selected_2_0": sorted(sel2),
            "kept_1_0": sel1,
            "b_sources": sorted(b_src),
        }
        print(
            f"{'OK ' if ok else 'BAD'} {case}: {len(a_ids)} 1.0 ids traced, {len(sel2)} selected for 2.0"
            + (f", kept on 1.0: {sel1}" if sel1 else "")
            + (f", traced but not selected: {sorted(a_ids - sel2 - set(sel1))}" if a_ids - sel2 - set(sel1) else "")
            + (f", selected but not traced: {sorted(sel2 - a_ids)}" if sel2 - a_ids else "")
        )
    res = {"cases": report, "seen": seen}
    if a.variants:
        want = [v["id"] for v in json.load(open(a.variants))]
        hit = [i for i in want if i in seen]
        miss = [i for i in want if i not in seen]
        res["variants_reproduced"], res["variants_not_reproduced"] = hit, miss
        print(f"traced variants reproduced: {len(hit)}/{len(want)}")
        for i in miss:
            print(f"  not reproduced: {i}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
