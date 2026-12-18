# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Reduce on-chip kernel events without comparing absolute clocks across devices."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def reduce(path: Path, names: list[str], replay: bool = False) -> dict:
    runs = defaultdict(lambda: defaultdict(lambda: [1 << 63, 0, 0, 0]))
    with path.open() as f:
        mhz = int(re.search(r"MHz\]: (\d+)", next(f)).group(1))
        next(f)
        for line in f:
            if "-KERNEL," not in line:
                continue
            fields = line.split(",", 12)
            device = int(fields[0])
            key = (int(fields[7]), fields[8], fields[9])
            rec = runs[device][key]
            t = int(fields[5])
            if fields[11] == "ZONE_START":
                rec[0] = min(t, rec[0])
                rec[2] += int(fields[10] == "BRISC-KERNEL")
                rec[3] += 1
            elif fields[11] == "ZONE_END":
                rec[1] = max(t, rec[1])
                rec[3] -= 1
    assert len(runs) == 32
    if replay:
        return paired(runs, mhz, names)
    by_chip = []
    for chip in sorted(runs):
        events = [x for _, x in sorted(runs[chip].items()) if x[2] > 16]
        assert len(events) == len(names) * 36, (chip, len(events))
        assert all(x[3] == 0 and x[0] < x[1] for x in events)
        by_chip.append(events)
    a = np.array(by_chip, dtype=np.int64)
    out = {}
    for j, name in enumerate(names):
        out[name] = {}
        for k, label in enumerate(("lookup", "wkv1", "wkv14")):
            offset = 36 * j + 12 * k
            start, end, cores, _ = a[:, offset : offset + 12, :].transpose(2, 0, 1)
            assert (cores == 100).all() if k else ((cores >= 60) & (cores < 100)).all()
            assert (start[:, 1:] >= end[:, :-1]).all()
            us = (end - start) / mhz
            slow = us.max(axis=0)
            out[name][label] = dict(
                active_workers=sorted(map(int, np.unique(cores))),
                mesh_us=slow.round(4).tolist(),
                median_us=float(np.median(slow[2:])),
                median_all_chips_us=float(np.median(us[:, 2:])),
                median_relaunch_gap_us=float(np.median((start[:, 2:] - end[:, 1:-1]) / mhz)),
            )
            print(name, label, out[name][label])
    return dict(mhz=mhz, chip_count=len(runs), warmups=2, measurements=out)


def paired(runs: dict, mhz: int, names: list[str]) -> dict:
    """Separate launches by local start cycle, checking trace counters and execution order."""
    by_chip = []
    for records in runs.values():
        events = sorted((v[0], v[1], int(k[2] or 0), v[2], v[3]) for k, v in records.items() if v[2] > 16)
        assert len(events) == 27 * len(names)
        assert all(n == 89 and balance == 0 and start < end for start, end, _, n, balance in events)
        assert all(a[1] <= b[0] for a, b in zip(events, events[1:]))
        by_chip.append(events)
    a = np.array(by_chip).reshape(32, len(names), 27, 5)
    out = {}
    expected = [i + 1 if (i + j) % 2 else 0 for i in range(12) for j in range(2)]
    for i, name in enumerate(names):
        events = a[:, i, 3:, :]
        assert (a[:, i, :3, 2] == 0).all() and (events[:, :, 2] == expected).all()
        us = (events[:, :, 1] - events[:, :, 0]) / mhz
        out[name] = {}
        for label, traced in (("eager", False), ("trace", True)):
            samples = us[:, (np.array(expected) > 0) == traced].max(axis=0)
            out[name][label] = dict(mesh_us=samples.round(4).tolist(), median_us=float(np.median(samples)))
    return dict(mhz=mhz, chip_count=32, active_workers=89, warmups=3, measurements=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("filename", type=Path)
    ap.add_argument("--methods", default="baseline,direct")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    args.out.write_text(json.dumps(reduce(args.filename, args.methods.split(","), args.replay), indent=2) + "\n")
