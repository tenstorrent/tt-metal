# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Reduce successful traced Engram counterfactual runs. All clocks are chip-local."""
import json
import re
import sys
from pathlib import Path

import numpy as np

MHZ = 1350


def waits(pairs):
    assert len(pairs) == 256
    # Time after the initial queue wait excludes most of the skew in request arrivals.
    r, s = max(pairs, key=lambda pair: pair[1][0] - pair[1][2])
    assert s[1] >= s[2] and r[4] == s[6] and sum(x[4] for x, _ in pairs) == 245760
    assert sum(r[1:4]) <= r[0] and sum(s[i] for i in [1, 3, 4, 5]) <= s[0]
    return dict(
        chip=s[11],
        sender=s[10],
        rows=r[4],
        remote_packets=s[7],
        peers=s[8],
        reader_us=np.round(np.array(r[:4]) / MHZ, 3).tolist(),
        sender_us=np.round(np.array([s[0], s[2], s[1] - s[2], s[3], s[4], s[5]]) / MHZ, 3).tolist(),
        noc_counts=[*r[8:10], *s[14:16]],
        mesh_counts=[sum(x[i] for x, _ in pairs) for i in [4, 5, 8, 9]]
        + [sum(y[i] for _, y in pairs) for i in [7, 14, 15]],
    )


def reduce_log(path: Path):
    log = path.read_text()
    assert "SAFE_PYTEST_RESULT: PASS" in log and "wrapper_rc=0" in log and "1 passed" in log
    rev = log.splitlines()[0]
    assert re.fullmatch("[0-9a-f]{40}", rev)
    runs = []
    samples = []
    timers = []
    for line in log.splitlines():
        if 'ENGRAM51 {"kind":' not in line:
            continue
        x = json.JSONDecoder().raw_decode(line.split("ENGRAM51 ", 1)[1])[0]
        if x["kind"] == "mode":
            assert not samples
            mode = x["mode"]
            trial = x.get("trial", mode)
        if x["kind"] == "waits":
            timers.append(waits(x["metrics"]))
        if x["kind"] == "phases":
            assert x["mode"] == mode and len(samples) == x["iteration"]
            samples.append(x["cycles"])
        if x["kind"] == "checked":
            assert x["mode"] == mode and x["rows"] == (mode in ("waits", "real", "whole", "seven", "four"))
            a = np.array(samples) / MHZ
            assert a.shape == (12, 32, 6) and a.min() >= 0
            total = a.sum(axis=2)
            slow = a[np.arange(12), total.argmax(axis=1)]
            metrics = {
                "total": total.max(axis=1),
                "hash": a[:, :, 1].max(axis=1),
                "reply": a[:, :, 3:5].sum(axis=2).max(axis=1),
                "exchange": a[:, :, 2:5].sum(axis=2).max(axis=1),
                "through_reply": a[:, :, :5].sum(axis=2).max(axis=1),
            }
            runs.append(
                dict(
                    mode=trial,
                    rows_checked=x["rows"],
                    critical_mean_us=slow.mean(axis=0).round(3).tolist(),
                    samples_us={k: v.round(3).tolist() for k, v in metrics.items()},
                    median_us={k: round(float(np.median(v)), 3) for k, v in metrics.items()},
                )
            )
            samples = []
    assert runs and not samples and len(timers) == 6 * sum(r["mode"].split("+")[-1] == "waits" for r in runs)
    return dict(revision=rev, runs=runs, waits=timers)


if __name__ == "__main__":
    print(json.dumps({p.stem: reduce_log(p) for p in map(Path, sys.argv[1:])}, indent=2))
