# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""ab_parse.py <case> <log> <ops csv> <launches>: one line per variant of a test_lr_ab.py run.

Device-op rows are taken in execution order (GLOBAL CALL COUNT); softmax markers (BENCH_FORM=ab) are
dropped; the remaining rows are cut into consecutive groups of <launches>, one per AB_VARIANT line of the
log, in the log's order. Launch 1 of each group is dropped; the median of the rest is reported
(DEVICE KERNEL DURATION [ns]) with the BRISC / NCRISC / TRISC0 / TRISC2 median spans.
"""
import csv
import re
import statistics
import sys

case, log, path, launches = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
text = open(log, errors="replace").read()
names = re.findall(r"^AB_VARIANT (\S+)", text, re.M)
oks = len(re.findall(r"^BENCH_OK", text, re.M))
failed = re.findall(r"^AB_CHECK_FAILED .*$", text, re.M) + re.findall(r"^(?:FAILED|ERROR) .*$", text, re.M)
result = (re.findall(r"SAFE_PYTEST_RESULT: (\S+)", text) or ["?"])[-1]

rows = []
with open(path, newline="") as f:
    for row in csv.DictReader(f):
        op = row.get("OP CODE", "")
        ns = row.get("DEVICE KERNEL DURATION [ns]", "")
        if not ns or "Softmax" in op:
            continue
        rows.append((int(row["GLOBAL CALL COUNT"]), op, row))
rows.sort(key=lambda r: r[0])


def med(group, column):
    values = [float(r[2][column]) for r in group if r[2].get(column)]
    return statistics.median(values) if values else float("nan")


print(f"== {case} {result} checks_passed={oks}/{len(names)} op_rows={len(rows)} expected={launches * len(names)}")
for line in failed[:6]:
    print(f"   !! {line[:220]}")
if len(rows) != launches * len(names):
    print("   row count mismatch: not reporting")
    sys.exit(0)
out = {}
for i, name in enumerate(names):
    group = rows[i * launches : (i + 1) * launches][1:]
    ops = sorted({g[1] for g in group})
    out[name] = med(group, "DEVICE KERNEL DURATION [ns]")
    spans = " ".join(
        f"{label}={med(group, f'DEVICE {label} KERNEL DURATION [ns]'):.0f}"
        for label in ("BRISC", "NCRISC", "TRISC0", "TRISC2")
    )
    print(f"   {name:<10} {out[name]:>12.0f} ns | {spans} | n={len(group)} {ops[0][:40]}")
first = names[0] if names[0] != "stock" else names[1]
for name in names:
    extra = []
    if name != first:
        extra.append(f"{name}/{first}={out[name] / out[first]:.4f}")
    if "stock" in out and name != "stock":
        extra.append(f"{name}/stock={out[name] / out['stock']:.4f}")
    if extra:
        print(f"   {' '.join(extra)}")
