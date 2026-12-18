# SPDX-License-Identifier: Apache-2.0
"""Estimate a million-token prompt from its per-stage profile and two matched attention replays.

Run in the model directory. Arguments are board job numbers under .work.
This reports a forecast only. The replay changes the sparse inner program,
while the other projection and synchronization costs come from the old run.
"""
import argparse
import ast
import json
from pathlib import Path
from statistics import mean

from report_scan import read

WORK = Path(__file__).resolve().parent / ".work"
N = 1 << 20
SPAN = 1 << 14


def job(epoch):
    (path,) = WORK.glob(f"{int(epoch)}-*")
    return path


def prompt(epoch, n):
    data = json.loads((job(epoch) / f"prompt_{n}.json").read_text())
    assert data["length"] == n
    return data


def checkpoints(epoch):
    previous = {k: 0.0 for k in "IM-*E"}
    steps = []
    for line in (job(epoch) / "output.log").read_text().splitlines():
        if line.startswith("profiled "):
            end = int(line.split()[1])
            assert end == (len(steps) + 1) * SPAN and line.endswith("})")
            values = ast.literal_eval(line[line.index("{") : -1])
            gap = {k: values[k] - previous[k] for k in previous}
            assert min(gap.values()) > 0
            steps.append((end - SPAN // 2, gap))
            previous = values
    assert len(steps) == N // SPAN
    return steps


def anchor(pair):
    old, new = map(lambda e: read(job(e)), pair)
    assert old.keys() == new.keys()
    (pos,) = {p for _, p in old}
    baseline, variant = (mean(row["host"] for row in data.values()) for data in (old, new))
    print(f"P{pos}  {baseline:.3f} to {variant:.3f} us/query, {variant/baseline:.3f}x")
    return pos, variant / baseline, variant - baseline


def interpolate(points, x):
    left = points[0]
    if x <= left[0]:
        return left[1:]
    for right in points[1:]:
        if x <= right[0]:
            weight = (x - left[0]) / (right[0] - left[0])
            return tuple((1 - weight) * a + weight * b for a, b in zip(left[1:], right[1:], strict=True))
        left = right
    return left[1:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--long", default=1797600720)
    p.add_argument("--short", default=1797617933)
    p.add_argument("--early", nargs=2, default=[1797603917, 1797609938])
    p.add_argument("--late", nargs=2, default=[1797605044, 1797617615])
    a = p.parse_args()
    points = [(32768, 1, 0), anchor(a.early), anchor(a.late)]
    assert points[0][0] < points[1][0] < points[2][0]
    steps = checkpoints(a.long)
    baseline = prompt(a.long, N)
    short = prompt(a.short, 32768)
    residual = baseline["seconds"] - sum(baseline["synchronized_s"].values())
    base = 0
    for k, t in baseline["synchronized_s"].items():
        if k == "O":
            base += t
            continue
        assert abs(sum(v[k] for _, v in steps) - t) < 1e-6
        if k == "*":
            continue
        estimate = short["synchronized_s"][k] * 32
        print(f"{k}  {t:.3f} to {estimate:.3f} s")
        base += estimate
    print("End position    measured DSA    ratio estimate    delta estimate (s)")
    ratio = delta = 0
    for i in range(0, len(steps), 8):
        block = steps[i : i + 8]
        t = sum(v["*"] for _, v in block)
        r = sum(v["*"] * interpolate(points, x)[0] for x, v in block)
        d = t + sum(interpolate(points, x)[1] * 8 * SPAN * 1e-6 for x, _ in block)
        assert d > 0
        print(f"{(i+8)*SPAN:12d} {t:15.3f} {r:17.3f} {d:17.3f}")
        ratio += r
        delta += d
    print(f"Unassigned difference {residual:.3f} s")
    for name, estimate in (("ratio", ratio), ("delta", delta)):
        prediction = base + estimate + residual
        print(
            f"{name} DSA {estimate:.3f}s total {prediction:.3f}s, {N/prediction:.2f} t/s. Before {baseline['seconds']:.3f}s."
        )


if __name__ == "__main__":
    main()
