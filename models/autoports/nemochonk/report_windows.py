# SPDX-License-Identifier: Apache-2.0
"""Compare paired DSA check_windows timings, using only verified prefixes.

The two full-chunk traces use the same mesh and inputs. The separate 512-row
control checks the exact outputs but has a different launch count. Interpolate
the difference, never extrapolate to earlier or later positions. An estimate
assumes the same timing change on all eight attention layers. It excludes
other layers, hosting costs and scheduling interactions.
"""

import argparse
import math
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

CHUNK = 4096
VALID = {0, 1, 513, CHUNK - 7, CHUNK}
TIMING = re.compile(r"^(.+) DSA 4096 rows prefix (\d+) ([\d.]+) us,")
EXACT = re.compile(r"^identical update and residual and normalized input 4096 (\d+) (\d+)$")
CACHE = re.compile(r"^identical caches 4096 (\d+)$")


def read(lines):
    checks = defaultdict(Counter)
    caches = Counter()
    times = defaultdict(dict)
    for line in lines:
        if match := EXACT.match(line):
            checks[int(match[1])][int(match[2])] += 1
        elif match := CACHE.match(line):
            caches[int(match[1])] += 1
        elif match := TIMING.match(line):
            name, p, t = match[1], int(match[2]), float(match[3])
            if name in times[p] or not math.isfinite(t) or t <= 0:
                raise ValueError(f"Invalid or duplicate measurement at {p}")
            times[p][name] = t
    if not times or not times.keys() == checks.keys() == caches.keys():
        raise ValueError("Missing prefix, timing or exact comparison")
    labels = set(next(iter(times.values())))
    if "candidate" not in labels or len(labels) != 2:
        raise ValueError("Expected two 4096-row traces without separate stage timings")
    (other,) = labels - {"candidate"}
    if other == "control":
        raise ValueError("A separate control cannot substitute for the paired variant")
    # In the KV phase and rolling comparisons, the new layout is
    # instantiated second. All other pairs disable an option in the sibling.
    rolling = other in {"rolling", "rolling exit", "rolling both"}
    old, new = ("candidate", other) if other == "KV phase" or rolling else (other, "candidate")
    required = VALID
    if other in {"ordinary W1", "serial first", "ordinary adjacent"}:
        required = VALID | {255, 256, 640, 641, 3712, 3713}
    if other in {"without decode workspace", "uncached coordinates"}:
        required = VALID | {255, 256, 257, 639, 640, 641, 1792, 1793, 2048, 2049, 3712, 3713}
    if other == "row-major dense K/V":
        required = VALID | {255, 256, 257, 639, 640, 641, 1792, 1793, 2048, 2049}
    if rolling:
        required = VALID | {3584, 3968}
    for p, row in times.items():
        if (
            row.keys() != labels
            or checks[p].keys() != required
            or any(c != 1 for c in checks[p].values())
            or caches[p] != 1
        ):
            raise ValueError(f"Missing or duplicate checks or changes in the comparison at {p}")
    return other, {p: times[p][old] - times[p][new] for p in sorted(times)}


def projection(savings):
    """Return covered aligned interval and projected seconds over eight layers."""
    anchors = sorted(savings)
    begin = (anchors[0] + CHUNK - 1) // CHUNK * CHUNK
    stop = (anchors[-1] // CHUNK + 1) * CHUNK

    def delta(p):
        if p in savings:
            return savings[p]
        i = bisect_left(anchors, p)
        left, right = anchors[i - 1], anchors[i]
        return savings[left] + (savings[right] - savings[left]) * (p - left) / (right - left)

    return begin, stop, 8 * math.fsum(delta(p) for p in range(begin, stop, CHUNK)) / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, nargs="+")
    for path in parser.parse_args().job:
        other, savings = read((path / "output.log").read_text().splitlines())
        begin, stop, seconds = projection(savings)
        print(
            f"{path.name} paired with {other}, {len(savings)} prefixes. Estimated savings [{begin}, {stop}) {seconds:+.4f} s"
        )
        print("µs/layer " + " ".join(f"{p} {delta:+.2f}" for p, delta in savings.items()))


if __name__ == "__main__":
    main()
