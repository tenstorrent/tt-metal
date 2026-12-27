# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""What served requests ask of prefill, and what a build needs for them. Host only.

  python -m ...tests.p_turns count NAME=proxy.jsonl.gz ..      the evals' request logs -> tests/p_turns.txt (start, new tokens, how often), bins
  python -m ...tests.p_turns judge output_of_test_p_ab.py ..   total prefill time of those requests on both builds, and the rule

  python -m ...tests.p_turns pool output output ..             the cases that are in all of these runs, all rounds together, nothing left
      out: slower by more than 0.5 % (a turn 1.0 %) and by more than two standard errors fails

A request that starts at the cached token `start` with prompt length n is prefilled in calls of 2048 from start to n, the last call split by
Prefill.take. A chunk's time by build, size and position is a straight line between measured places:
  128 and 512: at 0 (the whole prompt of that length) and behind 3072, 32768 and 126976 (turns), the last slope beyond;
  2048: at 0 and behind 2048 as measured; at 32768 and 131072 so that the sums over whole prompts of 32768 and 131072 come out.
Rule for the new scoring (coordinator, 27.12. before any of these numbers): the total is lower by at least 1 %, and no turn is slower by more
than 1.0 % beyond two standard errors."""
import gzip, json, re, sys
from collections import Counter
from pathlib import Path

import numpy as np

C, FILE = 2048, Path(__file__).with_suffix(".txt")
STARTS, NEWS = [0, 1, 2049, 4097, 8193, 16385, 32769, 65537, 131073], [1, 129, 513, 1025, 2049, 4097, 8193, 32769]


def splitter():
    from models.autoports.tencent_hy4_1_flash.tests import p_l1

    p_l1.install()
    from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import MS, Prefill

    p = object.__new__(Prefill)
    p.sizes, p.pair = sorted(MS), None
    return p


def chunks(p, start, new):
    """-> [(position, size)] of one request"""
    at, end, out = start, start + new, []
    while at < end:
        stop = min(at + C, end)
        while at < stop:
            k = p.take(stop - at, at)
            out.append((at, next(T for T in p.sizes if k <= T)))
            at += k
    return out


def count(files):
    rows, p = Counter(), splitter()
    for f in files:
        name, path = f.split("=")
        for line in gzip.open(path, "rt"):
            r = json.loads(line)
            u = r["reply"]["usage"]
            start = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            assert r["status"] == 200 and start % 256 == 0 and start < u["prompt_tokens"]
            rows[name, start, u["prompt_tokens"] - start] += 1
    FILE.write_text("# eval, cached start, new tokens, requests: tests/p_turns.py count\n" + "".join(f"{e} {s} {n} {k}\n" for (e, s, n), k in sorted(rows.items())))
    for e in [*dict.fromkeys(k[0] for k in rows)]:
        mine = {k[1:]: v for k, v in rows.items() if k[0] == e}
        size = Counter()
        for (s, n), v in mine.items():
            for _, T in chunks(p, s, n):
                size[T] += v
        print(f"RES {e}: {sum(mine.values())} requests, {sum(n * v for (_, n), v in mine.items())} tokens to prefill, chunks {dict(sorted(size.items()))}, longest prompt {max(s + n for s, n in mine)}")
        print("RES | cached start | " + " | ".join(f"{a} to {b - 1}" for a, b in zip(NEWS, NEWS[1:])) + f" | {NEWS[-1]} or more |")
        for a, b in zip(STARTS, [*STARTS[1:], 1 << 30]):
            v = [sum(k for (s, n), k in mine.items() if a <= s < b and c <= n < d) for c, d in zip(NEWS, [*NEWS[1:], 1 << 30])]
            if sum(v):
                print(f"RES | {a} to {b - 1} | " + " | ".join(map(str, v)) + " |")


def load():
    return [(e, int(s), int(n), int(k)) for e, s, n, k in (l.split() for l in FILE.read_text().splitlines() if l[0] != "#")]


def curves(t):
    """t: {case: s} of one build -> {size: (places, times)}"""
    out = {T: ([0, 3072, 32768, 126976], [t[f"{T}"], *(t[f"{b}+{T}"] for b in (3072, 32768, 126976))]) for T in (128, 512)}
    at = [0, C, 32768, 131072]
    A = np.array([np.interp(np.arange(0, n, C), at, np.eye(4)[i]).sum() for n in (32768, 131072) for i in range(4)]).reshape(2, 4)
    known = np.array([t["2048"], t["2048+2048"]])
    return {**out, C: (at, [*known, *np.linalg.solve(A[:, 2:], np.array([t["32768"], t["131072"]]) - A[:, :2] @ known)])}


def total(t, work):
    s, c = 0.0, curves(t)
    for (at, T), k in work.items():
        x, y = c[T]
        s += k * (np.interp(at, x, y) if at <= x[-1] else y[-1] + (at - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2]))
    return s


def judge(files):
    old, new, err, bad, p = {}, {}, {}, [], splitter()
    for f in files:
        for m in re.finditer(r"RES SUMMARY (\S+) tokens, s: other ([\d.]+) .*?, this ([\d.]+) .*?saves (\S+) \+- (\S+) ms", Path(f).read_text()):
            old[m[1]], new[m[1]], err[m[1]] = float(m[2]), float(m[2]) - float(m[4]) / 1e3, float(m[5]) / 1e3
    for c in old:
        if "+" in c:
            d = new[c] / old[c] - 1
            slow = d > 0.01 and new[c] - old[c] > 2 * err[c]
            bad += [c] * slow
            print(f"RES turn {c}: {old[c] * 1e3:.2f} -> {new[c] * 1e3:.2f} ms, {100 * d:+.2f} +- {100 * err[c] / old[c]:.2f} %{' TOO SLOW' * slow}")
    if "4096" in old:  # not used by the lines: how well they meet it
        for k, t in (("old", old), ("new", new)):
            print(f"RES check, {k}: 4096 tokens {total(t, Counter([(0, C), (C, C)])) * 1e3:.1f} ms by the lines, {t['4096'] * 1e3:.1f} measured; 2048 at 0, 2048, 32768, 131072: {(np.array(curves(t)[C][1]) * 1e3).round(1).tolist()} ms")
    rows = load()
    for e in [*dict.fromkeys(r[0] for r in rows), "all"]:
        work = Counter()
        for x, s, n, k in rows:
            if e in (x, "all"):
                for c in chunks(p, s, n):
                    work[c] += k
        a, b = total(old, work), total(new, work)
        # each case's own scatter, moved through the same sum
        se = sum((total({**new, c: new[c] + err[c]}, work) - b) ** 2 for c in new) ** 0.5
        print(f"RES TOTAL {e}: {sum(work.values())} chunks, {a:.2f} -> {b:.2f} s of prefill, {100 * (1 - b / a):.2f} +- {100 * se / a:.2f} % less")
    bad += ["total"] * (b > 0.99 * a)
    print("RES", "FAIL" if bad else "PASS", bad)
    return bool(bad)


def pool(files):
    runs, bad = [], []
    for f in files:
        runs.append({m[1]: (float(m[2]), json.loads(m[3])) for m in re.finditer(r"RES SUMMARY (\S+) tokens, s: other ([\d.]+) .*?round by round (\[[^\]]*\])", Path(f).read_text())})
    for c in [c for c in runs[0] if all(c in r for r in runs)]:
        d = np.concatenate([r[c][1] for r in runs])
        old = sum(r[c][0] * len(r[c][1]) for r in runs) / len(d) * 1e3
        err = d.std(ddof=1) / len(d) ** 0.5
        slow = -d.mean() > (0.01 if "+" in c else 0.005) * old and -d.mean() > 2 * err
        bad += [c] * slow
        print(f"RES pooled {c}: {len(d)} rounds ({' + '.join(str(len(r[c][1])) for r in runs)}), old {old:.1f} ms, saves {d.mean():.2f} +- {err:.2f} ms, {100 * d.mean() / old:.2f} +- {100 * err / old:.2f} %; by run {[round(float(np.mean(r[c][1])), 2) for r in runs]}, median of all {np.median(d):.2f}{' TOO SLOW' * slow}")
    print("RES", "FAIL" if bad else "PASS", bad)
    return bool(bad)


if __name__ == "__main__":
    if sys.argv[1] == "pool":
        sys.exit(pool(sys.argv[2:]))
    sys.exit(count(sys.argv[2:]) if sys.argv[1] == "count" else judge(sys.argv[2:]))
