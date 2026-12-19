"""Served-speed accounting for one eval window (served-speed skill): from the server log (vLLM's 10-s stats lines and the
adapter's step counters) and /metrics snapshots taken before and after the eval.

usage: python accounting.py --log server.log --start 2026-12-19T07:19:56 --end 2026-12-19T09:40:00
                            [--pre metrics_pre.txt --post metrics_post.txt] [--year 2026]
Prints: wall, mean running requests, generation tok/s total and per running request, prompt tokens (total, from
the prefix cache, computed), preemptions, decode steps, mean batch per step, wall per step, host-sampled steps.
"""
import argparse
import datetime as dt
import re

STAT = re.compile(
    r"INFO (\d\d-\d\d \d\d:\d\d:\d\d) \[loggers.py:\d+\] Engine \d+: Avg prompt throughput: ([\d.]+) tokens/s, "
    r"Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, TT KV cache usage: "
    r"([\d.]+)%, Prefix cache hit rate: ([\d.]+)%"
)
TS = re.compile(r"(\d\d-\d\d \d\d:\d\d:\d\d)")
ADP = re.compile(r"\[gemma4-adapter\] (?:final )?host_sampled_steps=(\d+) total_steps=(\d+) prefill_rows=(\d+)")
PF = re.compile(r"prefill_calls=(\d+) prefill_multi=(\d+) prefill_tokens=(\d+) prefill_s=([\d.]+)")


def metrics(path):
    out = {}
    for line in open(path):
        m = re.match(r"^(vllm:[a-z_]+)\{[^}]*\} ([\d.e+]+)", line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--pre")
    ap.add_argument("--post")
    ap.add_argument("--year", type=int, default=2026)
    a = ap.parse_args()
    t0 = dt.datetime.fromisoformat(a.start.rstrip("Z"))
    t1 = dt.datetime.fromisoformat(a.end.rstrip("Z"))
    stats, steps, pfs = [], [], []
    last_ts = None
    for line in open(a.log, errors="replace"):
        m = TS.search(line)
        if m and ("INFO" in line or "WARNING" in line):
            last_ts = dt.datetime.strptime(f"{a.year}-{m.group(1)}", "%Y-%m-%d %H:%M:%S")
        s = STAT.search(line)
        if s and last_ts and t0 <= last_ts <= t1:
            stats.append([float(v) for v in s.groups()[1:]])
        p = ADP.search(line)
        if p and last_ts and t0 <= last_ts <= t1 + dt.timedelta(seconds=90):
            steps.append(tuple(int(v) for v in p.groups()))
            q = PF.search(line)
            if q:
                pfs.append((int(q.group(1)), int(q.group(2)), int(q.group(3)), float(q.group(4))))
    wall = (t1 - t0).total_seconds()
    print(f"window {a.start} .. {a.end}: wall {wall:.0f} s ({wall / 3600:.2f} h), {len(stats)} stats lines")
    if stats:
        n = len(stats)
        run = sum(r[2] for r in stats) / n
        gen = sum(r[1] for r in stats) / n
        pr = sum(r[0] for r in stats) / n
        busy = [r for r in stats if r[2] > 0]
        per_user = sum(r[1] / r[2] for r in busy) / max(1, len(busy))
        print(
            f"  running requests mean {run:.1f} (max {max(r[2] for r in stats):.0f}), waiting max "
            f"{max(r[3] for r in stats):.0f}, KV usage max {max(r[4] for r in stats):.1f}%"
        )
        print(f"  generation {gen:.1f} tok/s total, {per_user:.1f} tok/s per running request (10-s windows)")
        print(f"  prompt (computed, vLLM's counter) {pr:.1f} tok/s; prefix-cache hit rate (last) {stats[-1][5]:.1f}%")
    if len(steps) >= 2:
        h0, s0, r0 = steps[0]
        h1, s1, r1 = steps[-1]
        ds = s1 - s0
        print(f"  decode steps {ds} (adapter counters), host-sampled {h1 - h0} ({100 * (h1 - h0) / max(1, ds):.2f}%)")
    if len(pfs) >= 2:
        c, m, t, sec = (pfs[-1][i] - pfs[0][i] for i in range(4))
        print(
            f"  prefill: {c} calls ({m} with > 1 row), {t} tokens computed, {sec:.0f} s host wall = {100 * sec / wall:.1f}% "
            f"of the window ({1e3 * sec / max(1, c):.1f} ms per call, {t / max(1, c):.0f} tokens per call)"
        )
    if a.pre and a.post:
        m0, m1 = metrics(a.pre), metrics(a.post)
        d = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1}
        pt = d.get("vllm:prompt_tokens_total", 0)
        gt = d.get("vllm:generation_tokens_total", 0)
        hits = d.get("vllm:prefix_cache_hits_total", 0)
        q = d.get("vllm:prefix_cache_queries_total", 0)
        print(
            f"  requests {d.get('vllm:request_success_total', 0):.0f}; prompt tokens {pt:.0f} (prefix-cache hits {hits:.0f} "
            f"of {q:.0f} queried = {100 * hits / max(1, q):.1f}%; computed ~{pt - hits:.0f}); generated {gt:.0f} "
            f"({gt / wall:.1f} tok/s over the wall); preemptions {d.get('vllm:num_preemptions_total', 0):.0f}"
        )
        if len(steps) >= 2 and ds:
            print(
                f"  mean batch per decode step {gt / ds:.2f}; wall per decode step {1e3 * wall / ds:.2f} ms "
                "(includes prefill chunks and idle time between requests)"
            )


if __name__ == "__main__":
    main()
