"""Host only: decompose served ms/token from served_bench.py --rows-out and the adapter's NEMOCHONK_STEP_LOG.

  python3 tools/served_timeline.py STEP_LOG.jsonl ROWS.jsonl [--batch 16 --prompt 128] [--pstats P.pstats]

Per wave (label repeat*, matching batch/prompt):
  bench      the bench's ms/token (mean of chunk gaps per request, then mean over requests), and per token
             ((last - first stamp) / (tokens - 1)), requests whose chunks != tokens
  steady     decode_forward submit intervals while every request has its first token and none has finished
             (all rows decoding, no prefill): the served step
  interleave per request, the prefill_forward time and re-capture time inside its decode span, / (tokens - 1)
  adapter    time inside adapter calls per decode step, host time between them, reload flags, uploads
Everything is perf_counter (CLOCK_MONOTONIC) in both files.
"""
import argparse
import json
import statistics as st


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1)))] if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step_log")
    ap.add_argument("rows")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--prompt", type=int, default=128)
    ap.add_argument("--pstats")
    a = ap.parse_args()
    recs = load(a.step_log)
    for r in recs:
        r["t0"] /= 1e9
        r["t1"] /= 1e9
    rows = [r for r in load(a.rows) if r["batch"] == a.batch and r["prompt"] == a.prompt]
    waves = {}
    for r in rows:
        waves.setdefault((r["label"], r["t_start"]), []).append(r)
    for (label, t_start), reqs in sorted(waves.items(), key=lambda kv: kv[0][1]):
        if not label.startswith("repeat") and label != "profiled":
            continue
        t_end = max(r["stamps"][-1] for r in reqs)
        W = [r for r in recs if t_start <= r["t0"] <= t_end]
        dec = [r for r in W if r["f"] == "decode_forward"]
        pre = [r for r in W if r["f"] == "prefill_forward"]
        firsts = [r["stamps"][0] for r in reqs]
        lasts = [r["stamps"][-1] for r in reqs]
        toks = [(r.get("usage") or {}).get("completion_tokens") or len(r["stamps"]) for r in reqs]
        chunk_mean = st.mean(st.mean([b - c for c, b in zip(r["stamps"], r["stamps"][1:])]) for r in reqs) * 1e3
        tok_mean = st.mean((l - f) / (n - 1) for f, l, n in zip(firsts, lasts, toks)) * 1e3
        merged = sum(1 for r, n in zip(reqs, toks) if len(r["stamps"]) != n)
        lo, hi = max(firsts), min(lasts)
        sd = [r for r in dec if lo <= r["t0"] <= hi]
        iv = [b["t0"] - c["t0"] for c, b in zip(sd, sd[1:])]
        print(f"== {label} batch {a.batch} prompt {a.prompt}: wall {t_end - t_start:.3f} s, TTFT mean "
              f"{st.mean(f - r['t0'] for f, r in zip(firsts, reqs)) * 1e3:.0f} ms max "
              f"{max(f - r['t0'] for f, r in zip(firsts, reqs)) * 1e3:.0f} ms")
        print(f"   bench ms/token (chunk gaps) {chunk_mean:.2f} | per token {tok_mean:.2f} | requests with merged "
              f"chunks {merged}/{len(reqs)}")
        if iv:
            print(f"   steady window {hi - lo:.3f} s, {len(sd)} decode submits: interval mean {st.mean(iv) * 1e3:.2f} "
                  f"median {st.median(iv) * 1e3:.2f} p90 {pct(iv, 0.9) * 1e3:.2f} max {max(iv) * 1e3:.2f} ms; "
                  f"active rows {sorted(set(r.get('active') for r in sd))}, buckets {sorted(set(str(r.get('bucket')) for r in sd))}")
        # interleave: prefill and re-capture time inside each request's decode span
        infl, rc_in = [], 0
        for f, l, n in zip(firsts, lasts, toks):
            p = sum(min(r["t1"], l) - max(r["t0"], f) for r in pre if r["t1"] > f and r["t0"] < l)
            rc = sum(r.get("d", {}).get("trace_recapture_ms", 0) / 1e3 for r in dec if f <= r["t0"] <= l)
            infl.append((p + rc) / (n - 1) * 1e3)
        rcs = [r for r in W if r.get("d", {}).get("trace_recaptures")]
        print(f"   prefill calls {len(pre)} ({sum(r['t1'] - r['t0'] for r in pre) * 1e3:.0f} ms, rows "
              f"{sum(r.get('prefill_rows', 0) for r in pre)}), re-captures {len(rcs)} "
              f"({sum(r['d'].get('trace_recapture_ms', 0) for r in rcs)} ms) | interleave per token, mean over "
              f"requests {st.mean(infl):.2f} ms (max {max(infl):.2f})")
        # adapter / host split per decode step (steady window)
        ins = [r["t1"] - r["t0"] for r in W if lo <= r["t0"] <= hi]
        n = max(len(sd), 1)
        by = {}
        for r in W:
            if lo <= r["t0"] <= hi:
                by.setdefault(r["f"], []).append(r["t1"] - r["t0"])
        span = (sd[-1]["t0"] - sd[0]["t0"]) if len(sd) > 1 else float("nan")
        print(f"   adapter time per steady step {sum(ins) / n * 1e3:.2f} ms of {span / max(len(sd) - 1, 1) * 1e3:.2f}: "
              + ", ".join(f"{k} {sum(v) / n * 1e3:.2f} (x{len(v) / n:.2f}, max {max(v) * 1e3:.1f})" for k, v in by.items()))
        flags = {k: sum(1 for r in sd if r.get(k)) for k in ("reload_inputs", "reload_page_table", "reload_sampling_params",
                                                              "read_from_device", "defer_device_sampling")}
        ups = {}
        for r in sd:
            for k, v in r.get("d", {}).items():
                ups[k] = ups.get(k, 0) + v
        print(f"   steady decode flags {flags}; counters {ups}")
    if a.pstats:
        import pstats

        print("== cProfile (profiled wave): top 25 by cumulative time")
        pstats.Stats(a.pstats).sort_stats("cumulative").print_stats(25)
        pstats.Stats(a.pstats).sort_stats("tottime").print_stats(20)


if __name__ == "__main__":
    main()
