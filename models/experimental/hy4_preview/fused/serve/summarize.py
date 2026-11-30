# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One AgentX run against the serving loop (a directory made by ``run_agentx.sh``): what the client measured,
what the server did, and what the trace simulator predicts for the same workload and the same parameters.

    PYTHONPATH=<tree> python summarize.py <run dir> [<run dir> ...] [--json out.json]

The simulator is run on the workload of the RUN'S OWN export (``agentx_model/workload.load``: streams, trees,
dependencies and gaps as the client issued them, prompt and output lengths as this server counted them), with the
run's configuration (``server/config.json``), in two forms: the simulator's own rules (every prefilled request
takes turns on the rows free of charge, no store costs) and the loop's rules (``sim_policy.PolicySim``).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from models.experimental.hy4_preview.fused.serve import sim_policy
from models.experimental.hy4_preview.fused.serve.config import ServeConfig

workload = sim_policy.workload


def pct(a, q):
    a = sorted(a)
    return a[min(len(a) - 1, int(len(a) * q))] if a else None


def merged_export(run: Path) -> str:
    """The client's export + the requests it cancelled at the end of the run, which it does not record but which
    took the engine's time: taken from the server's request log (prompt, requested output length, arrival) and
    written as export records. Returns the path of the merged file (in the run's server directory)."""
    export = run / "agentx" / "profile_export.jsonl"
    lines = open(export).read().splitlines()
    recs = [json.loads(line) for line in lines]
    known = {r["metadata"]["x_request_id"] for r in recs}
    by_stream = {}
    for r in recs:
        by_stream.setdefault(r["metadata"]["x_correlation_id"], []).append(r["metadata"])
    snap = json.loads(open(run / "server" / "stats.jsonl").readline())
    epoch0 = snap["time"] - snap["wall_s"]  # clock time of the scheduler's start
    prof = [r["metadata"]["request_start_ns"] for r in recs if r["metadata"]["benchmark_phase"] == "profiling"]
    t_prof = min(prof) / 1e9 if prof else 0.0
    added = 0
    for line in open(run / "server" / "requests.jsonl"):
        q = json.loads(line)
        rid = q["host"].get("x_request_id")
        start = epoch0 + q["t_submit"] - q["host"]["total"]
        if rid in known or q["reason"] != "cancelled" or start < t_prof:
            continue
        sid = q["host"]["x_correlation_id"]
        sibs = by_stream.get(sid, [])
        ref = sibs[-1] if sibs else {}
        meta = {
            "x_request_id": rid, "x_correlation_id": sid, "benchmark_phase": "profiling",
            "root_correlation_id": ref.get("root_correlation_id", sid), "agent_depth": ref.get("agent_depth", 0),
            "turn_index": max((m["turn_index"] for m in sibs), default=-1) + 1, "request_start_ns": int(start * 1e9),
            "cancelled_by_client": True,
        }  # fmt: skip
        if ref.get("parent_correlation_id"):
            meta["parent_correlation_id"] = ref["parent_correlation_id"]
        latency = (q["done"] or 0.0) + q["host"]["total"]
        ttft = (q["first"] + q["host"]["total"]) if q["first"] is not None else latency
        metrics = {
            "input_sequence_length": {"value": q["prompt"]}, "output_sequence_length": {"value": q["max_new"]},
            "time_to_first_token": {"value": ttft * 1e3}, "request_latency": {"value": latency * 1e3},
        }  # fmt: skip
        lines.append(json.dumps({"metadata": meta, "metrics": metrics}))
        added += 1
    out = run / "server" / "merged_export.jsonl"
    out.write_text("\n".join(lines) + "\n")
    return str(out), added


def load_workload(export: str):
    """``workload.load`` + what the warmup left in the cache: the longest prompt a stream sent in the warmup
    phase (``workload.load`` reads it from ``error_isl`` only, which a warmup request that succeeded lacks)."""
    reqs, trees = workload.load(export)
    warm = {}
    for line in open(export):
        r = json.loads(line)
        m = r["metadata"]
        if m["benchmark_phase"] != "warmup":
            continue
        x = r["metrics"]
        isl = x.get("input_sequence_length", x.get("error_isl", {})).get("value", 0)
        warm[m["x_correlation_id"]] = max(warm.get(m["x_correlation_id"], 0), int(isl))
    first = {}
    for q in reqs:
        first.setdefault(q.stream, q)
    for sid, q in first.items():
        q.warm_isl = min(warm.get(sid, 0), q.isl)
    return reqs, trees


def client_side(run: Path) -> dict:
    export = run / "agentx" / "profile_export.jsonl"
    recs = [json.loads(line) for line in open(export)]
    prof = [r for r in recs if r["metadata"]["benchmark_phase"] == "profiling"]
    ok = [r for r in prof if not r.get("error") and "output_sequence_length" in r["metrics"]]
    out = {"records": len(recs), "warmup": len(recs) - len(prof), "profiling": len(prof), "ok": len(ok),
           "errors": len([r for r in prof if r.get("error")]), "cancelled": sum(bool(r["metadata"].get("was_cancelled")) for r in prof)}  # fmt: skip
    if not ok:
        return out

    def vals(tag):
        return [r["metrics"][tag]["value"] for r in ok if tag in r["metrics"]]

    t0 = min(r["metadata"]["request_start_ns"] for r in prof)
    t1 = max(r["metadata"]["request_end_ns"] for r in prof)
    out.update(t0=t0 / 1e9, t1=t1 / 1e9)
    osl, isl = vals("output_sequence_length"), vals("input_sequence_length")
    gaps = [
        max(r["metrics"]["inter_chunk_latency"]["value"]) / 1e3
        for r in ok
        if r["metrics"].get("inter_chunk_latency", {}).get("value")
    ]
    ttft, itl = [v / 1e3 for v in vals("time_to_first_token")], vals("inter_token_latency")
    lat = [v / 1e3 for v in vals("request_latency")]
    out.update(latency_p50=pct(lat, 0.5), latency_p90=pct(lat, 0.9), latency_mean=statistics.fmean(lat))
    out.update(
        window_s=(t1 - t0) / 1e9, output_tokens=sum(osl), input_tokens=sum(isl), isl_p50=pct(isl, 0.5), isl_mean=statistics.fmean(isl),
        osl_p50=pct(osl, 0.5), osl_mean=statistics.fmean(osl), ttft_p50=pct(ttft, 0.5), ttft_p90=pct(ttft, 0.9),
        ttft_p99=pct(ttft, 0.99), ttft_mean=statistics.fmean(ttft), itl_p50_ms=pct(itl, 0.5), itl_p90_ms=pct(itl, 0.9),
        gap_p50=pct(gaps, 0.5), gap_p90=pct(gaps, 0.9), gap_max=max(gaps, default=None),
        osl_mismatch_nonzero=sum(1 for v in vals("osl_mismatch_diff_pct") if v),
        streams=len({r["metadata"]["x_correlation_id"] for r in prof}),
    )  # fmt: skip
    try:
        summary = json.load(open(run / "agentx" / "profile_export_aiperf.json"))
        for tag in ("output_token_throughput", "request_throughput", "request_count", "benchmark_duration"):
            blk = summary.get(tag)
            if isinstance(blk, dict) and "avg" in blk:
                out[f"aiperf_{tag}"] = blk["avg"]
    except FileNotFoundError:
        out["aiperf_summary"] = "missing"
    return out


def server_side(run: Path) -> dict:
    p = run / "server" / "stats_at_end.json"
    if not p.exists() or not p.read_text().strip():
        p = run / "server" / "stats_final.json"
    s = json.loads(p.read_text())
    reqs = [json.loads(line) for line in open(run / "server" / "requests.jsonl")]
    done = [r for r in reqs if r["reason"] == "length"]
    host = [r["host"]["total"] for r in done]
    cont = [r["host"]["total"] for r in done if r["host"].get("reused_tokens")]
    whole = [r["host"]["total"] for r in done if not r["host"].get("reused_tokens")]
    wall = s["wall_s"]
    e = s["engine_s"]
    return {
        "wall_s": wall, "share_prefill": e["prefill"] / wall, "share_decode": e["decode"] / wall,
        "share_copies": e["copy"] / wall, "share_tables": e["tables"] / wall, "share_idle": s["idle_s"] / wall,
        "share_loop": s["loop_s"] / wall, "engine_late_s": s.get("engine_late_s"),
        "rows_per_pass": s["rows_served"] / max(s["decode_passes"], 1), "decode_passes": s["decode_passes"],
        "prefill_passes": s["prefill_passes"], "table_writes": s["table_writes"], "swaps": s["swaps"],
        "rebinds": s["rebinds"], "requests": s["done"], "cancelled": s["cancelled"], "tokens": s["tokens"],
        "kinds": {k: s[k] for k in ("new", "continued", "forks", "after_eviction")}, "kv_waits": s["kv_waits"],
        "evictions": s["store"]["evictions"], "reprefill_tokens": s["store"]["reprefill_tokens"],
        "peak_kv_tokens": s["store"]["peak_frames"] * 8192, "peak_conversations": s["store"]["peak_conversations"],
        "prompt_tokens": s["prompt_tokens"], "prefill_tokens": s["prefill_tokens"],
        "host_p50_ms": 1e3 * pct(host, 0.5) if host else None, "host_p90_ms": 1e3 * pct(host, 0.9) if host else None,
        "host_max_ms": 1e3 * max(host, default=0), "host_incremental_p50_ms": 1e3 * pct(cont, 0.5) if cont else None,
        "host_whole_p50_ms": 1e3 * pct(whole, 0.5) if whole else None, "host_whole_n": len(whole),
        "host_total_s": s["host_s"], "encoder": s["encoder"],
    }  # fmt: skip


def server_window(run: Path, t0: float, t1: float) -> dict:
    """The device's time between two clock times (the profiling phase), from the 10 s snapshots."""
    snaps = [json.loads(line) for line in open(run / "server" / "stats.jsonl")]
    a = min(snaps, key=lambda s: abs(s["time"] - t0))
    b = min(snaps, key=lambda s: abs(s["time"] - t1))
    dt = b["wall_s"] - a["wall_s"]
    if dt <= 0:
        return {}
    d = lambda k: b[k] - a[k]  # noqa: E731
    e = lambda k: b["engine_s"][k] - a["engine_s"][k]  # noqa: E731
    return {
        "seconds": dt, "share_prefill": e("prefill") / dt, "share_decode": e("decode") / dt, "share_copies": e("copy") / dt,
        "share_tables": e("tables") / dt, "share_idle": d("idle_s") / dt, "share_loop": d("loop_s") / dt,
        "rows_per_pass": d("rows_served") / max(d("decode_passes"), 1), "rows_served_per_s": d("rows_served") / dt,
        "prefill_passes": d("prefill_passes"), "decode_passes": d("decode_passes"), "table_writes": d("table_writes"),
        "swaps": d("swaps"), "rebinds": d("rebinds"), "requests": d("done"), "prefill_tokens": d("prefill_tokens"),
        "prompt_tokens": d("prompt_tokens"), "evictions": b["store"]["evictions"] - a["store"]["evictions"],
        "reprefill_tokens": b["store"]["reprefill_tokens"] - a["store"]["reprefill_tokens"],
        "late_s": b.get("engine_late_s", 0.0) - a.get("engine_late_s", 0.0),
    }  # fmt: skip


def simulate(run: Path, duration: float, concurrency: int = 16) -> dict:
    """``duration``: the client's profiling time. The simulator ends the run as the client does (``PolicySim``:
    nothing issued after it, 30 s of grace, the rest cancelled and not counted)."""
    cfg = ServeConfig.load(str(run / "server" / "config.json"))
    path, added = merged_export(run)
    reqs, trees = load_workload(path)
    out = {"requests_in_workload": len(reqs), "trees": len(trees), "cancelled_requests_added": added}
    kw = dict(hold_truncated=True, stop_arrivals_at=duration)
    T = duration + 30.0
    # the simulator's own rules at the run's parameters
    rules = {**vars(cfg), "policy": "prefill_first", "queue": "fifo", "row_quantum": 0, "first_burst": 0, "trim": False}
    out["sim_rules"] = sim_policy.run(reqs, trees, ServeConfig.load(None, **rules), concurrency, T,
                                      round_robin=True, store_costs=False, fix_compaction=False, **kw)  # fmt: skip
    out["loop_rules"] = sim_policy.run(reqs, trees, cfg, concurrency, T, **kw)
    return out


def emitted_in(run: Path, t0: float, seconds: float) -> float:
    """Tokens per second the server emitted in [t0, t0 + seconds] (the 10 s snapshots, interpolated)."""
    snaps = [json.loads(line) for line in open(run / "server" / "stats.jsonl")]

    def at(t):
        prev = snaps[0]
        for s in snaps:
            if s["time"] >= t:
                if s is prev or s["time"] == prev["time"]:
                    return s["rows_served"]
                f = (t - prev["time"]) / (s["time"] - prev["time"])
                return prev["rows_served"] + f * (s["rows_served"] - prev["rows_served"])
            prev = s
        return snaps[-1]["rows_served"]

    return (at(t0 + seconds) - at(t0)) / seconds


def goal_row(run: Path) -> dict:
    """What the client allowed in a run: its throughput, the requests behind it, how long its lanes waited between
    turns, the per-user rate it saw, and the server's own count."""
    export = run / "agentx" / "profile_export.jsonl"
    recs = [json.loads(line) for line in open(export)]
    prof = [
        r
        for r in recs
        if r["metadata"]["benchmark_phase"] == "profiling"
        and "output_sequence_length" in r["metrics"]
        and not r.get("error")
    ]
    cfg = json.loads((run / "server" / "config.json").read_text())
    argv = (run / "run.log").read_text()
    lanes = int(argv.split("--concurrency ")[1].split()[0])
    D = float(argv.split("--benchmark-duration ")[1].split()[0])
    summary = json.load(open(run / "agentx" / "profile_export_aiperf.json"))
    t0 = min(r["metadata"]["request_start_ns"] for r in prof) / 1e9

    def val(r, tag):
        return r["metrics"][tag]["value"]

    streams = {}
    for r in prof:
        streams.setdefault(r["metadata"]["x_correlation_id"], []).append(r)
    gaps = []
    for v in streams.values():
        v.sort(key=lambda r: r["metadata"]["request_start_ns"])
        for a, b in zip(v, v[1:]):
            gaps.append((b["metadata"]["request_start_ns"] - a["metadata"]["request_end_ns"]) / 1e9)
    osl = [val(r, "output_sequence_length") for r in prof]
    lat = [val(r, "request_latency") / 1e3 for r in prof]
    per_user = [
        val(r, "output_token_throughput_per_user") for r in prof if "output_token_throughput_per_user" in r["metrics"]
    ]
    ttft = [val(r, "time_to_first_token") / 1e3 for r in prof]
    srv = [json.loads(line) for line in open(run / "server" / "requests.jsonl")]
    cut = [q for q in srv if q["reason"] == "cancelled" and q["max_new"] > 1]
    w = server_window(run, t0, t0 + D)
    host = [q["host"]["total"] for q in srv if q["max_new"] > 1]
    tps = summary["output_token_throughput"]["avg"]
    return {
        "run": run.name, "lanes": lanes, "decode_pass_ms": cfg["decode_pass_s"] * 1e3, "rows": cfg["rows"],
        "prefill_pass_s": cfg["prefill_pass_s"], "client_tok_s": tps, "requests": len(prof), "mean_osl": statistics.fmean(osl),
        "p50_osl": pct(osl, 0.5), "mean_isl": statistics.fmean(val(r, "input_sequence_length") for r in prof),
        "mean_gap_s": statistics.fmean(gaps) if gaps else None, "p50_gap_s": pct(gaps, 0.5), "turn_pairs": len(gaps),
        "mean_latency_s": statistics.fmean(lat), "p50_latency_s": pct(lat, 0.5),
        "lane_idle_per_request_s": (lanes * D - sum(lat)) / len(prof),
        "per_user_p50": pct(per_user, 0.5), "per_user_mean": statistics.fmean(per_user) if per_user else None,
        "ttft_p50": pct(ttft, 0.5), "ttft_mean": statistics.fmean(ttft), "cancelled": len(cut),
        "cancelled_tokens": sum(q["generated"] for q in cut), "phase_s": sum(osl) / tps,
        "server_emitted_tok_s": emitted_in(run, t0, D), "server_tokens_completed": sum(q["generated"] for q in srv if q["reason"] == "length" and q["max_new"] > 1),
        "rows_per_pass": w.get("rows_per_pass"), "share_prefill": w.get("share_prefill"), "share_decode": w.get("share_decode"),
        "share_idle": w.get("share_idle"), "share_loop": w.get("share_loop"), "late_s": w.get("late_s"),
        "decode_passes": w.get("decode_passes"), "host_p50_ms": 1e3 * pct(host, 0.5), "host_mean_ms": 1e3 * statistics.fmean(host),
        "in_flight_mean": sum(lat) / D,
    }  # fmt: skip


def goal_table(runs) -> None:
    rows = [goal_row(Path(r)) for r in runs]
    print(
        "| run | lanes | decode pass ms | prefill pass | client tok/s | requests completed | mean output tokens / request | mean (p50) gap return -> next send s | "
        "per-user rate the client saw, p50 tok/s | TTFT p50 s | request p50 s | cancelled at the end (tokens) | server: emitted tok/s in the profiling time | "
        "server: tokens of completed requests | rows / pass | device prefill / decode / idle | host per request p50 ms |"
    )
    print("|" + "---|" * 17)
    for g in rows:
        print(f"| `{g['run']}` | {g['lanes']} | {g['decode_pass_ms']:g} | {g['prefill_pass_s'] * 1e3:.0f} ms | **{g['client_tok_s']:.1f}** | {g['requests']} | {g['mean_osl']:.0f} | "
              f"{g['mean_gap_s']:.1f} ({g['p50_gap_s']:.1f}) | {g['per_user_p50']:.0f} | {g['ttft_p50']:.2f} | {g['p50_latency_s']:.1f} | {g['cancelled']} ({g['cancelled_tokens']}) | "
              f"{g['server_emitted_tok_s']:.1f} | {g['server_tokens_completed']} | {g['rows_per_pass']:.2f} | {g['share_prefill']:.0%} / {g['share_decode']:.0%} / {g['share_idle']:.0%} | {g['host_p50_ms']:.0f} |")  # fmt: skip
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--goal", action="store_true", help="only the table of what the client allowed (no simulation)")
    ap.add_argument("--json")
    ap.add_argument("--table", action="store_true", help="a markdown table of the runs at the end")
    args = ap.parse_args(argv)
    if args.goal:
        rows = goal_table(args.runs)
        if args.json:
            Path(args.json).write_text(json.dumps(rows, indent=1))
        return
    allout = {}
    for name in args.runs:
        run = Path(name)
        c, s = client_side(run), server_side(run)
        cfg = json.loads((run / "server" / "config.json").read_text())
        dur = c.get("aiperf_benchmark_duration") or 900.0
        argv = (run / "run.log").read_text()
        profiling = (
            float(argv.split("--benchmark-duration ")[1].split()[0]) if "--benchmark-duration " in argv else 900.0
        )
        sim = simulate(run, profiling) if c.get("ok") else {}
        w = server_window(run, c["t0"], c["t0"] + profiling) if c.get("ok") else {}
        if c.get("ok"):
            w["emitted_per_s"] = emitted_in(run, c["t0"], profiling)
            srv = [json.loads(line) for line in open(run / "server" / "requests.jsonl")]
            cut = [q for q in srv if q["reason"] == "cancelled" and q["max_new"] > 1]
            c.update(cancelled_at_end=len(cut), cancelled_tokens=sum(q["generated"] for q in cut))
        allout[run.name] = {"config": cfg, "client": c, "server": s, "server_profiling": w, "sim": sim}
        print(f"\n== {run.name}: decode pass {cfg['decode_pass_s'] * 1e3:g} ms, KV {cfg['kv_tokens'] / 1e6:g} M, {cfg['policy']}"
              f"{'(' + str(cfg['policy_k']) + ')' if cfg['policy'] in ('ratio', 'fill_rows') else ''} / {cfg['queue']} / "
              f"rows: {'burst ' + str(cfg.get('first_burst')) if cfg.get('first_burst') else ('quantum ' + str(cfg['row_quantum']) if cfg['row_quantum'] else 'kept')}")  # fmt: skip
        if not c.get("ok"):
            print("  no successful profiling request", c)
            continue
        tps = c.get("aiperf_output_token_throughput")
        phase = c["output_tokens"] / tps
        print(f"  client: {tps:.1f} tok/s (aiperf) = {c['output_tokens']} tokens of {c['ok']} completed requests / {phase:.1f} s; cancelled at the end "
              f"{c['cancelled_at_end']} requests with {c['cancelled_tokens']} tokens generated; errors {c['errors']}, output-length mismatches {c['osl_mismatch_nonzero']}")  # fmt: skip
        print(f"          prompt p50 {c['isl_p50']:.0f} mean {c['isl_mean']:.0f}, output p50 {c['osl_p50']:.0f} mean {c['osl_mean']:.0f}, {c['streams']} conversations; "
              f"TTFT p50 {c['ttft_p50']:.2f} p90 {c['ttft_p90']:.1f} p99 {c['ttft_p99']:.1f} s; ITL p50 {c['itl_p50_ms']:.1f} p90 {c['itl_p90_ms']:.1f} ms; "
              f"longest gap in a request p50 {c['gap_p50']:.2f} p90 {c['gap_p90']:.1f} max {c['gap_max']:.1f} s")  # fmt: skip
        print(f"  server, the {profiling:g} s of profiling: {w['emitted_per_s']:.1f} tok/s emitted; prefill {w['share_prefill']:.1%} decode {w['share_decode']:.1%} copies {w['share_copies']:.2%} "
              f"tables {w['share_tables']:.2%} loop {w['share_loop']:.2%} idle {w['share_idle']:.1%}; rows/pass {w['rows_per_pass']:.2f}; {w['prefill_passes']} prefill passes "
              f"for {w['prefill_tokens']} of {w['prompt_tokens']} prompt tokens; {w['table_writes']} table writes, {w['swaps']} swaps, {w['rebinds']} hand-overs; "
              f"evictions {w['evictions']} ({w['reprefill_tokens']} tokens again); passes ended {w['late_s'] * 1e3:.0f} ms late in all")  # fmt: skip
        print(f"  server, whole run ({s['wall_s']:.0f} s): {s['kinds']}; evictions {s['evictions']} ({s['reprefill_tokens']} tokens again), KV waits {s['kv_waits']}, "
              f"peak {s['peak_kv_tokens'] / 1e6:.2f} M in {s['peak_conversations']} conversations")  # fmt: skip
        print(f"          host per request p50 {s['host_p50_ms']:.1f} p90 {s['host_p90_ms']:.1f} max {s['host_max_ms']:.0f} ms "
              f"(incremental p50 {s['host_incremental_p50_ms'] or 0:.1f}, whole p50 {s['host_whole_p50_ms'] or 0:.0f} ms x {s['host_whole_n']}); {s['encoder']}")  # fmt: skip
        for label, key in (("simulator's rules", "sim_rules"), ("loop's rules", "loop_rules")):
            r = sim[key]
            r["measured_vs_sim"] = tps / r["client_tokens_per_s"] - 1
            r["emitted_vs_sim"] = w["emitted_per_s"] / r["emitted_in_profiling"] - 1
            print(f"  sim, {label:17s}: client {r['client_tokens_per_s']:.1f} tok/s (measured {r['measured_vs_sim']:+.1%}): {r['client_tokens']} tokens of {r['client_requests']} requests, "
                  f"{r['client_cancelled']} cancelled with {r['client_cancelled_tokens']} tokens; emitted {r['emitted_in_profiling']:.1f} (measured {r['emitted_vs_sim']:+.1%}); "
                  f"TTFT p50 {r['ttft_p50']:.2f} p90 {r['ttft_p90']:.1f}; ITL p50 {r['itl_p50_ms']:.1f} p90 {r['itl_p90_ms']:.1f}; rows {r['rows_per_pass']:.2f}; "
                  f"{r['chunk_passes']} prefill passes; evictions {r['evictions']}")  # fmt: skip
    if args.json:
        Path(args.json).write_text(json.dumps(allout, indent=1, default=str))
    if args.table:
        print()
        print(
            "| run | pass ms | KV M | prefill policy / queue | rows | client tok/s | sim | diff | emitted tok/s | sim | diff | completed | cancelled (tokens) | TTFT p50 / p90 / p99 s | ITL p50 / p90 ms | longest gap p90 / max s | request p50 / p90 s | prefill | rows/pass | evictions |"
        )
        print("|" + "---|" * 20)
        for name, o in allout.items():
            cfg, c, w, sim = o["config"], o["client"], o["server_profiling"], o["sim"]
            if not c.get("ok"):
                continue
            r = sim["loop_rules"]
            polname = (
                cfg["policy"]
                + (f" 1:{cfg['policy_k']}" if cfg["policy"] in ("ratio", "fill_rows") else "")
                + (f" <= {cfg['max_wait_s']:g} s" if cfg["policy"] == "decode_first" else "")
            )
            rows = (
                f"burst {cfg['first_burst']}"
                if cfg.get("first_burst")
                else (f"quantum {cfg['row_quantum']}" if cfg["row_quantum"] else "kept")
            )
            print(f"| `{name}` | {cfg['decode_pass_s'] * 1e3:g} | {cfg['kv_tokens'] / 1e6:g} | {polname} / {cfg['queue']} | {rows} | {c['aiperf_output_token_throughput']:.1f} | "
                  f"{r['client_tokens_per_s']:.1f} | {r['measured_vs_sim']:+.1%} | {w['emitted_per_s']:.1f} | {r['emitted_in_profiling']:.1f} | {r['emitted_vs_sim']:+.1%} | {c['ok']} | "
                  f"{c['cancelled_at_end']} ({c['cancelled_tokens']}) | {c['ttft_p50']:.2f} / {c['ttft_p90']:.1f} / {c['ttft_p99']:.1f} | {c['itl_p50_ms']:.0f} / {c['itl_p90_ms']:.0f} | "
                  f"{c['gap_p90']:.1f} / {c['gap_max']:.1f} | {c['latency_p50']:.0f} / {c['latency_p90']:.0f} | {w['share_prefill']:.0%} | {w['rows_per_pass']:.2f} | {w['evictions']} |")  # fmt: skip


if __name__ == "__main__":
    main()
