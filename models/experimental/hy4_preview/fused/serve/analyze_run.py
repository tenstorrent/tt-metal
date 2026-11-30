# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One AgentX run against the serving loop taken apart from its artifacts, PROFILING phase only (CPU, no ttnn):

    python -m models.experimental.hy4_preview.fused.serve.analyze_run <run dir> [--json out.json] [--config out_cfg.json]

Reads ``<run>/server/requests.jsonl`` (the loop's record of every request: times relative to its arrival),
``<run>/server/stats.jsonl`` (the scheduler's counters every 10 s) and ``<run>/agentx/profile_export.jsonl`` (the
client's record: the phase of every request, joined by X-Request-ID). Reports, for the profiling phase:

  * requests: kinds (new / continue / fork / after eviction), prompt and output lengths, prefill passes a request,
    real tokens a pass, what the store had of the prompt;
  * the wall: prefill / decode / copies / tables / the loop's Python / idle, passes, rows a decode pass (from the
    10-s snapshots that lie inside the phase);
  * a request's decode period (first token to last): tokens, the client's per-user figure (tokens after the first
    over the time after the first), and its STALL: the period less (tokens - 1) decode passes, i.e. the time its row
    stood while the device ran other requests' prefill passes, copies and tables;
  * the measured costs as ``ServeConfig`` fields (``--config``: a file ``run_agentx.sh`` / ``server.py --config``
    and ``sim_blocks.py`` take), so that the emulated engine and the simulator run on this run's costs.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def pct(a, q):
    a = sorted(a)
    return a[min(len(a) - 1, int(len(a) * q))] if a else None


def dist(a, digits=1):
    if not a:
        return None
    return {
        "n": len(a), "mean": round(statistics.fmean(a), digits), "p50": round(pct(a, 0.5), digits),
        "p90": round(pct(a, 0.9), digits), "max": round(max(a), digits),
    }  # fmt: skip


def prefill_fit(reqs) -> dict | None:
    """A prefill pass by what it holds: least squares over the one-pass requests of ("ready" - "pf_start" = copy-in +
    ONE pass with its restore + copy-out) on the pass's real tokens (prompt - restart) and the context before it
    (restart). Requests whose pass stood behind other work (more than 1.5 x the median) are left out. None with
    fewer than 20 such requests. The whole server log is used, not only the profiling phase: a pass costs the same."""
    import numpy as np

    one = [r for r in reqs if r.get("passes") == 1 and r.get("ready") is not None and r.get("pf_start") is not None]
    if len(one) < 20:
        return None
    x = np.array([(1.0, r["prompt"] - r["restart"], r["restart"]) for r in one])
    y = np.array([r["ready"] - r["pf_start"] for r in one])
    ok = y < 1.5 * np.median(y)
    coef = np.linalg.lstsq(x[ok], y[ok], rcond=None)[0]
    return {
        "requests": int(ok.sum()),
        "fixed_s": round(float(coef[0]), 4),
        "per_token_s": float(coef[1]),
        "per_context_token_s": float(coef[2]),
        "rms_s": round(float(np.sqrt(np.mean((x[ok] @ coef - y[ok]) ** 2))), 4),
    }


def analyze(run: Path, fit: bool = False) -> dict:
    reqs = [json.loads(line) for line in open(run / "server" / "requests.jsonl")]
    stats = [json.loads(line) for line in open(run / "server" / "stats.jsonl")]
    phase = {}
    for line in open(run / "agentx" / "profile_export.jsonl"):
        m = json.loads(line)["metadata"]
        phase[m["x_request_id"]] = (m["benchmark_phase"], bool(m.get("was_cancelled")))
    for r in reqs:
        r["phase"], r["client_cancelled"] = phase.get(r["host"].get("x_request_id"), ("not in the export", None))
        r["t_first"] = None if r["first"] is None else r["t_submit"] + r["first"]
        r["t_done"] = r["t_submit"] + r["done"]
    prof = [r for r in reqs if r["phase"] == "profiling"]
    assert prof, "no request of the profiling phase in the server's log"
    t0, t1 = min(r["t_submit"] for r in prof), max(r["t_done"] for r in prof)
    # every request whose life overlaps the phase (those the client cancelled at its end are in the server's log only)
    live = [r for r in reqs if r["t_done"] > t0 and r["t_submit"] < t1 and r["phase"] != "warmup"]
    inside = [s for s in stats if t0 <= s["wall_s"] <= t1]
    a, b = inside[0], inside[-1]
    span = b["wall_s"] - a["wall_s"]
    d = lambda k: b[k] - a[k]
    eng = {k: b["engine_s"][k] - a["engine_s"][k] for k in b["engine_s"]}
    cnt = {k: b["engine_count"][k] - a["engine_count"][k] for k in b["engine_count"]}
    idle, loop = d("idle_s"), d("loop_s")
    wall = {
        "window_s": round(span, 1),
        "share": {k: round(v / span, 4) for k, v in dict(eng, idle=idle, loop=loop).items()},
        "seconds": {k: round(v, 2) for k, v in dict(eng, idle=idle, loop=loop).items()},
        "prefill_passes": cnt["prefill"], "decode_passes": cnt["decode"], "rows_served": d("rows_served"),
        "rows_per_decode_pass": round(d("rows_served") / max(cnt["decode"], 1), 2),
        "prefill_pass_ms": round(1e3 * eng["prefill"] / max(cnt["prefill"], 1), 1),
        "decode_pass_ms": round(1e3 * eng["decode"] / max(cnt["decode"], 1), 2),
        "copies": cnt["copy_in"] + cnt["copy_out"] + cnt["copy_pool"],
        "copy_ms": round(1e3 * eng["copy"] / max(cnt["copy_in"] + cnt["copy_out"] + cnt["copy_pool"], 1), 2),
        "frames_copied": d("frames_copied"),
        "table_writes_on_device": cnt["tables"], "table_writes_skipped": cnt.get("tables_skipped", 0),
        "table_write_ms": round(1e3 * eng["tables"] / max(cnt["tables"], 1), 2),
        "tokens": d("tokens"), "tokens_per_s": round(d("tokens") / span, 1),
        "kv_used_tokens_end": b["kv_used_tokens"], "kv_capacity_tokens": b["kv_capacity_tokens"],
        "evictions": b["store"]["evictions"] - a["store"]["evictions"],
    }  # fmt: skip
    pass_s = eng["decode"] / max(cnt["decode"], 1)
    done = [r for r in prof if r["reason"] in ("length", "stop")]
    with_pf = [r for r in done if r["passes"]]
    periods = []
    for r in done:
        if r["generated"] > 1 and r["t_first"] is not None:
            period = r["t_done"] - r["t_first"]
            stall = period - (r["generated"] - 1) * pass_s
            periods.append(
                {
                    "tokens": r["generated"], "period_s": period, "per_user": (r["generated"] - 1) / period,
                    "stall_s": stall, "stall_share": stall / period, "stall_ms_per_token": 1e3 * stall / (r["generated"] - 1),
                }
            )  # fmt: skip
    tok = sum(p["tokens"] - 1 for p in periods)
    out = {
        "run": str(run),
        "phase_window_s": [round(t0, 1), round(t1, 1)],
        "requests": {
            "in_the_server_log": len(reqs), "warmup": sum(r["phase"] == "warmup" for r in reqs),
            "profiling": len(prof), "profiling_done": len(done),
            "cancelled_or_unfinished": sum(r["reason"] not in ("length", "stop") for r in live),
            "kinds": {k: sum(r["kind"] == k for r in prof) for k in ("new", "continue", "fork", "evicted")},
            "new_conversations": sum(r["kind"] in ("new", "fork") for r in prof),
            "prompt_tokens": dist([r["prompt"] for r in prof], 0),
            "output_tokens": dist([r["generated"] for r in done], 0),
            "cached_share": round(sum(r["restart"] for r in prof) / max(sum(r["prompt"] for r in prof), 1), 4),
            "with_no_pass": sum(r["passes"] == 0 for r in done),
            "passes_per_request": dist([r["passes"] for r in done], 2),
            "passes_per_request_with_any": dist([r["passes"] for r in with_pf], 2),
            "new_tokens_per_request": dist([r["prompt"] - r["shared"] for r in done], 0),
            "prefilled_tokens_per_request": dist([r["prompt"] - r["restart"] for r in with_pf], 0),
            "real_tokens_per_pass": round(sum(r["prompt"] - r["restart"] for r in with_pf) / max(sum(r["passes"] for r in with_pf), 1), 0),
            "new_tokens_per_pass": round(sum(r["prompt"] - r["shared"] for r in with_pf) / max(sum(r["passes"] for r in with_pf), 1), 0),
            "delta_below": {n: sum(r["prompt"] - r["shared"] <= n for r in with_pf) for n in (64, 256, 1024, 4096)},
            "ttft_s": dist([r["first"] for r in done if r["first"] is not None], 2),
            "wait_for_prefill_start_s": dist([r["pf_start"] - r["admit"] for r in with_pf], 2),
            "prefill_s": dist([r["ready"] - r["pf_start"] for r in with_pf], 2),
        },  # fmt: skip
        "wall": wall,
        "decode_period": {
            "requests": len(periods),
            "per_user_tokens_per_s": dist([p["per_user"] for p in periods], 2),
            "itl_ms": dist([1e3 / p["per_user"] for p in periods], 1),
            "stall_share_of_period": dist([p["stall_share"] for p in periods], 3),
            "stall_ms_per_token": dist([p["stall_ms_per_token"] for p in periods], 1),
            "token_weighted": {
                "itl_ms": round(1e3 * sum(p["period_s"] for p in periods) / max(tok, 1), 1),
                "decode_pass_ms": round(1e3 * pass_s, 1),
                "stall_ms_per_token": round(1e3 * sum(p["stall_s"] for p in periods) / max(tok, 1), 1),
            },
        },
    }
    out["config"] = {
        "decode_pass_s": round(pass_s, 5),
        "prefill_pass_s": round(eng["prefill"] / max(cnt["prefill"], 1), 4),
        "prefill_per_token_s": 0.0,
        "prefill_per_context_token_s": 0.0,
        "table_write_s": round(eng["tables"] / max(cnt["tables"], 1), 5),
        "copy_in_s": round(eng["copy"] / max(wall["copies"], 1), 5),
        "copy_out_s": round(eng["copy"] / max(wall["copies"], 1), 5),
        "copy_per_frame_s": 0.0,
        "kv_tokens": float(b["kv_capacity_tokens"]),
        "max_context": int(json.load(open(run / "server" / "stats_final.json")).get("max_context", 786432)),
    }
    out["prefill_fit"] = prefill_fit(reqs)
    if fit and out["prefill_fit"] is not None:  # (the pass by its real tokens and its context, not the run's mean)
        f = out["prefill_fit"]
        out["config"].update(
            prefill_pass_s=f["fixed_s"],
            prefill_per_token_s=max(f["per_token_s"], 0.0),
            prefill_per_context_token_s=max(f["per_context_token_s"], 0.0),
        )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--json")
    ap.add_argument("--config", help="write the measured costs as a ServeConfig file")
    ap.add_argument(
        "--fit",
        action="store_true",
        help="the configuration's prefill pass as fixed + per real token + per context token (the fit of the one-pass "
        "requests) in place of the run's mean pass: what a pass costs once passes start on a finer grid",
    )
    args = ap.parse_args()
    result = analyze(Path(args.run), fit=args.fit)
    print(json.dumps(result, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))
    if args.config:
        Path(args.config).write_text(json.dumps(result["config"], indent=1))
