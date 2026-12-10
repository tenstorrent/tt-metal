#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Speculative-decoding / walk statistics and result-table helper for AgentX runs (CPU only, stdlib only).

Reads ``/stats`` JSON snapshots written by ``agentx_client.sh`` (``server/stats_at_start.json`` and
``server/stats_at_end.json``, or a single snapshot) and handles all three serving forms:

  dfly2   tencent/Hy4 with the DFly2 drafter on the device (``walk`` holds ``section``, ``host_draft``,
          ``draft_rows`` from ``DflyWalkDriver`` in ``fused/model/walk.py``)
  mtp     tencent/Hy4-preview with the MTP draft layer (``WalkDriver`` in ``fused/model/walk.py``, or
          ``block_max > 1`` without DFly2 walk counters)
  plain   no drafts (``block_max == 1``, no walk)

CLI:
    python3 draft_stats.py --line <stats_end.json> [stats_start.json]
    python3 draft_stats.py --json <stats_end.json> [stats_start.json]
    python3 draft_stats.py --table <run_dir> [<run_dir> ...]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DFLY2_WALK_KEYS = ("section", "host_draft", "draft_rows")


def detect_form(stats: dict) -> str:
    """Identify the serving form reported by a ``/stats`` payload: ``dfly2``, ``mtp``, or ``plain``."""
    walk = stats.get("walk")
    if isinstance(walk, dict) and any(k in walk for k in DFLY2_WALK_KEYS):
        return "dfly2"
    if isinstance(walk, dict):
        return "mtp"
    if int(stats.get("block_max") or 1) > 1 or int(stats.get("draft_rows") or 0) > 0:
        return "mtp"
    bda = stats.get("blocks_drafts_accepted")
    if isinstance(bda, dict):
        for key in bda:
            head = str(key).split(":", 1)[0]
            if head.isdigit() and int(head) > 0:
                return "mtp"
    return "plain"


def _sub_int(end: dict, start: dict | None, key: str) -> int:
    ev = int(end.get(key) or 0)
    sv = int(start.get(key) or 0) if isinstance(start, dict) else 0
    return max(0, ev - sv)


def _sub_map(end_map: dict | None, start_map: dict | None) -> dict:
    if not isinstance(end_map, dict):
        return {}
    s = start_map if isinstance(start_map, dict) else {}
    out = {}
    for k, v in end_map.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            d = v - (s.get(k, 0) if isinstance(s.get(k, 0), (int, float)) else 0)
            if isinstance(v, int):
                d = int(d)
            if not start_map or d != 0:
                out[k] = max(0, d) if isinstance(d, int) else d
    return out


def _drafts_from_histogram(bda: dict) -> tuple[int, int]:
    """(draft_rows, drafts_accepted) summed from a ``blocks_drafts_accepted`` map ``{"k:a": count}``."""
    proposed = accepted = 0
    for key, count in bda.items():
        parts = str(key).split(":")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            k, a, n = int(parts[0]), int(parts[1]), int(count)
            proposed += k * n
            accepted += a * n
    return proposed, accepted


def delta_stats(start: dict | None, end: dict) -> dict:
    """Compute a run's draft / walk / block counters between ``start`` and ``end`` (or raw ``end`` if no start)."""
    form = detect_form(end)
    block_max = int(end.get("block_max") or 1)
    if "decode_passes" in end:
        decode_passes = _sub_int(end, start, "decode_passes")
    else:
        ec_end = end.get("engine_count") or {}
        ec_start = (start or {}).get("engine_count") or {}
        decode_passes = _sub_int(ec_end, ec_start, "decode")

    walk_end = end.get("walk")
    walk_start = start.get("walk") if isinstance(start, dict) else None
    walk = None
    if isinstance(walk_end, dict):
        walk = {}
        for k, v in walk_end.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                sv = walk_start.get(k, 0) if isinstance(walk_start, dict) else 0
                d = v - (sv if isinstance(sv, (int, float)) else 0)
                walk[k] = max(0, int(d)) if isinstance(v, int) else d

    blocks_by_rows = _sub_map(end.get("blocks_by_rows"), start.get("blocks_by_rows") if start else None)
    blocks_drafts_accepted = _sub_map(
        end.get("blocks_drafts_accepted"), start.get("blocks_drafts_accepted") if start else None
    )

    hist_proposed, hist_accepted = _drafts_from_histogram(blocks_drafts_accepted)
    if "draft_rows" in end:
        draft_rows = _sub_int(end, start, "draft_rows")
    elif walk is not None and "draft_rows" in walk:
        draft_rows = int(walk["draft_rows"])
    else:
        draft_rows = hist_proposed

    if "drafts_accepted" in end:
        drafts_accepted = _sub_int(end, start, "drafts_accepted")
    else:
        drafts_accepted = hist_accepted

    accept_rate = (drafts_accepted / draft_rows) if draft_rows > 0 else None
    out = {
        "form": form,
        "block_max": block_max,
        "decode_passes": decode_passes,
        "draft_rows": draft_rows,
        "drafts_accepted": drafts_accepted,
        "accept_rate": accept_rate,
        "blocks_by_rows": blocks_by_rows,
        "blocks_drafts_accepted": blocks_drafts_accepted,
        "walk": walk,
    }
    for key in ("walk_ahead", "walk_dropped"):
        if key in end:
            out[key] = _sub_int(end, start, key)
    return out


def format_line(summary: dict) -> str:
    """One concise log line describing the speculative / walk counters of a run."""
    form = summary["form"]
    bmax = summary["block_max"]
    if form == "plain":
        return f"form=plain block_max={bmax} decode_passes={summary['decode_passes']} (no drafts)"
    rate = f" ({summary['accept_rate'] * 100:.1f}%)" if summary["accept_rate"] is not None else ""
    parts = [
        f"form={form}",
        f"block_max={bmax}",
        f"draft_rows={summary['draft_rows']}",
        f"drafts_accepted={summary['drafts_accepted']}{rate}",
    ]
    walk = summary.get("walk")
    if isinstance(walk, dict):
        if form == "dfly2":
            keys = ("host", "host_draft", "device", "ahead", "section", "draft_rows", "mismatch", "fallback")
        else:
            keys = ("host", "device", "ahead", "mismatch", "fallback")
        items = [f"{k}={walk.get(k, 0)}" for k in keys if k in walk or k in ("host", "device", "mismatch", "fallback")]
        parts.append("walk(" + " ".join(items) + ")")
    return " ".join(parts)


_CONSOLE_FIELDS = (
    ("per_user", "Output Token Throughput Per User"),
    ("e2e", "E2E Output Token Throughput"),
    ("ttft_avg", "Time to First Token"),
    ("requests", "Request Count"),
)


def parse_console_metrics(path: Path) -> dict:
    """Read key summary figures (AIPerf's avg column) from ``profile_export_console.txt`` (empty dict when missing)."""
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text(errors="replace").splitlines():
        cols = [c.strip() for c in re.split(r"[|│]", line) if c.strip()]
        if len(cols) < 2:
            continue
        metric = cols[0]
        for key, label in _CONSOLE_FIELDS:
            if key not in out and (metric == label or metric.startswith(label + " (")):
                out[key] = cols[1]
    return out


def _load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    text = path.read_text().strip()
    return json.loads(text) if text else None


def run_row(run_dir: Path) -> dict:
    """Collect client throughput figures and server draft / walk stats for one AgentX run directory."""
    srv = run_dir / "server"
    start = _load_json(srv / "stats_at_start.json")
    end = _load_json(srv / "stats_at_end.json") or _load_json(srv / "stats_final.json")
    stats = delta_stats(start, end) if end is not None else None
    console = parse_console_metrics(run_dir / "agentx" / "profile_export_console.txt")
    return {"run": run_dir.name, "console": console, "stats": stats}


def format_table(run_dirs: list[Path]) -> str:
    """Markdown result table across one or more AgentX run directories (preview MTP, official DFly2, or plain)."""
    header = (
        "| run | form | block_max | per user (tok/s) | E2E (tok/s/user) | TTFT avg (ms) | requests | "
        "draft accept | walk (host / device / section / mismatch) |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for d in run_dirs:
        row = run_row(Path(d))
        c = row["console"]
        s = row["stats"]
        if s is None:
            form, bmax, acc, walk_cell = "-", "-", "-", "-"
        else:
            form, bmax = s["form"], str(s["block_max"])
            if s["form"] == "plain":
                acc = "-"
            elif s["accept_rate"] is not None:
                acc = f"{s['drafts_accepted']}/{s['draft_rows']} ({s['accept_rate'] * 100:.1f}%)"
            else:
                acc = f"{s['drafts_accepted']}/{s['draft_rows']}"
            w = s.get("walk")
            if isinstance(w, dict):
                sec = str(w["section"]) if "section" in w else "-"
                host = f"{w.get('host', 0)} ({w['host_draft']} draft)" if "host_draft" in w else str(w.get("host", 0))
                walk_cell = f"{host} / {w.get('device', 0)} / {sec} / {w.get('mismatch', 0)}"
            else:
                walk_cell = "-"
        lines.append(
            f"| `{row['run']}` | {form} | {bmax} | {c.get('per_user', '-')} | {c.get('e2e', '-')} | "
            f"{c.get('ttft_avg', '-')} | {c.get('requests', '-')} | {acc} | {walk_cell} |"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--line", nargs="+", metavar="JSON", help="<stats_end.json> [stats_start.json]")
    mode.add_argument("--json", nargs="+", metavar="JSON", help="<stats_end.json> [stats_start.json]")
    mode.add_argument("--table", nargs="+", metavar="RUN_DIR", help="AgentX run directories to tabulate")
    args = ap.parse_args(argv)
    if args.table:
        print(format_table([Path(p) for p in args.table]))
        return 0
    paths = args.line or args.json
    if len(paths) > 2:
        ap.error("expected <stats_end.json> [stats_start.json]")
    end = _load_json(Path(paths[0]))
    start = _load_json(Path(paths[1])) if len(paths) == 2 else None
    if end is None:
        print("no stats", file=sys.stderr)
        return 1
    summary = delta_stats(start, end)
    if args.json:
        print(json.dumps(summary, indent=1))
    else:
        print(format_line(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
