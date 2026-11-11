# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end effect of each variant (e.g. one optimization task applied) relative to the baseline.

  python models/demos/qwen38_flash_next/perf/compare.py <baseline dir> <variant dir> [<variant dir> ...]

Each directory is a bench.py output (results.json). Configurations are matched on (input length, batch, trace).
For every metric the table gives the variant's median, its change relative to the baseline (positive = better)
and the verdict of the noise-floor rule (stats.compare): a change smaller than the larger repetition spread of the
two runs is "within noise". The accuracy column is the variant's worst logit PCC against the golden. Switches of the
active configuration (tt/run_config.py, stored by bench.py) that differ from the baseline's are listed per variant, so
a speedup can be traced to the switches that produced it; a run without a stored configuration says so. The tt-metal
revision of every run (env.json; '+dirty' with uncommitted changes) is listed, and each variant is described by what
differs from the baseline: code, switches, both (flagged: its change cannot be put on the switches alone) or nothing.
The bench does not use vllm-tt-plugin or tt-inference-server, so their revisions are left out here (the server's
active-configuration line carries them for serving runs). Writes
compare.md and compare.json into the first variant directory's parent unless --out is given.
"""

import argparse
import json
from pathlib import Path

from models.demos.qwen38_flash_next.perf import stats
from models.demos.qwen38_flash_next.tt.run_config import REVISION_KEYS

TABLE_METRICS = ("ttft_ms", "prefill_tok_s", "decode_ms_per_step", "decode_tok_s_per_user", "decode_tok_s_total")


def load(path):
    results = json.loads((Path(path) / "results.json").read_text())
    env_path = Path(path) / "env.json"
    env = json.loads(env_path.read_text()) if env_path.exists() else {}
    configs = {(c["isl"], c["batch"], c["trace"]): c for c in results["configs"] if c.get("status") == "ok"}
    commit = env.get("repos", {}).get("tt_metal", {}).get("describe")
    return {
        "label": results.get("label", Path(path).name),
        "commit": commit,
        "revision": revision(env, configs),
        "configs": configs,
        "results": results,
    }


def revision(env, configs):
    """The tt-metal commit of a run ('+dirty' with uncommitted changes, None when unknown): env.json's, else the one
    of its stored active configuration."""
    info = env.get("repos", {}).get("tt_metal") or {}
    commit = info.get("commit")
    if commit:
        return commit[:10] + ("+dirty" if info.get("dirty_files") else "")
    stored = {c.get("active_config", {}).get("tt_metal") for c in configs.values()} - {None}
    return stored.pop() if len(stored) == 1 else None


def code_diff(base, cand):
    """(baseline, variant) tt-metal revisions when they differ or either is unknown, else None."""
    b, c = base["revision"], cand["revision"]
    return None if b is not None and b == c else (b, c)


def what_differs(base, variant, rows):
    """One line on what differs between a variant and the baseline: code, switches, both or nothing."""
    code = code_diff(base, variant)
    diffs = [r.get("config_diff") for r in rows if r["variant"] == variant["label"] and "config_diff" in r]
    switches = {}
    for d in diffs:
        switches.update(d or {})
    unknown = any(d is None for d in diffs)
    parts = []
    if code:
        parts.append(f"tt-metal code ({code[0] or 'unknown'} -> {code[1] or 'unknown'})")
    if switches:
        parts.append("switches (" + ", ".join(f"{k} {b} -> {c}" for k, (b, c) in sorted(switches.items())) + ")")
    elif unknown:
        parts.append("switches unknown (a run from before run_config)")
    if not parts:
        return f"- {variant['label']}: same code and switches (a repeat: the change is run-to-run noise)"
    line = f"- {variant['label']}: " + " and ".join(parts)
    if code and switches:
        line += ".\n  **The change mixes both and cannot be put on the switches alone.**"
    return line


def config_diff(base, cand):
    """The active-configuration switches that differ between two results (the tt-metal commit aside), or None when
    either result has no stored configuration (a run from before tt/run_config.py)."""
    b, c = base.get("active_config"), cand.get("active_config")
    if b is None or c is None:
        return None
    return {k: (b.get(k), c.get(k)) for k in sorted(set(b) | set(c)) if k not in REVISION_KEYS and b.get(k) != c.get(k)}


def compare_runs(baseline, variants):
    rows = []
    for key, base in sorted(baseline["configs"].items()):
        for v in variants:
            cand = v["configs"].get(key)
            if cand is None:
                continue
            row = {"isl": key[0], "batch": key[1], "trace": key[2], "variant": v["label"], "metrics": {}}
            row["config_diff"] = config_diff(base, cand)
            row["code_diff"] = code_diff(baseline, v)
            # Runs of different stacks or output lengths measure different things: no verdict for them.
            differs = [f"{k} {base.get(k)} vs {cand.get(k)}" for k in ("n_layers", "osl") if base.get(k) != cand.get(k)]
            if differs:
                row["not_comparable"] = ", ".join(differs)
                rows.append(row)
                continue
            for m in TABLE_METRICS:
                b, c = base["metrics"].get(m), cand["metrics"].get(m)
                row["metrics"][m] = {"baseline": b and b["median"], "variant": c and c["median"]}
                row["metrics"][m].update(stats.compare(m, b, c) or {})
            acc = cand.get("accuracy") or {}
            row["min_pcc"] = acc.get("min_pcc")
            row["accuracy_passed"] = acc.get("passed")
            rows.append(row)
    return rows


def markdown(baseline, variants, rows):
    lines = [f"Baseline: **{baseline['label']}** ({baseline['commit']})", ""]
    lines += ["| run | tt_metal |", "|---|---|"]
    lines += [f"| {run['label']} | {run['revision'] or 'unknown'} |" for run in (baseline, *variants)]
    lines += ["", "What differs from the baseline:", ""]
    lines += [what_differs(baseline, v, rows) for v in variants]
    lines += ["", "Change relative to the baseline median, positive = better; `~` = within the noise floor.", ""]
    head = "| input | batch | variant | " + " | ".join(TABLE_METRICS) + " | min PCC |"
    lines += [head, "|" + "--:|" * 2 + "---|" + "--:|" * (len(TABLE_METRICS) + 1)]
    for r in rows:
        if r.get("not_comparable"):
            lines.append(f"| {r['isl']} | {r['batch']} | {r['variant']} | not comparable: {r['not_comparable']} |")
            continue
        cells = []
        for m in TABLE_METRICS:
            x = r["metrics"][m]
            if x.get("variant") is None or "delta_pct" not in x:
                cells.append("-")
                continue
            if x["noise_floor_pct"] is None:
                cells.append(f"{x['variant']:.1f} ({x['delta_pct']:+.1f}%, no noise floor)")
                continue
            mark = "~" if x["verdict"] == "within noise" else ""
            cells.append(f"{x['variant']:.1f} ({mark}{x['delta_pct']:+.1f}%, ±{x['noise_floor_pct']:.1f})")
        pcc = "-" if r["min_pcc"] is None else f"{r['min_pcc']:.4f}" + ("" if r["accuracy_passed"] else " FAIL")
        lines.append(f"| {r['isl']} | {r['batch']} | {r['variant']} | " + " | ".join(cells) + f" | {pcc} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("baseline", type=Path)
    p.add_argument("variants", type=Path, nargs="+")
    p.add_argument("--out", type=Path, help="output directory (default: the parent of the first variant)")
    a = p.parse_args(argv)
    baseline = load(a.baseline)
    variants = [load(v) for v in a.variants]
    rows = compare_runs(baseline, variants)
    out = a.out or a.variants[0].parent
    out.mkdir(parents=True, exist_ok=True)
    md = markdown(baseline, variants, rows)
    (out / "compare.md").write_text(md)
    (out / "compare.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(md)


if __name__ == "__main__":
    main()
