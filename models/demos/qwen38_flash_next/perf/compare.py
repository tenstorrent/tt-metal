# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end effect of each variant (e.g. one optimization task applied) relative to the baseline.

  python models/demos/qwen38_flash_next/perf/compare.py <baseline dir> <variant dir> [<variant dir> ...]

Each directory is a bench.py output (results.json). Configurations are matched on (input length, batch, trace).
For every metric the table gives the variant's median, its change relative to the baseline (positive = better)
and the verdict of the noise-floor rule (stats.compare): a change smaller than the larger repetition spread of the
two runs is "within noise". The accuracy column is the variant's worst logit PCC against the golden. Writes
compare.md and compare.json into the first variant directory's parent unless --out is given.
"""

import argparse
import json
from pathlib import Path

from models.demos.qwen38_flash_next.perf import stats

TABLE_METRICS = ("ttft_ms", "prefill_tok_s", "decode_ms_per_step", "decode_tok_s_per_user", "decode_tok_s_total")


def load(path):
    results = json.loads((Path(path) / "results.json").read_text())
    env_path = Path(path) / "env.json"
    env = json.loads(env_path.read_text()) if env_path.exists() else {}
    configs = {(c["isl"], c["batch"], c["trace"]): c for c in results["configs"] if c.get("status") == "ok"}
    commit = env.get("repos", {}).get("tt_metal", {}).get("describe")
    return {"label": results.get("label", Path(path).name), "commit": commit, "configs": configs, "results": results}


def compare_runs(baseline, variants):
    rows = []
    for key, base in sorted(baseline["configs"].items()):
        for v in variants:
            cand = v["configs"].get(key)
            if cand is None:
                continue
            row = {"isl": key[0], "batch": key[1], "trace": key[2], "variant": v["label"], "metrics": {}}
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
    lines += [f"- {v['label']}: {v['commit']}" for v in variants]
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
