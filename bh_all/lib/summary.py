# summary.py <OUT> <pr>...: OUT/SUMMARY.md from each PR's meta.txt, status.txt, llk.json, ttnn_<group>.json and
# bits.status. Every number is a plain mean of per-row (tt-llk) or per-config (ttnn) % changes, branch against main.
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
prs = sys.argv[2:]


def kv(path):
    d = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                d[k] = v
    return d


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def pct(x):
    return "n/a" if x is None else f"{x:+.1f}%"


def words(x, less="lower", more="higher"):
    if x is None:
        return "n/a"
    if abs(x) < 0.05:
        return "unchanged"
    return f"{abs(x):.1f}% {less if x < 0 else more}"


def dtype_breakdown(combos, kind):
    by = {}
    for c, kinds in combos.items():
        by.setdefault(c.split(":")[-1], []).extend(kinds.get(kind, []))
    by = {k: v for k, v in by.items() if v}
    return ", ".join(f"{k} {pct(mean(v))}" for k, v in by.items()) if len(by) > 1 else ""


lines = []
first = next((kv(out / p / "meta.txt") for p in prs if (out / p / "meta.txt").exists()), {})
arch = first.get("arch", "?")
dry = first.get("dry_short") == "1"
runs = first.get("runs_per_side", "?")
arch_word = "Blackhole" if arch == "blackhole" else arch.capitalize()
lines += ["# SFPU op-class ports: perf and bit-exactness, main vs branch", "",
          f"Arch: **{arch}**. Runs per side: {runs} (tt-llk and ttnn), alternating order. Host build: `{first.get('build_head', '?')}`. "
          f"Started {first.get('started', '?')} UTC." + (" **DRY RUN (DRY_SHORT=1): 1 run per side, 2 shapes; not for the PRs.**" if dry else ""), "",
          "Every mean below is a plain mean of per-row (tt-llk) or per-config (ttnn) % changes, branch against main; "
          "the row and config counts are in brackets. tt-llk compares the branch's first commit (main's kernel plus the new "
          "test cases) with its HEAD; ttnn compares main's device sources (the same first commit's tree) with the branch's, on "
          "one host build.", ""]
for pr in prs:
    d = out / pr
    meta, status = kv(d / "meta.txt"), kv(d / "status.txt")
    lines += [f"## #{meta.get('pr', '?')} {meta.get('name', pr)}", "",
              f"`{meta.get('branch', '?')}` at `{meta.get('head', '?')[:11]}`; commit 0 `{meta.get('c0', '?')[:11]}`; "
              f"main `{meta.get('main', '?')[:11]}`. Arch {meta.get('arch', '?')}, {meta.get('runs_per_side', '?')} run(s) per side"
              + (", DRY_SHORT" if meta.get("dry_short") == "1" else "") + f", started {meta.get('started', '?')} UTC."
              + (f" Note: {meta['note']}" if meta.get("note") else ""), ""]
    table = ["| Measure | Mean change | Rows / configs |", "|---|---|---|"]
    paste = []
    llk = json.loads((d / "llk.json").read_text()) if (d / "llk.json").exists() else None
    if llk and llk.get("tile_loop_rows"):
        n = llk["tile_loop_rows"]
        extra = ""
        if len(llk.get("by_op", {})) > 1:
            extra = "; per op: " + ", ".join(f"{k} {pct(v['math_pct_mean'])}" for k, v in llk["by_op"].items())
        if len(llk.get("by_format", {})) > 1:
            extra += "; per format: " + ", ".join(f"{k} {pct(v['math_pct_mean'])}" for k, v in llk["by_format"].items())
        table += [f"| tt-llk math-only cycles per tile (`MATH_ISOLATE`, TILE_LOOP) | **{pct(llk['math_pct_mean'])}** | {n} rows{extra} |",
                  f"| tt-llk end-to-end cycles per tile (`L1_TO_L1`, TILE_LOOP) | {pct(llk['l1_pct_mean'])} | {n} rows |",
                  f"| tt-llk init, math only | {llk['init_math_delta_mean']:+.1f} cycles ({pct(llk['init_math_pct_mean'])}) | {llk['init_rows']} INIT rows |"]
        paste.append(f"{words(llk['math_pct_mean'], 'fewer', 'more')} math cycles per tile (mean of {n} tt-llk TILE_LOOP rows)")
    else:
        table.append(f"| tt-llk perf | {status.get('llk', 'not run')} | |")
    for g in [x for x in meta.get("groups", "").split(",") if x]:
        label = meta.get(f"label_{g}", g)
        f = d / f"ttnn_{g}.json"
        if not f.exists():
            table.append(f"| ttnn {label} | {status.get('ttnn_' + g, 'not run')} | |")
            continue
        j = json.loads(f.read_text())
        combos = j["combos"]
        parts = []
        for kind, where in (("sharded", "L1-sharded"), ("interleaved", "interleaved"), ("other", "its test shapes")):
            xs = [x for c in combos.values() for x in c.get(kind, [])]
            if not xs:
                continue
            bd = dtype_breakdown(combos, kind)
            table.append(f"| {label}: kernel time, {where} | **{pct(mean(xs))}** | {len(xs)} config{'s' if len(xs) != 1 else ''}{'; ' + bd if bd else ''} |")
            parts.append((kind, where, mean(xs), len(xs)))
        if parts:
            txt = []
            for i, (k, w, m, n) in enumerate(parts):
                if k == "other":
                    txt.append(f"{words(m)} at {w} ({n})")
                elif i == 0:
                    txt.append(f"{words(m)} on {w} tensors (mean of {n} configs)")
                else:
                    txt.append(f"{words(m)} on {w} ones ({n})")
            paste.append(f"{label}: kernel time " + " and ".join(txt))
    bits = (d / "bits.status").read_text().strip() if (d / "bits.status").exists() else status.get("bits", "not run")
    table.append(f"| Bit-exactness against main | {bits} | see bits.txt |")
    if bits == "BIT-EXACT":
        paste.append("bit-identical to main")
    elif bits not in ("skipped", "not run"):
        paste.append(f"bit-exactness: {bits}")
    lines += table + [""]
    pdry = meta.get("dry_short") == "1"
    pword = "Blackhole" if meta.get("arch") == "blackhole" else meta.get("arch", "?").capitalize()
    lines += ["Paste line:", "", f"> {pword}{' (dry run)' if pdry else ''}: " + "; ".join(paste) + ".", ""]
    lines += ["Stages: " + ", ".join(f"{k} {v}" for k, v in status.items()), "",
              f"Details: `{pr}/llk_perf.md`, `{pr}/ttnn_perf.md`, `{pr}/bits.txt`.", ""]
(out / "SUMMARY.md").write_text("\n".join(lines))
print("\n".join(lines))
