"""t1013: the per-seed rows of a group of pairs (full steps against the step cache), from the VBench logs, measure1013.py's
records and the clip records.

  <python> -I tt-project/t1013/rows1013.py <group> [--note]      group: a, t or b (this task's parts), or
                                                                 a932 / t932 (task 932's five pairs of the same test)
Prints one line per scored pair and the group's summary. --note prints the rows as one line for `ttp note`.
"""
import json
import re
import sys
from pathlib import Path
from statistics import mean, median, stdev

R = Path("/home/smarton/fasth3/data")
GROUPS = {  # out folder, vb folder, clip prefix, name of the cache arm, what it is
    "a": (R / "t1013/e2e/a", "vb", "fl2v", "default", "image jobs, first+last frame, still prompts"),
    "t": (R / "t1013/e2e/t", "vb", "t2v", "default", "text jobs, camera prompts"),
    "b": (R / "t1013/e2e/b", "vb", "i2v", "default", "image jobs, start frame, camera prompts"),
    "a932": (R / "t932/out/f243", "vb", "fl2v", "0.06276", "task 932's image pairs (first+last frame)"),
    "t932": (R / "t932/e2e/df9398148_f243", "vb", "t2v", "default", "task 932's text pairs (camera prompts)"),
}


def vb(folder, tag):
    f = folder / f"{tag}.log"
    if f.exists():
        for line in f.read_text(errors="replace").splitlines()[::-1]:
            if line.startswith("VB "):
                return json.loads(line[3:])
    return None


def rows(group):
    out, vbdir, mode, arm, _ = GROUPS[group]
    res = []
    for off in sorted(out.glob(f"{mode}_*_off.mp4"), key=lambda p: int(re.search(r"_s(\d+)_", p.name).group(1))):
        base = off.name[: -len("_off.mp4")]
        case, seed = re.fullmatch(rf"{mode}_(\w+)_s(\d+)", base).groups()
        row = {"group": group, "case": case, "seed": int(seed), "base": base}
        for name, tag in (("off", f"{base}_off"), ("on", f"{base}_{arm}")):
            v = vb(out / vbdir, tag)
            m = out / "m" / f"{tag}.json"
            g = out / f"gen_{tag}.json"
            row[name] = {"vb": v, "m": json.loads(m.read_text()) if m.exists() else None,
                         "gen": json.loads(g.read_text()) if g.exists() else None, "mp4": str(out / f"{tag}.mp4")}
        if row["off"]["vb"] and row["on"]["vb"]:
            res.append(row)
    return res


def val(row, arm, key):
    src = row[arm]["vb"] if key in (row[arm]["vb"] or {}) else (row[arm]["m"] or {})
    return src.get(key)


def delta(row, key):
    a, b = val(row, "off", key), val(row, "on", key)
    return None if a is None or b is None else (a, b, b - a, 100 * (b - a) / a if a else 0.0)


def line(row):
    out = [f"seed {row['seed']} {row['case']}:"]
    for key, name, fmt in (("imaging_quality", "imaging", ".4f"), ("sharp_mean", "sharpness", ".0f")):
        d = delta(row, key)
        if d:
            out.append(f"{name} {d[0]:{fmt}} -> {d[1]:{fmt}} ({d[2]:+{fmt}}, {d[3]:+.1f}%)")
    return " ".join(out)


def summary(rs, key="imaging_quality"):
    ds = [delta(r, key) for r in rs]
    ds = [d for d in ds if d]
    if not ds:
        return {}
    dv = [d[2] for d in ds]
    return {"n": len(ds), "mean_off": mean(d[0] for d in ds), "mean_on": mean(d[1] for d in ds), "mean_delta": mean(dv),
            "se": stdev(dv) / len(dv) ** 0.5 if len(dv) > 1 else None, "median_delta": median(dv), "worst": min(dv),
            "best": max(dv), "lower": sum(v < 0 for v in dv),
            "sd_off": stdev(d[0] for d in ds) if len(ds) > 1 else None}


if __name__ == "__main__":
    group = sys.argv[1]
    rs = rows(group)
    if "--note" in sys.argv:
        s = summary(rs)
        head = f"first rows, {GROUPS[group][4]} ({len(rs)} pairs scored; full steps -> step cache)"
        tail = f"so far: imaging mean {s['mean_delta']:+.4f}, lower on {s['lower']} of {s['n']}" if s else "no pair scored"
        print(f"{head}: " + "; ".join(line(r) for r in rs) + f"; {tail}")
    else:
        for r in rs:
            print(line(r))
        for key in ("imaging_quality", "sharp_mean", "subject_consistency", "background_consistency"):
            s = summary(rs, key)
            if s:
                print(key, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.items()}))
