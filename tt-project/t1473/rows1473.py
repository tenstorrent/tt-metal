"""Task 1473: rows of the author's Flash timing table from his own jsonl and the plugin's side records.

  python -I rows1473.py <data folder> <folder for the rows>
Writes ROWS-author.md, NOTE-1.txt (10 s cells), NOTE-2.txt (sparse arm), NOTE-3.txt (dense arm), MESSAGE.txt.
Standard library only; it reads no weights.
"""

import json
import statistics
import sys
from pathlib import Path

R = Path(sys.argv[1])
OUT = Path(sys.argv[2])
HIS = {  # (use case, clip seconds): (sparse, dense) seconds per clip, his table, 6 forwards
    (1, 5): (4.54, 5.80),
    (1, 10): (10.44, 13.54),
    (1, 15): (21.14, 24.58),
    (2, 5): (5.58, 7.06),
    (2, 10): (11.40, 14.20),
    (2, 15): (21.33, 25.17),
    (3, 5): (6.27, 8.09),
    (3, 10): (12.87, 15.22),
    (3, 15): (21.57, 27.77),
}
UC = {1: "from text", 2: "first keyframe", 3: "first + last keyframe"}
CELL = {1: "t2v", 2: "fl1", 3: "fl2"}
ARMS = ("sparse", "dense")
LINK = "https://github.com/tenstorrent/tt-metal/commit/4bf18ea1f153"
UNKNOWN = "His box, clock and host load are not known."
NEAR = 0.10


def read(path):
    out = []
    try:
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def split(rec, ev):
    s = rec["stages"]
    row = {
        "run": s.get("run", 0.0),
        "text": s.get("encoder", 0.0),
        "picture": s.get("vae_encode", 0.0),
        "denoise": s.get("denoising", 0.0),
        "decode": s.get("vae", 0.0),
        "audio": s.get("audio", 0.0),
        "seq": rec.get("seq"),
        "misses": None,
        "load": None,
        "soft": False,
    }
    row["rest"] = row["run"] - sum(row[k] for k in ("text", "picture", "denoise", "decode", "audio"))
    if ev:
        row["misses"] = sum(int(v) for v in (ev.get("misses") or {}).values())
        row["soft"] = bool(ev.get("soft"))
        row["load"] = (ev.get("load_before") or [None])[0]
        start = end = None
        steps = []
        for t, kind, name, _ in ev.get("events", []):
            if kind == "SectionStart" and name == "denoising":
                start = t
            elif kind == "SectionEnd" and name == "denoising":
                end = t
            elif kind == "DenoiseStep":
                steps.append(t)
        if start is not None and end is not None and steps:
            diffs = [b - a for a, b in zip(steps, steps[1:])]
            per = statistics.mean(diffs) if diffs else steps[0] - start
            row |= {
                "forwards": len(steps),
                "per": per,
                "setup": steps[0] - start - per,
                "post": end - steps[-1],
                "denoise_residue": row["denoise"] - (end - start),
            }
    return row


def arm_cells(arm):
    recs = read(R / "out" / arm / "bench" / "fl2va.jsonl")
    events = {}
    for ev in read(R / "out" / arm / "side" / "events.jsonl"):
        events[ev.get("what")] = ev
    cells = {}
    for rec in recs:
        key = (rec["use_case"], rec["duration"])
        ev = events.get(f"UC{rec['use_case']} {rec['duration']}s run {rec['run']}")
        cells.setdefault(key, []).append(split(rec, ev))
    return cells


def summary(rows):
    runs = [r["run"] for r in rows]
    med = statistics.median(runs)
    mid = min(rows, key=lambda r: abs(r["run"] - med))
    return {"n": len(rows), "median": med, "min": min(runs), "max": max(runs), "mid": mid}


def f2(x):
    return "-" if x is None else f"{x:.2f}"


def split_text(mid, short=False):
    if "per" not in mid:
        parts = [f"denoise {mid['denoise']:.2f}"]
    else:
        parts = [f"{mid['forwards']} x {mid['per']:.2f}", f"set-up {mid['setup']:.2f}", f"post {mid['post']:.2f}"]
    parts += [f"text {mid['text']:.2f}", f"picture {mid['picture']:.2f}", f"decode {mid['decode']:.2f}"]
    parts += [f"audio {mid['audio']:.2f}", f"rest {mid['rest']:.2f}"]
    if short:
        parts = [p for p in parts if not p.endswith(" 0.00")]
    return " + ".join(parts)


def loads(arm):
    side = R / "out" / arm / "side"
    values = [float(u["load"].split()[0]) for u in read(side / "uptime.jsonl") if u.get("load")]
    jobs = sorted({u.get("job") for u in read(side / "uptime.jsonl") if u.get("job")})
    return (f"{min(values):.0f}-{max(values):.0f}" if values else "not read"), jobs


def box(arm):
    lines = set()
    for p in sorted((R / "out" / arm / "side").glob("box.*.txt")):
        try:
            for line in p.read_text().splitlines():
                tail = line.split("|")[-1].strip()
                if tail:
                    lines.add(tail[:160])
        except OSError:
            pass
    fw = sorted({l for l in lines if "irmware" in l})
    clock = sorted({l for l in lines if "irmware" not in l})
    return fw, clock


def build(arm):
    recs = [r for r in read(R / "out" / arm / "side" / "prep.jsonl") if r.get("kind") == "create_pipeline"]
    return recs[-1] if recs else {}


def note_line(arm, key, s):
    his = HIS[key][ARMS.index(arm)]
    d = s["median"] - his
    text = f"{UC[key[0]]} {key[1]} s: {s['median']:.2f} ({s['min']:.2f}-{s['max']:.2f}, n={s['n']}) | his {his:.2f} | {d:+.2f} (x{s['median'] / his:.2f})"
    text += f" | {split_text(s['mid'], short=True)}"
    if key == (3, 10):
        text += f" | to 8.0 s: {s['median'] - 8.0:+.2f}"
    if s["mid"].get("misses"):
        text += f" | compiled {s['mid']['misses']} programs in the timed run"
    return text


def note(title, arm, keys, cells, path):
    load, jobs = loads(arm)
    fw, clock = box(arm)
    head = f"ROWS flash timings author {title}, blx04, task #1473. His branch ({LINK}), his bench test and pytest id, "
    head += (
        "sparse (his sparse setting at 0.9 added: his committed test passes none)" if arm == "sparse" else "dense (the test as committed)"
    )
    head += ", built without his build-time warm-up. Seconds per clip: ours median (min-max, n) | his | difference | split of the median run:"
    lines = [note_line(arm, k, summary(cells[k])) for k in keys if k in cells]
    missing = [f"{CELL[k[0]]}-{k[1]}" for k in keys if k not in cells]
    tail = f"Host load at job starts and ends {load}; jobs {', '.join(jobs) or 'none'}. "
    tail += ("Firmware " + fw[0].split()[-1] if fw else "Firmware line not found") + "; "
    tail += "the test prints no clock. " if not clock else f"clock lines: {clock[0][:80]}. "
    if missing:
        tail += f"Not measured yet: {', '.join(missing)}. "
    tail += f"{UNKNOWN} Rows: {OUT}/ROWS-author.md"
    text = "\n".join([head, *lines, tail])
    while len(text) >= 1100 and any(" | " in l for l in lines):  # too long: drop the splits, last row first
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].count(" | ") >= 3:
                parts = lines[i].split(" | ")
                lines[i] = " | ".join(parts[:3] + [p for p in parts[4:]])
                break
        else:
            break
        text = "\n".join([head, *lines, tail])
    path.write_text(text[:1099] + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells = {arm: arm_cells(arm) for arm in ARMS}
    md = ["# HyperFlow Flash timings: the author's branch and bench test on blx04 (task #1473)", ""]
    md += [
        f"Branch pshah/hyperflow-flash at {LINK}, his test file unedited under his pytest id (test_flash_bench, 4x8), 1344x768, 6 forwards.",
        "Sparse arm: his sparse-attention setting (sparsity 0.9, assumed from his other tests) is added at the constructor;",
        "his committed bench test passes none, so as committed it runs dense. Both arms are built without his build-time",
        "warm-up (it does not fit a 600 s job); each cell gets his own quiet warm call before its timed runs.",
        "His pictures and prompts are not on our box: the ex4 prompt and pictures stand in for every cell.",
        f"{UNKNOWN}",
        "",
    ]
    verdicts = {}
    for arm in ARMS:
        load, jobs = loads(arm)
        fw, clock = box(arm)
        b = build(arm)
        md += [f"## {arm} arm", ""]
        md += [f"Jobs {', '.join(jobs) or 'none yet'}; host load (1 min) at job starts and ends {load}."]
        md += ["Firmware: " + ("; ".join(fw) if fw else "no line found") + ". Clock: " + ("; ".join(clock) if clock else "the test prints no clock") + "."]
        if b:
            md += [f"Pipeline as built: {json.dumps({k: v for k, v in b.items() if k not in ('t', 'job', 'arm', 'kind')})}"]
        md += ["", "| cell | n | ours, median (min-max) | his | difference | ratio | our denoise stage | load | compiled in timed runs |", "|---|---|---|---|---|---|---|---|---|"]
        detail = []
        for key in sorted(HIS, key=lambda k: (k[1] != 10, k[1], k[0])):
            his = HIS[key][ARMS.index(arm)]
            name = f"{CELL[key[0]]}-{key[1]} ({UC[key[0]]}, {key[1]} s)"
            if key not in cells[arm]:
                md += [f"| {name} | 0 | not measured | {his:.2f} | | | | | |"]
                continue
            s = summary(cells[arm][key])
            mid = s["mid"]
            ratio = s["median"] / his
            verdicts[(arm, key)] = (s, his, ratio)
            misses = [r["misses"] for r in cells[arm][key]]
            md += [
                f"| {name} | {s['n']} | {s['median']:.2f} ({s['min']:.2f}-{s['max']:.2f}) | {his:.2f} | {s['median'] - his:+.2f} | x{ratio:.2f} | "
                f"{mid['denoise']:.2f} | {f2(mid['load'])} | {misses}{' (soft: his assert not raised)' if mid['soft'] else ''} |"
            ]
            total = sum(mid.get(k, 0.0) for k in ("text", "picture", "decode", "audio", "rest")) + mid["denoise"]
            line = f"- {name}: {split_text(mid)} = {total:.2f} s (the call: {mid['run']:.2f}; rest is the time in the call outside his five stages"
            if "per" in mid:
                line += f"; forwards from the step events, against his denoise stage {mid['denoise']:.2f}: {mid['denoise_residue']:+.3f}"
            line += f"). Tokens {mid['seq']}. Against his {his:.2f}: {s['median'] - his:+.2f} s."
            if key == (3, 10):
                line += f" Against 8.0 s on the device: {s['median'] - 8.0:+.2f} s."
            detail.append(line)
        md += ["", "Split of the median run of each cell (seconds):", "", *detail, ""]
    (OUT / "ROWS-author.md").write_text("\n".join(md) + "\n")

    ten = [(1, 10), (2, 10), (3, 10)]
    every = sorted(HIS, key=lambda k: (k[1], k[0]))
    first_arm = "sparse" if any(k in cells["sparse"] for k in ten) or not cells["dense"] else "dense"
    note("1/3, the 10 s cells", first_arm, ten, cells[first_arm], OUT / "NOTE-1.txt")
    note("2/3, sparse arm", "sparse", every, cells["sparse"], OUT / "NOTE-2.txt")
    note("3/3, dense arm", "dense", every, cells["dense"], OUT / "NOTE-3.txt")

    near = sum(1 for (_, _), (_, _, ratio) in verdicts.items() if abs(ratio - 1) <= NEAR)
    msg = [
        f"Flash timings with the author's own branch and bench test on blx04 (task #1473): {near} of {len(verdicts)} measured cells "
        f"are within {NEAR:.0%} of his table ({2 * len(HIS) - len(verdicts)} of 18 not measured yet).",
        "Seconds per clip, ours (median of the timed runs) against his; sparse first, dense in brackets:",
    ]
    for key in every:
        parts = []
        for arm in ARMS:
            his = HIS[key][ARMS.index(arm)]
            v = verdicts.get((arm, key))
            parts.append(f"{v[0]['median']:.2f} vs {his:.2f}, x{v[2]:.2f}" if v else f"not measured vs {his:.2f}")
        msg.append(f"- {key[1]} s {UC[key[0]]}: {parts[0]} ({parts[1]})")
    for arm in ARMS:
        v = verdicts.get((arm, (3, 10)))
        if v:
            msg.append(f"Where the time goes, 10 s first + last, {arm}: {split_text(v[0]['mid'], short=True)} = {v[0]['mid']['run']:.2f} s; against 8.0 s: {v[0]['median'] - 8.0:+.2f} s.")
    msg += [
        "Differences from his run: his committed bench test passes no sparse setting, so as committed it runs dense; our sparse arm adds his "
        "sparse setting at 0.9 (assumed from his other tests). We skip his build-time warm-up (it does not fit a 600 s job) and keep his "
        "warm call per cell. His pictures and prompts are not on our box, ours stand in. "
        f"{UNKNOWN} Our host load at job starts and ends: sparse {loads('sparse')[0]}, dense {loads('dense')[0]}.",
        f"Rows and splits: {OUT}/ROWS-author.md",
    ]
    (OUT / "MESSAGE.txt").write_text("\n".join(msg) + "\n")
    print(f"rows: {sum(len(c) for c in cells.values())} cells with runs ({len(cells['sparse'])} sparse, {len(cells['dense'])} dense); {near} of {len(verdicts)} within {NEAR:.0%}")


main()
