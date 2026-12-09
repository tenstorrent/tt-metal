"""gate1661.py <root>/out <label> [<canvas>...]: the gain line of RULE-1661-<canvas>.txt, from the lane driver's records.

  e.g. python3 -I gate1661.py /home/smarton/fasth3/data/t1661/out fl1661a5            (both canvases)
       python3 -I gate1661.py /home/smarton/fasth3/data/t1661/out fl1661a5 c768x1344
Task 1633's gate1633.py with the arms read inside ONE label: per canvas and seed, B = the clip
[<label>-]ex4s-n243-f6-e-s<seed>-<canvas> (table pins) and BAL = the same with -b (balanced pins). gate1633.py took
two labels. Warm clips (warm_up_clip, w*) and any other token are left out; a clip's last record counts.
The line (RULE-1661): the mean of the three seeds' saving is 0.10 s or more AND no seed is slower than B. A pair
counts only with the same start noise, with class pins at the canvas's rows in BAL's pins_clip, and none in B's.
B's twin check (seed 44 against the served clip) is judge1661.py's: it needs the warm label.
Reads records only; no pictures. Exit 0: every canvas asked for passes; 1: not; 2: usage or no records.
"""
import json
import re
import statistics
import sys
from pathlib import Path

ROWS = {"c768x1344": 10336, "c1536x672": 9728}  # the rows whose matmuls run class pins in BAL (judge1661.py's)
SEEDS = (44, 42, 43)
LINE = 0.10


def class_rows(r):
    """the row counts whose matmuls ran class pins in this clip (pins_clip), else in its process (pins)"""
    p = r.get("pins_clip") or r.get("pins") or {}
    return sorted({int(k.rsplit("rows", 1)[1]) for k, v in p.items() if v.get("class_pin")})


def steady(r):
    """median seconds between two steps: a steady forward (gate1633.py's)"""
    st = r.get("step_t") or []
    return statistics.median(b - a for a, b in zip(st, st[1:])) if len(st) >= 2 else float("nan")


def denoise(r):
    m = r.get("marks") or {}
    return m.get("denoising:end", 0.0) - m.get("denoising:start", 0.0)


def row(name, r):
    return (
        f"    {name:<3} {r['clip']:<42} call {r['call_s']:6.2f} s, steady forward {1000 * steady(r):6.1f} ms, denoise "
        f"{denoise(r):6.2f} s, load1 {(r.get('host') or {}).get('load1', float('nan')):.2f}, job {r.get('job')}, "
        f"mode key {r.get('agmm_mode_env')}, class-pin rows {class_rows(r)}, noise {str(r.get('noise_sha256'))[:12]}"
    )


def main(root, label, canvases):
    p = Path(root) / label / "results.jsonl"
    if not p.exists():
        print(f"no {p}")
        return 2
    pat = re.compile(r"(?:%s-)?ex4s-n243-f6-e-s(\d+)-(c\d+x\d+)(-b)?" % re.escape(label))
    last = {}  # (canvas, seed, arm) -> the clip's last record
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        m = pat.fullmatch(str(r.get("clip", "")))
        if m and "call_s" in r and not r.get("warm_up_clip"):
            last[(m.group(2), int(m.group(1)), "BAL" if m.group(3) else "B")] = r
    rc = 0
    for cv in canvases or list(ROWS):
        print(f"GAIN {label} {cv}: B = table pins (plain token), BAL = balanced pins (-b); line: mean saved >= {LINE:.2f} s and no seed slower than B")
        saved, bs, xs = [], [], []
        for seed in SEEDS:
            b, x = last.get((cv, seed, "B")), last.get((cv, seed, "BAL"))
            if not b or not x:
                print(f"  seed {seed}: no pair ({'no B' if not b else ''}{' ' if not b and not x else ''}{'no BAL' if not x else ''})")
                continue
            print(row("B", b))
            print(row("BAL", x))
            notes = []
            if not b.get("noise_sha256") or b.get("noise_sha256") != x.get("noise_sha256"):
                notes.append("NOISE DIFFERS: not a row")
            if "bal" in x and not x["bal"] or b.get("bal"):
                notes.append("THE RECORDS' bal KEY DOES NOT FIT THE CLIP NAMES: not a row")
            if cv in ROWS and ROWS[cv] in class_rows(b):
                notes.append(f"B RAN CLASS PINS at {ROWS[cv]} rows: not a row")
            if cv in ROWS and ROWS[cv] not in class_rows(x):
                notes.append(f"BAL shows no class pins at {ROWS[cv]} rows: does not count")
            if cv not in ROWS:
                notes.append("no class-pin rows known for this canvas: not checked")
            g = b["call_s"] - x["call_s"]
            counts = not any("not a row" in n or "does not count" in n for n in notes)
            if counts:
                saved.append(g)
                bs.append(b["call_s"])
                xs.append(x["call_s"])
            same = "one job" if b.get("job") == x.get("job") else "TWO JOBS"
            print(
                f"  seed {seed}: B {b['call_s']:.2f} s, BAL {x['call_s']:.2f} s, saved {g:+.2f} s"
                f"{' (BAL SLOWER)' if g < 0 else ''}, steady forward {1000 * (steady(b) - steady(x)):+.1f} ms, {same}"
                f"{'; ' + '; '.join(notes) if notes else ''}"
            )
        if len(saved) < len(SEEDS):
            print(f"GATE {cv} open: {len(saved)} of {len(SEEDS)} pairs count")
            rc = 1
            continue
        mean, low = statistics.mean(saved), min(saved)
        ok = mean >= LINE and low >= 0
        print(
            f"GATE {cv} {'pass' if ok else 'miss'}: B {statistics.mean(bs):.3f} s, BAL {statistics.mean(xs):.3f} s, saved mean "
            f"{mean:+.3f} s (line: {LINE:.2f} s), the least a seed saved {low:+.3f} s (line: not under 0)"
        )
        rc = rc or (0 if ok else 1)
    return rc


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
