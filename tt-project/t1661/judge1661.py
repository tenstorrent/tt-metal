"""t1661: the proof rows of the warm-up change and the seconds rows of the pins pairs, from the lane driver's records.

Usage: python3 -I judge1661.py <root>/out <warm label> <pins label>
  e.g. judge1661.py /home/smarton/fasth3/data/t1661/out fl1661w5 fl1661a5
Proof: each clip's hash beside PROOF-land2.txt's, and the set-up and forward seconds of a first request beside its -r2.
Pins: per canvas and seed, B (the tree's gate) beside BAL (-b) from the same noise, the 1-minute host load on each row,
B's twin check and BAL's own pins. Per seed lines only; the mean is printed last and decides nothing alone.
"""
import json
import re
import statistics
import sys
from pathlib import Path

WANT = {"c1536x672": "342f5af56f2cd30f", "": "1130b80fcce284ad", "text": "c126f1c4565da800"}
ROWS = {"c768x1344": 10336, "c1536x672": 9728}


def recs(root, label):
    p = Path(root) / label / "results.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def split(r):
    st, m = r.get("step_t") or [], r.get("marks") or {}
    if len(st) < 2:
        return None, None
    fw = statistics.median(b - a for a, b in zip(st, st[1:]))
    return round(st[0] - m.get("denoising:start", st[0]) - fw, 2), round(fw, 3)


def canvas(clip):
    m = re.search(r"-(c\d+x\d+)", clip)
    return m.group(1) if m else ("text" if "-t-s" in clip else "")


def class_rows(r):
    """The row counts whose matmuls ran class pins in this clip (pins_clip), else in its process (pins)."""
    p = r.get("pins_clip") or r.get("pins") or {}
    return sorted({int(k.rsplit("rows", 1)[1]) for k, v in p.items() if v.get("class_pin")})


def line(r):
    su, fw = split(r)
    return (
        f"{r['clip']:<46} {r['frames_sha256'][:16]} call {r['call_s']:6.2f} set-up {su} fw {fw} rung {r.get('bucket')} "
        f"load1 {r['host']['load1']:.2f} first {int(r.get('first_clip_of_process', 0))} class-pin rows {class_rows(r)}"
    )


def main(root, warm, pins):
    w = recs(root, warm)
    print(f"PROOF {warm}: {len(w)} clips")
    for r in w:
        want = WANT.get(canvas(r["clip"]))
        ok = "" if want is None else ("  hash ok" if r["frames_sha256"].startswith(want) else f"  HASH MISS want {want}")
        print(" ", line(r), ok)
    twin = {canvas(r["clip"]): r["frames_sha256"] for r in w if "-r2" not in r["clip"]}
    a = recs(root, pins)
    print(f"PINS {pins}: {len(a)} clips; noise equal per seed is checked per row")
    for cv in ROWS:
        rs = [r for r in a if canvas(r["clip"]) == cv]
        for r in rs:
            if r.get("warm_up_clip"):
                print("  untimed", line(r))
        gains = []
        for seed in (44, 42, 43):
            b = [r for r in rs if r["seed"] == seed and not r.get("bal") and not r.get("warm_up_clip")]
            x = [r for r in rs if r["seed"] == seed and r.get("bal") and not r.get("warm_up_clip")]
            if not b or not x:
                print(f"  {cv} seed {seed}: no pair yet")
                continue
            b, x = b[-1], x[-1]
            print(" ", line(b))
            print(" ", line(x))
            notes = []
            if b["noise_sha256"] != x["noise_sha256"]:
                notes.append("NOISE DIFFERS: not a row")
            if seed == 44 and twin.get(cv):
                notes.append("B twin ok" if b["frames_sha256"] == twin[cv] else "B TWIN MISS: B is not as served")
            if ROWS[cv] in class_rows(b):
                notes.append("B RAN CLASS PINS")
            if ROWS[cv] not in class_rows(x):
                notes.append(f"BAL shows no class pins at {ROWS[cv]} rows: does not count")
            g = b["call_s"] - x["call_s"]
            gains.append(g)
            print(f"  {cv} seed {seed}: B {b['call_s']:.2f} s, BAL {x['call_s']:.2f} s, gain {g:+.2f} s; {'; '.join(notes)}")
        if gains:
            print(f"  {cv}: mean gain {statistics.mean(gains):+.2f} s over {len(gains)} seeds (line: >= 0.10 and no seed slower)")


if __name__ == "__main__":
    main(*sys.argv[1:4])
