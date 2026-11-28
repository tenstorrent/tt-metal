# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t960: the per-request table of a plan's results.jsonl, and its pass/fail cells. CPU only, reads only.

Run: python3 -I tt-project/t960/table960.py <results.jsonl> [<results.jsonl> ...]
Per request: render s, encode s (to the first forward), denoise s (the forwards), the other sections, the residue
(render minus encode, forwards and sections), programs added, traces added, frames, the least free L1 of any bank and
its change since the request before, and which forwards ran dense (d) or sparse (s).
"""
import json
import sys

FULL = {107: 4, 158: 6, 243: 10, 362: 15}


def low(x):
    return min(x) if isinstance(x, (list, tuple)) else x


def main(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    up = next((r for r in rows if r.get("phase") == "up"), {})
    print(f"== {path}\nup {up.get('up_s')} s, task {up.get('task')}, file {up.get('file')}, env {up.get('env')}, "
          f"free L1 {low(up.get('l1', {}).get('free'))}, programs {up.get('programs')}")
    print("  i tag    ph   fw  render  encode denoise  rest  resid  +prog +trace frames     freeL1   dL1 dense     note")
    prev, bad, shapes = low(up.get("l1", {}).get("free")), [], {}
    for r in rows:
        if r.get("phase") == "up":
            continue
        tag, ph = r["tag"], r["phase"]
        if "wall_s" not in r:
            print(f"{r['i']:3d} {tag:6s} {ph:4s} skipped: {r.get('skipped')}")
            bad.append(f"{tag}: skipped")
            continue
        den = sum(r["step_s"])
        sec = {k: v for k, v in r["sections_s"].items() if k != "denoising"}
        rest = sum(sec.values())
        # sections inside the encode (before the first forward) are not counted twice: the residue names what is left
        resid = r["wall_s"] - r["to_denoise_s"] - den - rest
        free = low(r["l1"]["free"])
        fo = r.get("frames_out")
        note = r.get("error", "")
        if r.get("audio_capture_before_s"):
            note += f" audio traces {r['audio_capture_before_s']} s before"
        print(f"{r['i']:3d} {tag:6s} {ph:4s} {r['forwards']:2d} {r['wall_s']:7.2f} {r['to_denoise_s']:7.2f} {den:7.2f} {rest:5.2f} {resid:6.2f} "
              f"{r['programs_added']:6d} {r['traces_added']:6d} {str(fo):11s} {free:9d} {free - prev if prev is not None else 0:5d} {r.get('dense', ''):9s} {note[:120]}")
        prev = free
        key = f"{FULL.get(r['frames'], r['frames'])}{r['kind'][0]}"
        shape = shapes.setdefault(key, {})
        if ph == "warm":
            shape["warm"] = r["wall_s"]
        else:
            shape[r["forwards"]] = r["wall_s"]
            shape["prog"] = shape.get("prog", 0) + r["programs_added"]
            shape["trace"] = shape.get("trace", 0) + r["traces_added"]
            shape["free"] = free
            shape[f"dense{r['forwards']}"] = r.get("dense")
            if r["programs_added"]:
                bad.append(f"{tag}: {r['programs_added']} programs added")
            if r["traces_added"]:
                bad.append(f"{tag}: {r['traces_added']} traces captured at request time")
            if not fo or fo[0] != r["frames"] or fo[1] != r["frames"]:
                bad.append(f"{tag}: frames {fo} of {r['frames']}")
        if "error" in r:
            bad.append(f"{tag}: {r['error'][:160]}")
    print("shape   warm s   4 steps s   8 steps s   +prog  +trace  free L1 after   forwards dense/sparse (4, 8)")
    for key, s in shapes.items():
        f = lambda v: f"{v:8.2f}" if isinstance(v, float) else "       -"
        print(f"{key:5s} {f(s.get('warm'))}    {f(s.get(4))}    {f(s.get(8))}   {s.get('prog', '-'):>5}   {s.get('trace', '-'):>5}  {s.get('free', '-'):>13}   {s.get('dense4', '-')} {s.get('dense8', '-')}")
    served = [r for r in rows if r.get("phase") == "seq" and "wall_s" in r]
    frees = [low(r["l1"]["free"]) for r in rows if "wall_s" in r]
    print(f"served {len(served)}; free L1 after the first gen {frees[0] if frees else None}, after the last warm gen "
          f"{next((low(r['l1']['free']) for r in reversed(rows) if r.get('phase') == 'warm' and 'wall_s' in r), None)}, "
          f"at the end {frees[-1] if frees else None}")
    print("cells: " + ("PASS" if not bad else "FAIL: " + "; ".join(bad)))


for p in sys.argv[1:]:
    main(p)
