#!/usr/bin/env python3
"""Task #1356: the rows of RULE-INPUT.txt (parts 1 and 3) from the job's clips, read with task 1324's own functions.

  measure1356.py post  <out dir> [<arm>,<arm>]   exports, frames 0-16 kept, one rows file a clip (the one-pass dumps are removed)
  measure1356.py table             the table and the rule's lines, printed and written to input/table.txt
  measure1356.py first             the paragraph of the FIRST: note (exit 1 while arm N has no row)

Run with python -I. Everything is written under /home/smarton/fasth3/private/head-dip-rate/input: task 1324's own
rows, clips and table are read, never written.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

X = Path(os.environ.get("T1356_X") or "/home/smarton/fasth3/private/head-dip-rate/input")  # T1356_X: a test folder
os.environ["T1324_X"] = str(X)  # measure1324 writes its exports under X
sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1324")
import measure1324 as m  # noqa: E402
import pose1324 as pz  # noqa: E402

DATA = "/home/smarton/fasth3/data/t1356/"
CONTROL = Path("/home/smarton/fasth3/data/t1324/out/v1t")  # task 1324's S-E records
CROWS = Path("/home/smarton/fasth3/private/head-dip-rate/rows")  # and their rows
NAME = re.compile(r"^v1t-ex4s-10-f8-(sn|sh|2e|2n|2h)-s(\d+)$")
ARMS = {"sn": "N: 8 at 896x512, start picture as encoded", "sh": "H: 8 at 896x512, first latent held",
        "2e": "two-pass 8+3 as served", "2n": "two-pass 8+3, switch N on", "2h": "two-pass 8+3, first latent held"}  # fmt: skip
SEEDS = list(range(42, 52))
KEEP = 17  # frames 0..16: part 3 reads D16 and the pose jump over frames 8..16


def planes(raw, w, h):
    a = np.frombuffer(raw, np.uint8).reshape(-1, h * 3 // 2, w)[:KEEP, :h].astype(np.float32)
    assert len(a) == KEEP, len(a)
    if (w, h) == (m.W, m.H):
        return list(a)
    return [np.asarray(Image.fromarray(f, "F").resize((m.W, m.H), Image.BICUBIC), np.float32) for f in a]


def d16(frames):
    """largest dy (down) of the head window over frames 1..16, 24 px search: RULE-RATE's D on a longer span."""
    x0, y0, w, h = m.HEAD
    a0 = frames[0][y0 : y0 + h, x0 : x0 + w]
    dy = {t: m.search(a0, frames[t])[24][1] for t in range(9, KEEP)}
    return dy


def pose(frames, base):
    """pose1324's X and Q over frames base..base+8 (lossless frames at 1344x768)."""
    fr = [pz.blocks(f) for f in frames]
    far = [pz.dist(fr[base], fr[base + k]) for k in range(9)]
    det = [(far[k] + pz.dist(fr[base + k], fr[base + 8]) - far[8]) / 2 for k in range(1, 6)]
    x = max(det)
    q = x / far[8] if far[8] > 0 else float("inf")
    return {"X": round(x, 2), "Q": round(q, 3), "at": base + 1 + det.index(x), "d": round(far[8], 2),
            "jump": bool(q >= pz.LINE_Q and x >= pz.LINE_X)}  # fmt: skip


def same_noise(rec, seed):
    """the clip's start noise against task 1324's S-E clip of the same seed (one-pass arms)."""
    p = CONTROL / f"v1t-ex4s-10-f8-se-s{seed}.json"
    if not p.exists():
        return None
    c = json.loads(p.read_text())
    return bool(rec.get("noise_sha256") == c.get("noise_sha256")
                and (rec.get("small_noise") or {}).get("video_sha256") == (c.get("small_noise") or {}).get("video_sha256"))  # fmt: skip


def do_post(src, arms=None):
    src = Path(src)
    (X / "rows").mkdir(parents=True, exist_ok=True)
    for p in sorted(src.glob("v1t-*.json")):
        if arms and not any(f"-f8-{a}-" in p.name for a in arms):
            continue
        name = p.stem
        rec = json.loads(p.read_text())
        dump = src / f"{name}.yuv"
        if not rec.get("timed", True) or rec.get("warmup"):
            if dump.exists() and str(dump.resolve()).startswith(DATA):
                dump.unlink()
                print("trim warm-up", dump.name, flush=True)
            continue
        got = NAME.match(name)
        if not got:
            continue
        arm, seed = got.group(1), int(got.group(2))
        t0 = time.time()
        w, h = rec["size"]
        cut, rows, mp4 = src / f"{name}.f0-16.yuv", X / "rows" / f"{name}.json", X / "clips" / f"{name}.mp4"
        if dump.exists():
            # refine_forwards set: no sharpened export of the one-pass clips, nothing here reads one
            m.export(src, name, rec if arm in ("2e", "2n", "2h") else dict(rec, refine_forwards=1), dump)
            if not cut.exists():
                with open(dump, "rb") as f:
                    head = f.read(KEEP * w * h * 3 // 2)
                tmp = cut.with_suffix(".tmp")
                tmp.write_bytes(head)
                tmp.replace(cut)
        if not (mp4.exists() and cut.exists()):
            print(f"post: {name} has no lossless frames and no export, left out", flush=True)
            continue
        if not rows.exists():
            raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(mp4), "-map", "0:v:0", "-frames:v", str(KEEP),
                                  "-vf", f"scale=flags={m.ACC}", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                                 capture_output=True, check=True).stdout  # fmt: skip
            ex, lo = planes(raw, w, h), planes(cut.read_bytes(), w, h)
            d = {"name": name, "arm": arm, "seed": seed, "size": [w, h], "frames": rec["frames"],
                 "export": m.reading(ex[: m.KEEP]), "lossless": m.reading(lo[: m.KEEP]),
                 "dy9_16": {"export": d16(ex), "lossless": d16(lo)},
                 "pose": {"0-8": pose(lo, 0), "8-16": pose(lo, 8)},
                 "same_noise_as_control": same_noise(rec, seed) if arm in ("sn", "sh") else None,
                 "seconds": m.seconds(rec), "box": "blx04", "tree": "f08d45a1ebf1 + switch-f08d.patch",
                 "rendered": time.strftime("%Y-%m-%d %H:%M PST", time.gmtime(p.stat().st_mtime - 8 * 3600)),
                 "export_sha256": hashlib.sha256(mp4.read_bytes()).hexdigest(), "crc32": rec.get("crc32"),
                 "record": {k: rec.get(k) for k in ("sampler", "request_env", "noise_sha256", "small_noise", "keyframe_noise",
                                                    "latent_shape", "video_sigmas", "refine_video_sigmas", "upscale_log",
                                                    "sampler_log", "weights", "program_cache_misses", "warnings") if k in rec}}  # fmt: skip
            for srcname in ("export", "lossless"):
                d[srcname]["D16"] = max(0, d[srcname]["r24"]["D"], max(d["dy9_16"][srcname].values()))
            tmp = rows.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=1))
            tmp.replace(rows)
            print(f"rows {name}: D {d['export']['r24']['D']}|{d['lossless']['r24']['D']} D16 {d['export']['D16']} "
                  f"({time.time() - t0:.0f} s)", flush=True)  # fmt: skip
        if arm in ("sn", "sh") and dump.exists() and str(dump.resolve()).startswith(DATA):
            dump.unlink()  # the two-pass dumps stay: part 2's rows are read from the whole clip


def row(arm, seed):
    p = X / "rows" / f"v1t-ex4s-10-f8-{arm}-s{seed}.json"
    return json.loads(p.read_text()) if p.exists() else None


def dtext(d):
    if d is None:
        return "-"
    und = " UNDECIDED" if m.ducks(d) != m.ducks(d, "lossless") else ""
    return f"{d['export']['r24']['D']}|{d['lossless']['r24']['D']}{und}"


def step_s(d):
    """mean seconds of forwards 2.. (the first carries the set-up), or None."""
    st = d["seconds"]["step_s"][1:]
    return sum(st) / len(st) if st else None


def verdicts():
    """RULE-INPUT.txt's lines for part 1 (arm N) and part 3 (arm H), from the rows on disk."""
    out = {}
    for arm in ("sn", "sh"):
        got = {s: d for s in SEEDS if (d := row(arm, s)) and d["same_noise_as_control"]}
        duck = [s for s, d in got.items() if m.ducks(d)]
        und = [s for s, d in got.items() if m.ducks(d) != m.ducks(d, "lossless")]
        v = {"n": len(got), "ducks": duck, "undecided": und, "D": {s: d["export"]["r24"]["D"] for s, d in got.items()}}
        if arm == "sn":
            v["line"] = "NOT THE FIX" if duck else "THE SWITCH IS THE FIX" if len(got) == 10 and not und else "OPEN"
        else:
            v["D16"] = {s: d["export"]["D16"] for s, d in got.items()}
            long = [s for s, d in got.items() if d["export"]["D16"] >= 3]
            jump = [s for s, d in got.items() if d["pose"]["0-8"]["jump"] or d["pose"]["8-16"]["jump"]]
            v["d16_ducks"], v["jump"] = long, jump
            bad = duck or long or jump
            v["line"] = "CLOSED" if bad else "H IS A CANDIDATE" if len(got) == 10 and not und else "OPEN"
        out[arm] = v
    return out


def do_first():
    """one paragraph for the FIRST: note; exit 1 while arm N has no row."""
    v = verdicts()
    n, h = v["sn"], v["sh"]
    if not n["n"]:
        raise SystemExit(1)
    ctl = {}
    for s in SEEDS:
        p = CROWS / f"v1t-ex4s-10-f8-se-s{s}.json"
        ctl[s] = json.loads(p.read_text())["export"]["r24"]["D"] if p.exists() else "-"
    t = ("arm N (the small pass's start picture as encoded, MINIMAX_H3_LOWRES_KEYFRAME_CLEAN=1; 8 Euler forwards at 896x512, "
         "ErosMax v1t, hedgehog ex4, 10 s, same start noise as task 1324's S-E clips, blx04): head drop D in px (export) on "
         f"seeds {', '.join(map(str, n['D']))}: {' '.join(str(x) for x in n['D'].values())}; control on the same seeds: "
         f"{' '.join(str(ctl[s]) for s in n['D'])}. Arm N ducks (3 px or more) on {len(n['ducks'])} of {n['n']} "
         f"({', '.join(map(str, n['ducks'])) or 'none'}); control on 3 of 10 (42, 43, 49). RULE-INPUT.txt part 1: {n['line']}."
         + (f" UNDECIDED (export and lossless on opposite sides of 3 px): {', '.join(map(str, n['undecided']))}." if n["undecided"] else ""))  # fmt: skip
    if h["n"]:
        t += (f" Arm H (first latent held, MINIMAX_H3_FIRST_LATENT_HOLD=1, same route and noise) on seeds {', '.join(map(str, h['D']))}: "
              f"D {' '.join(str(x) for x in h['D'].values())}; D16 (frames 1..16) {' '.join(str(x) for x in h['D16'].values())}; "
              f"pose jump on {', '.join(map(str, h['jump'])) or 'none'}. Part 3: {h['line']}.")  # fmt: skip
    print(t)


def do_table():
    out = []
    say = out.append
    say(f"Task 1356, RULE-INPUT.txt rows, written {time.strftime('%Y-%m-%d %H:%M PST', time.gmtime(time.time() - 8 * 3600))}")
    say("D = largest drop of the head window over frames 1..8, px, export|lossless; a clip ducks at 3 px or more (export counts).")
    say("")
    say("Part 1 and part 3: one pass of 8 Euler forwards at 896x512, same start noise as task 1324's S-E clips")
    say("seed | control S-E | arm N (as encoded) | arm H (first latent held): D, D16, pose 0-8 X/Q, pose 8-16 X/Q")
    ctl, n, h = {}, {}, {}
    for s in SEEDS:
        p = CROWS / f"v1t-ex4s-10-f8-se-s{s}.json"
        ctl[s] = json.loads(p.read_text()) if p.exists() else None
        n[s], h[s] = row("sn", s), row("sh", s)
        t = f"{s}   | {dtext(ctl[s]):11} | "
        if n[s]:
            k = n[s]["record"].get("keyframe_noise")
            t += f"{dtext(n[s])} noise {'same' if n[s]['same_noise_as_control'] else 'DIFFERS'}"
            t += "" if k and all(c.get("as_encoded") for c in k) else " (rows NOT as encoded)"
        else:
            t += "-"
        t += " | "
        if h[s]:
            a, b = h[s]["pose"]["0-8"], h[s]["pose"]["8-16"]
            t += (f"{dtext(h[s])}, D16 {h[s]['export']['D16']}|{h[s]['lossless']['D16']}, {a['X']}/{a['Q']}"
                  f"{' JUMP' if a['jump'] else ''}, {b['X']}/{b['Q']}{' JUMP' if b['jump'] else ''}"
                  f" noise {'same' if h[s]['same_noise_as_control'] else 'DIFFERS'}")  # fmt: skip
        else:
            t += "-"
        say(t)
    for tag, rows_, long in (("control S-E", ctl, False), ("arm N", n, False), ("arm H", h, True)):
        got = {s: d for s, d in rows_.items() if d}
        if not got:
            say(f"{tag}: no clip")
            continue
        duck = [s for s, d in got.items() if m.ducks(d)]
        und = [s for s, d in got.items() if m.ducks(d) != m.ducks(d, "lossless")]
        t = f"{tag}: ducks on {len(duck)} of {len(got)} seeds ({', '.join(map(str, duck)) or 'none'})"
        t += f"; UNDECIDED {', '.join(map(str, und))}" if und else ""
        if long:
            d16s = [s for s, d in got.items() if d["export"]["D16"] >= 3]
            jump = [s for s, d in got.items() if d["pose"]["0-8"]["jump"] or d["pose"]["8-16"]["jump"]]
            t += f"; D16 >= 3 on {len(d16s)} ({', '.join(map(str, d16s)) or 'none'}); pose jump on {len(jump)} ({', '.join(map(str, jump)) or 'none'})"
        if tag != "control S-E":
            off = [s for s, d in got.items() if not d["same_noise_as_control"]]
            t += f"; noise differs from control on {', '.join(map(str, off))}: those do not count" if off else ""
            st = [x for x in map(step_s, got.values()) if x is not None]
            t += f"; mean s a forward after the first {np.mean(st):.3f}; render s {np.mean([d['seconds']['render_s'] for d in got.values()]):.2f}" if st else ""
        say(t)
    v = verdicts()
    say(f"RULE-INPUT.txt part 1 (arm N): {v['sn']['line']} ({len(v['sn']['ducks'])} of {v['sn']['n']} clips duck)")
    say(f"RULE-INPUT.txt part 3 (arm H): {v['sh']['line'] if v['sh']['n'] else 'not read'} ({v['sh']['n']} clips)")
    say("")
    say("Two-pass 8 small + 3 full, Euler (head D, export|lossless; the other rows of part 2 are read with step4d's tools)")
    say("seed | as served (2e) | switch N on (2n) | first latent held (2h) | render s 2e / 2n / 2h | same noise 2e=2n")
    for s in (44, 42, 43):
        r = {a: row(a, s) for a in ("2e", "2n", "2h")}
        if not any(r.values()):
            continue
        sec = " / ".join(f"{r[a]['seconds']['render_s']:.2f}" if r[a] else "-" for a in ("2e", "2n", "2h"))
        same = "-"
        if r["2e"] and r["2n"]:
            same = "yes" if r["2e"]["record"].get("noise_sha256") == r["2n"]["record"].get("noise_sha256") else "NO"
        say(f"{s}   | {dtext(r['2e'])} | {dtext(r['2n'])} | {dtext(r['2h'])} | {sec} | {same}")
    warn = []
    for p in sorted((X / "rows").glob("*.json")):
        d = json.loads(p.read_text())
        for w in d["record"].get("warnings") or []:
            warn.append(f"{d['name']}: {w}")
    say("")
    say("warnings of the records: " + ("none" if not warn else ""))
    out.extend(warn[:40])
    text = "\n".join(out) + "\n"
    X.mkdir(parents=True, exist_ok=True)
    tmp = X / "table.tmp"
    tmp.write_text(text)
    tmp.replace(X / "table.txt")
    print(text, end="")


if __name__ == "__main__":
    if sys.argv[1:2] == ["post"]:
        do_post(sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else None)
    elif sys.argv[1:2] == ["table"]:
        do_table()
    elif sys.argv[1:2] == ["first"]:
        do_first()
    else:
        raise SystemExit(__doc__)
