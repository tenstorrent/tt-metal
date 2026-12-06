#!/usr/bin/env python3
"""post1405.py <label> [token,...]: CPU only. For the frame-job clips of a chain's label (pairs of one seed, the picture in the
prompt against text alone): the raw export (x264 veryfast crf 17, mbtree=0, the same for both arms), the measures per clip
(bgkept.py, first.py, perframe.py through pf1405.py; cached per clip), the same-noise check, a playable pair, a look sheet and a
strip with the windows drawn per pair, and per case and length a section with the rows and the lines of its rule by numbers.

  e2, m3: part B, RULE-LENGTHS.txt lines L1-L4 on the seeds' mean, written under .../blur-textonly/lengths/
  c3:     part C, hedgehog lines H1-H6 of RULE-MYSTIC4.txt, written under .../blur-textonly/mystic4/ (the orbit scene's
          lines are measure1405c.py's)
  h2:     the head test's 10 s pair, as a check of this script, written under the data folder

Run as: fasth3-cpu python -I post1405.py <label>. A rerun skips what is on disk. The look is not made here.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

T = Path("/home/smarton/fasth3/tt-metal/tt-project")
D = T / "t1405"
PRIV = Path("/home/smarton/fasth3/private/blur-textonly")
CHAT = "/home/smarton/chat-run"
PICS = {"ex4": CHAT + "/chili/ex4-first.jpg"}
HEAD = "100,330,320,240"  # head fur window (x, y, w, h at 1344x768), MARGIN=16
BOXES = (("head fur", 100, 330, 320, 240), ("sign text", 1150, 300, 192, 192), ("leaves", 0, 270, 192, 192))
TEXT, PICT = ("zero", "unset", "m4zero"), ("one", "m4one")
MODEL = {"e2": "ErosMax", "h2": "ErosMax", "m3": "Mystic", "c3": "Mystic"}
FILE = {"e2": "v1t", "h2": "v1t", "m3": "v1tm025", "c3": "v1tm025"}

# rec, export, kept, still and their constants are spot1405.py's own (its main() is not run).
_src = (D / "spot1405.py").read_text()
_ns = {"__name__": "spot1405_helpers"}
exec(compile(_src[: _src.index("\ndef main(")], str(D / "spot1405.py"), "exec"), _ns)
rec, export, kept, still, OUT, PY = (_ns[k] for k in ("rec", "export", "kept", "still", "OUT", "PY"))


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text)
    tmp.rename(path)


def run(cmd, env=None):
    return subprocess.run(cmd, env=env, capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout


def pf(mp4, pic, frames, box):
    env = dict(os.environ, FR=",".join(str(f) for f in frames), MARGIN="16")
    env.pop("BOX", None)
    if box:
        env["BOX"] = box
    out = run([PY, "-I", str(D / "pf1405.py"), pic, str(mp4)], env).strip().splitlines()
    head = out[0].split()
    row = lambda i: out[i].split(":", 1)[1].split()  # noqa: E731
    fr = [int(v) for v in row(1)]
    return {"still_pct": head[head.index("still") + 1], "flicker": float(head[head.index("flicker") + 1]),
            "detail": dict(zip(fr, (float(v) for v in row(2)))), "luma": dict(zip(fr, (float(v) for v in row(3))))}  # fmt: skip


def measure(label, token, case):
    """One clip's measures, cached beside its record."""
    r = rec(label, token)
    cache = OUT / label / "meas" / f"{token}.json"
    if cache.exists():
        m = json.loads(cache.read_text())
        if m.get("crc32") == r["crc32"]:
            return r, m
    mp4 = export(label, token, r)
    (w, h), n = r["size"], r["frames"]
    frames = sorted({0, 1, 2, 3, 4, 5, 6, 8, 24, n // 2} | ({120} if n > 120 else set()))
    st, counted = still(mp4, w, h)
    assert counted == n, (token, counted, n)
    sec = r["sections_s"]
    low = r.get("lowres_forwards") or 0
    m = {"token": token, "crc32": r["crc32"], "latent": r["latent_sha256"], "frames": n, "mid": n // 2, "mp4": str(mp4),
         "kept": kept(mp4), "first_line": run([PY, "-I", CHAT + "/first.py", str(mp4)]).strip().splitlines()[-1],
         "sign": st["sign text"], "leaves": st["leaves"],
         "head": pf(mp4, PICS[case], frames, HEAD), "whole": pf(mp4, PICS[case], frames, None),
         "timed": bool(r.get("timed")), "render_s": r["render_s"], "sections_s": sec,
         "steps_small_s": round(sum(r["step_s"][:low]), 3), "steps_full_s": round(sum(r["step_s"][low:]), 3),
         "n_small": low, "n_full": len(r["step_s"]) - low,
         "residue_s": round(r["render_s"] - sum(sec.values()), 3)}  # fmt: skip
    save(cache, json.dumps(m, indent=1))
    return r, m


def shape(r):
    return {"ran": r["prompt"][0]["ran"], "pictures": r["prompt"][0]["pictures_in_prompt"], "sampler": r["sampler"],
            "small": r.get("lowres_forwards") or 0, "small_latent": r.get("lowres_latent"), "forwards": r["ran_forwards"],
            "refine": r.get("refine_forwards"), "warnings": r.get("warnings"), "weights": r["weights"][:16]}  # fmt: skip


def grab(mp4, frames):
    cap, out = cv2.VideoCapture(str(mp4)), {}
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(f, n - 1))
        ok, img = cap.read()
        assert ok, (mp4, f)
        out[f] = img
    cap.release()
    return out


def strip(path, left, right, frames, lt, rt):
    """Frames of both arms at 640 px with the three measure windows drawn."""
    if path.exists():
        return
    rows = []
    for f in frames:
        cells = []
        for title, mp4 in ((lt, left), (rt, right)):
            img = grab(mp4, [f])[f]
            for name, x, y, w, h in BOXES:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 3)
                cv2.putText(img, name, (x + 6, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            img = cv2.resize(img, (640, 366), interpolation=cv2.INTER_AREA)
            cv2.putText(img, f"{title} f{f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cells.append(img)
        rows.append(np.hstack(cells))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name)
    cv2.imwrite(str(tmp), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    tmp.rename(path)


def mean(v):
    return sum(v) / len(v)


def section(label, case, length, seeds, pairs, root, rule):
    """Rows and the rule's lines by numbers for one case and length. pairs: {seed: (picture token, text token)}."""
    model, lines, data = MODEL[label], [], {}
    for seed in seeds:
        for arm, token in zip(("pictures", "text"), pairs[seed]):
            data[seed, arm] = measure(label, token, case)
    n, mid = data[seeds[0], "text"][1]["frames"], data[seeds[0], "text"][1]["mid"]
    dfr = [8, 24, 120] if rule == "H" else [8, 24, mid]
    lines.append(f"{model} ({FILE[label]}), hedgehog {case}, {length} s ({n} frames), 1344x768, seeds {'/'.join(map(str, seeds))}; "
                 "raw export x264 veryfast crf 17 mbtree=0, both arms alike")  # fmt: skip
    ok, why = True, []
    for seed in seeds:
        (rp, mp), (rt, mt) = data[seed, "pictures"], data[seed, "text"]
        same = rp["noise_sha256"] == rt["noise_sha256"] and rp.get("lowres_noise_sha256") == rt.get("lowres_noise_sha256")
        sp, stx = shape(rp), shape(rt)
        if not same:
            ok = False
            why.append(f"seed {seed}: noise differs")
        if (sp["ran"], sp["pictures"] > 0, stx["ran"], stx["pictures"]) != ("fl2va", True, "t2va", 0):
            ok = False
            why.append(f"seed {seed}: prompt forms are {sp['ran']}/{sp['pictures']} and {stx['ran']}/{stx['pictures']}")
        if {k: v for k, v in sp.items() if k not in ("ran", "pictures")} != {k: v for k, v in stx.items() if k not in ("ran", "pictures")}:
            ok = False
            why.append(f"seed {seed}: the arms ran different shapes: {sp} against {stx}")
        lines.append(f"  seed {seed}: noise {'EQUAL' if same else 'DIFFERS'} (video {rt['noise_sha256'][0]['video'][:12]}); weights {stx['weights']}; "
                     f"pictures arm ran {sp['ran']} with {sp['pictures']} picture(s), text arm ran {stx['ran']} with {stx['pictures']}; "
                     f"{stx['small']} small forwards at {stx['small_latent']} + {stx['forwards'] - stx['small']} full, sampler {stx['sampler']}; "
                     f"warnings {stx['warnings'] or 'none'}; crc32 pictures {mp['crc32']} text {mt['crc32']}")  # fmt: skip
    cols = ("kept_min", "fur flick", "sign flick", "leaves flick") + tuple(f"fur@{f}" for f in dfr) + ("luma120", "drop1-8", "s/clip")
    get = {
        "kept_min": lambda m: m["kept"]["kept_min"], "fur flick": lambda m: m["head"]["flicker"],
        "sign flick": lambda m: m["sign"], "leaves flick": lambda m: m["leaves"],
        "luma120": lambda m: m["whole"]["luma"].get("120", m["whole"]["luma"].get(120)),
        "drop1-8": lambda m: min(v for k, v in m["head"]["luma"].items() if int(k) in (1, 2, 3, 4, 5, 6, 8)),
        "s/clip": lambda m: m["render_s"],
    }  # fmt: skip
    for f in dfr:
        get[f"fur@{f}"] = lambda m, f=f: m["head"]["detail"].get(str(f), m["head"]["detail"].get(f))
    lines.append("  %-9s %-5s " % ("arm", "seed") + " ".join("%12s" % c for c in cols))
    means = {}
    for arm in ("pictures", "text"):
        vals = {c: [get[c](data[s, arm][1]) for s in seeds] for c in cols}
        for i, s in enumerate(seeds):
            lines.append("  %-9s %-5s " % (arm, s) + " ".join("%12s" % ("-" if vals[c][i] is None else "%.4f" % vals[c][i]) for c in cols)
                         + ("" if data[s, arm][1]["timed"] else "  (first of its arm in the job: untimed)"))  # fmt: skip
        means[arm] = {c: (None if None in vals[c] else mean(vals[c])) for c in cols}
        timed = [data[s, arm][1]["render_s"] for s in seeds if data[s, arm][1]["timed"]]
        means[arm]["timed"] = (mean(timed), len(timed)) if timed else (None, 0)
        lines.append("  %-9s %-5s " % (arm, "mean") + " ".join("%12s" % ("-" if means[arm][c] is None else "%.4f" % means[arm][c]) for c in cols))
    a, b = means["pictures"], means["text"]
    verdicts = []

    def line(tag, what, fails, text):
        verdicts.append((tag, not fails))
        lines.append(f"  {tag} {what}: {text}: {'FAILS' if fails else 'holds'}")

    line(rule + "1", "background kept (kept_min, not lower; under 0.005 the same)", b["kept_min"] < a["kept_min"] - 0.005,
         f"text {b['kept_min']:.4f} against pictures {a['kept_min']:.4f} ({b['kept_min'] - a['kept_min']:+.4f})")  # fmt: skip
    for i, c, what in ((2, "fur flick", "fur flicker (perframe.py, head window)"), (3, "sign flick", "sign-text flicker (first.py window, full precision)"),
                       (4, "leaves flick", "leaves flicker (first.py window, full precision)")):  # fmt: skip
        line(f"{rule}{i}", what + ", not over by 3% or more", b[c] >= a[c] * 1.03,
             f"text {b[c]:.4f} against pictures {a[c]:.4f} ({100 * (b[c] / a[c] - 1):+.1f}%)")  # fmt: skip
    diffs = [(f, b[f"fur@{f}"] - a[f"fur@{f}"]) for f in dfr]
    dtext = ", ".join(f"frame {f}: {b[f'fur@{f}']:.2f} against {a[f'fur@{f}']:.2f} ({d:+.2f})" for f, d in diffs)
    if rule == "H":
        line("H5", "head fur detail at 8/24/120, not lower by more than 0.3", any(d < -0.3 for _, d in diffs), "text against pictures, " + dtext)
        line("H6", "whole-frame luma at frame 120, not lower by more than 2.0", b["luma120"] < a["luma120"] - 2.0,
             f"text {b['luma120']:+.2f} against pictures {a['luma120']:+.2f} grey levels from the picture")  # fmt: skip
        lines.append(f"  told, no line: head drop in frames 1-8 (lowest head-window luma at 1,2,3,4,5,6,8; seeds' mean): text {b['drop1-8']:+.2f}, pictures {a['drop1-8']:+.2f}")
    else:
        lost = [f for f, d in diffs if d <= -0.3]
        lines.append("  reported, no line: head fur detail, text against pictures, " + dtext
                     + (f"; A LOSS OF 0.3 OR MORE at frame(s) {lost}" if lost else "; no loss of 0.3 or more"))  # fmt: skip
    lines.append("  first.py's own printed lines (2 decimals), for the check against the full-precision figures:")
    for seed in seeds:
        for arm in ("pictures", "text"):
            lines.append(f"    {arm} s{seed}: " + data[seed, arm][1]["first_line"])
    for arm in ("pictures", "text"):
        m = next((data[s, arm][1] for s in seeds if data[s, arm][1]["timed"]), data[seeds[-1], arm][1])
        sec = m["sections_s"]
        t, k = means[arm]["timed"]
        lines.append(f"  seconds a clip, {arm}: " + (f"{t:.2f} (mean of {k} timed clip(s))" if k else "no timed clip") + f"; reconcile on {m['token']}"
                     f"{'' if m['timed'] else ' (untimed)'}: {m['n_small']} small forwards {m['steps_small_s']:.2f} + {m['n_full']} full {m['steps_full_s']:.2f}"
                     f" + rest of the denoising section (set-up, upscale) {sec['denoising'] - m['steps_small_s'] - m['steps_full_s']:.2f}"
                     f" + prompt {sec['encoder']:.2f} + picture encode {sec['vae_encode']:.2f} + audio {sec['audio']:.2f} + decode {sec['vae']:.2f}"
                     f" = {sum(sec.values()):.2f}; whole clip {m['render_s']:.2f}; residue {m['residue_s']:+.2f} (between the stages)")  # fmt: skip
    fails = [t for t, held in verdicts if not held]
    if not ok:
        numbers = "CANNOT BE DECIDED: " + "; ".join(why)
    else:
        numbers = ("MISSES by numbers: " + ", ".join(fails) + " fail(s)") if fails else "every line holds by numbers (the look is still to be added)"
    lines.append("  NUMBERS: " + numbers)
    # pairs, sheets and strips
    for seed in seeds:
        left, right = (Path(data[seed, arm][1]["mp4"]) for arm in ("pictures", "text"))
        stem = f"{model.lower()}-{case}-{length}s-s{seed}"
        pair = root / "pairs" / f"{stem}.mp4"
        if not pair.exists():
            pair.parent.mkdir(parents=True, exist_ok=True)
            run([PY, "-I", str(T / "t1361/pairs1361.py"), "video", str(pair), "picture in prompt", str(left), "text alone", str(right)])
        sheet = root / "look" / f"{stem}-sheet.jpg"
        if not sheet.exists():
            sheet.parent.mkdir(parents=True, exist_ok=True)
            fr = [0, 8, 24, n // 4, n // 2, 3 * n // 4, n - 1]
            run([PY, "-I", str(T / "t1380/look1380.py"), str(sheet), ",".join(map(str, fr)), "448", f"picture={left}", f"text={right}"])
        strip(root / "look" / f"{stem}-strip.jpg", left, right, [24, n - 1], "picture", "text")
        lines.append(f"  pair s{seed}: {pair} (picture in prompt left, text alone right); look: {sheet}, {root / 'look' / (stem + '-strip.jpg')}")
    text = "\n".join(lines) + "\n"
    save(root / "sections" / f"{model.lower()}-{case}-{length}s.txt", text)
    save(root / "sections" / f"{model.lower()}-{case}-{length}s.json",
         json.dumps({"numbers": numbers, "fails": fails, "decided": ok, "means": means}, indent=1, default=str))  # fmt: skip
    return text


def main():
    label = sys.argv[1]
    root = {"e2": PRIV / "lengths", "m3": PRIV / "lengths", "c3": PRIV / "mystic4", "h2": OUT / "h2" / "post"}[label]
    tokens = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    if tokens is None:
        tokens = sorted(p.name[len(label) + 1 : -5] for p in (OUT / label).glob(f"{label}-*.json"))
    groups = {}
    for t in tokens:
        m = re.fullmatch(r"(ex\d+)-(\d+p?)-(\w+)-s(\d+)", t)
        if not m or m[1] not in PICS or rec(label, t) is None:
            continue
        arm = "text" if m[3] in TEXT else "pictures" if m[3] in PICT else None
        if arm:
            groups.setdefault((m[1], m[2]), {}).setdefault(int(m[4]), {})[arm] = t
    order = {"15": 0, "4": 1, "8": 2, "6": 3}
    done = []
    for (case, length), seeds in sorted(groups.items(), key=lambda kv: order.get(kv[0][1], 9)):
        whole = {s: (v["pictures"], v["text"]) for s, v in seeds.items() if len(v) == 2}
        want = {"c3": 3, "h2": 1}.get(label, 2)
        if len(whole) < want:
            print(f"SKIP {case} {length} s: {len(whole)} whole pair(s) of {want}: {sorted(seeds)}", flush=True)
            continue
        text = section(label, case, length, sorted(whole), whole, root, "H" if label == "c3" else "L")
        print(text, flush=True)
        done.append(f"{case}-{length}")
    if label in ("e2", "m3"):
        head = ("TABLE-LENGTHS.txt, task 1405 part B: the 8 + 3 start-picture job (8 small LCM forwards at 2/3, the learned upscaler, 3 full) of ErosMax\n"
                "and Mystic at 4, 6, 8 and 15 s, the picture in the prompt (MINIMAX_H3_PROMPT_KEYFRAMES=1) against text alone (=0), same noise.\n"
                "Rule: RULE-LENGTHS.txt beside this file (written before any clip). Tools: /home/smarton/chat-run/bgkept.py, first.py, perframe.py\n"
                "(through tt-project/t1405/pf1405.py: its frame list and 4 decimals of flicker). L3 and L4 are decided on first.py's own arithmetic at\n"
                "full precision; its printed 2-decimal lines are beside. Mystic's rows are the tree's 8 + 3 cell, which serving has not requested\n"
                "for Mystic since 12:39 PST 12-05 (sulphur's commit c8a6387c4). No TT Console clip exists at these lengths; its 10 s rows are the\n"
                "only outside reference: head fur 2.39 / 2.45 / 2.31 at frames 8 / 24 / 120, background kept 0.64 / 0.62 / 0.84.\n\n")  # fmt: skip
        parts = [p.read_text() for mdl in ("erosmax", "mystic") for n in ("15", "4", "8", "6")
                 for p in [root / "sections" / f"{mdl}-ex4-{n}s.txt"] if p.exists()]  # fmt: skip
        save(root / "TABLE-LENGTHS.txt", head + "\n".join(parts))
    print(f"POST {label}: sections {done}", flush=True)


if __name__ == "__main__":
    main()
