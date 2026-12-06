#!/usr/bin/env python3
"""spot1405.py LABEL [SHAPE:SEED ...] -> the same-noise pairs of RULE-WIDER-2026-12-05.txt, read from the label's clips
under /home/smarton/fasth3/data/t1405/out/LABEL (arm zero = text-only prompt, arm one = frames in the prompt, the tree's
request). Default pairs: 5:42 and 10p:42. Per pair: the x264 crf 17 export of both clips (kept under out/LABEL/spot),
K = bgkept.py's kept_min, W = first.py's `static` measure (mean |f[t+1]-f[t]| over frames 24..last, each frame's mean step
removed) in the rule's two still windows of the shape, and the rule's line (a change counts from 3% of the tree's value).
Then the head test: each kept clip's hashes against the expected ones. CPU only; run through fasth3-cpu."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

OUT = Path("/home/smarton/fasth3/data/t1405/out")
PY = "/home/smarton/fasth3/tt-metal/python_env/bin/python"
X264 = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24").split()  # measure1345.py's
WINDOWS = {(1344, 768): (("sign text", 1150, 300, 192), ("leaves", 0, 270, 192)),
           (768, 1344): (("sign text", 192, 160, 192), ("wall and shelf", 384, 560, 192))}
# label -> token -> (crc32, latent sha256, where the expected clip was measured)
EROS = {"ex4-10-unset-s43": ("59241e14", "1f62b68aeae61fb1", "text-only, job 171 on 2e9396fa9340"),
        "ex4-10-one-s43": ("8bcb13ab", "3c55131015720f8d", "frames in the prompt, job 171"),
        "ex4-10-e4u-s42": ("93342498", "9752fa7027b812fd", "task 1380's text arm, 4+3 LCM"),
        "ex4-10-st31u-s42": ("532f0538", "d7f1e3afc05b332f", "task 1380's text arm, first+last 3+1 Euler"),
        "ex4-10-st4u-s42": ("c0bed629", "1119efda2649a6c3", "task 1380's text arm, first+last one pass 4 Euler"),
        "ex4-10-fl-s43": ("1de86237", "5d4763b2a68c66f4", "first+last 8+3, frames in the prompt, job 171"),
        "ex4-10-s6-s43": ("05363d28", "ba20fbc16736102f", "6+3, frames in the prompt, job 171"),
        "ex4-10-r2-s43": ("822f2c40", "73401b11328ee783", "8+2, frames in the prompt, job 171")}
FRAMES = {"ex4-10-e4u-s42": ("93342498", "9752fa7027b812fd", "task 1380's TEXT arm, 4+3 LCM: this head must differ")}
EXPECT = {"w2": EROS,
          "x2": {k: EROS[k] for k in ("ex4-10-unset-s43", "ex4-10-one-s43")} | FRAMES,
          "x3": {"ex4-10-unset-s43": ("43354526", "3f92cfd66036bc9d", "task 1380's text arm, job 156"),
                 "ex4-10-one-s43": ("9fa0b903", "c6da4fddaeca9a62", "task 1380's tree arm, job 156")},
          "w3": {"ex4-10-unset-s43": ("43354526", "3f92cfd66036bc9d", "task 1380's text arm, job 156"),
                 "ex4-10-one-s43": ("9fa0b903", "c6da4fddaeca9a62", "task 1380's tree arm, job 156")}}
# y2 and y3: the full head rebased onto ltx-rt 8f7435b42188 (f4984e219a90), the same checks as on the full head
EXPECT["y2"] = {k: EROS[k] for k in ("ex4-10-unset-s43", "ex4-10-one-s43", "ex4-10-e4u-s42", "ex4-10-st31u-s42", "ex4-10-st4u-s42")}
EXPECT["y3"] = EXPECT["w3"]
# z2 and z3: the landing head 9039ff49a1e4 on ltx-rt 8f7435b42188. ErosMax: 8+3 start picture text-only at every shape, every
# other frame job with its frames in the prompt. Mystic: text-only at 10 s 1344x768 alone.
EXPECT["z2"] = {k: EROS[k] for k in ("ex4-10-unset-s43", "ex4-10-one-s43")} | {
    "ex4-10-e4u-s42": ("edfc7da1", "94391f2993dc526a", "4+3 LCM with the frames in the prompt, job 190 on the reduced head")}
EXPECT["z3"] = EXPECT["w3"]
# n2: the head 4357e651603e on ltx-rt ef206bbfd4a5. ErosMax: 8+3 start picture text-only at 1344x768 alone (every length),
# the first+last 3 + 1 Euler job text-only at 10 s 1344x768 alone with `1` as its off switch; 4+3 LCM and the first+last one pass
# with their frames in the prompt.
EXPECT["n2"] = {k: EROS[k] for k in ("ex4-10-unset-s43", "ex4-10-one-s43", "ex4-10-st31u-s42")} | {
    "ex4-10-st31one-s42": ("787c85e6", "4bbaf901225284c8", "first+last 3+1 Euler with the frames in the prompt, job z2's key-unset clip on head 9039ff49a1e4"),
    "ex4-10-e4u-s42": ("edfc7da1", "94391f2993dc526a", "4+3 LCM with the frames in the prompt, job 190 on the reduced head"),
    "ex4-10-st4u-s42": ("254d770c", "5ea5300ce0197711", "first+last one pass 4 with the frames in the prompt, job z2's clip on head 9039ff49a1e4")}

# c2: the head 4179135b06b9 on ltx-rt 4357e651603e (the sampler in the table, then two cells). ErosMax: as n2, and at 10 s
# 1344x768 the first+last one pass of 4 forwards (Euler) and the start-picture 4 + 3 LCM job text-only, each with `1` as
# its off switch.
EXPECT["c2"] = {k: EROS[k] for k in ("ex4-10-st4u-s42", "ex4-10-st31u-s42", "ex4-10-unset-s43", "ex4-10-one-s43",
                                     "ex4-10-e4u-s42")} | {
    "ex4-10-st4one-s42": ("254d770c", "5ea5300ce0197711", "first+last one pass 4 with the frames in the prompt, job 225's key-unset clip on head 4357e651603e"),
    "ex4-10-e4one-s42": ("edfc7da1", "94391f2993dc526a", "4+3 LCM with the frames in the prompt, job 190 on the reduced head")}
EXPECT["h2"] = EXPECT["c2"]  # task 1405, part A: the head must give the tip's clips (label c2 of task 1385)


T1385 = Path("/home/smarton/fasth3/data/t1385/out")  # the tip's own head test (label c2, blx04 job 246)


def rec(label, token, out=OUT):
    p = out / label / f"{label}-{token}.json"
    return json.loads(p.read_text()) if p.exists() else None


def export(label, token, r):
    w, h = r["size"]
    yuv, mp4 = OUT / label / f"{label}-{token}.yuv", OUT / label / "spot" / f"{label}-{token}.mp4"
    mp4.parent.mkdir(exist_ok=True)
    if not mp4.exists():
        tmp = mp4.with_suffix(".tmp.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s",
                        f"{w}x{h}", "-r", "24", "-i", str(yuv), *X264, "-an", str(tmp)], check=True)
        tmp.rename(mp4)
    return mp4


def kept(mp4):
    out = subprocess.run([PY, "-I", "/home/smarton/chat-run/bgkept.py", str(mp4)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def still(mp4, w, h):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)
    out = {}
    for name, x0, y0, s in WINDOWS[(w, h)]:
        win = y[24:, y0:y0 + s, x0:x0 + s]
        d = win[1:] - win[:-1]
        d = d - d.mean((1, 2), keepdims=True)
        out[name] = float(np.abs(d).mean())
    return out, len(y)


def main():
    label = sys.argv[1]
    pairs = [a.split(":") for a in sys.argv[2:]] or [["5", "42"], ["10p", "42"]]
    lines, verdicts = [], []
    for shape, seed in pairs:
        arms = {}
        for arm in ("zero", "one"):
            token = f"ex4-{shape}-{arm}-s{seed}"
            r = rec(label, token)
            if r is None:
                lines.append(f"PAIR {shape} seed {seed}: clip {label}-{token} is not kept: not read")
                break
            mp4 = export(label, token, r)
            w, h = r["size"]
            flick, n = still(mp4, w, h)
            arms[arm] = (r, kept(mp4), flick, n, mp4)
        else:
            (rt, kt, ft, nt, mt), (ro, ko, fo, no, mo) = arms["zero"], arms["one"]
            w, h = rt["size"]
            same = rt.get("noise_sha256") == ro.get("noise_sha256")
            lines.append(f"PAIR {shape} seed {seed}: {rt['seconds']} s {w}x{h}, {nt} frames; same noise: {same} ({rt.get('noise_sha256')})")
            for tag, (r, k, f, n, m) in (("text-only (key 0)", arms["zero"]), ("tree request (key 1)", arms["one"])):
                p = (r.get("prompt") or [{}])[0]
                lines.append(
                    f"  {tag}: kept_min {k['kept_min']:.3f} (quarters {k['kept_25']:.3f} {k['kept_50']:.3f} {k['kept_75']:.3f} "
                    f"{k['kept_100']:.3f}); flicker " + ", ".join(f"{a} {b:.2f}" for a, b in f.items())
                    + f"; {r['render_s']} s, {len(r['step_s'])} forwards ({r['lowres_forwards']} low-res at {r['lowres_latent']}), "
                    f"prompt {p.get('ran')} with {p.get('pictures_in_prompt')} pictures; crc32 {r['crc32']} latent "
                    f"{r['latent_sha256']}; warnings {r['warnings']}; {m}")
            ok = [kt["kept_min"] >= ko["kept_min"] * 0.97]
            lines.append(f"  K background kept: text-only {kt['kept_min']:.3f} against {ko['kept_min']:.3f} "
                         f"({(kt['kept_min'] / ko['kept_min'] - 1) * 100:+.1f}%): {'not worse' if ok[-1] else 'WORSE'}")
            for name in ft:
                ok.append(ft[name] <= fo[name] * 1.03)
                lines.append(f"  W flicker, {name}: text-only {ft[name]:.2f} against {fo[name]:.2f} "
                             f"({(ft[name] / fo[name] - 1) * 100:+.1f}%): {'not worse' if ok[-1] else 'WORSE'}")
            two = rt["lowres_forwards"] > 0 and ro["lowres_forwards"] > 0
            if not two:
                lines.append("  this shape fell back to one pass: read as rendered, not measured as two passes")
            un = rec(label, f"ex4-{shape}-unset-s{seed}")
            if un is not None:
                eq = (un["crc32"], un["latent_sha256"]) == (rt["crc32"], rt["latent_sha256"])
                lines.append(f"  key unset on this head: crc32 {un['crc32']} latent {un['latent_sha256']}: "
                             f"{'equals the text-only clip' if eq else 'DIFFERS from the text-only clip'}; warnings {un['warnings']}")
            verdicts.append((shape, all(ok)))
            lines.append(f"  LINE {shape}: {'holds' if all(ok) else 'MISSES'}")
    for token, (crc, lat, what) in EXPECT.get(label, {}).items():
        r = rec(label, token)
        if r is None:
            lines.append(f"HEAD {token}: not kept")
            continue
        eq = (r["crc32"], r["latent_sha256"]) == (crc, lat)
        p = (r.get("prompt") or [{}])[0]
        lines.append(f"HEAD {token}: crc32 {r['crc32']} latent {r['latent_sha256']} {'EQUALS' if eq else 'DIFFERS FROM'} {crc} {lat} "
                     f"({what}); prompt {p.get('ran')} with {p.get('pictures_in_prompt')} pictures; {r['render_s']} s; warnings {r['warnings']}")
    # a head's unset clips at the spot shapes against the full head's clips: its text-only clips, or (z3: Mystic's cell is
    # 1344x768 alone, at every length) its frames-in-prompt clip at 768x1344
    twin, arms = {"x2": ("w2", "zero"), "x3": ("w3", "zero"), "y2": ("w2", "zero"), "y3": ("w3", "zero"), "z2": ("w2", "zero"),
                  "z3": ("w3", {"5": "zero", "10p": "one"}), "n2": ("w2", {"5": "zero", "10p": "one"}), "c2": ("w2", {"5": "zero", "10p": "one"}), "h2": ("c2", {"5": "unset", "10p": "unset"})}.get(label, (None, None))
    for shape in ("5", "10p") if twin else ():
        arm = arms[shape] if isinstance(arms, dict) else arms
        kind = {"zero": "text-only", "one": "frames-in-prompt", "unset": "key-unset"}[arm]
        r, t = rec(label, f"ex4-{shape}-unset-s42"), rec(twin, f"ex4-{shape}-{arm}-s42", T1385 if twin == "c2" else OUT)
        if r is None or t is None:
            lines.append(f"HEAD ex4-{shape}-unset-s42: {'not kept' if r is None else twin + ' has no ' + kind + ' clip'}")
            continue
        eq = (r["crc32"], r["latent_sha256"]) == (t["crc32"], t["latent_sha256"])
        p = (r.get("prompt") or [{}])[0]
        lines.append(f"HEAD ex4-{shape}-unset-s42: crc32 {r['crc32']} latent {r['latent_sha256']} {'EQUALS' if eq else 'DIFFERS FROM'} "
                     f"{twin}'s {kind} clip {t['crc32']} {t['latent_sha256']}; prompt {p.get('ran')} with "
                     f"{p.get('pictures_in_prompt')} pictures; {r['render_s']} s; warnings {r['warnings']}")
    nu = rec(label, "ex4-10-nu-s43")  # part A: 8 + 3 with no upscaler named, key unset, must keep the picture in the prompt
    if nu is not None:
        p = (nu.get("prompt") or [{}])[0]
        ok = (p.get("ran"), p.get("pictures_in_prompt")) == ("fl2va", 1) and nu["lowres_forwards"] == 8
        lines.append(f"NARROW ex4-10-nu-s43: prompt {p.get('ran')} with {p.get('pictures_in_prompt')} pictures, {nu['lowres_forwards']} low-res forwards at "
                     f"{nu['lowres_latent']}: {'KEEPS the picture in the prompt' if ok else 'DIFFERS from the narrowing'}; crc32 {nu['crc32']} latent "
                     f"{nu['latent_sha256']}; {nu['render_s']} s; warnings {nu['warnings']}")
    lines.append("SPOT " + label + ": " + ("no pair read" if not verdicts else "; ".join(f"{s} {'holds' if v else 'MISSES'}" for s, v in verdicts)))
    text = "\n".join(lines) + "\n"
    (OUT / label / "SPOT.txt").write_text(text)
    sys.stdout.write(text)


main()
