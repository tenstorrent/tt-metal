"""rows1870s.py <packet dir> [seeds]: the seeds table of task 1870 from the packet's files (no model, no device).
Per seed and arm: frame 0 against the first picture (PSNR RGB, dB), the last frame against the last picture (PSNR of
stored Y / RGB, dB), the sound (rms dB, peak, clipped %), the ECAPA whole-track cosine against the voice file
(reads/snd/voice-blx04.jsonl; line 0.68). Per pair: the fair flicker rows (tt-project/t1883/RULE.txt), twin / voice."""
import json
import sys
from pathlib import Path

P = Path(sys.argv[1])
seeds = [int(s) for s in (sys.argv[2].split() if len(sys.argv) > 2 else "42 43 44".split())]
vf = P / "reads/snd/voice-blx04.jsonl"
cosv = {json.loads(l)["name"]: json.loads(l)["cos_voice_whole"] for l in vf.read_text().splitlines()} if vf.exists() else {}
out = {"seeds": {}, "control_reference_halves": cosv.get("reference-halves")}
for s in seeds:
    rf = P / ("reads/rows-video.json" if s == 42 else "reads/rows-video-s%d.json" % s)
    if not rf.exists():
        print("seed %d: no %s" % (s, rf.name)); continue
    arms = json.loads(rf.read_text())["arms"]
    row = out["seeds"][s] = {}
    for k in ("v6", "t6", "v4", "t4"):
        a = arms.get(k if s == 42 else "%ss%d" % (k, s))
        if a is None:
            print("seed %d %s: not in the rows" % (s, k)); continue
        snd = a.get("sound") or {}
        row[k] = {"f0_psnr_rgb": a.get("first_frame0_psnr_rgb"), "last_psnr_y": a.get("last_psnr_y_stored"),
                  "last_psnr_rgb": a.get("last_psnr_rgb"), "rms_db": snd.get("rms_db"), "peak": snd.get("peak"),
                  "clipped_pct": snd.get("clipped_share_pct"), "luma_off": a.get("first_luma_offset"),
                  "cos_voice": cosv.get("%s-s%d" % (k, s))}
        r = row[k]
        f = lambda v, n=2: "-" if v is None else ("%." + str(n) + "f") % v
        print("seed %d %s: f0 %s dB, last %s / %s dB, rms %s dB, peak %s, clipped %s %%, likeness %s" % (
            s, k, f(r["f0_psnr_rgb"], 1), f(r["last_psnr_y"], 1), f(r["last_psnr_rgb"], 1), f(r["rms_db"]), f(r["peak"], 3),
            f(r["clipped_pct"], 4), f(r["cos_voice"], 4)))
    for fw in (6, 4):
        ff = P / ("reads/flickfair-f%d-s%d.json" % (fw, s))
        if not ff.exists():
            print("seed %d, %d forwards: no fair flicker file" % (s, fw)); continue
        d = json.loads(ff.read_text())["clips"]["voice"]
        row["flick%d" % fw] = {k: [d[k]["ref"], d[k]["clip"], d[k]["ratio"], d[k]["blocks"]] for k in ("both", "strict", "own", "turned")}
        print("seed %d, %d forwards, flicker twin / voice (ratio): " % (s, fw) + "; ".join(
            "%s %.3f / %.3f (%.2f)%s" % (k, d[k]["ref"], d[k]["clip"], d[k]["ratio"], " [%d]" % d[k]["blocks"] if k == "strict" else "")
            for k in ("both", "strict", "own", "turned")))
(P / "reads/rows-seeds.json").write_text(json.dumps(out, indent=1))
