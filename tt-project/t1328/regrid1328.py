#!/usr/bin/env python3
"""Task 1328 cell regrid-4 (rule line D6 of RULE-SHARP2P.txt): the table, the frames 0-11 sheets and the verdict.

  regrid1328.py <result folder> <clip folder>
      reads <clip folder>/srv-ex4fl-10-f4-<eu|ga|gb>-s<44|42|43>.json and .yuv (lossless frames), the exports
      <result>/clips/<SRVg|GA|GB>-s<S>.st.mp4 and .st.sharp.mp4, the fur rows
      <result>/tools/perframe.fur.regrid.<mode>.txt (perframe.py, BOX=100,330,320,240, MARGIN=16) and
      <result>/rows.jsonl (task 1316's clip_rows); writes <result>/TABLE-REGRID.txt, regrid.json and
      sheet-regrid-s<S>.jpg (rows SRVg, GA, GB from the top; columns frames 0..11; crop x 96-608, y 256-768 at half size).
  regrid1328.py selftest <perframe file> <clip.mp4>

Head rows: task 1324's reading() (head window x 240, y 328, w 224, h 208 against the clip's own frame 0) on the st
export and on the lossless frames; travel T and pose jump J from the 48 px search, dip D from the 24 px search, as in
task 1324's table. Only pure functions of task 1324's script are imported: nothing of task 1324 is written.
"""
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "t1324"))
import measure1324 as m24  # noqa: E402

SEEDS = (44, 42, 43)
ARMS = (("SRVg", "eu"), ("GA", "ga"), ("GB", "gb"))
GRID = {"SRVg": [1.0, 0.97297, 0.92308, 0.8, 0.0], "GA": [1.0, 0.829, 0.6176, 0.35, 0.0],
        "GB": [1.0, 0.7778, 0.5385, 0.28, 0.0]}
FR, KEY, LINE = (0, 2, 4, 8, 12, 24, 120), (8, 24, 120), {8: 2.09, 24: 2.15, 120: 2.01}
ROWS = ("i", "ii", "iii", "iv", "v", "vi")
T1324 = Path("/home/smarton/fasth3/data/t1324/out/srv")
X1324 = Path("/home/smarton/fasth3/private/head-dip-rate/rows")
PERFRAME = Path("/home/smarton/chat-run/perframe.py")


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def perframe(path):
    got, cur = {}, None
    for line in Path(path).read_text().splitlines():
        t = line.split()
        if "frames" in t and "flicker" in t:
            cur = got.setdefault(Path(t[0]).name.replace(".mp4", ""), {"flicker": float(t[t.index("flicker") + 1])})
        elif cur is not None and ":" in line:
            k, v = line.split(":", 1)
            if k.strip() in ("frame", "detail", "luma"):
                cur[k.strip()] = [float(x) for x in v.split()]
    return {n: {"flicker": d["flicker"], "detail": dict(zip(map(int, d["frame"]), d["detail"])),
                "luma": dict(zip(map(int, d["frame"]), d["luma"]))} for n, d in got.items()}


def head(mp4, yuv, w, h):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(mp4), "-map", "0:v:0", "-frames:v",
                          str(m24.KEEP), "-vf", f"scale=flags={m24.ACC}", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                          "-"], capture_output=True, check=True).stdout
    out = {"export": m24.reading(m24.planes(raw, w, h))}
    if yuv is not None and Path(yuv).exists():
        with open(yuv, "rb") as f:
            out["lossless"] = m24.reading(m24.planes(f.read(m24.KEEP * w * h * 3 // 2), w, h))
    return out


def tdj(rd):
    sh = rd["r48"]["shift"]
    return rd["r48"]["T"], rd["r24"]["D"], round(max(math.hypot(*sh[str(n)][:2]) for n in (1, 2)), 1)


def served_noise(seed):
    name = f"srv-ex4fl-10-f4-eu-s{seed}.json"
    if (T1324 / name).exists():
        return json.loads((T1324 / name).read_text()).get("noise_sha256")
    if (X1324 / name).exists():
        return json.loads((X1324 / name).read_text())["record"].get("noise_sha256")
    return None


def sheet(R, s):
    rows = []
    for lab, _ in ARMS:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(R / "clips" / f"{lab}-s{s}.st.mp4"),
                              "-frames:v", "12", "-vf", "crop=512:512:96:256,scale=256:256", "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        rows.append(np.concatenate(list(np.frombuffer(raw, np.uint8).reshape(12, 256, 256, 3)), axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(R / f"sheet-regrid-s{s}.jpg", quality=92)


def arm_secs(C, lab):
    q = [C[lab, s]["seconds"] for s in SEEDS]
    tot = [x["render_s"] for x in q]
    steady = mean(v for x in q for v in x["step_s"][1:])
    part = {k: round(mean(x["sections_s"].get(k, 0.0) for x in q), 3) for k in ("encoder", "vae_encode", "denoising", "audio", "vae")}
    return {"mean": round(mean(tot), 3), "min": min(tot), "max": max(tot), "per_forward": round(steady, 3),
            "forwards": round(4 * steady, 3), "setup": round(part["denoising"] - 4 * steady, 3), "parts": part,
            "residue": round(mean(x["residue_s"] for x in q), 3)}


def sec_line(c):
    q = c["seconds"]
    s, dp, h, nan = q["sections_s"], q.get("decode_profile") or {}, q.get("host") or {}, float("nan")
    return (f"render {q['render_s']:.2f} s = text {s.get('encoder', 0):.2f} + picture {s.get('vae_encode', 0):.2f} + "
            f"denoise {s.get('denoising', 0):.2f} + sound {s.get('audio', 0):.2f} + decode {s.get('vae', 0):.2f} + "
            f"residue {q['residue_s']:.2f}; steps " + " ".join(f"{x:.3f}" for x in q["step_s"]) +
            f"; decode device {dp.get('device', nan):.2f}, joining {dp.get('readback_join', nan):.2f}, blend "
            f"{dp.get('blend', nan):.2f}; host load {h.get('load1', nan):.1f}, MemAvailable {h.get('MemAvailable', nan):.0f} G")


def verdict(C, lab):
    S, out = "SRVg", {}

    def raw(a, s, k):
        return C[a, s]["fur"]["st"]["detail"][k]

    def shp(a, s, k):
        return C[a, s]["fur"]["st.sharp"]["detail"][k]

    lift = {k: [round(raw(lab, s, k) - raw(S, s, k), 2) for s in SEEDS] for k in (8, 24)}
    out["lift"] = {"diff": lift, "mean": {k: round(mean(v), 3) for k, v in lift.items()},
                   "ok": all(round(mean(v), 2) >= 0.2 and sum(x >= 0.2 for x in v) >= 2 for v in lift.values())}
    worst = min(round(f(lab, s, k) - f(S, s, k), 2) for f in (raw, shp) for s in SEEDS for k in KEY)
    out["i"] = {"worst_fur_diff": worst, "ok": worst >= -0.1}
    jumps = [s for s in SEEDS if C[lab, s]["J"] >= 3.0 and C[lab, s]["J"] - C[S, s]["J"] > 1.0]
    out["ii"] = {"jump_seeds": jumps, "ok": not jumps}
    dT = [round(C[lab, s]["T"] - C[S, s]["T"], 1) for s in SEEDS]
    worse, better = sum(d > 1.0 for d in dT), sum(d < -1.0 for d in dT)
    duck = [s for s in SEEDS if C[lab, s]["D"] >= 3 and C[S, s]["D"] < 3]
    out["iii"] = {"dT": dT, "worse": worse, "better": better, "new_duck_seeds": duck, "ok": worse <= better and not duck}
    fl = {}
    for name, get in (("fur", lambda a, s: C[a, s]["fur"]["st"]["flicker"]), ("sign", lambda a, s: C[a, s]["sign"]),
                      ("leaves", lambda a, s: C[a, s]["leaves"])):
        a, b = mean(get(lab, s) for s in SEEDS), mean(get(S, s) for s in SEEDS)
        fl[name] = {"arm": round(a, 3), "srv": round(b, 3), "ratio": round(a / b, 3)}
    out["iv"] = {"flicker": fl, "ok": all(v["ratio"] <= 1.10 for v in fl.values())}
    lum = max(round(abs(C[lab, s]["luma"][k]) - abs(C[S, s]["luma"][k]), 2) for s in SEEDS for k in KEY)
    out["v"] = {"worst_abs_luma_growth": lum, "ok": lum <= 1.0}
    sec = round(mean(C[lab, s]["seconds"]["render_s"] for s in SEEDS) - mean(C[S, s]["seconds"]["render_s"] for s in SEEDS), 3)
    out["vi"] = {"mean_seconds_minus_srv": sec, "ok": sec <= 0.15}
    out["failing"] = [k for k in ROWS if not out[k]["ok"]]
    if out["lift"]["ok"]:
        out["verdict"] = "CANDIDATE" if not out["failing"] else "lifts, not a candidate"
    else:
        out["verdict"] = "no lift of 0.2 at frames 8 and 24" + (", and a rule row is worse" if out["failing"] else "")
    return out


def main(argv):
    if argv[0] == "selftest":
        pf = perframe(argv[1])
        k = sorted(pf)[0]
        print(len(pf), sorted(pf), k, pf[k])
        print(tdj(head(argv[2], None, m24.W, m24.H)["export"]))
        return
    R, src = Path(argv[0]), Path(argv[1])
    fur = {m: perframe(R / "tools" / f"perframe.fur.regrid.{m}.txt") for m in ("st", "st.sharp")}
    cut = {}
    for line in (R / "rows.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            cut[r["name"]] = r
    C, bad = {}, []
    for s in SEEDS:
        want = served_noise(s)
        for lab, tok in ARMS:
            base = src / f"srv-ex4fl-10-f4-{tok}-s{s}"
            rec = json.loads(base.with_name(base.name + ".json").read_text())
            n, sig = f"{lab}-s{s}", rec.get("video_sigmas") or []
            if want is None or rec.get("noise_sha256") != want:
                bad.append(f"{n}: noise_sha256 {rec.get('noise_sha256')} is not task 1324's served {want}")
            if len(sig) != 5 or any(abs(a - b) > 2e-3 for a, b in zip(sig, GRID[lab])):
                bad.append(f"{n}: video_sigmas {sig} is not the grid of the rule {GRID[lab]}")
            hd = head(R / "clips" / f"{n}.st.mp4", base.with_name(base.name + ".yuv"), *rec["size"])
            T, D, J = tdj(hd["export"])
            row = cut[f"{n}.st"]
            C[lab, s] = {"name": n, "video_sigmas": sig, "audio_sigmas": rec.get("audio_sigmas"),
                         "grid_shift": rec.get("grid_shift"), "noise_sha256": rec.get("noise_sha256"),
                         "fur": {"st": fur["st"][f"{n}.st"], "st.sharp": fur["st.sharp"][f"{n}.st.sharp"]},
                         "T": T, "D": D, "J": J, "lossless_TDJ": tdj(hd["lossless"]) if "lossless" in hd else None,
                         "sign": row["flicker"]["sign"], "leaves": row["flicker"]["leaves"],
                         "luma": {int(k): v for k, v in row["luma"].items()}, "seconds": m24.seconds(rec),
                         "crc32": rec.get("crc32"), "program_cache_misses": rec.get("program_cache_misses")}
        sheet(R, s)
    now = time.strftime("%H:%M PST %Y-%m-%d", time.gmtime(time.time() - 8 * 3600))
    sha = hashlib.sha256(PERFRAME.read_bytes()).hexdigest()
    L = [f"TABLE-REGRID: cell regrid-4 of task 1328, by rule line D6 of RULE-SHARP2P.txt. Made {now}.",
         "ErosMax v1t, serving's load keys, 10 s 1344x768 first+last-frame hedgehog ex4, one pass, 4 Euler forwards, the",
         "served clip's start noise per seed (noise_sha256 checked against task 1324's served record). Arms interleaved in",
         "one chain of blx04 broker jobs; each arm's first clip of a job is an untimed warm-up and is left out.",
         "Video grids (from the clips' records): " + "; ".join(f"{lab} {C[lab, 44]['video_sigmas']}" for lab, _ in ARMS),
         "Audio grids: " + "; ".join(f"{lab} {C[lab, 44]['audio_sigmas']}" for lab, _ in ARMS) + ". The sound is not judged here.",
         f"Fur window: /home/smarton/chat-run/perframe.py sha256 {sha}, BOX=100,330,320,240, MARGIN=16,",
         "detail against the start picture's same window. Blur line (Console's fur row 2.39 / 2.45 / 2.31 less 0.3, raw",
         "export): 2.09 / 2.15 / 2.01 at frames 8 / 24 / 120.", ""]
    if bad:
        L += ["NOT DECIDED: a clip is not the one the rule reads:"] + ["  " + b for b in bad] + [""]
    for mode, what in (("st", "RAW export (serving's stream encode, no sharpen)"),
                       ("st.sharp", "SHARPENED export (unsharp 5:5:0.5 in the same encode)")):
        L.append(f"Fur detail, {what}, at frames " + " / ".join(map(str, FR)) + "; arm minus SRVg at 8 / 24 / 120;")
        L.append("flicker of the window's still pixels; the window's luma offset at 8 / 24 / 120")
        for s in SEEDS:
            for lab, _ in ARMS:
                f, b = C[lab, s]["fur"][mode], C["SRVg", s]["fur"][mode]
                dif = "" if lab == "SRVg" else "   diff " + " / ".join(f"{f['detail'][k] - b['detail'][k]:+.2f}" for k in KEY)
                L.append(f"  {lab:4s} s{s}: " + " / ".join(f"{f['detail'][k]:.2f}" for k in FR) + dif +
                         f"   flicker {f['flicker']:.2f}   luma " + " / ".join(f"{f['luma'][k]:+.1f}" for k in KEY))
        L.append("")
    reach = [C[lab, s]["name"] for s in SEEDS for lab, _ in ARMS
             if all(C[lab, s]["fur"]["st"]["detail"][k] >= LINE[k] for k in KEY)]
    L += ["Against the blur line on the raw export (all three frames): " + (", ".join(reach) + " reach it." if reach else "no clip reaches it."), ""]
    L.append("Head and pose (st export; lossless frames in brackets): travel T px, dip D px, pose jump J px at frames 1-2;")
    L.append("sign / leaves flicker (RULE-CUTS rows, raw export); whole-frame luma offset against the start picture at 8 / 24 / 120")
    for s in SEEDS:
        for lab, _ in ARMS:
            c, b = C[lab, s], C["SRVg", s]
            lo = c["lossless_TDJ"]
            dif = "" if lab == "SRVg" else f"   T {c['T'] - b['T']:+.1f}, J {c['J'] - b['J']:+.1f} against SRVg"
            L.append(f"  {lab:4s} s{s}: T {c['T']:.1f}  D {c['D']}  J {c['J']:.1f}" + (f"  [{lo[0]:.1f} / {lo[1]} / {lo[2]:.1f}]" if lo else "") +
                     f"   sign {c['sign']:.3f}  leaves {c['leaves']:.3f}   luma " + " / ".join(f"{c['luma'][k]:+.1f}" for k in KEY) + dif)
    L += ["", "Seconds per clip (device-side render of the driver, without serving's ToneHold and export; timed clips only)"]
    for s in SEEDS:
        for lab, _ in ARMS:
            L.append(f"  {lab:4s} s{s}: " + sec_line(C[lab, s]))
    secs = {lab: arm_secs(C, lab) for lab, _ in ARMS}
    for lab, _ in ARMS:
        a, p = secs[lab], secs[lab]["parts"]
        L.append(f"  {lab} mean {a['mean']:.2f} s ({a['min']:.2f}-{a['max']:.2f}), against 8.0 s: {a['mean'] - 8.0:+.2f} s; forwards 4 x "
                 f"{a['per_forward']:.3f} = {a['forwards']:.2f}, set-up {a['setup']:.2f}, text {p['encoder']:.2f}, picture {p['vae_encode']:.2f}, "
                 f"sound {p['audio']:.2f}, decode {p['vae']:.2f}, residue {a['residue']:.2f}")
    V = {lab: verdict(C, lab) for lab in ("GA", "GB")}
    L += ["", "Verdict by rule line D6 (candidate: fur +0.2 or more at frames 8 and 24 on the raw export, mean and 2 seeds or more, and no row worse)"]
    for lab, v in V.items():
        fl = v["iv"]["flicker"]
        L += [f"  {lab}: {'NOT DECIDED (see above); the rows would say: ' if bad else ''}{v['verdict']}" + (f" (failing rows: {', '.join(v['failing'])})" if v["failing"] else ""),
              f"     lift raw, seeds {SEEDS}: frame 8 {v['lift']['diff'][8]} mean {v['lift']['mean'][8]:+.2f}; frame 24 {v['lift']['diff'][24]} mean {v['lift']['mean'][24]:+.2f}: {'yes' if v['lift']['ok'] else 'no'}",
              f"     (i) fur not lower by more than 0.1 (8, 24, 120, raw and sharpened): worst {v['i']['worst_fur_diff']:+.2f}: {'ok' if v['i']['ok'] else 'WORSE'}",
              f"     (ii) pose jump: seeds with a jump beyond served {v['ii']['jump_seeds']}: {'ok' if v['ii']['ok'] else 'WORSE'}",
              f"     (iii) head: T minus SRVg {v['iii']['dT']}, worse {v['iii']['worse']}, better {v['iii']['better']}, new ducks {v['iii']['new_duck_seeds']}: {'ok' if v['iii']['ok'] else 'WORSE'}",
              "     (iv) flicker, arm / SRVg: " + ", ".join(f"{k} {fl[k]['arm']:.3f} / {fl[k]['srv']:.3f} = x{fl[k]['ratio']:.2f}" for k in fl) + f": {'ok' if v['iv']['ok'] else 'WORSE'}",
              f"     (v) brightness: largest growth of |luma offset| {v['v']['worst_abs_luma_growth']:+.2f} grey levels: {'ok' if v['v']['ok'] else 'WORSE'}",
              f"     (vi) seconds: mean minus SRVg {v['vi']['mean_seconds_minus_srv']:+.2f} s: {'ok' if v['vi']['ok'] else 'WORSE'}"]
    L += ["", "Sheets of frames 0-11 (rows SRVg, GA, GB from the top): " + ", ".join(f"sheet-regrid-s{s}.jpg" for s in SEEDS),
          "Keys: MINIMAX_H3_VIDEO_SHIFT and MINIMAX_H3_AUDIO_SHIFT are load keys (fixed when the pipeline is built), not request",
          "keys: GA = 1.6154 / 0.404, GB = 1.1667 / 0.2917 would change every job of that model load. A grid per request",
          "needs a tree change (a shift or sigma-list request key read in _build_schedulers). Nothing went to sulphur."]
    (R / "TABLE-REGRID.txt").write_text("\n".join(L) + "\n")
    (R / "regrid.json").write_text(json.dumps({"made": now, "perframe_sha256": sha, "bad": bad, "seconds": secs, "verdict": V,
                                               "clips": {c["name"]: c for c in C.values()}}, indent=1) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
