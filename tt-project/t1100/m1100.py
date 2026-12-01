#!/usr/bin/env python3
"""t1100 measures, by /home/smarton/fasth3/private/fine-noise/two-pass/AMENDMENT-plain-upscale.txt (08:18 PST 12-01,
written before any of the four clips existed). One run, resumable (a number already in a file is not measured again):

  (the hedgehog's five clips first, with hedgehog.txt, its stills and hedgehog.ready, then the alley: update 08:30 PST)
  shimmer   /home/smarton/chat-run/shimmer.py (unchanged, `python -I`, from an empty folder) on the whole frame and on
            the case's fixed window (a lossless crop: hedgehog shelf plants 160,0 512x256, alley right wall 864,64
            320x384) for the four new clips and, again in this run, their six controls: task 1094's learned two-pass
            clip of the same first pass, task 1066's 8-forward all-dense anchor, task 1086's dddd clip
  verdict   the amendment's words for bicubic and for trilinear over both scenes (item 3), with the detail check of
            item 4 (shimmer.py detail more than 5% under the anchor's = softer); the look on stills is not in here
  fur       bandnoise.py band b1 in the hedgehog's 128x128 fur window (290,500, as task 1094) and on the whole frame
  bg        tt-project/t990/bgstab.py, each new clip against the 8-dense anchor of its scene
  near      first pass only: PSNR of each new clip against the learned clip (ffmpeg psnr), cosine of its sound
  stills    frames 0, 40, 80, 100, 120, 160, 200, 242 of every clip; full-size crops of five clips side by side
  pairs     full-size labelled pairs: learned two-pass left, plain right; 8-dense anchor left, plain right
export: x264 veryfast crf 17, no sharpen (the served stream recipe), from lossless frames; measures on that export.
"""
import json
import os
import subprocess
import tempfile
import time

R = "/home/smarton/fasth3/data/t1100"
EXP, OUT = f"{R}/exports", f"{R}/measures"
HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS, PY, FF = "/home/smarton/chat-run", "/home/smarton/fasth3/tt-metal/python_env/bin/python", "/usr/bin/ffmpeg"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
CTL = "/home/smarton/fasth3/private/fine-noise/two-pass/clips"  # byte-identical copies of tasks 1094/1066/1086's exports
WINDOWS = {"c4-s42": (160, 0, 512, 256), "ca-s6": (864, 64, 320, 384)}
LOOK = {"c4-s42": (226, 320), "ca-s6": (800, 64)}  # 448x384 crops for the look: the hedgehog's body, the right wall
FUR = (290, 500)
FRAMES = (0, 40, 80, 100, 120, 160, 200, 242)
SCENES = {"c4-s42": "hedgehog seed 42", "ca-s6": "alley seed 6"}
ARMS = {"bic": "bicubic", "tri": "trilinear"}
OUT94 = "/home/smarton/fasth3/data/t1094/out/ad0eadcc6592-v1tm025"
OUT00 = f"{R}/out/ad0eadcc6592-v1tm025"


def clip_of(kind, cs):
    return {"bic": f"{EXP}/v1tm025-2p-bic-fl-{cs}.mp4", "tri": f"{EXP}/v1tm025-2p-tri-fl-{cs}.mp4",
            "learned": f"{CTL}/v1tm025-2p-046-fl-{cs}.mp4", "anchor": f"{CTL}/anchor8-dense-{cs}.mp4",
            "dddd": f"{CTL}/dddd-1344-{cs}.mp4"}[kind]


KINDS = ("bic", "tri", "learned", "anchor", "dddd")
LABEL = {"bic": "two-pass, BICUBIC upscale", "tri": "two-pass, TRILINEAR upscale", "learned": "two-pass, learned upscaler",
         "anchor": "8 dense forwards one pass", "dddd": "dddd 4 dense forwards"}


def stamp():
    return time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600))


def load(path):
    return [json.loads(ln) for ln in open(path) if ln.strip()] if os.path.exists(path) else []


def add(name, rec):
    with open(f"{OUT}/{name}", "a") as f:
        f.write(json.dumps(rec) + "\n")


def tool(scr, *cmd):
    p = subprocess.run([PY, "-I", *cmd], capture_output=True, text=True, cwd=scr)
    if p.returncode:
        raise RuntimeError(f"{cmd[0]} failed: {p.stderr[-600:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def ff(*args):
    subprocess.run([FF, "-v", "error", "-y", *args], check=True)


def probe(clip):
    p = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=width,height,nb_read_frames,r_frame_rate", "-of", "csv=p=0", clip], capture_output=True, text=True)
    return p.stdout.strip()


def step(what, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - one failed side step does not hold the others
        print(f"{stamp()} {what} failed: {str(e)[-500:]}", flush=True)


def text(t):
    return f"drawtext=fontfile={FONT}:text='{t}':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6"


def shimmer(cs):
    done = {m["id"] for m in load(f"{OUT}/measures.jsonl")}
    box = WINDOWS[cs]
    if True:
        for kind in KINDS:
            cid, clip = f"{kind}-{cs}", clip_of(kind, cs)
            if cid in done:
                continue
            got = probe(clip)
            if not got.startswith("1344,768,24/1,243"):
                raise SystemExit(f"{cid}: {clip} is not 1344x768, 24 fps, 243 frames: {got!r}")
            with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
                x, y, w, h = box
                crop = f"{OUT}/crops/{cid}.win.mp4"
                ff("-i", clip, "-an", "-vf", f"crop={w}:{h}:{x}:{y}", "-c:v", "libx264", "-preset", "veryfast",
                   "-qp", "0", "-pix_fmt", "yuv420p", "-threads", "4", crop)
                rec = {"id": cid, "kind": kind, "case": cs, "clip": clip, "at": stamp(), "probe": got, "window_box": list(box),
                       "full": tool(scr, f"{TOOLS}/shimmer.py", clip), "window": tool(scr, f"{TOOLS}/shimmer.py", crop),
                       "load1": round(os.getloadavg()[0], 1)}
            add("measures.jsonl", rec)
            print(f"{stamp()} shimmer {cid}: whole {rec['full']} window {rec['window']}", flush=True)


def times():
    """Each new clip's time by stage from the driver's own record (seconds), and the interpolation's host time."""
    recs = {r.get("name"): r for r in load(f"{OUT00}/results.jsonl") if r.get("kept")}
    ups = {r["name"]: r for r in load(f"{HERE}/plain.jsonl")}
    out = {}
    for cs in WINDOWS:
        for arm in ARMS:
            r, u = recs.get(f"2p-{arm}-fl-{cs}"), ups.get(f"up-{arm}-fl-{cs}", {})
            if not r:
                continue
            sec, dec = r.get("sections_s") or {}, r.get("decode_profile") or {}
            out[f"{arm}-{cs}"] = {
                "job": r.get("job"), "prompt": sec.get("encoder"), "frames": sec.get("vae_encode"), "forwards": r.get("step_s"),
                "denoising": sec.get("denoising"), "audio": sec.get("audio"), "decode": sec.get("vae"), "decode_device": dec.get("device"),
                "call": r.get("render_s"), "to_first_forward": r.get("to_denoise_s"), "cache_misses": r.get("cache_misses"),
                "steady": not r.get("not_steady"), "load1": r.get("load1"), "noise_sha256": r.get("noise_sha256"),
                "interpolation_host_s": u.get("seconds_last_call"), "interpolation_call": u.get("call")}
    json.dump(out, open(f"{OUT}/times.json", "w"), indent=1)
    return out


def tline(cid, t):
    return (f"{cid} (job {t['job']}): prompt {t['prompt']}, frames {t['frames']}, forwards {' '.join(str(x) for x in t['forwards'])}, "
            f"audio {t['audio']}, decode {t['decode']} (device {None if t['decode_device'] is None else round(t['decode_device'], 2)}), "
            f"call {t['call']} s{'' if t['steady'] else ' (not steady: ' + str(t['cache_misses']) + ' cache misses)'}; interpolation on the host "
            f"{t['interpolation_host_s']} s")


def hedgehog():
    """The hedgehog's part first (update 08:30 PST 12-01): numbers, the rule's hedgehog tests, the 0.015 line."""
    ms = {m["id"]: m for m in load(f"{OUT}/measures.jsonl")}
    cs, tm, lines = "c4-s42", times(), []
    both = lambda k: (ms[f"{k}-{cs}"]["full"]["shimmer_p90"], ms[f"{k}-{cs}"]["window"]["shimmer_p90"])  # noqa: E731
    lrn, anc, d4 = both("learned"), both("anchor"), both("dddd")
    lines.append(f"hedgehog seed 42, shimmer_p90 whole frame / window (x 160 y 0 512x256), measured {stamp()} in one run: learned two-pass "
                 f"{lrn[0]} / {lrn[1]}; 8-dense anchor {anc[0]} / {anc[1]}; dddd {d4[0]} / {d4[1]}")
    for arm, name in ARMS.items():
        v, f = both(arm), ms[f"{arm}-{cs}"]["full"]
        lines.append(
            f"{name}: {v[0]} / {v[1]} = {v[0] / lrn[0]:.2f}x / {v[1] / lrn[1]:.2f}x the learned clip, {v[0] / anc[0]:.2f}x / {v[1] / anc[1]:.2f}x "
            f"the anchor, {v[0] / d4[0]:.2f}x / {v[1] / d4[1]:.2f}x dddd. Rule, hedgehog part: at or under 1.10x the learned clip on both: "
            f"{'yes' if all(v[i] <= 1.10 * lrn[i] for i in (0, 1)) else 'no'}; at or under 0.85x the anchor on both: "
            f"{'yes' if all(v[i] <= 0.85 * anc[i] for i in (0, 1)) else 'no'}. Stream owner's line (whole frame under about 0.015): "
            f"{'yes' if v[0] < 0.015 else 'no'} ({v[0]}). detail {f['detail']} (anchor {ms[f'anchor-{cs}']['full']['detail']}, learned "
            f"{ms[f'learned-{cs}']['full']['detail']}; softer by the 5% rule: {'yes' if f['detail'] < 0.95 * ms[f'anchor-{cs}']['full']['detail'] else 'no'}); "
            f"noise_rms {f['noise_rms']} (learned {ms[f'learned-{cs}']['full']['noise_rms']}, anchor {ms[f'anchor-{cs}']['full']['noise_rms']})")
        if f"{arm}-{cs}" in tm:
            lines.append("  time by stage, s: " + tline(f"{arm}-{cs}", tm[f"{arm}-{cs}"]))
    lines.append("the rule's words need both scenes: the alley follows; the look on stills is not in these lines")
    open(f"{OUT}/hedgehog.txt.tmp", "w").write("\n".join(lines) + "\n")
    os.replace(f"{OUT}/hedgehog.txt.tmp", f"{OUT}/hedgehog.txt")
    print("\n".join(lines), flush=True)


def verdict():
    ms = {m["id"]: m for m in load(f"{OUT}/measures.jsonl")}
    need = [f"{k}-{cs}" for cs in WINDOWS for k in KINDS]
    if any(n not in ms for n in need):
        raise SystemExit(f"verdict: not measured: {[n for n in need if n not in ms]}")
    both = lambda cid: (ms[cid]["full"]["shimmer_p90"], ms[cid]["window"]["shimmer_p90"])  # noqa: E731
    out, lines = {"rule": "AMENDMENT-plain-upscale.txt items 3 and 4", "at": stamp(), "arms": {}}, []
    for arm, name in ARMS.items():
        a = {"scenes": {}}
        for cs in WINDOWS:
            v, lrn, anc, d4 = (both(f"{k}-{cs}") for k in (arm, "learned", "anchor", "dddd"))
            det, det_a, det_l = (ms[f"{k}-{cs}"]["full"]["detail"] for k in (arm, "anchor", "learned"))
            a["scenes"][cs] = {
                "p90": v, "learned": lrn, "anchor": anc, "dddd": d4,
                "x_learned": [v[i] / lrn[i] for i in (0, 1)], "x_anchor": [v[i] / anc[i] for i in (0, 1)],
                "x_dddd": [v[i] / d4[i] for i in (0, 1)],
                "detail": det, "detail_anchor": det_a, "detail_learned": det_l, "detail_x_anchor": det / det_a,
                "softer_by_detail": det < 0.95 * det_a,
                "noise_rms": [ms[f"{k}-{cs}"]["full"]["noise_rms"] for k in (arm, "learned", "anchor", "dddd")],
            }
        s = a["scenes"]
        same = all(x <= 1.10 for cs in s for x in s[cs]["x_learned"])
        keeps = all(x <= 0.85 for x in s["c4-s42"]["x_anchor"]) and all(x <= 1.0 for x in s["ca-s6"]["x_anchor"])
        a["words"] = "same as the learned upscaler" if same else ("keeps the fix" if keeps else "the learned upscaler is needed")
        a["softer_by_detail"] = any(s[cs]["softer_by_detail"] for cs in s)
        out["arms"][arm] = a
        lines.append(f"{name}: {a['words'].upper()}" + (" but SOFTER by the detail number (does not count as a fix)" if a["softer_by_detail"] else ""))
        for cs in WINDOWS:
            x = s[cs]
            lines.append(f"  {SCENES[cs]}: shimmer_p90 whole frame / window {x['p90'][0]} / {x['p90'][1]}; learned {x['learned'][0]} / "
                         f"{x['learned'][1]} ({x['x_learned'][0]:.2f}x / {x['x_learned'][1]:.2f}x); 8-dense anchor {x['anchor'][0]} / "
                         f"{x['anchor'][1]} ({x['x_anchor'][0]:.2f}x / {x['x_anchor'][1]:.2f}x); dddd {x['dddd'][0]} / {x['dddd'][1]} "
                         f"({x['x_dddd'][0]:.2f}x / {x['x_dddd'][1]:.2f}x); detail {x['detail']} against the anchor {x['detail_anchor']} "
                         f"({x['detail_x_anchor']:.3f}x) and the learned clip {x['detail_learned']}; noise_rms plain / learned / anchor / "
                         f"dddd {' / '.join(str(n) for n in x['noise_rms'])}")
    for cid, t in times().items():
        lines.append("time by stage, s: " + tline(cid, t))
    lines.append(f"measured {stamp()}; the look on stills (softness, sheet content, tile seams, ghost frames) is not in these words")
    json.dump(out, open(f"{OUT}/verdict.json.tmp", "w"), indent=1)
    os.replace(f"{OUT}/verdict.json.tmp", f"{OUT}/verdict.json")
    open(f"{OUT}/verdict.txt.tmp", "w").write("\n".join(lines) + "\n")
    os.replace(f"{OUT}/verdict.txt.tmp", f"{OUT}/verdict.txt")
    print("\n".join(lines), flush=True)


def stills(scenes=tuple(LOOK)):
    for cs in scenes:
        lx, ly = LOOK[cs]
        for kind in KINDS:
            cid, clip = f"{kind}-{cs}", clip_of(kind, cs)
            if not os.path.exists(f"{OUT}/stills/{cid}.jpg"):
                ff("-i", clip, "-an", "-vf", "select='" + "+".join(f"eq(n,{n})" for n in FRAMES) + "',scale=672:-2,tile=4x2",
                   "-vsync", "0", "-frames:v", "1", "-q:v", "3", f"{OUT}/stills/{cid}.jpg")
        for n in (40, 100, 120, 200):  # full-size crops, five clips side by side: the softness look
            path = f"{OUT}/stills/look-{cs}.f{n}.jpg"
            if os.path.exists(path):
                continue
            ins, parts = [], []
            for i, kind in enumerate(KINDS):
                ins += ["-i", clip_of(kind, cs)]
                small = f"drawtext=fontfile={FONT}:text='{kind}':x=8:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6"
                parts.append(f"[{i}:v]select='eq(n,{n})',crop=448:384:{lx}:{ly},{small}[v{i}]")
            vf = ";".join(parts) + ";" + "".join(f"[v{i}]" for i in range(len(KINDS))) + f"hstack=inputs={len(KINDS)}[v]"
            ff(*ins, "-filter_complex", vf, "-map", "[v]", "-vsync", "0", "-frames:v", "1", "-q:v", "2", path)
    print(f"{stamp()} stills made", flush=True)


def fur():
    done = {m["id"] for m in load(f"{OUT}/fur.jsonl")}
    x, y = FUR
    for kind in KINDS:
        cid, clip = f"{kind}-c4-s42", clip_of(kind, "c4-s42")
        if cid in done:
            continue
        with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
            rec = {"id": cid, "window": [x, y, 128, 128], "at": stamp(),
                   "win": tool(scr, f"{TOOLS}/bandnoise.py", f"{clip}@{x}:{y}:128:128"),
                   "whole": tool(scr, f"{TOOLS}/bandnoise.py", clip)}
        add("fur.jsonl", rec)
        print(f"{stamp()} fur {cid}: {json.dumps(rec['win'])[:300]}", flush=True)


def bg():
    for cs in WINDOWS:
        for arm in ARMS:
            cid = f"{arm}-{cs}"
            if os.path.exists(f"{OUT}/bg/{cid}.jsonl"):
                continue
            with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
                with open(f"{scr}/pairs.txt", "w") as f:
                    f.write(f"{cid} {clip_of('anchor', cs)} {clip_of(arm, cs)}\n")
                p = subprocess.run([PY, f"{HERE}/../t990/bgstab.py", "--pairs", f"{scr}/pairs.txt", "--out",
                                    f"{OUT}/bg/{cid}.jsonl.tmp", "--viz", f"{OUT}/bg/viz"], cwd=scr, capture_output=True, text=True)
                if p.returncode:
                    raise RuntimeError(p.stderr[-500:])
                os.replace(f"{OUT}/bg/{cid}.jsonl.tmp", f"{OUT}/bg/{cid}.jsonl")
            r = json.loads(open(f"{OUT}/bg/{cid}.jsonl").read().splitlines()[-1])
            print(f"{stamp()} background {cid}: " + json.dumps({k: (({kk: vv for kk, vv in v.items() if kk != 'series'}) if isinstance(v, dict) else v)
                                                               for k, v in r.items() if k not in ('dense_clip', 'arm_clip')})[:700], flush=True)


def near():
    import numpy as np

    done = {m["id"] for m in load(f"{OUT}/near.jsonl")}
    for cs in WINDOWS:
        for arm in ARMS:
            cid = f"{arm}-{cs}"
            if cid in done:
                continue
            p = subprocess.run([FF, "-v", "info", "-i", clip_of(arm, cs), "-i", clip_of("learned", cs), "-an", "-lavfi", "psnr",
                                "-threads", "4", "-f", "null", "-"], capture_output=True, text=True)
            line = [ln for ln in p.stderr.splitlines() if "PSNR" in ln and "average" in ln]
            a, b = np.load(f"{OUT00}/2p-{arm}-fl-{cs}.aud.npy").astype("float64").ravel(), np.load(f"{OUT94}/2p-046-fl-{cs}.aud.npy").astype("float64").ravel()
            rec = {"id": cid, "against": "the learned two-pass clip of the same first pass", "at": stamp(),
                   "psnr": line[-1].split("]", 1)[-1].strip() if line else None,
                   "audio_cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) if a.shape == b.shape else None,
                   "audio_equal": bool(a.shape == b.shape and (a == b).all())}
            add("near.jsonl", rec)
            print(f"{stamp()} near {cid}: {rec}", flush=True)


def pairs():
    for cs in WINDOWS:
        for arm, name in ARMS.items():
            for kind in ("learned", "anchor"):
                pair = f"{OUT}/pairs-full/v1tm025-2p-{arm}-fl-{cs}.vs-{kind}.full.mp4"
                if os.path.exists(pair):
                    continue
                left = {"learned": "two-pass 896x512 + LEARNED upscaler + 3 lcm dense (task 1094)",
                        "anchor": "8 dense forwards one pass (task 1066)"}[kind]
                right = f"two-pass 896x512 + plain {name.upper()} upscale + 3 lcm dense"
                vf = f"[0:v]{text(left)}[a];[1:v]{text(right)}[b];[a][b]hstack=inputs=2[v]"
                ff("-i", clip_of(kind, cs), "-i", clip_of(arm, cs), "-filter_complex", vf, "-map", "[v]", "-map", "1:a?", "-c:v", "libx264",
                   "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy", "-threads", "4", pair + ".tmp.mp4")
                os.replace(pair + ".tmp.mp4", pair)
    print(f"{stamp()} pairs made", flush=True)


if __name__ == "__main__":
    for d in ("crops", "stills", "pairs-full", "bg", "tmp"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
    shimmer("c4-s42")  # the hedgehog first (update 08:30 PST 12-01)
    hedgehog()
    step("hedgehog stills", lambda: stills(("c4-s42",)))
    open(f"{OUT}/hedgehog.ready", "w").write(stamp() + "\n")
    shimmer("ca-s6")
    verdict()  # the words: every step after this is a side measure or a file for the look
    for what, fn in (("stills", stills), ("fur", fur), ("background", bg), ("near", near), ("pairs", pairs)):
        step(what, fn)
    open(f"{OUT}/all.done", "w").write(stamp() + "\n")
