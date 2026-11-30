#!/usr/bin/env python3
"""t1057: the mechanical part of the refine-switch result (from t1045's post1045.py). CPU only; run it as
`tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I post1057.py <stage>...`.
  joba     cells 1 and 2 of RULES.txt (v1 Turbo, job A): job-a.json.
  numbers  copy the kept clips into the result folder; shimmer.py and shimser.py (the chat agent's, read in place) on
           every clip of ours and on the reference clips: shimmer.jsonl; the sound of our clips; first pass
           (firstpass.json); times.json; bg-pairs.txt; vbench.list.
  stills   the look sheets of RULES.txt.   pairs  one side-by-side mp4 per Mystic cell and arm.
  bg       tt-project/t990/bgstab.py on bg-pairs.txt.
  page     judge.json, index.html and, last, REFINE-SWITCH.txt.
A stage skips what is on disk, so a rerun resumes.
"""
import hashlib, html, importlib.util, json, math, os, re, shutil, statistics, subprocess, sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # the tools are imported from the chat agent's folder: nothing is written there
HERE = Path(__file__).resolve().parent
if (HERE / "shim" / "ffmpeg").exists():  # every ffmpeg started below (the tools' too) decodes with one thread
    os.environ["PATH"] = f"{HERE / 'shim'}:{os.environ['PATH']}"
SHA = "8f79ff9811f4"
DATA = Path(os.environ.get("T1057_DATA", "/home/smarton/fasth3/data/t1057"))  # the two overrides are for smoke1057.py only
OUT_T, OUT_M = DATA / "out" / f"{SHA}-turbo", DATA / "out" / f"{SHA}-mystic"
DEST = Path(os.environ.get("T1057_DEST", "/home/smarton/fasth3/private/dense-parity-v1t/refine-switch"))
TOOLS = Path("/home/smarton/chat-run")
REF_1048 = Path("/home/smarton/fasth3/data/t1048/out/044720054576-turbo-served/turbo-euler-served-sol-c4-s42.mp4")
REF_1045 = Path("/home/smarton/fasth3/data/t1045/out/4dd5215c522c/c4-8p3-lcm.mp4")
NOISE_1045 = [("3fde9827836fc7a0", "5db5528fac75b9a4"), ("edc20f665521b218", "e154bee79a84b138")]  # main, refine (seed 42)
BORDER = (0, 4, 8, 12, 16)
TARGET_S = 3.7
W, H = 1344, 768
CELLS = [(c, s) for c in ("4", "1") for s in (42, 43)]
ARMS = {"8p3": "8+3 LCM", "6p3": "6+3 LCM"}
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")
EXPORT = "/v1 path, x264 ultrafast crf 20, no sharpen (the tree's default export)"
KEYS = ("shimmer", "shimmer_p90", "spike_height", "between", "detail")


# Two sets of the same cells: `dense` (job C, label mysticd: every forward of every arm dense, as serving asks for Mystic
# text jobs over 6 s; the set scored for the look) and `sol` (job B: the tree default's Sol main pass; the second set).
SET = os.environ.get("T1057_SET", "dense")
MODE = {"dense": "all dense (H3_SOL_DENSE_JOB=1 on every request: main and refine forwards, control and arms alike)",
        "sol": "Sol-Attn on the main pass as the tree default runs it (3 dense + 5 Sol forwards of 8, 3 + 3 of 6), refine forwards dense"}
TAG = {"dense": " all dense", "sol": " Sol"}


def use(name):
    global SET, OUT_M
    SET, OUT_M = name, DATA / "out" / f"{SHA}-{'mysticd' if name == 'dense' else 'mystic'}"


def sf(name):
    """A file or folder of the current set."""
    stem, dot, ext = name.partition(".")
    return name if SET == "sol" else f"{stem}-dense{dot}{ext}"


def kinds():
    return ("ctl", "dense", "8p3", "6p3") if SET == "sol" else ("ctl", "8p3", "6p3")  # in the dense set the control is the dense clip


def cell_name(c, s):
    return f"mystic-c{c}-s{s}"


def clip(kind, c, s):
    if SET == "dense":
        return f"mysticd-{ {'ctl': 'ctl', 'dense': 'ctl', '8p3': '8p3-lcm', '6p3': '6p3-lcm'}[kind] }-c{c}-s{s}"
    return f"mystic-{ {'ctl': 'ctl', 'dense': 'dense', '8p3': '8p3-lcm', '6p3': '6p3-lcm'}[kind] }-c{c}-s{s}"


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def records():
    return {r["name"]: r for o in (OUT_T, OUT_M) for r in rows(o / "results.jsonl") if "error" not in r and not r.get("warm_up")}


def load(name, default=None):
    p = DEST / name
    return json.loads(p.read_text()) if p.exists() else default


def dump(name, obj):
    (DEST / (name + ".part")).write_text(json.dumps(obj, indent=1) + "\n")
    (DEST / (name + ".part")).rename(DEST / name)


def tool(name):
    argv, sys.argv = sys.argv, [str(TOOLS / name)]  # its command-line loop sees no clip
    spec = importlib.util.spec_from_file_location(f"t1057_{name[:-3]}", TOOLS / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.argv = argv
    return mod


def spike(sh):
    """RULES.txt: the border pairs are i mod 17 in BORDER; a short series is not put on the cycle."""
    if len(sh) < 242:
        return {"n": len(sh), "spike_height": None, "between": None}
    b = [x for i, x in enumerate(sh) if i % 17 in BORDER]
    o = [x for i, x in enumerate(sh) if i % 17 not in BORDER]
    return {"n": len(sh), "spike_height": round(float(np.median(b)), 4), "between": round(float(np.median(o)), 4)}


def encode(path):
    """What the file says about its own encode: the stream fields and x264's settings line when it is in the stream."""
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,profile,pix_fmt,width,height,r_frame_rate,nb_frames,bit_rate", "-of", "json", str(path)],
                       capture_output=True, text=True)
    s = (json.loads(p.stdout or "{}").get("streams") or [{}])[0]
    out = {k: s.get(k) for k in ("codec_name", "profile", "pix_fmt", "width", "height", "r_frame_rate", "nb_frames", "bit_rate")}
    m = re.search(rb"x264 - core (\d+)[^\x00]*?options: ([^\x00]*)", Path(path).read_bytes())
    if m:
        opts = dict(kv.split("=", 1) for kv in m.group(2).decode("ascii", "replace").split() if "=" in kv)
        out["x264"] = {k: opts.get(k) for k in ("rc", "crf", "me", "subme", "ref", "bframes", "cabac", "trellis", "deblock", "threads", "mbtree", "aq") if k in opts}
    else:
        out["x264"] = None
    return out


def enc_text(e):
    x = (e or {}).get("x264") or {}
    return (f"x264 crf {x.get('crf')}, subme {x.get('subme')}, ref {x.get('ref')}, bframes {x.get('bframes')}, cabac {x.get('cabac')}" if x
            else "x264 settings not in the stream") + f", {int(e.get('bit_rate') or 0) // 1000} kb/s"


def pcm(path):
    raw = subprocess.run(["nice", "-n", "19", "ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "s16le", "-acodec", "pcm_s16le", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw[: len(raw) // 2 * 2], dtype=np.int16)


def sound(path):
    """Integrated loudness and true peak (ffmpeg ebur128), the share of 16-bit samples at full scale."""
    p = subprocess.run(["nice", "-n", "19", "ffmpeg", "-v", "info", "-nostats", "-i", str(path), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True)
    tail = p.stderr[p.stderr.rfind("Summary:"):]
    i, pk = re.search(r"I:\s+(-?[\d.]+) LUFS", tail), re.search(r"Peak:\s+(-?[\d.]+|-?inf) dBFS", tail)
    x = pcm(path)
    return {"lufs": float(i.group(1)) if i else None, "true_peak_dbfs": (float(pk.group(1)) if pk and "inf" not in pk.group(1) else None),
            "full_scale_share": round(float((np.abs(x.astype(np.int32)) >= 32767).mean()), 6) if x.size else None, "samples": int(x.size)}


def frames(path):
    """The decoded clip as planar yuv420p frames (T, H * 3 / 2, W); the first H rows of a frame are its luma."""
    raw = subprocess.run(["nice", "-n", "19", "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, H * 3 // 2, W)


def compare(a, b):
    """Luma PSNR (mean and lowest over the frames; 99 dB for an identical frame) and PCC of two decoded clips."""
    n = min(len(a), len(b))
    ps, same, acc = [], 0, np.zeros(5)
    for i in range(n):
        x, y = a[i, :H].astype(np.float64), b[i, :H].astype(np.float64)
        mse = float(np.mean((x - y) ** 2))
        same += mse == 0
        ps.append(99.0 if mse == 0 else 10 * math.log10(255.0**2 / mse))
        acc += (x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum())
    k = n * H * W
    cov, vx, vy = acc[4] / k - acc[0] * acc[1] / k**2, acc[2] / k - (acc[0] / k) ** 2, acc[3] / k - (acc[1] / k) ** 2
    return {"frames": [len(a), len(b)], "luma_identical_frames": int(same), "psnr_mean_db": round(statistics.mean(ps), 2),
            "psnr_min_db": round(min(ps), 2), "pcc": round(float(cov / math.sqrt(vx * vy)), 5)}


def cosine(x, y):
    n = min(x.size, y.size)
    if not n:
        return None
    x, y = x[:n].astype(np.float64), y[:n].astype(np.float64)
    d = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    return round(float((x * y).sum()) / d, 4) if d else None


def md5s(fr):
    return [hashlib.md5(f.tobytes()).hexdigest() for f in fr]


def measure(path, m1, m2):
    a, b = m1.measure(str(path)), m2.measure(str(path))
    return {**{k: a[k] for k in ("frames", "shimmer", "shimmer_p90", "noise_rms", "detail")}, **spike(b["sh"]), "sh": b["sh"]}


def pct(a, b):
    return None if a is None or b in (None, 0) else round(100.0 * (a - b) / b, 1)


def fmt(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def sg(x):
    return "-" if x is None else f"{x:+.1f}%"


def now():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST")


def joba():
    DEST.mkdir(parents=True, exist_ok=True)
    res, out = records(), {"measured": now(), "export": EXPORT}
    m1, m2 = tool("shimmer.py"), tool("shimser.py")
    # cell 1
    mine = OUT_T / "turbo-plain-c4-s42.mp4"
    base = sorted((DATA / "out").glob("*-base/turbo-plain-c4-s42.mp4"))
    c1 = {"clip": str(mine), "refs": {}}
    fa, sa = frames(mine), pcm(mine)
    for tag, ref in [("t1048", REF_1048)] + [("base-88df83e0c5e", p) for p in base[:1]]:
        fb, sb = frames(ref), pcm(ref)
        ma, mb = md5s(fa), md5s(fb)
        d = {"clip": str(ref), "frames": [len(ma), len(mb)], "frames_identical": sum(x == y for x, y in zip(ma, mb)),
             "sound_identical": bool(sa.size == sb.size and hashlib.md5(sa.tobytes()).hexdigest() == hashlib.md5(sb.tobytes()).hexdigest()),
             "sound_cosine": cosine(sa, sb), **compare(fa, fb)}
        d["identical"] = bool(len(ma) == len(mb) == 243 and d["frames_identical"] == 243 and d["sound_identical"])
        c1["refs"][tag] = d
        del fb
    c1["verdict"] = ("pass" if any(d["identical"] for d in c1["refs"].values())
                     else ("miss" if len(c1["refs"]) > 1 else "not identical to task 1048's clip: the base job is due"))
    c1["record"] = {k: res.get("turbo-plain-c4-s42", {}).get(k) for k in ("render_s", "step_s", "noise_sha256", "video_sigmas", "host", "job")}
    out["v1t-unset-identical"] = c1
    del fa
    # cell 2
    mine = OUT_T / "turbo-8p3-lcm-dense-c4-s42.mp4"
    r = res.get("turbo-8p3-lcm-dense-c4-s42", {})
    fa, fb = frames(mine), frames(REF_1045)
    c2 = {"clip": str(mine), "ref": str(REF_1045), "against_1045": {**compare(fa, fb), "frames_identical": sum(x == y for x, y in zip(md5s(fa), md5s(fb))),
                                                                   "sound_cosine": cosine(pcm(mine), pcm(REF_1045))}}
    del fb
    raw = OUT_T / "turbo-8p3-lcm-dense-c4-s42.yuv"
    prev = (load("job-a.json") or {}).get("v1t-8p3-lcm-match", {})
    if raw.exists():
        c2["export_loss"] = compare(fa, np.memmap(raw, dtype=np.uint8, mode="r").reshape(-1, H * 3 // 2, W))
    elif prev.get("export_loss"):  # the raw frames are deleted once scored: E is kept from that run
        c2["export_loss"] = prev["export_loss"]
    del fa
    # where a difference to 1045's clip comes from: the same main pass without any refine, as two earlier tasks rendered it
    # (both all dense, case 4, seed 42): task 1048 with the landed LCM step, task 1045 with task 1030's host edit of it
    ma, mb = REF_1048.with_name("turbo-lcm-served-dense-c4-s42.mp4"), REF_1045.with_name("c4-8f-lcm.mp4")
    if ma.exists() and mb.exists():
        c2["main_pass_only"] = {"landed_lcm_1048": str(ma), "host_edit_lcm_1045": str(mb), **compare(frames(ma), frames(mb))}
    a, b = measure(mine, m1, m2), measure(REF_1045, m1, m2)
    c2["mine"], c2["reference"] = {k: a[k] for k in KEYS}, {k: b[k] for k in KEYS}
    c2["spike_pct"], c2["p90_pct"] = pct(a["spike_height"], b["spike_height"]), pct(a["shimmer_p90"], b["shimmer_p90"])
    noise = r.get("noise_sha256") or []
    c2["noise_as_1045"] = [bool(n["video"].startswith(v) and n["audio"].startswith(au)) for n, (v, au) in zip(noise, NOISE_1045)]
    c2["record"] = {k: r.get(k) for k in ("render_s", "step_s", "noise_sha256", "video_sigmas", "refine_video_sigmas", "refine_audio_sigmas", "dense_steps", "host", "job")}
    e = (c2.get("export_loss") or {}).get("psnr_mean_db")
    ok_a = c2["against_1045"]["frames_identical"] == 243 or (e is not None and c2["against_1045"]["psnr_mean_db"] >= e - 3.0)
    ok_b = c2["spike_pct"] is not None and abs(c2["spike_pct"]) <= 2.0 and abs(c2["p90_pct"]) <= 2.0
    c2["rule_a_frames"], c2["rule_b_measures"], c2["verdict"] = bool(ok_a), bool(ok_b), "pass" if ok_a and ok_b else "miss"
    out["v1t-8p3-lcm-match"] = c2
    dump("job-a.json", out)
    print("JOBA:", "; ".join(joba_lines(out)), flush=True)


def joba_lines(j):
    c1, c2 = j["v1t-unset-identical"], j["v1t-8p3-lcm-match"]
    L = []
    for tag, d in c1["refs"].items():
        L.append(f"v1t-unset-identical against {tag}: {d['frames_identical']} of {d['frames'][1]} frames identical, sound "
                 f"{'identical' if d['sound_identical'] else 'not identical (cosine ' + fmt(d['sound_cosine'], 4) + ')'}, luma PSNR {d['psnr_mean_db']} dB (lowest frame {d['psnr_min_db']})")
    L.append(f"v1t-unset-identical: {c1['verdict']}")
    x, e = c2["against_1045"], c2.get("export_loss") or {}
    L.append(f"v1t-8p3-lcm-match: against task 1045's clip luma PSNR {x['psnr_mean_db']} dB (lowest frame {x['psnr_min_db']}, PCC {x['pcc']}, {x['frames_identical']} frames identical); "
             f"this clip's own export loss E = {e.get('psnr_mean_db', '-')} dB, so the bar is {round(e['psnr_mean_db'] - 3, 2) if e else '-'} dB: {'met' if c2['rule_a_frames'] else 'NOT met'}; "
             f"spike height {fmt(c2['mine']['spike_height'], 4)} against {fmt(c2['reference']['spike_height'], 4)} ({sg(c2['spike_pct'])}), worst tenth "
             f"{fmt(c2['mine']['shimmer_p90'])} against {fmt(c2['reference']['shimmer_p90'])} ({sg(c2['p90_pct'])}), bar 2%: {'met' if c2['rule_b_measures'] else 'NOT met'}; "
             f"starting and refine noise the same as 1045's: {c2['noise_as_1045']}; {c2['verdict']}")
    mp = c2.get("main_pass_only")
    if mp and mp.get("luma_identical_frames") == mp["frames"][1]:
        L.append(f"v1t-8p3-lcm-match, where the difference is not: the 8-forward LCM main pass alone, with no refine, is frame-identical ({mp['luma_identical_frames']} of "
                 f"{mp['frames'][1]} frames) between the landed LCM step (task 1048's clip) and task 1030's host edit of it (task 1045's clip), same case, seed and noise, both all dense")
    elif mp:
        L.append(f"v1t-8p3-lcm-match: the 8-forward LCM main pass alone, with no refine, differs between the landed LCM step (task 1048's clip) and task 1030's host edit of it "
                 f"(task 1045's clip) by luma PSNR {mp['psnr_mean_db']} dB (lowest frame {mp['psnr_min_db']}, PCC {mp['pcc']}), same case, seed and noise, both all dense")
    if (DEST / "cell2.txt").exists():  # the cause and the cut against the no-refine controls, written once both were checked
        L += [x.strip() for x in (DEST / "cell2.txt").read_text().splitlines() if x.strip()]
    return L


def timing(r):
    """Parts of one request's render seconds; they add up to render_s by construction (reconcile_gap_s = 0)."""
    st, m, k, sec = r["step_s"], r["main_forwards"], r["refine_forwards"], r["sections_s"]
    main = statistics.median(st[1:m])
    t = {"render_s": r["render_s"], "main_forwards": m, "main_forward_s": round(main, 3), "main_forwards_s": round(main * m, 3),
         "main_setup_s": round(st[0] - main, 3), "refine_forwards": k, "refine_forward_s": 0.0, "refine_forwards_s": 0.0, "refine_setup_s": 0.0}
    jitter = sum(st[1:m]) - main * (m - 1)
    if k:
        ref = statistics.median(st[m + 1:]) if k > 1 else st[m]
        t.update(refine_forward_s=round(ref, 3), refine_forwards_s=round(ref * k, 3), refine_setup_s=round(st[m] - ref, 3))
        jitter += sum(st[m + 1:]) - ref * (k - 1)
    after = r["render_s"] - r["to_denoise_s"] - sum(st)
    t.update(step_jitter_s=round(jitter, 3), before_denoise_s=r["to_denoise_s"], encoder_s=sec.get("encoder"), after_denoise_s=round(after, 3),
             vae_s=sec.get("vae"), audio_s=sec.get("audio"), after_residue_s=round(after - (sec.get("vae") or 0) - (sec.get("audio") or 0), 3),
             export_s=r.get("export_s"), host=r.get("host"), job=r.get("job"), sections_s=sec, step_s=st,
             vae_log=[x for x in r.get("log", []) if "VAE decode profile" in x or "device (dispatch)" in x or "blend  " in x][:6],
             adaln=next((x for x in r.get("log", []) if "adaLN tables" in x), ""))
    parts = (t["main_forwards_s"] + t["main_setup_s"] + t["refine_forwards_s"] + t["refine_setup_s"] + t["step_jitter_s"]
             + t["before_denoise_s"] + t["after_denoise_s"])
    t["reconcile_gap_s"] = round(r["render_s"] - parts, 3)
    return t


def times(res):
    out = {"target_s": TARGET_S, "clips": {n: timing(r) for n, r in res.items()}, "arms": {}}
    for kind in kinds():
        ts = [out["clips"][clip(kind, c, s)] for c, s in CELLS if clip(kind, c, s) in out["clips"]]
        if ts:
            med = {k: round(statistics.median(t[k] for t in ts), 3) for k in (
                "render_s", "main_forward_s", "main_forwards_s", "main_setup_s", "refine_forward_s", "refine_forwards_s", "refine_setup_s",
                "step_jitter_s", "before_denoise_s", "after_denoise_s", "vae_s", "audio_s", "export_s") if all(t.get(k) is not None for t in ts)}
            med.update(clips=len(ts), renders_s=[t["render_s"] for t in ts], gap_to_target_s=round(med["render_s"] - TARGET_S, 3),
                       load1=[(t["host"] or {}).get("load1") for t in ts])
            out["arms"][kind] = med
    return out


def clip_list():
    mine = [(n, DEST / f"{n}.mp4", "t1057") for n in records()]
    refs = [("ref-1048-turbo-plain-c4-s42", REF_1048, "reference"), ("ref-1045-c4-8p3-lcm", REF_1045, "reference")]
    for c, s in CELLS:
        refs += [(f"chili-c{c}-s{s}", TOOLS / "ref" / f"chili-slo-ex{c}-t2v-10s_{s}.mp4", "reference"),
                 (f"mystic8e-c{c}-s{s}", TOOLS / "ref" / f"mystic8e-slo-ex{c}-t2v-10s_{s}.mp4", "reference")]
    return refs + mine


def numbers():
    DEST.mkdir(parents=True, exist_ok=True)
    res = records()
    for name in res:
        src = next((o / f"{name}.mp4" for o in (OUT_T, OUT_M) if (o / f"{name}.mp4").exists()), None)
        if src and not (DEST / src.name).exists():
            shutil.copy2(src, DEST / (src.name + ".part"))
            (DEST / (src.name + ".part")).rename(DEST / src.name)
    dump(sf("times.json"), times(res))
    have = {r["name"]: r for r in rows(DEST / "shimmer.jsonl")}
    todo = [c for c in clip_list() if c[0] not in have and c[1].exists()]
    if todo:
        m1, m2 = tool("shimmer.py"), tool("shimser.py")
        from concurrent.futures import ThreadPoolExecutor

        def one(c):
            name, path, group = c
            rec = {"name": name, "clip": str(path), "group": group, "export": EXPORT if group == "t1057" else "its own encode (see encode)",
                   **measure(path, m1, m2), "encode": encode(path)}
            if group == "t1057":
                rec["sound"] = sound(path)
            return rec
        with ThreadPoolExecutor(4) as pool:
            for rec in pool.map(one, todo):
                with (DEST / "shimmer.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                have[rec["name"]] = rec
                print("measured", rec["name"], rec["shimmer"], rec["shimmer_p90"], rec["spike_height"], rec["detail"], now(), flush=True)
    fp = load(sf("firstpass.json"), {})
    for c, s in CELLS:
        cell = cell_name(c, s)
        paths = {k: DEST / f"{clip(k, c, s)}.mp4" for k in kinds()}
        if cell in fp or not all(p.exists() for p in paths.values()):
            continue
        fr, au = {k: frames(p) for k, p in paths.items()}, {k: pcm(p) for k, p in paths.items()}
        fp[cell] = {f"{a}_vs_{b}": {**compare(fr[a], fr[b]), "sound_cosine": cosine(au[a], au[b])}
                    for a, b in (("ctl", "dense"), ("8p3", "ctl"), ("8p3", "dense"), ("6p3", "ctl"), ("6p3", "dense")) if a in fr and b in fr}
        dump(sf("firstpass.json"), fp)
        print("first pass", cell, json.dumps(fp[cell]), flush=True)
    bg, vb = [], []
    (DATA / "vb").mkdir(exist_ok=True)
    for c, s in CELLS:
        for k in sorted(kinds(), key=lambda k: k == "dense"):
            p = DEST / f"{clip(k, c, s)}.mp4"
            if not p.exists():
                continue
            vb.append(f"{p} {p.stem} {','.join(DIMS)} {DATA / 'vb' / (p.stem + '.log')}")
            if clip(k, c, s) != clip("dense", c, s) and (DEST / f"{clip('dense', c, s)}.mp4").exists():
                bg.append(f"{cell_name(c, s)}_{k} {DEST / (clip('dense', c, s) + '.mp4')} {p}")
    (DEST / sf("bg-pairs.txt")).write_text("\n".join(bg) + "\n")
    (DATA / sf("vbench.list")).write_text("\n".join(vb) + "\n")
    print(f"ROWS: {len(have)} clips measured; " + "; ".join(
        f"{cell_name(c, s)} spike ctl {have[clip('ctl', c, s)]['spike_height']} 8+3 {have[clip('8p3', c, s)]['spike_height']} 6+3 {have[clip('6p3', c, s)]['spike_height']} "
        f"Chili {have.get(f'chili-c{c}-s{s}', {}).get('spike_height')}" for c, s in CELLS if all(clip(k, c, s) in have for k in ("ctl", "8p3", "6p3"))), flush=True)


def bgrun():
    (DEST / sf("bg")).mkdir(exist_ok=True)
    r = subprocess.run(["nice", "-n", "19", sys.executable, str(HERE.parent / "t990" / "bgstab.py"), "--pairs", str(DEST / sf("bg-pairs.txt")),
                        "--out", str(DEST / sf("bg") / "rows.jsonl")], capture_output=True, text=True)
    print("bgstab rc", r.returncode, r.stdout[-1500:], r.stderr[-1500:], flush=True)


def pre():
    return "dense_" if SET == "dense" else ""


def pairs():
    (DEST / "pairs").mkdir(exist_ok=True)
    for c, s in CELLS:
        for k, lab in ARMS.items():
            a, b = DEST / f"{clip('ctl', c, s)}.mp4", DEST / f"{clip(k, c, s)}.mp4"
            out = DEST / "pairs" / f"{pre()}{cell_name(c, s)}_{k}_control-left_refine-right.mp4"
            if out.exists() or not (a.exists() and b.exists()):
                continue

            def text(t):
                return f"drawtext=text='{t}':x=10:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6"
            fc = (f"[0:v]crop=640:768:352:0,{text(f'case {c} seed {s} control 8 Euler{TAG[SET]}')}[l];"
                  f"[1:v]crop=640:768:352:0,{text(f'case {c} seed {s} refine {lab}{TAG[SET]}')}[r];[l][r]hstack=inputs=2[v]")
            subprocess.run(["nice", "-n", "19", "ffmpeg", "-v", "error", "-y", "-i", str(a), "-threads", "1", "-i", str(b), "-filter_complex_threads", "1",
                            "-filter_complex", fc, "-map", "[v]", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast", "-threads", "2", "-crf", "14",
                            "-pix_fmt", "yuv420p", "-c:a", "copy", str(out.with_suffix(".part.mp4"))], check=True)
            out.with_suffix(".part.mp4").rename(out)
            print("pair", out, flush=True)


def grab(path, i):
    """Frames i and i+1, the centre 672x384 at 1:1, as uint8 RGB."""
    raw = subprocess.run(["nice", "-n", "19", "ffmpeg", "-v", "error", "-i", str(path), "-vf", rf"select=between(n\,{i}\,{i + 1}),crop=672:384:336:192",
                          "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(2, 384, 672, 3)


def stills():
    from PIL import Image, ImageDraw
    have = {r["name"]: r for r in rows(DEST / "shimmer.jsonl")}
    (DEST / "stills").mkdir(exist_ok=True)
    picks = {}
    for c in ("4", "1"):
        base = have.get(clip("ctl", c, 42))
        if not base or len(base["sh"]) < 242:
            continue
        picks[c] = []
        for i in sorted((i for i in range(len(base["sh"])) if i % 17 in BORDER), key=lambda i: -base["sh"][i])[:2]:
            fa = grab(DEST / f"{clip('ctl', c, 42)}.mp4", i)
            entry = {"pair": [i, i + 1], "sh_control": base["sh"][i], "arms": {}}
            for k, lab in ARMS.items():
                arm = have.get(clip(k, c, 42))
                if not arm:
                    continue
                fb = grab(DEST / f"{clip(k, c, 42)}.mp4", i)
                tiles = []
                for f in (fa, fb):
                    d = np.clip(np.abs(f[0].astype(np.int16) - f[1].astype(np.int16)) * 8, 0, 255).astype(np.uint8)
                    tiles.append(np.concatenate([f[0], f[1], d], axis=1))
                sheet = Image.fromarray(np.concatenate(tiles, axis=0))
                draw = ImageDraw.Draw(sheet)
                for row, who in enumerate((f"control 8 Euler{TAG[SET]}", f"refine {lab}{TAG[SET]}")):
                    for col, what in enumerate((f"frame {i}", f"frame {i + 1}", "|difference| x8")):
                        draw.rectangle([col * 672 + 4, row * 384 + 4, col * 672 + 330, row * 384 + 20], fill=(0, 0, 0))
                        draw.text((col * 672 + 8, row * 384 + 6), f"case {c} seed 42 {who}: {what}", fill=(255, 255, 255))
                name = f"{pre()}{cell_name(c, 42)}_{k}_pair{i}-{i + 1}.png"
                sheet.save(DEST / "stills" / name)
                entry["arms"][k] = {"sheet": f"stills/{name}", "sh_arm": arm["sh"][i] if len(arm["sh"]) > i else None,
                                    "mean_abs_diff_control": round(float(np.abs(fa[0].astype(np.int16) - fa[1].astype(np.int16)).mean()), 3),
                                    "mean_abs_diff_arm": round(float(np.abs(fb[0].astype(np.int16) - fb[1].astype(np.int16)).mean()), 3)}
                print("sheet", DEST / "stills" / name, flush=True)
            picks[c].append(entry)
    dump(sf("stills.json"), picks)


def vbench():
    out = {}
    for p in sorted((DATA / "vb").glob("*.log")):
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("VB "):
                out[p.stem] = json.loads(line[3:])
    return out


def judge():
    """Each Mystic cell by RULES.txt, and the parts of line 1."""
    have = {r["name"]: r for r in rows(DEST / "shimmer.jsonl")}
    bg = {r.get("label"): r for r in rows(DEST / sf("bg") / "rows.jsonl")}
    t, fp, vb = load(sf("times.json"), {"clips": {}, "arms": {}}), load(sf("firstpass.json"), {}), vbench()
    out = {"cells": {}, "arms": {}, "vbench": {}}
    for c, s in CELLS:
        cell = cell_name(c, s)
        ctl, chili, dense = have.get(clip("ctl", c, s)), have.get(f"chili-c{c}-s{s}"), have.get(clip("dense", c, s)) if SET == "sol" else None
        chat = have.get(f"mystic8e-c{c}-s{s}") if SET == "sol" else None  # a Sol clip: never beside a dense row (correction #1875)
        if not ctl:
            out["cells"][cell] = {"done": False}
            continue
        d = {"done": True, "case": c, "seed": s, "control": {k: ctl[k] for k in KEYS}, "render_control_s": (t["clips"].get(clip("ctl", c, s)) or {}).get("render_s"),
             "chili": {k: chili[k] for k in KEYS} if chili else None, "dense": {k: dense[k] for k in KEYS} if dense else None, "arms": {}}
        if chat:
            p = pct(ctl["shimmer_p90"], chat["shimmer_p90"])
            d["controls_check"] = {"chat_clip": {k: chat[k] for k in KEYS}, "p90_pct": p, "over_15": p is not None and abs(p) > 15,
                                   "encode_chat": enc_text(chat["encode"]), "encode_ours": enc_text(ctl["encode"])}
        cb = bg.get(f"{cell}_ctl")
        for k in ARMS:
            a = have.get(clip(k, c, s))
            if not a:
                continue
            x = {"clip": {q: a[q] for q in KEYS}, "render_s": (t["clips"].get(clip(k, c, s)) or {}).get("render_s"),
                 "spike_pct": pct(a["spike_height"], ctl["spike_height"]), "p90_pct": pct(a["shimmer_p90"], ctl["shimmer_p90"]),
                 "detail_pct": pct(a["detail"], ctl["detail"]), "median_pct": pct(a["shimmer"], ctl["shimmer"])}
            if x["spike_pct"] is None:
                x["verdict"] = "not measured"
            else:
                lower = x["spike_pct"] < -10.0 and x["p90_pct"] < -10.0
                x["verdict"] = ("pass" if x["detail_pct"] >= -5.0 else "lower, but blurred: miss") if lower else "miss"
            if chili and x["spike_pct"] is not None:
                for key, lab in (("spike_height", "spike"), ("shimmer_p90", "p90")):
                    gap = ctl[key] - chili[key]
                    x[f"gap_closed_{lab}"] = None if gap <= 0 else round((ctl[key] - a[key]) / gap, 2)
                    x[f"no_gap_{lab}"] = gap <= 0
                x["reaches_chili"] = bool(a["spike_height"] <= chili["spike_height"] and a["shimmer_p90"] <= chili["shimmer_p90"])
            for who, b in (("bg", bg.get(f"{cell}_{k}")), ("bg_control", cb)):
                if b and b.get("valid"):
                    own = b["arm"].get("own") or {}
                    cd, ca = b["dense"].get("cam_px"), own.get("cam_px", b["arm"].get("cam_px"))
                    ro, sa, sd = b.get("ratio_own"), b["arm"].get("static_frac"), b["dense"].get("static_frac")
                    counts = bool(cd is not None and ca is not None and min(cd, ca) >= 0.5 and max(cd, ca) <= 3 * min(cd, ca))
                    x[who] = {"ratio_own": ro, "ratio_mean": b.get("ratio_mean"), "static_frac_dense": sd, "static_frac_clip": sa, "cam_px_dense": cd, "cam_px_clip": ca,
                              "swim_mean_dense": b["dense"].get("swim_mean"), "swim_mean_clip": own.get("swim_mean", b["arm"].get("swim_mean")), "counts": counts,
                              "outside": bool(counts and ((ro is not None and ro - 1 > 0.5) or (sa is not None and sd and sa < 0.7 * sd)))}
                elif b:
                    x[who] = {"not_measured": b.get("why", "the tool found no valid static background")}
            x["swims"] = bool((x.get("bg") or {}).get("outside") and not (x.get("bg_control") or {}).get("outside"))
            x["bg_miss"] = bool((x.get("bg") or {}).get("outside"))
            sc, sa_ = ctl.get("sound"), a.get("sound")
            if sc and sa_ and sc["lufs"] is not None and sa_["lufs"] is not None:
                why = []
                if abs(sa_["lufs"] - sc["lufs"]) > 3:
                    why.append(f"loudness {sa_['lufs']} against {sc['lufs']} LUFS")
                if (sa_["true_peak_dbfs"] or -99) > 0 and not (sc["true_peak_dbfs"] or -99) > 0:
                    why.append(f"true peak {sa_['true_peak_dbfs']} dBTP")
                if (sa_["full_scale_share"] or 0) - (sc["full_scale_share"] or 0) > 0.001:
                    why.append(f"full-scale share {sa_['full_scale_share']}")
                x["sound"] = {"control": sc, "arm": sa_, "named": why}
            x["first_pass"] = {q: (fp.get(cell) or {}).get(q) for q in (f"{k}_vs_ctl", f"{k}_vs_dense")}
            d["arms"][k] = x
        passed = [ARMS[k] for k, x in d["arms"].items() if x["verdict"] == "pass"]
        d["verdict"] = ("pass (" + (" and ".join(passed)) + ")") if passed else "miss"
        out["cells"][cell] = d
    done = [d for d in out["cells"].values() if d.get("done")]
    for k, lab in ARMS.items():
        xs = [d["arms"][k] for d in done if k in d["arms"]]
        out["arms"][k] = {"label": lab, "cells": len(xs), "reaches_chili": sum(bool(x.get("reaches_chili")) for x in xs),
                          "passes_rule": sum(x["verdict"] == "pass" for x in xs), "swims": [c for c, d in out["cells"].items() if d.get("done") and d["arms"].get(k, {}).get("swims")],
                          "render_s": (t["arms"].get(k) or {}).get("render_s"), "control_render_s": (t["arms"].get("ctl") or {}).get("render_s")}
    for kind in ("dense", "ctl", "8p3", "6p3"):
        got = [vb.get(clip(kind, c, s)) for c, s in CELLS]
        if all(got):
            out["vbench"][kind] = {dim: round(statistics.mean(g[dim] for g in got), 4) for dim in DIMS}
    for kind in ("ctl", "8p3", "6p3"):
        if kind in out["vbench"] and "dense" in out["vbench"]:
            out["vbench"][kind]["worse_than_dense"] = [dim for dim in DIMS if out["vbench"][kind][dim] < out["vbench"]["dense"][dim] * 0.99]
    out["yes"] = any(a["cells"] == 4 and a["reaches_chili"] == 4 for a in out["arms"].values())
    return out, have, t


def text(j, have, t, full=True):
    landed, ja, looks = load("landed.json"), load("job-a.json") if full else None, load("looks.json")
    ctl_lab = "all dense" if SET == "dense" else "tree default (Sol)"
    arm_lab = ", all dense" if SET == "dense" else ", Sol main pass + dense refine"
    arms = "; ".join(f"{a['label']}: at or below Chili on both measures in {a['reaches_chili']} of {a['cells']} cells, passes the arm rule in {a['passes_rule']} of {a['cells']}, "
                     f"render {fmt(a['render_s'], 2)} s a clip beside the control's {fmt(a['control_render_s'], 2)} s" for a in j["arms"].values())
    L = [f"{'yes' if j['yes'] else 'no'}: does the opt-in refine pass (MINIMAX_H3_REFINE_STEPS=3) reach Chili's worst tenth and spike height on Mystic 0.25 with attention {'all dense' if SET == 'dense' else 'Sol on the main pass'}? {arms}. "
         f"attention: {MODE[SET]}. export: {EXPORT}; arms and controls compared at this one export only. Landed: {landed['text'] if landed else 'not yet'}.",
         "", f"written {now()} 2026-11-30 by task 1057; the rule is RULES.txt (written 06:38 PST, before any clip was rendered).",
         "Like for like: Chili is Mystic at 8 calls in one pass, so the first rows of each cell are our Mystic 0.25 at 8 forwards beside Chili's clip of the same case and seed.",
         "", "cell | clip | median | worst tenth | spike height | between spikes | detail | render s | against the control | toward Chili | by the rule",
         "--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---"]

    def row(cell, who, r, render=None, vs="", chili="", rule=""):
        return (f"{cell} | {who} | {fmt(r['shimmer'])} | {fmt(r['shimmer_p90'])} | {fmt(r['spike_height'], 4)} | {fmt(r['between'], 4)} | {fmt(r['detail'], 2)} | "
                f"{fmt(render, 2)} | {vs} | {chili} | {rule}")
    for cell, d in j["cells"].items():
        if not d.get("done"):
            L.append(f"{cell} | not rendered | - | - | - | - | - | - | | | ")
            continue
        if d["chili"]:
            L.append(row(cell, "Chili (its own encode)", d["chili"]))
        if d.get("controls_check"):
            L.append(row(cell, "chat agent's Mystic 8 Euler, a Sol clip (its own encode)", d["controls_check"]["chat_clip"]))
        L.append(row(cell, f"control: Mystic 0.25, 8 forwards Euler, {ctl_lab}", d["control"], d["render_control_s"]))
        if d["dense"]:
            L.append(row(cell, "dense reference: 8 forwards Euler, all dense", d["dense"], (t["clips"].get(clip("dense", d["case"], d["seed"])) or {}).get("render_s")))
        for k, x in d["arms"].items():
            ch = ("reaches Chili" if x.get("reaches_chili") else "above Chili") + "; gap closed: spike " + (
                "no gap" if x.get("no_gap_spike") else fmt(x.get("gap_closed_spike"), 2)) + ", worst tenth " + ("no gap" if x.get("no_gap_p90") else fmt(x.get("gap_closed_p90"), 2))
            L.append(row(cell, ARMS[k] + arm_lab, x["clip"], x["render_s"], f"spike {sg(x['spike_pct'])}, worst tenth {sg(x['p90_pct'])}, detail {sg(x['detail_pct'])}", ch if d["chili"] else "", x["verdict"]))
        L.append(f"{cell} | cell: {d['verdict']} | | | | | | | | | ")
    L += ["", "export: " + EXPORT + ". The Chili and chat-agent rows carry their own encode: " + "; ".join(sorted({
        f"{n.split('-')[0]}: {enc_text(r['encode'])}" for n, r in have.items() if r["group"] == "reference" and n.startswith(("chili", "mystic8e"))})) + "."]
    if ja:
        L += ["", "v1 Turbo cells (job A, on the landing head):"] + ["- " + x for x in joba_lines(ja)]
    L += ["", "Controls check (changes no verdict):"] if SET == "sol" else []
    for cell, d in j["cells"].items():
        cc = d.get("controls_check") if d.get("done") else None
        if cc:
            L.append(f"- {cell}: our control's worst tenth {fmt(d['control']['shimmer_p90'])} against the chat agent's clip {fmt(cc['chat_clip']['shimmer_p90'])} ({sg(cc['p90_pct'])})"
                     + (f": OVER 15% apart; its encode: {cc['encode_chat']}; ours: {cc['encode_ours']}" if cc["over_15"] else ": within 15%"))
    L += ["", "Background (bgstab, each clip against the " + ("dense control" if SET == "dense" else "dense reference") + " of the same case, seed and noise):"]
    for cell, d in j["cells"].items():
        for k, x in (d.get("arms") or {}).items():
            b, cb = x.get("bg"), x.get("bg_control")
            if b is None:
                L.append(f"- {cell} {ARMS[k]}: not run")
            elif "not_measured" in b:
                L.append(f"- {cell} {ARMS[k]}: not measured ({b['not_measured']})")
            else:
                L.append(f"- {cell} {ARMS[k]}: ratio_own {fmt(b['ratio_own'], 2)}, static share {fmt(b['static_frac_clip'], 2)} of dense's {fmt(b['static_frac_dense'], 2)}, camera "
                         f"{fmt(b['cam_px_clip'], 2)} px a frame against {fmt(b['cam_px_dense'], 2)}: {'the pair counts' if b['counts'] else 'the pair does not count (camera rule)'}; "
                         f"{'OUTSIDE' if b['outside'] else 'inside'}; its control: " + ("-" if not cb or "not_measured" in cb else f"ratio_own {fmt(cb['ratio_own'], 2)}, {'outside' if cb['outside'] else 'inside'}")
                         + ("; SWIMS: not proposed for default-on" if x["swims"] else ""))
    L += ["", "Sound, by its own quality (the arm's sound is its own main pass's):"]
    for cell, d in j["cells"].items():
        for k, x in (d.get("arms") or {}).items():
            s = x.get("sound")
            if s:
                L.append(f"- {cell} {ARMS[k]}: {s['arm']['lufs']} LUFS, true peak {s['arm']['true_peak_dbfs']} dBTP, full-scale share {s['arm']['full_scale_share']}; control {s['control']['lufs']} LUFS, "
                         f"{s['control']['true_peak_dbfs']} dBTP, {s['control']['full_scale_share']}: " + ("NAMED: " + ", ".join(s["named"]) if s["named"] else "nothing named"))
    L += ["Speech and sync are not measured by a tool: they are for the listen on the playable pairs.", "",
          "First pass (reported, not a gate: the refine starts from fresh noise, and an LCM main pass is not the Euler control's):"]
    for cell, d in j["cells"].items():
        for k, x in (d.get("arms") or {}).items():
            f1, f2 = x["first_pass"].get(f"{k}_vs_ctl"), x["first_pass"].get(f"{k}_vs_dense")
            if f1 and not f2:
                L.append(f"- {cell} {ARMS[k]}: against its dense control luma PSNR {f1['psnr_mean_db']} dB, PCC {f1['pcc']}, sound cosine {f1['sound_cosine']}: a first-pass miss, reported")
            if f1 and f2:
                L.append(f"- {cell} {ARMS[k]}: against its control luma PSNR {f1['psnr_mean_db']} dB, PCC {f1['pcc']}, sound cosine {f1['sound_cosine']}; against the dense reference "
                         f"PSNR {f2['psnr_mean_db']} dB, PCC {f2['pcc']}, sound cosine {f2['sound_cosine']}: a first-pass miss, reported")
    L += ["", "VBench (mean over the four Mystic cells; not worse than dense = within 1% of the dense reference's mean):"]
    if j["vbench"]:
        for kind, v in j["vbench"].items():
            if SET == "dense" and kind == "dense":
                continue  # the control is the dense clip
            L.append(f"- {({'dense': 'dense reference', 'ctl': 'control'} | ARMS)[kind]}: " + ", ".join(f"{dim} {v[dim]}" for dim in DIMS)
                     + ("" if kind == "dense" else ("; WORSE than dense on " + ", ".join(v["worse_than_dense"]) if v.get("worse_than_dense") else "; not worse than dense")))
    else:
        L.append("- not scored yet")
    L += ["", f"Speed (steady clips; each arm ran as a block after one untimed warm-up clip; medians over the four clips; target {TARGET_S} s for this clip):"]
    for kind, a in t["arms"].items():
        L.append(f"- {({'dense': 'dense reference', 'ctl': 'control'} | ARMS)[kind]}: {fmt(a['render_s'], 2)} s a clip = {fmt(a.get('main_forwards_s'), 2)} main forwards ({fmt(a.get('main_forward_s'), 3)} s each) "
                 f"+ {fmt(a.get('main_setup_s'), 2)} first-forward set-up + {fmt(a.get('refine_forwards_s'), 2)} refine forwards ({fmt(a.get('refine_forward_s'), 3)} s each) + {fmt(a.get('refine_setup_s'), 2)} refine set-up (re-noise, "
                 f"upload, first refine forward's extra) + {fmt(a.get('before_denoise_s'), 2)} before the first forward (text encode, noise) + {fmt(a.get('after_denoise_s'), 2)} after the last (VAE decode {fmt(a.get('vae_s'), 2)}, "
                 f"audio decode {fmt(a.get('audio_s'), 2)}) + {fmt(a.get('step_jitter_s'), 2)} step jitter (medians of parts, so the sum can differ from the median clip by the residue "
                 f"{fmt(round(a['render_s'] - sum(a.get(q, 0) for q in ('main_forwards_s', 'main_setup_s', 'refine_forwards_s', 'refine_setup_s', 'before_denoise_s', 'after_denoise_s', 'step_jitter_s')), 2), 2)} s); "
                 f"clips {a['renders_s']}; gap to {TARGET_S} s: {fmt(a['gap_to_target_s'], 2)} s; export beside it {fmt(a.get('export_s'), 2)} s; host load {a['load1']}")
    if not full:
        return L
    if (DEST / "gap.txt").exists():
        L += ["", (DEST / "gap.txt").read_text().strip()]
    L += ["", "Model card (https://huggingface.co/TenStrip/10Eros-Max, section v1.0; quoted in ../card-workflow/CARD.txt) beside what ran here:",
          "- sampler: card LCM / simple; here Euler is the tree's default (the control), and LCM is the two arms.",
          "- steps: card 8-12; here 8 (control, 8+3) and 6 (6+3).",
          "- sparse attention: card 10% VSA or 13% SLA on all blocks from 0.2; here every forward dense in the first set (what serving asks for on Mystic text jobs over 6 s), and the tree's Sol attention on the main pass in the second set; the refine forwards are dense in both.",
          "- second pass: card an upscale pass, then a refine at denoise 0.3; here the same refine sigmas (0.813, 0.618, 0.347) at the same resolution, no upscale (no trilinear or learned-upscaler arm, by the task's rule).",
          "- shift: card 12 video / 3 audio; the same here."]
    L += ["", "AI look (an AI's look on stills, not a person's):"]
    L += ["- " + x for x in (looks or {}).get("lines", ["not done yet"])]
    L += ["", "Open condition: the user's look at the playable pairs (pairs/, index.html) and his word on trading the added seconds a clip for lower shimmer. Until then the switch is opt-in and no default table names it."]
    return L


def page():
    sets = {}
    for name in ("dense", "sol"):
        use(name)
        j, have, t = judge()
        dump(sf("judge.json"), j)
        sets[name] = (j, text(j, have, t, full=name == "dense"))
    L = sets["dense"][1] + ["", "", "SECOND SET, for the record (not the set to judge the look by): the same cells with " + MODE["sol"] + " (job 634).", ""] + sets["sol"][1]
    H_ = ["<!doctype html><meta charset=utf-8><title>t1057 refine switch</title><style>body{font:14px sans-serif;margin:20px;max-width:1400px}table{border-collapse:collapse}"
          "td,th{border:1px solid #999;padding:3px 6px;font-size:12px}video{max-width:100%}pre{white-space:pre-wrap}</style>",
          f"<h2>Refine switch (MINIMAX_H3_REFINE_STEPS) on Mystic 0.25 beside Chili</h2><p><b>{html.escape(L[0])}</b></p>",
          "<p><a href=REFINE-SWITCH.txt>REFINE-SWITCH.txt</a> | <a href=RULES.txt>RULES.txt</a> | <a href=shimmer.jsonl>shimmer.jsonl</a> | <a href=times-dense.json>times-dense.json</a> | "
          "<a href=judge-dense.json>judge-dense.json</a> | <a href=times.json>times.json</a> | <a href=judge.json>judge.json</a> | <a href=job-a.json>job-a.json</a></p>"]
    for name in ("dense", "sol"):
        use(name)
        H_.append(f"<h3>{'Pairs to judge by' if name == 'dense' else 'Second set'}: {html.escape(MODE[name])}. Control left, refine right (centre 640 px of each at 1:1; "
                  "the pair file is a crf 14 re-encode for the look, the numbers are from each clip's own export)</h3>")
        for cell, d in sets[name][0]["cells"].items():
            for k, x in (d.get("arms") or {}).items():
                p = f"pairs/{pre()}{cell}_{k}_control-left_refine-right.mp4"
                if (DEST / p).exists():
                    H_.append(f"<h4>{cell}: control 8 Euler{TAG[name]} | {ARMS[k]}{TAG[name]} ({x['verdict']}; spike {sg(x['spike_pct'])}, worst tenth {sg(x['p90_pct'])}, detail {sg(x['detail_pct'])}; "
                              f"render {fmt(d['render_control_s'], 2)} -> {fmt(x['render_s'], 2)} s)</h4><video controls loop preload=metadata src='{p}'></video>")
    tab = [x for x in L if " | " in x and not x.startswith("---")]
    H_.append("<h3>Table (the all-dense set first, then the Sol set)</h3><table>" + "".join("<tr>" + "".join(f"<td>{html.escape(c.strip())}</td>" for c in r.split("|")) + "</tr>" for r in tab) + "</table>")
    H_.append("<h3>Each clip alone</h3><p>" + " | ".join(f"<a href='{p.name}'>{p.stem}</a>" for p in sorted(DEST.glob("*.mp4"))) + "</p>")
    for name in ("dense", "sol"):
        use(name)
        st = load(sf("stills.json"), {})
        if st:
            H_.append(f"<h3>Look sheets, {html.escape(TAG[name].strip())} set (frames i and i+1 at the two highest border pairs of the control, |difference| x8)</h3>" + "".join(
                f"<p>{html.escape(a['sheet'])}<br><img src='{a['sheet']}' style='max-width:100%'></p>" for es in st.values() for e in es for a in e["arms"].values()))
    H_.append("<h3>Everything</h3><pre>" + html.escape("\n".join(L)) + "</pre>")
    (DEST / "index.html").write_text("\n".join(H_) + "\n")
    (DEST / "REFINE-SWITCH.txt.part").write_text("\n".join(L) + "\n")
    (DEST / "REFINE-SWITCH.txt.part").rename(DEST / "REFINE-SWITCH.txt")
    print("PAGE:", L[0], flush=True)


if __name__ == "__main__":
    use(SET)
    for stage in sys.argv[1:]:
        {"joba": joba, "numbers": numbers, "bg": bgrun, "pairs": pairs, "stills": stills, "page": page}[stage]()
