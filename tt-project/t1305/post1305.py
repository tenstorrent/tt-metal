"""Task 1305: the reads of the blx04 job's three arms (twin, cpu-text, cpu-both) by RULE-COND.txt. CPU only, 2 threads.

 a. twin against job 574's saves (bit-equal or not), b. that the CPU's inputs went in on the cpu arms, c. forward 1 (and
 2 where the CPU's is on disk) of each arm against the CPU's by FWD1-CHECK's formula, d. the device's final 2288 rows
 against the CPU's (picture-tagged and text-tagged apart, very large rows), and the device's own row assembly,
 e. the crf-17 export, the level row and the five stills of each arm. No time figure is read or written.
Usage: post1305.py <out folder>
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(2)
HERE = Path(__file__).resolve().parent
REF = Path("/home/smarton/fasth3/data/t1296/ref/ex4-158-s44")
OUT5 = "/home/smarton/fasth3/data/t1305/out/pin/pin-%s-s44"
J574 = "/home/smarton/fasth3/data/t1292/out/pin/pin-fp-d-s44"
CPU = Path("/home/smarton/fasth3/data/t1305/cpu")
POST = Path(sys.argv[1])
POST.mkdir(parents=True, exist_ok=True)
ARMS = ("twin", "cpu-text", "cpu-both")
W, H, FRAMES, PICK = 1344, 768, 158, (0, 40, 79, 120, 157)
ENC = "-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
res = {}


def st(base, key):
    return np.load(f"{base}.st-{key}.npy", allow_pickle=False)


def f64(x):
    return np.asarray(x, dtype=np.float64).ravel()


def rel(c, d):  # |c - d| / |c|: the CPU (or the first one named) is the base
    c, d = f64(c), f64(d)
    return float(np.linalg.norm(c - d) / np.linalg.norm(c))


def pcc(a, b):
    a, b = f64(a), f64(b)
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def bf16(x):
    return torch.from_numpy(np.ascontiguousarray(x)).to(torch.bfloat16).float().numpy()


def r4(v):
    return None if v is None else round(float(v), 4)


def pt(name):
    try:
        return torch.load(REF / name, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(REF / name, map_location="cpu", weights_only=False)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()[:16]


# a. twin against job 574
a = {}
for k in ("in-video", "in-audio", "enc-video", "prompt", "dev0-video", "dev0-audio") + tuple(f"fwd{i}-{m}" for i in (1, 2, 3, 4) for m in ("video", "audio")):
    try:
        x, y = st(OUT5 % "twin", k), st(J574, k)
        eq = bool(x.shape == y.shape and np.array_equal(x, y))
        a[k] = {"equal": eq}
        if not eq and x.shape == y.shape:
            a[k].update(rel_l2=rel(y, x), max_abs=float(np.abs(f64(x) - f64(y)).max()))
        elif not eq:
            a[k]["shapes"] = [list(x.shape), list(y.shape)]
    except FileNotFoundError as e:
        a[k] = {"missing": str(e)[-70:]}
try:
    a["yuv"] = {"twin": sha(OUT5 % "twin" + ".yuv"), "job574": sha(J574 + ".yuv")}
    a["yuv"]["equal"] = a["yuv"]["twin"] == a["yuv"]["job574"]
except FileNotFoundError as e:
    a["yuv"] = {"missing": str(e)[-70:]}
res["a_twin_vs_job574"] = a

# the CPU side's forward-1 input and its states
start = json.load(open(REF / "start.json"))
sv, sa = start["video_sigmas"], start["audio_sigmas"]
n = start["video_rows"]
f0 = pt("forward00.pt")
keys = {"forward00": sorted(f0.keys())}
x0 = f0["x"].float().numpy().reshape(-1, 96)
x0a = f0["xa"].float().numpy().reshape(-1, 32)
v0 = f0["v"].float().numpy().reshape(-1, 96) if "v" in f0 else None
nc, na = x0.shape[0] - n, x0a.shape[0]
del f0
f1 = pt("forward01.pt")
keys["forward01"] = sorted(f1.keys())
x1 = f1["x"].float().numpy().reshape(-1, 96)
x1a = f1["xa"].float().numpy().reshape(-1, 32)
v1 = f1["v"].float().numpy().reshape(-1, 96) if "v" in f1 else None
del f1
keys["folder"] = sorted(p.name for p in REF.glob("forward*.pt"))
x2 = x2a = None
if (REF / "forward02.pt").exists():
    f2 = pt("forward02.pt")
    x2, x2a = f2["x"].float().numpy().reshape(-1, 96), f2["xa"].float().numpy().reshape(-1, 32)
    keys["forward2_from"] = "forward02.pt (the CPU's saved state after forward 2)"
    del f2
elif v0 is not None and v1 is not None:  # Euler on the CPU's saved model output, its sign and rows checked on forward 1
    fit = f64(x1[nc:]) - (f64(x0[nc:]) + (sv[1] - sv[0]) * f64(v0[-n:]))
    keys["euler_fit_fwd1_max_abs"] = float(np.abs(fit).max())
    if keys["euler_fit_fwd1_max_abs"] < 1e-4:
        x2 = x1.copy()
        x2[nc:] = (x1[nc:].astype(np.float64) + (sv[2] - sv[1]) * v1[-n:].astype(np.float64)).astype(np.float32)
        keys["forward2_from"] = "forward01.pt's model output by the Euler step (video rows only)"
res["cpu_files"] = keys

# b. did the CPU's inputs go in
cpu_prompt = np.load(CPU / "cpu-prompt.npy", allow_pickle=False)
cpu_tags = np.load(CPU / "cpu-tags.npy", allow_pickle=False)
twin_prompt = st(OUT5 % "twin", "prompt").reshape(-1, 5120)
b = {}
for arm in ARMS:
    js = json.load(open(OUT5 % arm + ".json"))
    stg = js.get("stages") or {}
    r = {"errors": stg.get("errors"), "swap": stg.get("swap"), "arrays": len(stg.get("arrays") or {})}
    p = st(OUT5 % arm, "prompt").reshape(-1, 5120)
    r["prompt_rows"] = int(p.shape[0])
    r["prompt_first2288_equal_bf16_of_cpu"] = bool(np.array_equal(p[:2288], bf16(cpu_prompt)))
    r["prompt_first2288_rel_l2_vs_cpu"] = rel(cpu_prompt, p[:2288])
    r["prompt_equal_twin"] = bool(np.array_equal(p, twin_prompt))
    r["pad_rows_max_abs"] = float(np.abs(p[2288:]).max()) if p.shape[0] > 2288 else None
    r["tags_equal_cpu"] = bool(np.array_equal(st(OUT5 % arm, "tags").reshape(-1), cpu_tags))
    if arm != "twin":
        r["own_equal_twin"] = bool(np.array_equal(st(OUT5 % arm, "prompt-own").reshape(-1, 5120), twin_prompt))
    del p
    xin = st(OUT5 % arm, "in-video")
    r["in_picture_rows_rel_l2_vs_cpu"] = rel(x0[:nc], xin[:nc])
    r["in_picture_rows_max_abs_vs_cpu"] = float(np.abs(f64(x0[:nc]) - f64(xin[:nc])).max())
    r["in_video_rows_max_abs_vs_cpu"] = float(np.abs(f64(x0[nc:]) - f64(xin[nc:])).max())
    r["in_audio_rows_max_abs_vs_cpu"] = float(np.abs(f64(x0a) - f64(st(OUT5 % arm, "in-audio")[-na:])).max())
    b[arm] = r
res["b_inputs"] = b


# c. forward 1 and 2 by FWD1-CHECK's formula: the x0 estimate from the state before and after the step
def est(before, after, s0, s1):
    return before.astype(np.float64) + (after.astype(np.float64) - before.astype(np.float64)) * (s0 / (s0 - s1))


def row(c, e, video):
    out = {"rel_l2": rel(c, e), "pcc": pcc(c, e), "best_scale": float(f64(c) @ f64(e) / (f64(e) @ f64(e)))}
    if video:
        cf, ef = c.reshape(47, -1), e.reshape(47, -1)
        out["by_latent_frame"] = {k: r4(rel(cf[i:j], ef[i:j])) for k, (i, j) in {"0-4": (0, 5), "5-8": (5, 9), "9-36": (9, 37), "37-46": (37, 47)}.items()}
    return out


c = {}
c1, c1a = est(x0[nc:], x1[nc:], sv[0], sv[1]), est(x0a, x1a, sa[0], sa[1])
c2 = est(x1[nc:], x2[nc:], sv[1], sv[2]) if x2 is not None else None
c2a = est(x1a, x2a, sa[1], sa[2]) if x2a is not None else None
e1 = {}
for arm in ARMS:
    d0, d1 = st(OUT5 % arm, "dev0-video"), st(OUT5 % arm, "fwd1-video")
    d0a, d1a = st(OUT5 % arm, "dev0-audio")[-na:], st(OUT5 % arm, "fwd1-audio")[-na:]
    e1[arm] = est(d0, d1, sv[0], sv[1])
    r = {"fwd1_video": row(c1, e1[arm], True), "fwd1_audio": row(c1a, est(d0a, d1a, sa[0], sa[1]), False)}
    r["dev0_video_rel_l2_vs_cpu_in"] = rel(x0[nc:], d0)
    r["state_after_fwd1_rel_l2_vs_cpu"] = rel(x1[nc:], d1)
    if arm != "twin":
        r["fwd1_video_vs_twin"] = {"rel_l2": rel(e1["twin"], e1[arm]), "pcc": pcc(e1["twin"], e1[arm])}
    d2, d2a = st(OUT5 % arm, "fwd2-video"), st(OUT5 % arm, "fwd2-audio")[-na:]
    if c2 is not None:
        r["fwd2_video"] = row(c2, est(d1, d2, sv[1], sv[2]), True)
        r["state_after_fwd2_rel_l2_vs_cpu"] = rel(x2[nc:], d2)
    if c2a is not None:
        r["fwd2_audio"] = row(c2a, est(d1a, d2a, sa[1], sa[2]), False)
    c[arm] = r
res["c_forwards"] = c
del e1, c1, c2


# d. the device's final rows against the CPU's, and the device's own row assembly
def norms(x):
    return np.linalg.norm(x.astype(np.float64), axis=1)


def big(x):  # very large rows: norm > 5 x the side's median row norm
    nr = norms(x)
    idx = np.flatnonzero(nr > 5 * np.median(nr))
    return [int(i) for i in idx], {int(i): round(float(nr[i] / np.median(nr)), 1) for i in idx}, float(np.median(nr))


def group(cc, dd, idx):
    cc, dd = cc[idx], dd[idx]
    if len(idx) == 0:
        return {"rows": 0}
    pr = norms(cc - dd) / np.maximum(norms(cc), 1e-12)
    return {"rows": int(len(idx)), "rel_l2": rel(cc, dd), "pcc": pcc(cc, dd), "rows_over_10pct": int((pr > 0.1).sum()),
            "rows_over_30pct": int((pr > 0.3).sum()), "median_row_rel": float(np.median(pr))}


d = {}
dev = twin_prompt[:2288]
bc, bcn, mc = big(cpu_prompt)
bd, bdn, md = big(dev)
pic, txt = np.flatnonzero(cpu_tags == 0), np.flatnonzero(cpu_tags == 1)
calm = np.asarray([i for i in pic if i not in set(bc) | set(bd)])
d["very_large_rows"] = {"cpu": bcn, "device": bdn, "median_norm_cpu": mc, "median_norm_device": md,
                        "tags_cpu_rows": [int(cpu_tags[i]) for i in bc], "tags_device_rows": [int(cpu_tags[i]) for i in bd]}
d["final_rows"] = {"all": group(cpu_prompt, dev, np.arange(2288)), "picture_tagged": group(cpu_prompt, dev, pic),
                   "text_tagged": group(cpu_prompt, dev, txt), "picture_tagged_without_very_large": group(cpu_prompt, dev, calm)}
try:
    runs = st(OUT5 % "twin", "runs").reshape(-1, 2)
    d["runs"] = runs.tolist()
    ids = st(OUT5 % "twin", "pres-input-ids").reshape(-1)
    d["presentation"] = {"ids": int(ids.shape[0]), "pres_tags_equal_cpu": bool(np.array_equal(st(OUT5 % "twin", "pres-tags").reshape(-1), cpu_tags)),
                         "grid_thw": st(OUT5 % "twin", "grid-thw").tolist(), "pixels_shape": list(st(OUT5 % "twin", "pixels").shape),
                         "tag0_first_last": [int(pic[0]), int(pic[-1])], "pos_ids_shape": list(st(OUT5 % "twin", "pos-ids").shape)}
    rr = np.concatenate([np.arange(s, s + ln) for s, ln in runs])
    d["presentation"]["run_rows"] = int(len(rr))
    d["presentation"]["picture_tagged_not_in_runs"] = [int(i) for i in pic if i not in set(rr.tolist())][:12]
    for i, (s, ln) in enumerate(runs):
        d["final_rows"][f"picture_{i + 1}_rows"] = group(cpu_prompt, dev, np.arange(s, s + ln))
    asm = {}
    for key, tk in (("merge-out", "tower-merged"), ("merge-deep0", "tower-deep0"), ("merge-deep1", "tower-deep1"), ("merge-deep2", "tower-deep2")):
        m, t = st(OUT5 % "twin", key), st(OUT5 % "twin", tk)
        t = t.reshape(-1, t.shape[-1])
        m = m.reshape(-1, m.shape[-1])
        one = {"merge_shape": list(m.shape), "tower_shape": list(t.shape), "tower_big_rows": big(t[: len(rr)])[1],
               "picture_rows_equal_tower": bool(np.array_equal(m[rr], t[: len(rr)])), "picture_rows_rel_l2_vs_tower": rel(t[: len(rr)], m[rr])}
        rest = np.setdiff1d(np.arange(m.shape[0]), rr)
        one["other_rows_max_abs"] = float(np.abs(m[rest]).max())
        one["tower_pad_rows_max_abs"] = float(np.abs(t[len(rr):]).max()) if t.shape[0] > len(rr) else None
        asm[key] = one
        del m, t
    d["device_assembly"] = asm
except Exception as e:  # a stage save that is missing is reported, not hidden
    d["stage_read_error"] = repr(e)[:300]
res["d_rows"] = d
del twin_prompt, cpu_prompt

# e. export, level row, stills
lv = {}
sel = "+".join(f"eq(n\\,{i})" for i in PICK)
for arm in ARMS:
    base, mp4 = OUT5 % arm, POST / f"{arm}.mp4"
    tmp = POST / f"{arm}.tmp.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "24", "-i", base + ".yuv", *ENC.split(), str(tmp)], check=True)
    tmp.replace(mp4)
    out = subprocess.run([sys.executable, "-I", str(HERE / "rows1305.py"), "clip", arm, base + ".json", str(mp4), str(W), str(H)], capture_output=True, text=True)
    rj = json.load(open(str(mp4)[:-4] + ".rows.json")) if out.returncode == 0 else {"error": out.stderr[-300:]}
    y = np.memmap(base + ".yuv", dtype=np.uint8, mode="r").reshape(FRAMES, -1)[:, : W * H].mean(axis=1)
    lv[arm] = {"export_five": rj.get("five"), "export_mean_of_five": rj.get("mean_of_five"), "export_clip_mean": rj.get("clip_mean"),
               "lossless_five": [round(float(y[i]), 1) for i in PICK], "lossless_mean_of_five": round(float(np.mean([y[i] for i in PICK])), 1),
               "lossless_clip_mean": round(float(y.mean()), 1), "lossless_min": [int(y.argmin()), round(float(y.min()), 1)], "error": rj.get("error")}
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-i", base + ".yuv",
                    "-vf", f"select='{sel}',scale=448:256,tile=5x1", "-frames:v", "1", str(POST / f"stills-{arm}.png")], check=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", *sum((["-i", str(POST / f"stills-{arm}.png")] for arm in ARMS), []), "-filter_complex", "vstack=inputs=3", str(POST / "stills.png")], check=True)
res["e_level"] = lv
(POST / "post.json").write_text(json.dumps(res, indent=1))


def show(o, pre=""):
    for k, v in o.items():
        if isinstance(v, dict) and any(isinstance(w, dict) for w in v.values()):
            show(v, pre + str(k) + ".")
        else:
            s = json.dumps({a: (round(w, 4) if isinstance(w, float) else w) for a, w in v.items()}) if isinstance(v, dict) else json.dumps(v)
            print(f"{pre}{k}: {s[:420]}")


show(res)
