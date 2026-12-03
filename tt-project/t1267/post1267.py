#!/usr/bin/env python3
"""post1267.py <A|B|table>: task #1267's read of one CPU/twin pair by RULE.txt (sha256 1910cbd121c0), and the table.

A = 448x256 x 124 frames, B = 1344x768 x 39 frames. The CPU side is the authors' code (ref1267.py: frames/%04d.png and
record.json); the twin is the device clip from the same start noise (drive_t1267.py: .yuv and .json). Two forms of each
clip: the lossless frames (judged) and the served export (x264 veryfast crf 17, yuv420p, 24 fps, no sharpen; printed).
Writes pairs/<A|B>/{part.txt,numbers.json,*.mp4,*.png} under the output folder; `table` joins the parts into TABLE.txt.
Run with python_env/bin/python -I from a scratch folder (post1267.sh does). A missing side is said, never an error.
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, uniform_filter

FF = "/usr/bin/ffmpeg"
D = os.environ.get("T1267_DATA", "/home/smarton/fasth3/data/t1267")
OUT = os.environ.get("T1267_OUT", "/home/smarton/fasth3/private/lx-fl-cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
CAD = "/home/smarton/fasth3/private/lightx2v-cadence-cpu/cadence.py"
TOOLS = "/home/smarton/chat-run"
SIZES = {"A": (448, 256, 124, "cpu448", "lx-ex4s-w448x256-n124-f4-e-s44"),
         "B": (1344, 768, 39, "cpu1344", "lx-ex4s-w1344x768-n39-f4-e-s44")}
WIN = {"sign text": (1150, 300, 192), "leaves": (0, 270, 192), "fur": (256, 464, 176)}
X264 = ["-an", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-threads", "4", "-x264-params",
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv", "-r", "24"]
TO_YUV = "scale=out_color_matrix=bt601:out_range=tv:flags=bicubic,format=yuv420p"
BANDS = ("lap", "hair", "edge")


def ff(*a, stdin=None):
    r = subprocess.run([FF, "-v", "error", "-y", "-threads", "4", *a], input=stdin, capture_output=True, timeout=900)
    if r.returncode:
        raise RuntimeError("ffmpeg: " + r.stderr.decode(errors="replace")[-300:])
    return r.stdout


def raw(w, h, path):
    return ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "%dx%d" % (w, h), "-r", "24", "-i", path]


def enc(w, h, yuv, crf, out):
    ff(*raw(w, h, yuv), *X264, "-crf", str(crf), out)


def dec(mp4, out):
    ff("-i", mp4, "-f", "rawvideo", "-pix_fmt", "yuv420p", out)


def luma(yuv, w, h):  # full-range grey levels from the studio-range Y plane
    a = np.fromfile(yuv, np.uint8)
    k = w * h * 3 // 2
    n = a.size // k
    return (a[: n * k].reshape(n, k)[:, : w * h].reshape(n, h, w).astype(np.float32) - 16.0) / 0.859


def rgb(yuv, w, h):
    b = ff(*raw(w, h, yuv), "-vf", "scale=in_color_matrix=bt601:in_range=tv:flags=bicubic,format=rgb24", "-f", "rawvideo", "-")
    return np.frombuffer(b, np.uint8).reshape(-1, h, w, 3)


def cover(img, w, h):  # dark.py's
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def l601(img):
    a = np.asarray(img, np.float32)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def through(img, w, h, crf, stem):  # the placed picture through the clip's own codec: full-range luma
    img.save(stem + ".png")
    ff("-i", stem + ".png", "-vf", TO_YUV, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", stem + ".yuv")
    if crf:
        enc(w, h, stem + ".yuv", crf, stem + ".mp4")
        dec(stem + ".mp4", stem + ".yuv")
    return luma(stem + ".yuv", w, h)[0]


def lap(f):  # first.py's
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def three(f):
    b1 = gaussian_filter(f, 0.8, mode="reflect", truncate=4.0)
    b3 = gaussian_filter(f, 3.0, mode="reflect", truncate=4.0)
    return {"lap": lap(f), "hair": float(((f - b1) ** 2).mean()), "edge": float(((b1 - b3) ** 2).mean())}


def blocks(f, k=32):
    h, w = f.shape
    return f[: h // k * k, : w // k * k].reshape(h // k, k, w // k, k).mean((1, 3)).ravel().astype(np.float64)


def psnr(a, b):
    m = float(((a - b) ** 2).mean())
    return 99.0 if m < 1e-12 else 10 * math.log10(255.0 ** 2 / m)


def pcc(a, b):
    return float(np.corrcoef(a.ravel().astype(np.float64), b.ravel().astype(np.float64))[0, 1])


def box(f):  # dark.py's blur: 5x5 mean
    return uniform_filter(f, 5, mode="nearest")


def fit(x, y, mask=None):
    x, y = (x[mask], y[mask]) if mask is not None else (x.ravel(), y.ravel())
    if x.size < 100:
        return None
    a, b = np.polyfit(x.astype(np.float64), y.astype(np.float64), 1)
    return [float(a), float(b)]


def win(name, w, h):  # first.py's scaling
    x0, y0, s = WIN[name]
    return int(x0 * w / 1344.0), int(y0 * h / 768.0), int(s * w / 1344.0)


def side(L, P, w, h):
    n = L.shape[0]
    last = n - 1
    F = [0, min(8, last), min(24, last), last]
    o = {"frames": n}
    o["D0"] = float((L[0] - P["first"]).mean())
    o["D0_other"] = float((L[0] - P["first_other"]).mean())
    o["M2"] = float(np.polyfit(blocks(P["first"]), blocks(L[0]), 1)[0])
    o["m"] = [float(v) for v in L[:25].mean((1, 2))]
    ref, refl = three(P["first_c"]), three(P["last_c"])
    o["abs"] = {str(f): three(L[f]) for f in F}
    o["share"] = {f: {k: v[k] / ref[k] for k in BANDS} for f, v in o["abs"].items()}
    o["share_last_pic"] = {k: o["abs"][str(last)][k] / refl[k] for k in BANDS}
    o["win"] = {}
    for name in WIN:
        a, b, q = win(name, w, h)
        r = lap(P["first_c"][b:b + q, a:a + q])
        o["win"][name] = {str(f): lap(L[f][b:b + q, a:a + q]) / r for f in F}
    d = L[last] - P["last"]
    o["DL"] = float(d.mean())
    o["DL_other"] = float((L[last] - P["last_other"]).mean())
    o["PL"] = psnr(L[last], P["last"])
    o["PL_nomean"] = psnr(d - d.mean(), np.zeros_like(d))
    o["Q"] = {}
    for name in ("sign text", "leaves"):
        a, b, q = win(name, w, h)
        g = L[:, b:b + q, a:a + q]
        s = g[1:] - g[:-1]
        s = np.abs(s - s.mean((1, 2), keepdims=True)).mean((1, 2))  # s[i] is frame i+1 against frame i
        ns = np.arange(9, n)
        at = ns % 8 == 1
        lo = float(np.median(s[ns[~at] - 1]))
        o["Q"][name] = {"Q": float(np.median(s[ns[at] - 1])) / lo if lo > 0 else float("nan"), "border": int(at.sum())}
    y0, y8, y24, yl = (box(L[f]) for f in F)
    still = (np.abs(y24 - y8) < 3) & (np.abs(yl - y24) < 6)
    o["fit"] = {"0 on first": fit(box(P["first"]), y0), "8 on 0": fit(y0, y8, still), "24 on 0": fit(y0, y24, still),
                "last on 0": fit(y0, yl, still), "last on last picture": fit(box(P["last"]), yl), "still": float(still.mean())}
    return o


def cad(name, w, h, clip, scratch):  # task 1213's R, read by its own script; classes as tt-project/t1267/hf_block.py
    try:
        r = subprocess.run([sys.executable, "-I", "-B", CAD, name, "%dx%d" % (w, h), clip], capture_output=True, text=True,
                           cwd=scratch, timeout=600)
    except Exception as e:  # noqa: BLE001
        return {"R": None, "class": "no read", "low": None, "err": str(e)[:200]}
    for line in r.stdout.splitlines():
        if line.startswith("CAD "):
            j = json.loads(line[4:])
            s = j.get("samples") or [0]
            s = list(s.values()) if isinstance(s, dict) else s
            lim = [v for v in (j.get("R7"), j.get("R9")) if v is not None]
            R = j["R"]
            if min(s) < 4:
                c = "too few"
            elif R < 0.5:
                c = "uneven" if (not lim or R <= 0.8 * min(lim)) else "uneven, not period 8"
            elif R > 0.7:
                c = "even"
            else:
                c = "in between"
            return {"R": float(R), "class": c, "low": j.get("low")}
    return {"R": None, "class": "no read", "low": None, "err": (r.stderr or "")[-200:]}


def g2(v):
    return "n/a" if v is None else "%.2f" % v


def judge(c, t, thin):
    """RULE.txt's judged lines 1 to 5 as (key, same, text, rows printed under it)."""
    J = []
    th = " (THIN)" if thin else ""
    d0, dm = abs(c["D0"] - t["D0"]), abs(c["M2"] - t["M2"])
    J.append(("1", d0 <= 0.6 and dm <= 0.010,
              "frame 0 against the first picture, grey levels: D0 cpu %+.2f twin %+.2f, apart %.2f (bound 0.6); M2 gain cpu %.3f "
              "twin %.3f, apart %.3f (bound 0.010); picture cover-cropped instead: D0 cpu %+.2f twin %+.2f"
              % (c["D0"], t["D0"], d0, c["M2"], t["M2"], dm, c["D0_other"], t["D0_other"]), []))
    mc, mt = np.array(c["m"]), np.array(t["m"])
    k = min(len(mc), len(mt))
    cc, ct = mc[:k] - mc[0], mt[:k] - mt[0]
    dc = float(np.abs(cc[1:] - ct[1:]).max())
    i8, i24 = min(8, k - 1), min(24, k - 1)
    alike = "; both sides move alike by frame 8: the job's own, not the device's" if dc <= 1.0 and min(abs(cc[i8]), abs(ct[i8])) >= 2.0 else ""
    J.append(("2", dc <= 1.0,
              "mean luma of frames 1-24 against frame 0: max |c cpu - c twin| %.2f (bound 1.0); c[8] cpu %+.2f twin %+.2f; c[24] cpu "
              "%+.2f twin %+.2f; max |m cpu - m twin| %.2f%s"
              % (dc, cc[i8], ct[i8], cc[i24], ct[i24], float(np.abs(mc[:k] - mt[:k]).max()), alike), []))
    rows, bad = [], []
    for f in c["share"]:
        cs, ts = c["share"][f], t["share"][f]
        r = {q: cs[q] / ts[q] for q in BANDS}
        rows.append("       frame %3s: " % f + "; ".join("%s cpu %.2f twin %.2f ratio %.2f" % (q, cs[q], ts[q], r[q]) for q in BANDS))
        bad += [(f, q, r[q]) for q in BANDS if not 0.85 <= r[q] <= 1.15]
    how = ""
    if bad:
        how = "differs" if any(b[1] == "lap" for b in bad) else "differs at " + " and ".join(sorted({b[1] + " scale" for b in bad}))
        how = " " + how + ": " + ", ".join("frame %s %s ratio %.2f" % b for b in bad)
    rows.append("       last frame as a share of the last picture's: " + "; ".join(
        "%s cpu %.2f twin %.2f" % (q, c["share_last_pic"][q], t["share_last_pic"][q]) for q in BANDS))
    for name in WIN:
        rows.append("       window %s (Laplacian share, printed): " % name + "; ".join(
            "f%s cpu %.2f twin %.2f" % (f, c["win"][name][f], t["win"][name][f]) for f in c["win"][name]))
    J.append(("3", not bad, "sharpness as a share of the first picture's (lap = Laplacian variance, hair band, edge band; cpu/twin "
              "within 0.85-1.15 at each frame)" + how, rows))
    dl, dp = abs(c["DL"] - t["DL"]), abs(c["PL"] - t["PL"])
    J.append(("4", dl <= 0.6 and dp <= 1.1,
              "last frame against the last picture: DL cpu %+.2f twin %+.2f, apart %.2f (bound 0.6); PL cpu %.2f dB twin %.2f dB, apart "
              "%.2f (bound 1.1); mean difference removed: cpu %.2f twin %.2f dB; picture stretched instead: DL cpu %+.2f twin %+.2f"
              % (c["DL"], t["DL"], dl, c["PL"], t["PL"], dp, c["PL_nomean"], t["PL_nomean"], c["DL_other"], t["DL_other"]), []))
    ca, ta = c["cad"], t["cad"]
    un = [x["class"].startswith("uneven") for x in (ca, ta)]
    diff = (un[0] and ta["class"] == "even") or (un[1] and ca["class"] == "even")
    J.append(("5a", not diff, "cadence R, whole frame at 336x192%s: cpu %s (%s, low %s) twin %s (%s, low %s)"
              % (th, g2(ca["R"]), ca["class"], ca["low"], g2(ta["R"]), ta["class"], ta["low"]), []))
    ok, parts = True, []
    for name in c["Q"]:
        qc, qt = c["Q"][name]["Q"], t["Q"][name]["Q"]
        nb = 0.8 <= qc <= 1.25 and 0.8 <= qt <= 1.25
        ratio = qc / qt if qt else float("nan")
        ok = ok and (nb or 0.67 <= ratio <= 1.5)
        parts.append("%s Q cpu %.2f twin %.2f (%s; %d border frames)"
                     % (name, qc, qt, "no border step on either" if nb else "ratio %.2f, bound 0.67-1.5" % ratio, c["Q"][name]["border"]))
    J.append(("5b", ok, "still-pixel change at frames 8k+1 over the other frames, n >= 9%s: %s" % (th, "; ".join(parts)), []))
    return J


def verdict(J, thin):
    fails = [j[0] for j in J if not j[1]]
    if not fails:
        return "SAME AS THE AUTHORS' CODE"
    if thin and all(f.startswith("5") for f in fails):
        return ("SAME AS THE AUTHORS' CODE on lines 1 to 4; line %s reads differs on thin cadence data: an open point, not the verdict"
                % ", ".join(fails))
    return "DIFFERS on line %s" % ", ".join(fails)


def fits_line(tag, o):
    f = o["fit"]

    def s(v):
        return "n/a" if not v else "%.3f x %+.2f" % (v[0], v[1])
    return ("  fits (printed) %s: frame 0 on the first picture %s; on frame 0 over still pixels (%.0f%% of the frame): frame 8 %s, "
            "frame 24 %s, last %s; last frame on the last picture %s"
            % (tag, s(f["0 on first"]), 100 * f["still"], s(f["8 on 0"]), s(f["24 on 0"]), s(f["last on 0"]), s(f["last on last picture"])))


def solo(tag, o):
    m = np.array(o["m"])
    sh = "; ".join("f%s %s" % (f, "/".join("%.2f" % v[q] for q in BANDS)) for f, v in o["share"].items())
    return ("  %s alone: D0 %+.2f, M2 %.3f; c[8] %+.2f, c[24] %+.2f; shares lap/hair/edge %s; DL %+.2f, PL %.2f dB; R %s (%s); Q %s"
            % (tag, o["D0"], o["M2"], m[min(8, len(m) - 1)] - m[0], m[min(24, len(m) - 1)] - m[0], sh, o["DL"], o["PL"],
               g2(o["cad"]["R"]), o["cad"]["class"], ", ".join("%s %.2f" % (k, v["Q"]) for k, v in o["Q"].items())))


def label(im, text):
    ImageDraw.Draw(im).text((4, 4), text, fill=(255, 255, 0))
    return im


def x8(a, b, k=8):
    return np.clip(np.abs(a.astype(np.int16) - b.astype(np.int16)) * k, 0, 255).astype(np.uint8)


def step(v):  # |frame n - frame n-1| x 8, frame 0 black
    d = np.zeros_like(v)
    d[1:] = x8(v[1:], v[:-1])
    return d


def video(path, fr):
    n, hh, ww, _ = fr.shape
    ff("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (ww, hh), "-r", "24", "-i", "-", "-an", "-c:v", "libx264", "-preset",
       "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "4", path, stdin=fr.tobytes())


def pictures(O, w, h, V, pf, pl):
    """A difference video under each colour video, the pair video, stills and window crops (from the lossless frames)."""
    made = []
    for s, v in V.items():
        video("%s/%s-with-step.mp4" % (O, s), np.concatenate([v, step(v)], axis=1))
        made.append("%s-with-step.mp4 (colour over |frame n - frame n-1| x 8)" % s)
    both = len(V) == 2 and V["cpu"].shape == V["twin"].shape
    if both:
        vc, vt = V["cpu"], V["twin"]
        video("%s/pair.mp4" % O, np.concatenate([np.concatenate([vc, vt], axis=2),
                                                  np.concatenate([x8(vc, vt), x8(vc, vt, 2)], axis=2)], axis=1))
        made.append("pair.mp4 (cpu | twin over |cpu - twin| x 8 | x 2)")
    any_v = next(iter(V.values()))
    last = any_v.shape[0] - 1
    F = [0, min(8, last), min(24, last), last]
    order = [s for s in ("cpu", "twin") if s in V]
    for f in F:
        im = Image.fromarray(np.concatenate([V[s][f] for s in order], axis=1))
        label(im, "%s, frame %d" % (" | ".join(order), f)).save("%s/still-f%03d.png" % (O, f))
    z = 3 if w < 1000 else 1
    for name in WIN:
        a, b, q = win(name, w, h)
        rows = []
        for i, f in enumerate(F):
            pic = np.asarray(pl if i == len(F) - 1 else pf)
            rows.append(np.concatenate([pic[b:b + q, a:a + q]] + [V[s][f][b:b + q, a:a + q] for s in order], axis=1))
        im = Image.fromarray(np.concatenate(rows, axis=0))
        im = im.resize((im.width * z, im.height * z), Image.NEAREST)
        label(im, "picture | %s; frames %s" % (" | ".join(order), F)).save("%s/crop-%s.png" % (O, name.replace(" ", "-")))
    made.append("still-f*.png, crop-*.png (picture | %s; rows frames %s; the last row beside the last picture)" % (" | ".join(order), F))
    return made


def tool(script, args, scratch):
    try:
        r = subprocess.run([sys.executable, "-I", "%s/%s" % (TOOLS, script), *args], capture_output=True, text=True, cwd=scratch,
                           timeout=600)
    except Exception as e:  # noqa: BLE001
        return ["    %s: %s" % (script, str(e)[:200])]
    out = ["    " + ln[:220] for ln in (r.stdout or "").splitlines() if ln.strip()][:40]
    return out or ["    %s: no output (rc %d) %s" % (script, r.returncode, (r.stderr or "")[-200:])]


def facts(rec, tw):
    T, void = [], []
    if rec:
        fw = rec.get("forwards")
        T.append("  cpu record: recipe %s, forwards %s, video sigmas %s, diffusers %s, torch %s, noise sha256 %s"
                 % (rec.get("recipe"), len(fw) if isinstance(fw, list) else fw, rec.get("video_sigmas"), rec.get("diffusers"),
                    rec.get("torch"), [str(x)[:12] for x in (rec.get("noise_sha256") or [])]))
    if tw:
        nz = tw.get("noise") or {}
        res = str(nz.get("result"))
        if not (res == "equal" or res.startswith("replaced by the reference")):
            void.append("start noise: " + res)
        if tw.get("forwards") != 4:
            void.append("twin forwards %s" % tw.get("forwards"))
        if "fl2v_turbo_4step_v1.3" not in str(tw.get("adapter")):
            void.append("twin adapter %s" % tw.get("adapter"))
        if tw.get("error"):
            void.append("twin error: %s" % str(tw.get("error"))[:160])
        T.append("  twin record: job %s, commit %s, start noise: %s; forwards %s (steps %s); adapter %s; warnings %s; reference noise sha256 %s"
                 % (tw.get("job"), str(tw.get("commit"))[:12], res, tw.get("forwards"), tw.get("num_inference_steps"),
                    os.path.basename(str(tw.get("adapter"))), tw.get("warnings") or "none",
                    [str(x)[:12] for x in (nz.get("ref_files_sha256") or [])] if isinstance(nz.get("ref_files_sha256"), list)
                    else str(nz.get("ref_files_sha256"))[:120]))
        for ln in [x for x in (tw.get("log") or []) if any(k in str(x) for k in ("packed sequence", "shift", "sigma"))][:5]:
            T.append("    twin log: " + str(ln)[:200])
    return T, void


def put(path, text):
    with open(path + ".new", "w") as f:
        f.write(text)
    os.replace(path + ".new", path)


def read_size(X):
    w, h, n, arm, twn = SIZES[X]
    S, O = "%s/post/%s" % (D, X), "%s/pairs/%s" % (OUT, X)
    os.makedirs(S, exist_ok=True)
    os.makedirs(O, exist_ok=True)
    rec_p, tw_y, tw_j = "%s/%s/record.json" % (D, arm), "%s/out/lx/%s.yuv" % (D, twn), "%s/out/lx/%s.json" % (D, twn)
    have_c = os.path.exists(rec_p) and os.path.isdir("%s/%s/frames" % (D, arm))
    have_t = os.path.exists(tw_j) and os.path.exists(tw_y) and os.path.getsize(tw_y) >= w * h * 3 // 2
    thin = X == "B"
    T = ["PAIR %s: %dx%d, %d frames; ex4 first and last picture, seed 44; base H3 + LightX2V fl2v v1.3, 4 forwards; cpu = the "
         "authors' code, fp32; twin = our device from the same start noise%s" % (X, w, h, n, "; cadence lines THIN at this length" if thin else "")]
    num = {"size": X, "width": w, "height": h, "have_cpu": have_c, "have_twin": have_t}
    if not (have_c or have_t):
        T.append("  no clip of this size is on disk yet")
        put(O + "/part.txt", "\n".join(T) + "\n")
        print(T[-1])
        return
    rec = json.load(open(rec_p)) if have_c else None
    tw = json.load(open(tw_j)) if have_t else None
    ft, void = facts(rec, tw)
    T += ft
    if not have_c:
        T.append("  the CPU clip is not on disk yet: the twin is read alone, nothing is judged")
    if not have_t:
        T.append("  the twin is not on disk yet: the CPU clip is read alone, nothing is judged")
    if void:
        T.append("  PAIR VOID by the rule: " + "; ".join(void))
    first = Image.open(D + "/inputs/first.jpg").convert("RGB")
    lastp = Image.open(D + "/inputs/last.jpg").convert("RGB")
    pf, pfo = first.resize((w, h), Image.LANCZOS), cover(first, w, h)  # the authors' placement, and the other
    pl, plo = cover(lastp, w, h), lastp.resize((w, h), Image.LANCZOS)
    yuv = {}
    if have_c:
        ff("-framerate", "24", "-i", "%s/%s/frames/%%04d.png" % (D, arm), "-vf", TO_YUV, "-f", "rawvideo", "-pix_fmt", "yuv420p", S + "/cpu.yuv")
        yuv["cpu"] = S + "/cpu.yuv"
    if have_t:
        yuv["twin"] = tw_y
    clips = {}
    for form, crf in (("lossless", 0), ("served", 17)):
        P = {"first": l601(pf), "first_other": l601(pfo), "last": l601(pl), "last_other": l601(plo),
             "first_c": through(pf, w, h, crf, "%s/pic-first-%d" % (S, crf)), "last_c": through(pl, w, h, crf, "%s/pic-last-%d" % (S, crf))}
        num[form] = {}
        Ls = {}
        for s, y in yuv.items():
            mp4 = "%s/%s.exact.mp4" % (S, s) if crf == 0 else "%s/%s.x264.mp4" % (O, s)
            enc(w, h, y, crf, mp4)
            clips[(form, s)] = mp4
            src = y
            if crf:
                src = "%s/%s.dec.yuv" % (S, s)
                dec(mp4, src)
            Ls[s] = luma(src, w, h)
            o = side(Ls[s], P, w, h)
            o["cad"] = cad("%s.%s.%s" % (X, s, form), w, h, y if crf == 0 else mp4, S)
            num[form][s] = o
        T.append("  -- %s --" % ("lossless frames (judged)" if crf == 0 else "served export: x264 veryfast crf 17, yuv420p, 24 fps, no sharpen (printed)"))
        c, t = num[form].get("cpu"), num[form].get("twin")
        if c and t:
            if c["frames"] != t["frames"] or c["frames"] != n:
                T.append("  frame counts: cpu %d, twin %d, planned %d" % (c["frames"], t["frames"], n))
            k = min(c["frames"], t["frames"])
            last = k - 1
            F = [0, min(8, last), min(24, last), last]
            ps = [psnr(Ls["cpu"][i], Ls["twin"][i]) for i in range(k)]
            pc = [pcc(Ls["cpu"][i], Ls["twin"][i]) for i in range(k)]
            num[form]["first_pass"] = {"psnr": {str(f): ps[f] for f in F}, "pcc": {str(f): pc[f] for f in F},
                                       "psnr_mean": float(np.mean(ps)), "pcc_mean": float(np.mean(pc))}
            T.append("  first pass (printed, not judged): cpu against twin on luma, PSNR dB / PCC: "
                     + ", ".join("f%d %.1f / %.3f" % (f, ps[f], pc[f]) for f in F) + "; mean over all frames %.1f / %.3f" % (np.mean(ps), np.mean(pc)))
            J = judge(c, t, thin)
            for j in J:
                T.append("  %-2s %s: %s" % (j[0], j[2], "SAME" if j[1] else "DIFFERS"))
                T += j[3]
            v = "VOID" if void else verdict(J, thin)
            num[form]["lines"] = {j[0]: bool(j[1]) for j in J}
            num[form]["verdict"] = v
            T.append("  %s %s, %s: %s" % ("VERDICT" if crf == 0 else "on the served export", X, form, v))
        else:
            T += [solo(s, o) for s, o in num[form].items()]
        T += [fits_line(s, o) for s, o in num[form].items() if isinstance(o, dict) and "fit" in o]
    if "lines" in num["lossless"] and "lines" in num["served"]:
        other = [k for k, v in num["lossless"]["lines"].items() if num["served"]["lines"].get(k) != v]
        T.append("  served export against lossless frames: " + ("the same outcome on every line" if not other else
                                                                "another outcome on line " + ", ".join(other)))
    try:
        V = {s: rgb(y, w, h) for s, y in yuv.items()}
        T.append("  pictures in pairs/%s/: " % X + "; ".join(pictures(O, w, h, V, pf, pl)) + "; served exports cpu.x264.mp4, twin.x264.mp4")
    except Exception as e:  # noqa: BLE001
        T.append("  pictures not made: %s" % str(e)[:200])
    T.append("  first.py as it prints (lossless, then served):")
    T += tool("first.py", [clips[k] for k in sorted(clips)], S)
    padded = []
    for k in sorted(clips):
        pad = clips[k]
        if n < 124:  # dark.py reads frame 120: the last frame held, as task 1194 did
            pad = "%s/pad-%s" % (S, os.path.basename(clips[k]))
            ff("-i", clips[k], "-vf", "tpad=stop_mode=clone:stop=%d" % (124 - n), *X264, "-crf", "0", pad)
        padded.append(pad)
    T.append("  dark.py as it prints (it cover-crops the first picture; %s):" % ("its frame 120 is the last frame held" if n < 124 else "its frame 120 is frame 120"))
    T += tool("dark.py", [D + "/inputs/first.jpg"] + padded, S)
    put(O + "/numbers.json", json.dumps(num, indent=1, default=float) + "\n")
    put(O + "/part.txt", "\n".join(T) + "\n")
    for ln in T:
        if "VERDICT" in ln or "VOID" in ln or "not on disk" in ln or "served export against" in ln:
            print(ln)


def vb_lines(X):
    got = {}
    for s in ("cpu", "twin"):
        p = "%s/pairs/%s/vb-%s.log" % (OUT, X, s)
        if os.path.exists(p):
            for ln in open(p, errors="replace"):
                if ln.startswith("VB "):
                    got[s] = {k: v for k, v in json.loads(ln[3:]).items() if isinstance(v, (int, float))}
    if not got:
        return ["  VBench (printed): not scored yet"]
    T = ["  VBench on the served exports (printed): " + "; ".join("%s %s" % (s, ", ".join("%s %.4f" % kv for kv in sorted(d.items()))) for s, d in got.items())]
    if len(got) == 2:
        worse = [k for k in got["cpu"] if k in got["twin"] and got["twin"][k] < got["cpu"][k] - 0.02]
        T.append("  twin not worse (no dimension more than 0.02 below the CPU clip's): " + ("yes" if not worse else "no: " + ", ".join(worse)))
    return T


def table():
    T = ["Task #1267: the first+last-frame LightX2V job on base H3, the authors' own code on CPU against our device from the same start noise.",
         "Rule: RULE.txt (sha256 1910cbd121c07d12bacc50c28e5c0f49ae3efd764f513fa4d2e5284cec99b5d9), written before any clip was opened.", ""]
    for X in SIZES:
        p = "%s/pairs/%s/part.txt" % (OUT, X)
        T += open(p).read().splitlines() if os.path.exists(p) else ["PAIR %s: not read yet" % X]
        T += vb_lines(X) + [""]
    notes = HERE + "/table-notes.txt"
    if os.path.exists(notes):
        T += open(notes).read().splitlines()
    put(OUT + "/TABLE.txt", "\n".join(T) + "\n")
    print("TABLE %s/TABLE.txt, %d lines" % (OUT, len(T)))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "table":
        table()
    elif what in SIZES:
        read_size(what)
    else:
        sys.exit("usage: post1267.py <A|B|table>")
