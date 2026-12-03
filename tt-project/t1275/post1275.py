"""post1275.py: task 1275's reads (steps 5 and 7), by RULE.txt. CPU only; run with python -I through fasth3-cpu.
Reads the clips that exist (a missing clip is said so, never an error), all on the x264 veryfast crf 17 export made
from the lossless frames and decoded back: the level rows of each clip; arm S beside job 477's our-shift clip
(PSNR/PCC, hair-scale and edge-scale detail against the conditioning picture at frames 0, 8, 24, 120, still-pixel
change on the two windows of windows.json, crops, colour over step videos, the pair with its difference); the twin
and job C against main's job 514 (frames sha256, PSNR-Y, PCC, five-frame luma). Writes TABLE.txt, rows.json and
index.html under the page folder. An eye read goes in look.json beside this file (keys crops_no_loss, no_flashing:
true or false; notes) and is folded into rule 3's rows on the next run. No time figures are read or printed."""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import zoneinfo
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

T = Path(__file__).resolve().parent
R = Path("/home/smarton/fasth3/data/t1275")
O = R / "out"
C = Path(os.environ.get("T1275_CMP") or O / "cmp")  # the two overrides and T1275_FAKE are for a dry run of this script only
PAGE = Path(os.environ.get("T1275_PAGE") or "/home/smarton/fasth3/private/lx-ref-dark/shift")
N, PICK, DET, PICS = 158, [0, 40, 79, 120, 157], [0, 8, 24, 120], 125.05
ENC = "-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24".split()
CLIPS = {  # key: (words, lossless frames and record without suffix, width, height)
    "ours": ("our shift, video 12.0 / audio 3.0 (task 1227 arm fp-d, ltx-rt as tested there)", "/home/smarton/fasth3/data/t1227/out/lxd/lxd-fp-d-s44", 1344, 768),
    "S": ("arm S: job 477's request at video shift 6.0 / audio 3.0", O / "lxa/lxa-s6-d-s44", 1344, 768),
    "H": ("arm H: 896x512 x 158 at shifts 12.0 / 3.0", O / "lxa/lxa-hp-d-s44", 896, 512),
    "twin": ("twin: ltx-rt set like main, job 514's request and start noise", O / "twin/twin-fp-d-s44", 1344, 768),
    "main": ("tt-metal main, dynamic length off (task 1257's job 514)", "/home/smarton/fasth3/data/t1257/out/main-fp-d/main-fp-d-s44", 1344, 768),
    "mainc": ("job C: tt-metal main at its own default load line", O / "mainc-fp-d/mainc-fp-d-s44", 1344, 768),
}
for _k, _b in json.loads(os.environ.get("T1275_FAKE") or "{}").items():  # dry run: a clip that exists stands in for one that does not yet
    CLIPS[_k] = (CLIPS[_k][0] + " (DRY RUN: " + _b + ")", _b, CLIPS[_k][2], CLIPS[_k][3])
OUT = []


def p(s=""):
    OUT.append(s)
    print(s[:300])


def have(k):
    _, base, w, h = CLIPS[k]
    y, j = Path(str(base) + ".yuv"), Path(str(base) + ".json")
    return y.is_file() and j.is_file() and y.stat().st_size == w * h * 3 // 2 * N


def run(cmd, data=None):
    return subprocess.run(cmd, input=data, capture_output=True, check=True).stdout


def export(k):
    _, base, w, h = CLIPS[k]
    out = C / f"{k}-crf17.mp4"
    if not out.is_file():
        tmp = C / f"{k}-crf17.tmp.mp4"
        run(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "24",
             "-i", str(base) + ".yuv", *ENC, str(tmp)])
        tmp.rename(out)
    return out


def dec_y(mp4, w, h):  # the export decoded back: uint8 [frames, h, w]
    raw = run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, h * 3 // 2, w)[:, :h]


def dec_rgb(mp4, w, h, vf):
    raw = run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(mp4), "-vf", vf, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def video(out, frames):  # rgb uint8 [n, h, w, 3] -> x264 crf 17
    if Path(out).is_file():
        return
    n, h, w, _ = frames.shape
    tmp = str(out)[:-4] + ".tmp.mp4"
    run(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "24", "-i", "-", *ENC, tmp],
        data=frames.tobytes())
    Path(tmp).rename(out)


def lossless_y(k, t):
    _, base, w, h = CLIPS[k]
    m = np.memmap(str(base) + ".yuv", np.uint8, "r")
    f = w * h * 3 // 2
    return np.asarray(m[t * f:t * f + w * h]).reshape(h, w)


def sha(path):
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            d.update(b)
    return d.hexdigest()


def luma(y8):  # TV-range Y plane -> 0..255 float
    return np.clip((y8.astype(np.float32) - 16.0) * (255.0 / 219.0), 0.0, 255.0)


def bands(y):  # the hair band and the edge band of one frame, squared (task 1260's measure)
    b1 = gaussian_filter(y, 0.8, mode="reflect", truncate=4.0)
    b3 = gaussian_filter(y, 3.0, mode="reflect", truncate=4.0)
    return (y - b1) ** 2, (b1 - b3) ** 2


def psnr_pcc(a, b):  # per frame on Y; a, b: callables t -> uint8 [h, w]
    ps, pc = [], []
    for t in range(N):
        x, y = a(t).astype(np.float32), b(t).astype(np.float32)
        mse = float(np.mean((x - y) ** 2))
        ps.append(99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse))
        pc.append(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]))
    return {"psnr_mean": round(float(np.mean(ps)), 2), "psnr_min": round(float(np.min(ps)), 2), "pcc_mean": round(float(np.mean(pc)), 4),
            "pcc_min": round(float(np.min(pc)), 4)}


def level(k, Y):
    _, base, w, h = CLIPS[k]
    rec = json.load(open(str(base) + ".json"))
    m = Y.reshape(Y.shape[0], -1).mean(1)
    five = [float(m[i]) for i in PICK if i < len(m)]
    noise = rec.get("noise") or (rec.get("noise_sha256") or [{}])[0]
    when = datetime.datetime.fromtimestamp(Path(str(base) + ".json").stat().st_mtime, zoneinfo.ZoneInfo("America/Los_Angeles"))
    return {
        "key": k, "words": CLIPS[k][0], "name": rec.get("name"), "job": rec.get("job"), "commit": rec.get("commit") or rec.get("tree"),
        "size": f"{w}x{h}", "frames": int(len(m)), "five": [round(v, 1) for v in five], "mean_of_five": round(sum(five) / len(five), 1),
        "clip_mean": round(float(m.mean()), 1), "lowest": [round(float(m.min()), 1), int(m.argmin())],
        "holds": sum(five) / len(five) >= 103.0, "above_126": sum(five) / len(five) > 126.0, "low_1257": float(m.mean()) < PICS - 20,
        "video_sigmas": rec.get("video_sigmas"), "audio_sigmas": rec.get("audio_sigmas"), "noise": {x: noise.get(x) for x in ("condition", "video", "audio")},
        "weights": rec.get("dit_weight_mode"), "switches": rec.get("switches"), "attrs": rec.get("attrs"), "warnings": rec.get("warnings"),
        "latent_sha256": rec.get("latent_sha256"), "rendered": when.strftime("%Y-%m-%d %H:%M PST"), "host": rec.get("host") or "blx04",
    }


def gaps(a, b):  # rule 1 between two clips
    g = [abs(x - y) for x, y in zip(a["five"], b["five"])] + [abs(a["clip_mean"] - b["clip_mean"])]
    return [round(x, 1) for x in g], ("differs" if max(g) > 10 else "same level")


def norm(v):
    return json.dumps(v) if isinstance(v, (list, dict)) else str(v)


def differ(mine, theirs):  # each key whose value differs between two flat dicts
    out = []
    for key in sorted(set(mine or {}) | set(theirs or {})):
        a, b = norm((mine or {}).get(key, "(not set)"))[:200], norm((theirs or {}).get(key, "(not set)"))[:200]
        if a != b and str((mine or {}).get(key))[:200] != str((theirs or {}).get(key))[:200]:
            out.append(f"{key}: ours {a} | job 514 {b}")
    return out


def main():
    C.mkdir(parents=True, exist_ok=True)
    PAGE.mkdir(parents=True, exist_ok=True)
    look = json.load(open(T / "look.json")) if (T / "look.json").is_file() else {}
    L, res, made = {}, {}, []
    half = {}
    for k in CLIPS:
        if not have(k):
            p(f"{k} ({CLIPS[k][0]}): no clip")
            continue
        _, base, w, h = CLIPS[k]
        mp4 = export(k)
        L[k] = level(k, dec_y(mp4, w, h))
        shutil.copyfile(mp4, PAGE / f"{k}.mp4")
        sheet = PAGE / f"{k}-sheet.jpg"
        if not sheet.is_file():
            run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-vf", "select='eq(n\\,0)+eq(n\\,40)+eq(n\\,79)+eq(n\\,120)+eq(n\\,157)',scale=448:256,tile=5x1",
                 "-frames:v", "1", str(sheet)])
        r = L[k]
        p(f"{k} ({r['words']}; blx04 job {r['job']}, {str(r['commit'])[:12]}, {r['size']} x {r['frames']}, rendered {r['rendered']}): luma at frames "
          f"0/40/79/120/157 {'/'.join(str(v) for v in r['five'])}, mean of the five {r['mean_of_five']}, clip mean {r['clip_mean']}, lowest "
          f"{r['lowest'][0]} at frame {r['lowest'][1]}; rule 2: {'holds the level' if r['holds'] else 'low'}{' (above 126)' if r['above_126'] else ''}; "
          f"video sigmas {r['video_sigmas']}; weights {r['weights']}")
    res["levels"] = L
    p()

    # arm S beside the our-shift clip
    if "S" in L and "ours" in L:
        w, h = 1344, 768
        Yo, Ys = dec_y(C / "ours-crf17.mp4", w, h), dec_y(C / "S-crf17.mp4", w, h)
        same = L["S"]["noise"] == L["ours"]["noise"]
        g, word = gaps(L["S"], L["ours"])
        sup = psnr_pcc(lambda t: Ys[t], lambda t: Yo[t])
        cases = json.load(open(R / "cases.json"))["ex4"]
        pics = {}
        for which in ("first", "last"):
            im = Image.open(cases[which]).convert("RGB")
            pics[which] = (im.size, np.asarray(im if im.size == (w, h) else im.resize((w, h), Image.LANCZOS), np.uint8))
        py = pics["first"][1].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        ph, pe = (float(x.mean()) for x in bands(py))
        det = {a: {t: [float(x.mean()) / d for x, d in zip(bands(luma(Y[t])), (ph, pe))] for t in DET} for a, Y in (("ours", Yo), ("S", Ys))}
        det_ok = all(det["S"][t][i] >= 0.9 * det["ours"][t][i] for t in DET for i in (0, 1))
        wins = json.load(open(T / "windows.json"))["windows"]
        fl = {}
        for a, Y in (("ours", Yo), ("S", Ys)):
            fl[a] = []
            for q in wins:
                v = Y[:, q["y"]:q["y"] + q["h"], q["x"]:q["x"] + q["w"]].astype(np.float32)
                d = v[1:] - v[:-1]
                fl[a].append([float(np.abs(d).mean()), float(np.abs(d[24:] - d[24:].mean((1, 2), keepdims=True)).mean())])
        fl_ok = all(fl["S"][i][0] <= 1.1 * fl["ours"][i][0] for i in range(len(wins)))

        def row(num_ok, eye):
            if eye is None:
                return f"numbers: {'not worse' if num_ok else 'worse'}; the eye read is not in look.json yet"
            return "not worse" if num_ok and eye else "worse" if not num_ok and not eye else "not settled (numbers and the eye read disagree)"

        res["S"] = {"noise_same_as_job_477": same, "gaps_rule1": g, "level_word": word, "support": sup, "detail": det, "detail_numbers_ok": det_ok,
                    "flicker": fl, "flicker_numbers_ok": fl_ok, "picture_size": list(pics["first"][0]), "look": look}
        p(f"S against our shift: start noise {'the same' if same else 'NOT the same: the pair is not comparable'}; gaps at the five frames and in the "
          f"clip mean {g}: {word}; support: PSNR(Y) mean {sup['psnr_mean']} dB, min {sup['psnr_min']}; PCC(Y) mean {sup['pcc_mean']}, min {sup['pcc_min']}")
        p("S detail, share of the first picture's band energy at frames 0/8/24/120 (1.00 = as much as the picture):")
        for i, nm in ((0, "hair scale"), (1, "edge scale")):
            p(f"  {nm}: our shift " + "/".join(f"{det['ours'][t][i]:.2f}" for t in DET) + "; S " + "/".join(f"{det['S'][t][i]:.2f}" for t in DET)
              + "; S / ours " + "/".join(f"{det['S'][t][i] / det['ours'][t][i]:.2f}" for t in DET) + " (rule: 0.90 or more at each)")
        p(f"  rule 3 detail: {row(det_ok, look.get('crops_no_loss'))}")
        p("S flicker, mean absolute luma change between neighbouring frames on the two static windows (grey levels):")
        for i, q in enumerate(wins):
            p(f"  window x {q['x']} y {q['y']} {q['w']}x{q['h']}: our shift {fl['ours'][i][0]:.3f}, S {fl['S'][i][0]:.3f}, S / ours "
              f"{fl['S'][i][0] / fl['ours'][i][0]:.2f} (rule: 1.10 or less); from frame 24 with each pair's mean step removed: {fl['ours'][i][1]:.3f}, {fl['S'][i][1]:.3f}")
        p(f"  rule 3 flicker: {row(fl_ok, look.get('no_flashing'))}")
        both = L["S"]["holds"] and det_ok and fl_ok and look.get("crops_no_loss") and look.get("no_flashing")
        p(f"  rule 4: S {'holds the level' if L['S']['holds'] else 'is low'}; {'a proposal' if both else 'not a proposal'}")
        if look.get("notes"):
            p(f"  eye read: {look['notes']}")
        # crops at native size: the window of most hair-scale energy on our frame 24, and the first static window's surround
        hmap = bands(luma(Yo[24]))[0]
        ii = np.pad(hmap.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        best = max(((ii[y + 256, x + 256] - ii[y, x + 256] - ii[y + 256, x] + ii[y, x], x, y) for y in range(0, h - 255, 64) for x in range(0, w - 255, 64)))
        boxes = {"detail": (best[1], best[2]), "static": (min(max(wins[0]["x"] - 80, 0), w - 256), min(max(wins[0]["y"] - 80, 0), h - 256))}
        sel = "select='" + "+".join(f"eq(n\\,{t})" for t in DET) + "'"
        fo, fs = dec_rgb(C / "ours-crf17.mp4", w, h, sel), dec_rgb(C / "S-crf17.mp4", w, h, sel)
        for nm, (x, y) in boxes.items():
            rows = [np.concatenate([pics["first"][1][y:y + 256, x:x + 256], fo[i][y:y + 256, x:x + 256], fs[i][y:y + 256, x:x + 256]], axis=1) for i in range(len(DET))]
            Image.fromarray(np.concatenate(rows, axis=0)).save(PAGE / f"crop-{nm}.png")
            made.append((f"crop-{nm}.png", f"native-size crop at x {x}, y {y}, 256x256: first picture | our shift | S; rows: frames 0, 8, 24, 120"))
        res["S"]["crop_boxes"] = boxes
        for k in ("ours", "S"):
            half[k] = dec_rgb(C / f"{k}-crf17.mp4", 672, 384, "scale=672:384")
            st = np.zeros_like(half[k])
            st[1:] = np.clip(np.abs(half[k][1:].astype(np.int16) - half[k][:-1].astype(np.int16)) * 8, 0, 255).astype(np.uint8)
            video(PAGE / f"{k}-with-step.mp4", np.concatenate([half[k], st], axis=1))
            made.append((f"{k}-with-step.mp4", f"{k}: colour over |frame n - frame n-1| x 8, half size"))
        pair(PAGE / "pair-S-ours.mp4", half["ours"], half["S"])
        made.append(("pair-S-ours.mp4", "our shift | S over |our shift - S| x 8 | x 2, half size"))
        del Yo, Ys
    else:
        p("S against our shift: not read (a clip is missing)")
    p()

    # rule 6
    if "S" in L and "H" in L:
        s, hh = L["S"]["holds"], L["H"]["holds"]
        res["reading"] = ("the level follows the shift" if s and not hh else "tied to full size (448x256 holds)" if hh and not s
                          else "both move it" if s and hh else "neither: not the shift, and already low at 896x512")
        p(f"reading by rule 6: S {'holds' if s else 'low'}, H {'holds' if hh else 'low'}: {res['reading']}")
    else:
        p("reading by rule 6: not possible (S or H is missing)")
    p()

    # the twin and job C against main's job 514
    m514 = {}
    try:
        m514 = json.loads(open("/home/smarton/fasth3/data/t1257/out/main-fp-d/setup.jsonl").readline())
    except Exception as e:  # noqa: BLE001
        p(f"job 514's setup record not read: {e}")
    if "main" in L:
        L["main"]["weights"] = m514.get("dit_weight_mode")
        shas = {"main": sha(str(CLIPS["main"][1]) + ".yuv")}
        for k in ("twin", "mainc"):
            if k not in L:
                p(f"{k} against main's job 514: not read (no clip)")
                continue
            shas[k] = sha(str(CLIPS[k][1]) + ".yuv")
            equal = shas[k] == shas["main"]
            Ya, Yb = dec_y(C / f"{k}-crf17.mp4", 1344, 768), dec_y(C / "main-crf17.mp4", 1344, 768)
            ex = psnr_pcc(lambda t: Ya[t], lambda t: Yb[t])
            ll = psnr_pcc(lambda t: lossless_y(k, t), lambda t: lossless_y("main", t))
            g, word = gaps(L[k], L["main"])
            same = L[k]["noise"] == L["main"]["noise"]
            res[k] = {"frames_sha256": shas[k], "main_frames_sha256": shas["main"], "equal": equal, "export": ex, "lossless": ll, "gaps_rule1": g,
                      "level_word": word, "noise_same": same, "latent_sha256": L[k]["latent_sha256"], "main_latent_sha256": L["main"]["latent_sha256"]}
            p(f"{k} against main's job 514: lossless frames {'bit-identical: equal' if equal else 'not bit-identical'} (sha256 {shas[k][:12]} against "
              f"{shas['main'][:12]}; latent {str(L[k]['latent_sha256'])[:12]} against {str(L['main']['latent_sha256'])[:12]}); start noise "
              f"{'the same' if same else 'NOT the same'}; five-frame luma {'/'.join(str(v) for v in L[k]['five'])} against "
              f"{'/'.join(str(v) for v in L['main']['five'])}, gaps with the clip mean {g}: {word}; PSNR(Y) on the exports mean {ex['psnr_mean']} dB, min "
              f"{ex['psnr_min']}, PCC(Y) mean {ex['pcc_mean']}, min {ex['pcc_min']}; on the lossless frames PSNR(Y) mean {ll['psnr_mean']} dB, min "
              f"{ll['psnr_min']}, PCC(Y) mean {ll['pcc_mean']}, min {ll['pcc_min']}")
            del Ya, Yb
            if k == "twin":
                d = differ(L["twin"]["attrs"], m514.get("attrs"))
                res["twin"]["attrs_differ"] = d
                p("  twin's pipeline values that differ from job 514's record (" + str(len(L['twin']['attrs'] or {})) + " keys set beside it): " + ("; ".join(d) if d else "none"))
                p(f"  twin's switches: {json.dumps(L['twin']['switches'])[:900]}")
                p(f"  job 514's switches: {json.dumps(m514.get('switches'))[:400]}")
            else:
                try:
                    c = json.loads(open(O / "mainc-fp-d/setup.jsonl").readline())
                    L["mainc"]["weights"] = c.get("dit_weight_mode")
                    d = differ(c.get("attrs"), m514.get("attrs"))
                    res["mainc"]["attrs_differ"] = d
                    p(f"  job C's pipeline values that differ from job 514's record: {'; '.join(d) if d else 'none'}; weights {c.get('dit_weight_mode')}")
                except Exception as e:  # noqa: BLE001
                    p(f"  job C's setup record not read: {e}")
            for kk in (k, "main"):
                if kk not in half:
                    half[kk] = dec_rgb(C / f"{kk}-crf17.mp4", 672, 384, "scale=672:384")
            pair(PAGE / f"pair-{k}-main.mp4", half["main"], half[k])
            made.append((f"pair-{k}-main.mp4", f"main's job 514 | {k} over |main - {k}| x 8 | x 2, half size"))
    if "ours" in L and "main" in L:
        g, word = gaps(L["ours"], L["main"])
        p(f"for scale, task 1257's pair (ltx-rt as tested, job 477, against main's job 514): gaps {g}: {word}; PSNR(Y) 23.6 dB, PCC(Y) 0.913 (task 1257's TABLE.txt)")
    p()
    p("weights each job loaded: " + "; ".join(f"{k}: {L[k]['weights']}" for k in L))
    (PAGE / "TABLE.txt").write_text("task 1275, by RULE.txt (measures on the x264 veryfast crf 17 exports, decoded back)\n" + "\n".join(OUT) + "\n")
    json.dump(res, open(PAGE / "rows.json", "w"), indent=1, default=str)
    page(L, made)
    print("POST1275: done", len(L), "clips")


def pair(out, a, b):
    if Path(out).is_file():
        return
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    video(out, np.concatenate([np.concatenate([a, b], axis=2), np.concatenate([np.clip(d * 8, 0, 255), np.clip(d * 2, 0, 255)], axis=2).astype(np.uint8)], axis=1))


def page(L, made):
    esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;")  # noqa: E731
    h = ["<!doctype html><meta charset=utf-8><title>LightX2V reference clip of ex4: the card's shift, half size, the twin of main</title>",
         "<style>body{font:14px sans-serif;max-width:1400px;margin:1em auto}video,img{max-width:100%}pre{white-space:pre-wrap;background:#f4f4f4;padding:8px}</style>",
         "<h1>LightX2V plain-reference clip of case ex4: video shift, size, and ltx-rt set like main</h1>",
         "<p>Base H3 with the LightX2V reference adapter, 4 forwards, seed 44, both pictures as plain references. Each clip is the x264 veryfast crf 17 "
         "export of the lossless frames, no sharpen. The pictures' mean luma is 125.05.</p>", "<h2>Table</h2><pre>" + esc("\n".join(OUT)) + "</pre>",
         "<p><a href=TABLE.txt>TABLE.txt</a>, <a href=rows.json>rows.json</a></p>", "<h2>Each clip alone</h2>"]
    for k, r in L.items():
        h.append(f"<h3>{esc(k)}: {esc(r['words'])}</h3><p>rendered {r['rendered']} on {esc(r['host'])} (blx04 job {r['job']}), commit {esc(str(r['commit'])[:12])}, "
                 f"{r['size']} x {r['frames']} frames; mean luma at frames 0/40/79/120/157: {'/'.join(str(v) for v in r['five'])}</p>"
                 f"<video controls loop muted src={k}.mp4></video><br><img src={k}-sheet.jpg>")
    h.append("<h2>Pairs, steps and crops</h2>")
    for f, words in made:
        h.append(f"<p>{esc(words)}</p>" + (f"<video controls loop muted src={f}></video>" if f.endswith(".mp4") else f"<img src={f}>"))
    (PAGE / "index.html").write_text("\n".join(h) + "\n")


if __name__ == "__main__":
    main()
