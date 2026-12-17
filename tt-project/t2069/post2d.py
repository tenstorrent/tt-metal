#!/usr/bin/env python3
"""Task 2069, step 2d: CPU post-processing of a device job's clips (no device, no GPU, no speech recognizer).

  fasth3-cpu python post2d.py <O> --arms hold,full,control --seeds 42,43,44 --key hold --ref full --control control \
      --look <dir> --listen <dir> [--out <dir>]

Per seed and arm, from <O>/<arm>-s<seed>.{mp4,wav,json} and <O>/frames/<arm>-s<seed>.yuv (an arm/seed with a file
missing is skipped and named). Writes <out or O>/rows2d.json and rows2d.txt, PNGs into --look, wav excerpts into --listen.
Reused methods:
  sound    wav2076.py (t2076): db(), mid = mean of channels, side = (L-R)/2, librosa.pyin(fmin 70, fmax 500, frame 2048,
           hop 480) voiced share and median f0 per window; copied, so the numbers compare.
  PSNR     deep2076.py yframe()/psnr(): Y plane, float, 255^2 / mse, 99 when identical.
  swim     models/tt_dit/tests/models/ltx/tools/h3_bg_stability.py (the script behind the earlier "background row" in NOTES.md):
           dense_side(), analyze(), bg_mask(), stats(); the body of its pair(), run on the mp4 files, default (BGR grey) reading,
           with the control as the dense clip. ratio_mean = arm swim_mean in the control's mask / control's; ratio_own = arm in its own mask.
  flicker  look2069.py flicker() and flicker_row() at its two still places (price rail, hose reel); copied, because look2069.py
           runs main() on import. luma2069.py and split2069.py and pair2069.sh hold no swim or flicker measure.
"""

import argparse
import importlib.util
import json
import os
import wave
from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

W, H = 1344, 768
FSZ = W * H * 3 // 2
FRAMES = (0, 8, 24, 60, 120, 180, 242)
DIFF_FRAMES = (24, 120, 242)
WIN = {"make": (6.30, 6.58), "carrots": (6.58, 6.93), "instantly": (7.26, 7.94), "rabbit line": (4.20, 8.65)}
PLACES = {"rail": (1190, 219, 136, 42), "reel": (620, 428, 61, 34)}  # x, y, w, h: look2069.py
BGSTAB = Path(__file__).resolve().parents[2] / "models/tt_dit/tests/models/ltx/tools/h3_bg_stability.py"
EARLIER = {k: f"/home/smarton/fasth3/data/t2069/out/{k}/control-s42.json" for k in ("full1", "coarse1")}


def rnd(v, n=3):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), n)


# ---- sound (wav2076.py) ----
def read_wav(p):
    with wave.open(str(p)) as w:
        ch, sr = w.getnchannels(), w.getframerate()
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, ch), sr


def db(x):
    return 20 * np.log10(max(float(np.sqrt(np.mean(x**2))), 1e-9))


def sound_rows(x16, sr):
    x = x16.astype(np.float64) / 32768.0
    m, side = x.mean(1), (x[:, 0] - x[:, -1]) / 2
    f0, vf, _ = librosa.pyin(m.astype(np.float32), fmin=70, fmax=500, sr=sr, frame_length=2048, hop_length=480)
    t = np.arange(len(f0)) * 480 / sr
    out = {}
    for name, (a, b) in {"clip": (0, len(m) / sr), **WIN}.items():
        sl, k = slice(int(a * sr), int(b * sr)), (t >= a) & (t < b)
        v = vf[k]
        out[name] = {
            "level_dbfs": rnd(db(m[sl]), 2),
            "voiced": rnd(v.mean() if len(v) else float("nan"), 2),
            "f0_hz": rnd(np.nanmedian(f0[k][v]) if v.any() else float("nan"), 0),
            "side_minus_mid_db": rnd(db(side[sl]) - db(m[sl]), 2),
            "peak": rnd(np.abs(x[sl]).max(), 4),
        }
    out["clip"]["clipped"] = int((np.abs(x16.astype(np.int32)) >= 32767).sum())
    return out


# ---- picture (deep2076.py) ----
def yview(path):
    n = Path(path).stat().st_size // FSZ
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(n, H * 3 // 2, W))[:, :H, :]


def yf(y, i):
    return y[i].astype(np.float64)


def psnr(a, b):
    m = ((a - b) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255**2 / m)


def psnr_rows(ya, yb):
    return {str(i): rnd(psnr(yf(ya, i), yf(yb, i)), 2) for i in FRAMES if i < min(len(ya), len(yb))}


# ---- flicker (look2069.py) ----
def flicker(y, box):
    x, t, w, h = box
    r = y[:, t : t + h, x : x + w].astype(np.int16)
    return np.abs(r[1:] - r[:-1]).mean(axis=(1, 2))  # d[i] is the change into frame i + 1


def flicker_row(d):
    by17 = d[np.arange(16, len(d), 17)]
    rest = np.delete(d, np.arange(16, len(d), 17))
    return {
        "mean_from_f24": rnd(d[23:].mean()),
        "median": rnd(np.median(d)),
        "into_f17_34_51_etc_mean": rnd(by17.mean()),
        "other_frames_mean": rnd(rest.mean()),
    }


# ---- swim (h3_bg_stability.py) ----
def load_bg():
    spec = importlib.util.spec_from_file_location("h3_bg_stability", BGSTAB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def swim_rows(bg, ctl_mp4, arm_mp4):
    """arm_mp4: {arm: path}; the control clip is the dense side. Same steps as pair() in h3_bg_stability.py."""
    dn, mask = bg.dense_side(str(ctl_mp4))
    sd = bg.stats(dn, mask)
    out = {}
    for arm, p in arm_mp4.items():
        if Path(p) == Path(ctl_mp4):
            out[arm] = {
                "valid": sd["valid"],
                "swim_mean": sd.get("swim_mean"),
                "ratio_mean": 1.0,
                "ratio_own": 1.0,
                "stride": sd.get("stride"),
            }
            continue
        ar = bg.analyze(str(p), dn["stride"])
        if len(ar["flow"]) != len(dn["flow"]) or ar["tex"].shape[1:] != dn["tex"].shape[1:]:
            out[arm] = {"valid": False, "why": "frame count or size differs"}
            continue
        own_mask = bg.bg_mask(ar)
        own, sa = bg.stats(ar, own_mask), bg.stats(ar, mask)
        r = {
            "valid": bool(sd["valid"] and sa["valid"]),
            "stride": dn["stride"],
            "mask_iou": rnd((mask & own_mask).sum() / max((mask | own_mask).sum(), 1)),
        }
        if r["valid"]:
            r.update(
                swim_mean=sa["swim_mean"],
                swim_p95=sa["swim_p95"],
                ratio_mean=rnd(sa["swim_mean"] / max(sd["swim_mean"], 1e-6)),
            )
            if own["valid"]:
                r["ratio_own"] = rnd(own["swim_mean"] / max(sd["swim_mean"], 1e-6))
        out[arm] = r
        del ar
    out["_control_dense"] = {k: sd.get(k) for k in ("valid", "swim_mean", "swim_p95", "stride", "pairs")}
    return out


# ---- pictures ----
def stills_png(ys, seed, path):
    arms, cw, ch, lab = list(ys), 280, 160, 14
    fr = [i for i in FRAMES if i < min(len(y) for y in ys.values())]
    img = Image.new("L", (cw * len(fr), (ch + lab) * len(arms)), 0)
    d = ImageDraw.Draw(img)
    for r, arm in enumerate(arms):
        for c, i in enumerate(fr):
            tile = Image.fromarray(np.ascontiguousarray(ys[arm][i])).resize((cw, ch), Image.BOX)
            img.paste(tile, (c * cw, r * (ch + lab) + lab))
            d.text((c * cw + 2, r * (ch + lab) + 1), f"{arm} s{seed} f{i} (Y)", fill=255)
    img.save(path)


def best_crop(d, s=256, step=32):
    """Top-left (y, x) of the s x s window with the largest mean difference (integral image)."""
    ii = np.pad(d.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    yy, xx = np.arange(0, H - s + 1, step)[:, None], np.arange(0, W - s + 1, step)[None, :]
    tot = ii[yy + s, xx + s] - ii[yy, xx + s] - ii[yy + s, xx] + ii[yy, xx]
    i, j = np.unravel_index(tot.argmax(), tot.shape)
    return int(yy[i, 0]), int(xx[0, j])


def diffs_png(ys, pairs, seed, path):
    """Per pair a row of cells (one per frame): |a - b| x8 downscaled with the crop box, then that crop at 2x."""
    cw, sh, ch, lab = 640, 366, 512, 14
    pairs = [(a, b) for a, b in pairs if a in ys and b in ys and a != b]
    fr = [i for i in DIFF_FRAMES if i < min(len(y) for y in ys.values())]
    if not pairs or not fr:
        return None
    cell = lab + sh + ch + 4
    img = Image.new("RGB", (cw * len(fr), cell * len(pairs)), 0)
    d = ImageDraw.Draw(img)
    for r, (a, b) in enumerate(pairs):
        for c, i in enumerate(fr):
            df = np.abs(yf(ys[a], i) - yf(ys[b], i))
            amp = np.clip(df * 8, 0, 255).astype(np.uint8)
            y0, x0 = best_crop(df)
            small = Image.fromarray(amp).resize((cw, sh), Image.BOX).convert("RGB")
            k = cw / W
            ImageDraw.Draw(small).rectangle([x0 * k, y0 * k, (x0 + 256) * k, (y0 + 256) * k], outline=(255, 0, 0))
            big = Image.fromarray(np.repeat(np.repeat(amp[y0 : y0 + 256, x0 : x0 + 256], 2, 0), 2, 1))
            ox, oy = c * cw, r * cell
            img.paste(small, (ox, oy + lab))
            img.paste(big.convert("RGB"), (ox + (cw - 512) // 2, oy + lab + sh + 2))
            d.text((ox + 2, oy + 1), f"s{seed} |{a} - {b}| Y x8, frame {i}; crop y{y0} x{x0} 2x", fill=(255, 255, 255))
    img.save(path)
    return path


def words_png(wavs, seed, path):
    t0, t1, n = 6.2, 8.0, len(wavs)
    fig, ax = plt.subplots(2 * n, 1, figsize=(16, 4.2 * n), sharex=True, gridspec_kw={"height_ratios": [3, 1] * n})
    for k, (arm, (x16, sr)) in enumerate(wavs.items()):
        y = (x16.astype(np.float64).mean(1) / 32768.0)[int(t0 * sr) : int(t1 * sr)]
        ax[2 * k].specgram(y, NFFT=1024, Fs=sr, noverlap=896, cmap="magma", vmin=-110, vmax=-30, xextent=(t0, t1))
        ax[2 * k].set_ylim(0, 8000)
        ax[2 * k].set_title(
            f"{arm} s{seed}: mid signal, 0-8 kHz (word windows from the seed-42 dense clip)", fontsize=9
        )
        ax[2 * k + 1].plot(np.arange(len(y)) / sr + t0, y, lw=0.4, color="k")
        ax[2 * k + 1].set_ylim(-1, 1)
        for w in ("make", "carrots", "instantly"):
            a, b = WIN[w]
            for e in (a, b):
                ax[2 * k].axvline(e, color="w", lw=0.6, ls=":")
                ax[2 * k + 1].axvline(e, color="r", lw=0.6, ls=":")
            ax[2 * k].text((a + b) / 2, 7400, w, color="w", ha="center", fontsize=9)
    ax[-1].set_xlabel("s")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---- table ----
def f(v, spec=""):
    return "-" if v is None else format(v, spec)


def table(rows, seeds, arms, key, ref, ctl, facts):
    L = []
    for s in seeds:
        r = rows["seeds"].get(str(s))
        if not r:
            continue
        L.append(f"== seed {s}")
        L.append("sound: arm | window | level dBFS | voiced | f0 Hz | side-mid dB | peak | clipped (whole clip)")
        for arm, a in r["arms"].items():
            for w, v in a["sound"].items():
                L.append(
                    f"  {arm:8s} {w:12s} {f(v['level_dbfs'], '7.2f')} {f(v['voiced'], '5.2f')} {f(v['f0_hz'], '5.0f')} {f(v['side_minus_mid_db'], '7.2f')} {f(v['peak'], '7.4f')}"
                    + (f" {v['clipped']}" if "clipped" in v else "")
                )
        L.append(f"Y-PSNR dB, frame | {key} vs {ref} | {ref} vs {ctl}")
        for i in FRAMES:
            L.append(
                f"  {i:4d} | {f(r['psnr_key_ref'].get(str(i)), '6.2f')} | {f(r['psnr_ref_control'].get(str(i)), '6.2f')}"
            )
        L.append(
            "per arm: swim_mean | ratio vs control (control mask) | ratio own mask | mask_iou | flicker rail mean_f24 (x control) | reel mean_f24 (x control)"
        )
        for arm, a in r["arms"].items():
            sw, fl = a.get("swim", {}), a["flicker"]
            fr = lambda p: f"{f(fl[p]['mean_from_f24'], '.3f')} (x{f(fl[p].get('ratio_to_control'), '.2f')})"
            L.append(
                f"  {arm:8s} {f(sw.get('swim_mean'), '.4f')} | {f(sw.get('ratio_mean'), '.3f')} | {f(sw.get('ratio_own'), '.3f')} | {f(sw.get('mask_iou'), '.3f')} | {fr('rail')} | {fr('reel')}"
            )
        L.append(
            "seconds (single-clip): "
            + "; ".join(
                f"{arm} call_s {f(a['seconds']['call_s'])} forward_s {f(a['seconds']['forward_s'])}"
                for arm, a in r["arms"].items()
            )
        )
        L.append(
            f"same noise across arms: {r['same_noise']}; control frames_sha256 {r['control_frames_sha256'][:16] if r['control_frames_sha256'] else None}; arms with frames identical to control: {r['frames_same_as_control']}"
        )
    L.append("== key-unset check, seed 42 control frames_sha256: " + json.dumps(facts))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("O")
    ap.add_argument("--arms", default="hold,full,control")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--key", default="hold")
    ap.add_argument("--ref", default="full")
    ap.add_argument("--control", default="control")
    ap.add_argument("--look", required=True)
    ap.add_argument("--listen", required=True)
    ap.add_argument("--out", help="folder for rows2d.json/.txt (default: O)")
    a = ap.parse_args()
    O, arms, seeds = Path(a.O), a.arms.split(","), [int(s) for s in a.seeds.split(",")]
    out, look, listen = Path(a.out or O), Path(a.look), Path(a.listen)
    for d in (out, look, listen):
        d.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    import cv2

    cv2.setNumThreads(min(4, int(os.environ["OMP_NUM_THREADS"])))
    bg = load_bg()
    rows, skipped = {"args": vars(a), "seeds": {}, "skipped": []}, []
    for s in seeds:
        fl = {
            arm: {
                e: (O / f"{arm}-s{s}.{e}" if e != "yuv" else O / "frames" / f"{arm}-s{s}.yuv")
                for e in ("mp4", "wav", "json", "yuv")
            }
            for arm in arms
        }
        have = []
        for arm in arms:
            miss = [str(p.name) for p in fl[arm].values() if not p.exists()]
            if miss:
                skipped.append(f"{arm}-s{s}: missing {', '.join(miss)}")
                print("SKIP", skipped[-1], flush=True)
            else:
                have.append(arm)
        if not have:
            continue
        js = {arm: json.loads(fl[arm]["json"].read_text()) for arm in have}
        ys = {arm: yview(fl[arm]["yuv"]) for arm in have}
        wavs = {arm: read_wav(fl[arm]["wav"]) for arm in have}
        r = {"arms": {arm: {} for arm in have}}
        for arm in have:
            print(f"s{s} {arm}: sound, flicker", flush=True)
            r["arms"][arm]["sound"] = sound_rows(*wavs[arm])
            r["arms"][arm]["flicker"] = {p: flicker_row(flicker(ys[arm], box)) for p, box in PLACES.items()}
            r["arms"][arm]["seconds"] = {
                "label": "single-clip",
                "call_s": js[arm].get("call_s"),
                "forward_s": js[arm].get("forward_s"),
                "step_gaps": js[arm].get("step_gaps"),
                "job": js[arm].get("job"),
            }
            r["arms"][arm]["frames_sha256"] = js[arm].get("frames_sha256")
        c = a.control
        if c in have:
            for arm in have:
                for p in PLACES:
                    cf, af = r["arms"][c]["flicker"][p], r["arms"][arm]["flicker"][p]
                    af["ratio_to_control"] = (
                        rnd(af["mean_from_f24"] / cf["mean_from_f24"]) if cf["mean_from_f24"] else None
                    )
                    af["median_ratio_to_control"] = rnd(af["median"] / cf["median"]) if cf["median"] else None
            print(f"s{s}: swim (control is the dense clip)", flush=True)
            sw = swim_rows(bg, fl[c]["mp4"], {arm: fl[arm]["mp4"] for arm in have})
            for arm in have:
                r["arms"][arm]["swim"] = sw[arm]
            r["swim_control_dense"] = sw["_control_dense"]
        k_, f_ = a.key, a.ref
        r["psnr_key_ref"] = psnr_rows(ys[k_], ys[f_]) if k_ in have and f_ in have else {}
        r["psnr_ref_control"] = psnr_rows(ys[f_], ys[c]) if f_ in have and c in have else {}
        noises = {json.dumps(js[arm].get("noise"), sort_keys=True) for arm in have}
        r["same_noise"] = len(noises) == 1
        r["control_frames_sha256"] = js[c].get("frames_sha256") if c in have else None
        r["frames_same_as_control"] = [
            arm for arm in have if arm != c and c in have and js[arm].get("frames_sha256") == js[c].get("frames_sha256")
        ]
        rows["seeds"][str(s)] = r
        print(f"s{s}: pictures, listening copies", flush=True)
        stills_png(ys, s, look / f"s{s}-stills.png")
        diffs_png(ys, [(k_, f_), (f_, c)], s, look / f"s{s}-diffs.png")
        words_png(wavs, s, look / f"s{s}-words.png")
        for arm in have:
            x16, sr = wavs[arm]
            with wave.open(str(listen / f"s{s}-{arm}-4.20-8.65s.wav"), "wb") as w:
                w.setnchannels(x16.shape[1]), w.setsampwidth(2), w.setframerate(sr)
                w.writeframes(np.ascontiguousarray(x16[int(4.20 * sr) : int(8.65 * sr)]).tobytes())
    facts = {}
    for name, p in {"this_job": None, **EARLIER}.items():
        facts[name] = (
            rows["seeds"].get("42", {}).get("control_frames_sha256")
            if p is None
            else (json.loads(Path(p).read_text()).get("frames_sha256") if Path(p).exists() else None)
        )
    facts["equal_full1"] = facts["this_job"] is not None and facts["this_job"] == facts["full1"]
    facts["equal_coarse1"] = facts["this_job"] is not None and facts["this_job"] == facts["coarse1"]
    facts = {k: (v[:16] if isinstance(v, str) else v) for k, v in facts.items()}
    rows["skipped"], rows["key_unset_check_seed42"] = skipped, facts
    (out / "rows2d.json").write_text(json.dumps(rows, indent=1))
    txt = table(rows, seeds, arms, a.key, a.ref, a.control, facts)
    if skipped:
        txt += "\nSKIPPED: " + "; ".join(skipped)
    (out / "rows2d.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
