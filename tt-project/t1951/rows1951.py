"""Task 1951: the table of one timed job (floor off against floor on, same noise) and the judge against the pass line
of NOTES.md. CPU only. Run on blx04 as: fasth3-cpu python rows1951.py <out folder of the job> [--picture home.png]

Reads <out>/{off,on}/rows.jsonl, ykeys-<block>-s<seed>.npy (raw Y planes of frames 0, 8, 24, 120, 242, tv range),
clip-<block>-s<seed>.mp4, audio-<block>-s<seed>.npy. Writes <out>/table.json and prints the lines.
luma lines are read on raw clips; the serving host corrects them for users.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops
from scipy.ndimage import uniform_filter

ROOT = Path("/home/smarton/fasth3/tt-metal")
KEYS_AT = (0, 8, 24, 120, 242)
W, H = 1344, 768


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rows(folder):
    p = folder / "rows.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def pic_y(im):
    a = np.asarray(im.convert("RGB"), dtype=np.float32)
    return 16.0 + (65.481 * a[..., 0] + 128.553 * a[..., 1] + 24.966 * a[..., 2]) / 255.0


def hair(y):  # hair-scale detail: mean distance of a pixel from its 5 px box mean
    y = y.astype(np.float32)
    return float(np.abs(y - uniform_filter(y, 5)).mean())


def edge(y):  # edge-scale detail: mean gradient length of the 5 px box mean
    s = uniform_filter(y.astype(np.float32), 5)
    gy, gx = np.gradient(s)
    return float(np.hypot(gx, gy).mean())


def psnr(a, b):
    d = a.astype(np.float32) - b.astype(np.float32)
    mse = float(np.mean(d * d, dtype=np.float64))
    return 99.0 if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def pcc(a, b):
    return float(np.corrcoef(a.astype(np.float32).ravel(), b.astype(np.float32).ravel())[0, 1])


def seconds(clips):
    """Mean seconds of the timed clips: the whole clip, each stage, each forward (step ends apart)."""
    if not clips:
        return None
    wall = [c["wall_s"] for c in clips]
    sec = {k: round(float(np.mean([c["sections_s"].get(k, 0) for c in clips])), 3) for k in clips[0]["sections_s"]}
    steps = np.array([c["step_end_s"] for c in clips], dtype=np.float64)
    fwd = np.diff(np.concatenate([np.zeros((len(clips), 1)), steps], axis=1), axis=1).mean(0)
    seq = sorted({tuple(c["seq"]) for c in clips if c.get("seq")})
    packed = sorted(
        {
            l[1].split("packed sequence", 1)[1].strip()[:60]
            for c in clips
            for l in c.get("lines", [])
            if "packed sequence" in l[1]
        }
    )
    stages = sum(sec.values())
    return {
        "n": len(clips),
        "wall_s": round(float(np.mean(wall)), 3),
        "wall_each": wall,
        "stages_s": sec,
        "residue_s": round(float(np.mean(wall)) - stages, 3),  # the clip minus its named stages
        "forwards_s": [round(float(v), 3) for v in fwd],  # small 1-3, upscale + full 1, full 2
        "full2_each": [round(c["step_end_s"][-1] - c["step_end_s"][-2], 3) for c in clips],
        "seq": seq,
        "packed": packed,
        "load1": [c["before"]["load1"] for c in clips],
        "aiclk": [c["before"].get("aiclk") for c in clips][:1],
        "misses": sorted({json.dumps(c.get("misses")) for c in clips})[:2],
        "export_s": [c.get("export_s") for c in clips],
    }


def picture_rows(folder, block, c, picture):
    k = folder / f"ykeys-{block}-s{c['seed']}.npy"
    if not k.exists():
        return None
    y = np.load(k)
    n = c["shift"]
    first, last = pic_y(ImageChops.offset(picture, 16 * n, 0)), pic_y(ImageChops.offset(picture, 16 * n + 8, 0))
    out = {"luma": {}, "hair": {}, "edge": {}}
    for i, f in enumerate(KEYS_AT[:4]):
        out["luma"][f] = round(float(y[i].mean() - first.mean()), 2)
        out["hair"][f] = round(100 * hair(y[i]) / hair(first), 1)
        out["edge"][f] = round(100 * edge(y[i]) / edge(first), 1)
    out["first_psnr"] = round(psnr(y[0], first), 2)
    out["last_psnr"] = round(psnr(y[4], last), 2)
    out["last_luma"] = round(float(y[4].mean() - last.mean()), 2)
    return out, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--picture", default="/home/smarton/fasth3/data/t1912/in/home.png")
    ap.add_argument("--no-clips", action="store_true", help="skip the measures that decode the mp4s")
    a = ap.parse_args()
    out = Path(a.out)
    picture = Image.open(a.picture).convert("RGB")
    if picture.size != (W, H):
        print(f"picture is {picture.size}, not {W}x{H}: the picture rows assume the pipeline's resize is LANCZOS")
        picture = picture.resize((W, H), Image.LANCZOS)
    m1923 = _mod("m1923", ROOT / "tt-project/t1923/measure1923.py")
    r1886 = _mod("r1886", ROOT / "tt-project/t1886/rows1886.py")
    bg = _mod("bg", ROOT / "tt-project/worktrees/t1951/models/tt_dit/tests/models/ltx/tools/h3_bg_stability.py")
    data = {p: rows(out / p) for p in ("off", "on")}
    table = {"out": str(out), "load": {p: next((r for r in data[p] if r.get("kind") == "load"), None) for p in data}}
    table["cuts"] = {p: [r for r in data[p] if r.get("kind") in ("cut", "block-failed", "failed")] for p in data}
    blocks = []
    for r in data["off"]:
        if r.get("kind") == "clip" and r["block"] not in blocks:
            blocks.append(r["block"])
    table["blocks"] = {}
    fails = []
    for b in blocks:
        tb = {"seconds": {}, "seeds": {}}
        clips = {p: [r for r in data[p] if r.get("kind") == "clip" and r["block"] == b and r["timed"]] for p in data}
        for p in data:
            tb["seconds"][p] = seconds(clips[p])
        so, sn = tb["seconds"]["off"], tb["seconds"]["on"]
        if so and sn:
            tb["saved_s"] = round(so["wall_s"] - sn["wall_s"], 3)
            tb["saved_denoise_s"] = round(so["stages_s"].get("denoising", 0) - sn["stages_s"].get("denoising", 0), 3)
            tb["saved_full2_s"] = round(so["forwards_s"][-1] - sn["forwards_s"][-1], 3)
            tb["saved_forwards_s"] = [round(x - y, 3) for x, y in zip(so["forwards_s"], sn["forwards_s"])]
        for c in clips["off"]:
            s = c["seed"]
            d = next((x for x in clips["on"] if x["seed"] == s), None)
            row = {}
            po = picture_rows(out / "off", b, c, picture)
            pn = picture_rows(out / "on", b, d, picture) if d else None
            if po:
                row["off"] = po[0]
            if pn:
                row["on"] = pn[0]
            if po and pn:
                row["on_vs_off"] = {
                    "psnr": {f: round(psnr(po[1][i], pn[1][i]), 2) for i, f in enumerate(KEYS_AT)},
                    "pcc": {f: round(pcc(po[1][i], pn[1][i]), 4) for i, f in enumerate(KEYS_AT)},
                }
                row["same_sha"] = c.get("sha") == d.get("sha")
            for p, folder, cc in (("off", out / "off", c), ("on", out / "on", d)):
                if cc is None:
                    continue
                au = folder / f"audio-{b}-s{s}.npy"
                if au.exists() and cc.get("audio"):
                    x = np.load(au).astype(np.float64)
                    x = x if x.ndim == 2 else x.reshape(1, -1)
                    st = r1886.sound_stats(x, cc["audio"]["rate"])
                    row.setdefault("sound", {})[p] = {
                        k: st[k] for k in ("rms_db", "peak_db", "clipped_samples", "noise_floor_db")
                    }
                mp4 = folder / f"clip-{b}-s{s}.mp4"
                if mp4.exists() and not a.no_clips:
                    row.setdefault("flicker", {})[p] = round(m1923.flick(str(mp4))["still_quarter"], 4)
            if (
                d
                and not a.no_clips
                and (out / "off" / f"clip-{b}-s{s}.mp4").exists()
                and (out / "on" / f"clip-{b}-s{s}.mp4").exists()
            ):
                pr = bg.pair(str(out / "off" / f"clip-{b}-s{s}.mp4"), str(out / "on" / f"clip-{b}-s{s}.mp4"))
                row["bg_pair"] = {k: pr.get(k) for k in ("valid", "ratio_mean", "ratio_own", "why")}
                for side, name in (("dense", "off"), ("arm", "on")):
                    st = pr.get(side) or {}
                    row["bg_pair"][name] = {
                        k: st.get(k)
                        for k in ("valid", "swim_mean", "swim_p95", "cam_px", "static_frac", "mask_iou", "why")
                        if k in st
                    }
            # the pass line, per seed, on against off
            j = {}
            if "on" in row and "off" in row:
                j["luma"] = max(abs(row["on"]["luma"][f] - row["off"]["luma"][f]) for f in KEYS_AT[:4]) <= 2.0
                j["hair"] = min(row["on"]["hair"][f] / max(row["off"]["hair"][f], 1e-6) for f in KEYS_AT[:4]) >= 0.90
                j["edge"] = min(row["on"]["edge"][f] / max(row["off"]["edge"][f], 1e-6) for f in KEYS_AT[:4]) >= 0.90
                j["last_psnr"] = row["on"]["last_psnr"] >= row["off"]["last_psnr"] - 1.0
            if "flicker" in row and len(row["flicker"]) == 2:
                j["flicker"] = row["flicker"]["on"] <= 1.10 * row["flicker"]["off"]
            if row.get("bg_pair", {}).get("valid"):
                j["background"] = row["bg_pair"]["ratio_mean"] <= 1.10
            elif "bg_pair" in row:
                j["background"] = None  # not scored: no still background found
            if "sound" in row and len(row["sound"]) == 2:
                j["sound_level"] = abs(row["sound"]["on"]["rms_db"] - row["sound"]["off"]["rms_db"]) <= 0.5
                j["clipping"] = row["sound"]["on"]["clipped_samples"] <= row["sound"]["off"]["clipped_samples"]
            row["judge"] = j
            fails += [f"{b} s{s} {k}" for k, v in j.items() if v is False]
            tb["seeds"][s] = row
        tb["speed_pass"] = tb.get("saved_s") is not None and tb["saved_s"] >= 0.05
        table["blocks"][b] = tb
    table["fails"] = fails
    (out / "table.json").write_text(json.dumps(table, indent=1))
    for p in ("off", "on"):
        ld = table["load"][p] or {}
        print(
            f"LOAD {p}: floor {ld.get('floor')} rows {ld.get('floor_rows')} load_s {ld.get('load_s')} load1 {ld.get('load1')} aiclk {ld.get('aiclk')} host {ld.get('host')} ladder {str(ld.get('ladder_near'))[:60]}"
        )
        for c in table["cuts"][p]:
            print(
                f"CUT {p}: {json.dumps({k: c.get(k) for k in ('kind', 'block', 'why', 'left_s', 'timed', 'error')})[:240]}"
            )
    for b, tb in table["blocks"].items():
        for p in ("off", "on"):
            s = tb["seconds"][p]
            if s:
                print(
                    f"SEC {b} {p}: n {s['n']} clip {s['wall_s']} each {s['wall_each']} stages {s['stages_s']} residue {s['residue_s']} forwards {s['forwards_s']} full2 {s['full2_each']} seq {s['seq']} load1 {s['load1']} aiclk {s['aiclk']} misses {s['misses']}"
                )
                print(f"PACKED {b} {p}: {s['packed']}")
        print(
            f"SAVED {b}: clip {tb.get('saved_s')} denoise {tb.get('saved_denoise_s')} full2 {tb.get('saved_full2_s')} forwards {tb.get('saved_forwards_s')} speed_pass {tb['speed_pass']}"
        )
        for s, row in tb["seeds"].items():
            for p in ("off", "on"):
                if p in row:
                    print(
                        f"PIC {b} s{s} {p}: luma {row[p]['luma']} hair% {row[p]['hair']} edge% {row[p]['edge']} last_psnr {row[p]['last_psnr']} first_psnr {row[p]['first_psnr']}"
                    )
            print(
                f"PAIR {b} s{s}: on_vs_off {row.get('on_vs_off')} same_sha {row.get('same_sha')} flicker {row.get('flicker')} bg_pair {row.get('bg_pair')} sound {row.get('sound')}"
            )
            print(f"JUDGE {b} s{s}: {row['judge']}")
    print(f"FAILS: {fails or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
