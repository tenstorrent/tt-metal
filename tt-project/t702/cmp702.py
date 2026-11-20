# t702 compare (CPU only, run on blx06 where the raw frames are): speed and quality of the A/B arms.
# Reads <root>/out_<arm>/ (gen_<tag>.json, <tag>.video.npy, <tag>.audio.npy, <arm>.log) for the arms hifi2 (flag
# unset), lofi and hifi2x (flag "hifi2"). Writes <root>/cmp/: cmp.json, table.txt, stills at t=3 s (frame 72) of the
# hifi2 and lofi arms with a side-by-side, and mp4s with audio of both arms.
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

import numpy as np

R = Path(os.environ.get("T702_ROOT", "/home/smarton/fasth3/data/t702"))
CMP = R / "cmp"
ARMS = ("hifi2", "lofi", "hifi2x")
H, W, FPS, STILL = 768, 1344, 24, 72
BREAKDOWN = re.compile(
    r"denoise breakdown: preamble ([\d.]+)s \(rope ([\d.]+)s\) \| first step ([\d.]+)s \| "
    r"steady ([\d.]+)s over (\d+) steps \((\d+) ms/step\)"
)
GEN = re.compile(r"\[t702\] gen (\S+):")
FLAG = re.compile(r"\[t702\] MINIMAX_H3_SDPA_MM_FIDELITY=.*")


def psnr(mse):
    return math.inf if mse == 0 else 10 * math.log10(255.0**2 / mse)


def pair_stats(a, b):
    """PSNR (all yuv samples, Y plane, worst Y frame) and PCC of two uint8 (T, H*3/2, W) clips."""
    se_all = se_y = sa = sb = saa = sbb = sab = 0.0
    worst, worst_i = math.inf, -1
    for i in range(a.shape[0]):
        x, y = a[i].astype(np.float64), b[i].astype(np.float64)
        d2 = (x - y) ** 2
        fy = float(d2[:H].sum())
        se_y += fy
        se_all += float(d2.sum())
        p = psnr(fy / (H * W))
        if p < worst:
            worst, worst_i = p, i
        sa += float(x.sum())
        sb += float(y.sum())
        saa += float((x * x).sum())
        sbb += float((y * y).sum())
        sab += float((x * y).sum())
    n = a.size
    den = math.sqrt(max(n * saa - sa * sa, 0.0) * max(n * sbb - sb * sb, 0.0))
    return {
        "psnr_yuv": psnr(se_all / n),
        "psnr_y": psnr(se_y / (a.shape[0] * H * W)),
        "psnr_y_worst_frame": worst,
        "worst_frame": worst_i,
        "pcc": (n * sab - sa * sb) / den if den else float("nan"),
    }


def audio_pcc(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    if a.shape != b.shape or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def load_arm(arm):
    d = R / f"out_{arm}"
    if not (d / "complete").exists():
        return None
    gens = {p.stem[4:]: json.loads(p.read_text()) for p in sorted(d.glob("gen_*.json"))}
    flag, last = None, None
    for line in (d / f"{arm}.log").read_text(errors="replace").splitlines():
        if flag is None and (m := FLAG.search(line)):
            flag = m.group(0)[len("[t702] ") :]
        if m := BREAKDOWN.search(line):
            last = {"preamble_s": float(m[1]), "first_step_s": float(m[3]), "steady_s": float(m[4]), "ms_per_step": int(m[6])}
        elif (m := GEN.search(line)) and m[1] in gens:
            gens[m[1]]["breakdown"], last = last, None
    return {"dir": str(d), "flag": flag, "gens": gens}


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else float("nan")


def speed(arm):
    out = {}
    for mode in ("t2v", "fl2v"):
        g = [v for k, v in arm["gens"].items() if k.startswith(mode + "_") and not k.endswith("_warm")]
        if not g:
            continue
        out[mode] = {
            "clips": len(g),
            "wall_s": med([x["wall_s"] for x in g]),
            "wall_s_all": [x["wall_s"] for x in g],
            "denoise_s": med([x["sections"].get("denoising") for x in g]),
            "vae_s": med([x["sections"].get("vae") for x in g]),
            "ms_per_step": med([(x.get("breakdown") or {}).get("ms_per_step") for x in g]),
            "ms_per_step_all": [(x.get("breakdown") or {}).get("ms_per_step") for x in g],
            "ms_per_step_events": med([1000 * statistics.mean(x["steps"][1:]) for x in g if len(x["steps"]) > 1]),
        }
    return out


def still(frame):
    import av

    return av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="yuv420p").to_image()


def side_by_side(left, right, labels):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (2 * W, H))
    img.paste(left, (0, 0))
    img.paste(right, (W, 0))
    draw = ImageDraw.Draw(img)
    for i, text in enumerate(labels):
        draw.rectangle((i * W, 0, i * W + 8 * len(text) + 12, 18), fill=(0, 0, 0))
        draw.text((i * W + 6, 3), text, fill=(255, 255, 255))
    return img


def export(arm, tag, video, rate):
    import torch

    from models.tt_dit.utils.video import Audio, export_video_audio_yuv

    out = CMP / "videos" / arm / f"{tag}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    wave = torch.from_numpy(np.load(R / f"out_{arm}" / f"{tag}.audio.npy"))
    export_video_audio_yuv(np.asarray(video), str(out), fps=FPS, audio=Audio(waveform=wave[0], sampling_rate=rate))
    return str(out)


def main():
    CMP.mkdir(parents=True, exist_ok=True)
    (CMP / "stills").mkdir(exist_ok=True)
    arms = {a: v for a in ARMS if (v := load_arm(a))}
    if "hifi2" not in arms or "lofi" not in arms:
        print(f"[cmp702] need complete hifi2 and lofi arms, have {sorted(arms)}")
        return 2
    res = {"arms": {a: {"flag": v["flag"], "dir": v["dir"], "speed": speed(v)} for a, v in arms.items()}, "clips": {}, "errors": []}
    base = arms["hifi2"]["gens"]
    tags = [t for t in base if not t.endswith("_warm") and t in arms["lofi"]["gens"]]
    for tag in tags:
        ref = np.load(R / "out_hifi2" / f"{tag}.video.npy", mmap_mode="r")
        ref_audio = np.load(R / "out_hifi2" / f"{tag}.audio.npy")
        row = {"sha": {a: v["gens"].get(tag, {}).get("video_sha256") for a, v in arms.items()}}
        for a in ("lofi", "hifi2x"):
            if a not in arms or tag not in arms[a]["gens"]:
                continue
            vid = np.load(R / f"out_{a}" / f"{tag}.video.npy", mmap_mode="r")
            if vid.shape != ref.shape:
                res["errors"].append(f"{tag}: {a} shape {vid.shape} != hifi2 {ref.shape}")
                continue
            if row["sha"][a] == row["sha"]["hifi2"]:
                st = {"psnr_yuv": math.inf, "psnr_y": math.inf, "psnr_y_worst_frame": math.inf, "worst_frame": -1, "pcc": 1.0}
            else:
                st = pair_stats(ref, vid)
            st["identical"] = row["sha"][a] == row["sha"]["hifi2"]
            st["audio_pcc"] = audio_pcc(ref_audio, np.load(R / f"out_{a}" / f"{tag}.audio.npy"))
            row[a] = st
            if a == "lofi":
                left, right = still(ref[STILL]), still(vid[STILL])
                left.save(CMP / "stills" / f"{tag}_hifi2.png")
                right.save(CMP / "stills" / f"{tag}_lofi.png")
                side_by_side(left, right, (f"{tag} hifi2 t=3s", f"{tag} lofi t=3s")).save(CMP / "stills" / f"{tag}_side.png")
                worst = st["worst_frame"]
                if worst >= 0:
                    side_by_side(still(ref[worst]), still(vid[worst]), (f"{tag} hifi2 f{worst}", f"{tag} lofi f{worst}")).save(
                        CMP / "stills" / f"{tag}_worst_side.jpg", quality=92
                    )
                rate = base[tag].get("sampling_rate")
                try:
                    row["videos"] = {"hifi2": export("hifi2", tag, ref, rate), "lofi": export("lofi", tag, vid, rate)}
                except Exception as e:  # noqa: BLE001
                    res["errors"].append(f"{tag}: mp4 export failed: {e!r}")
            del vid
        res["clips"][tag] = row
        print(f"[cmp702] {tag}: " + json.dumps({k: v for k, v in row.items() if k in ("lofi", "hifi2x")}), flush=True)

    lines = ["flags: " + "; ".join(f"{a}: {v['flag']}" for a, v in arms.items()), ""]
    lines.append("speed, median of the saved clips per mode (the warm clip is left out)")
    lines.append(f"{'arm':7} {'mode':5} {'clips':>5} {'clip s':>8} {'denoise s':>10} {'ms/step':>8} {'ms/step(ev)':>12} {'vae s':>7}")
    for a, v in res["arms"].items():
        for mode, s in v["speed"].items():
            lines.append(
                f"{a:7} {mode:5} {s['clips']:5d} {s['wall_s']:8.2f} {s['denoise_s']:10.2f} {s['ms_per_step']:8.0f} "
                f"{s['ms_per_step_events']:12.0f} {s['vae_s']:7.2f}"
            )
    for a in ("lofi", "hifi2x"):
        for mode, s in res["arms"].get(a, {}).get("speed", {}).items():
            b = res["arms"]["hifi2"]["speed"].get(mode)
            if b:
                dm, dw = s["ms_per_step"] - b["ms_per_step"], s["wall_s"] - b["wall_s"]
                lines.append(
                    f"{a} vs hifi2, {mode}: {dm:+.0f} ms/step ({100 * dm / b['ms_per_step']:+.1f}%), "
                    f"clip {dw:+.2f} s ({100 * dw / b['wall_s']:+.1f}%)"
                )
    lines += ["", "quality against the hifi2 arm, same case, seed and prompt (PSNR in dB, peak 255)"]
    lines.append(f"{'clip':16} {'arm':7} {'PSNR yuv':>9} {'PSNR Y':>8} {'worst Y frame':>14} {'PCC':>9} {'audio PCC':>10} {'same bytes':>10}")
    for tag, row in res["clips"].items():
        for a in ("lofi", "hifi2x"):
            if a in row:
                s = row[a]
                lines.append(
                    f"{tag:16} {a:7} {s['psnr_yuv']:9.2f} {s['psnr_y']:8.2f} {s['psnr_y_worst_frame']:8.2f} (f{s['worst_frame']:3d}) "
                    f"{s['pcc']:9.6f} {s['audio_pcc']:10.6f} {str(s['identical']):>10}"
                )
    lofi = [row["lofi"] for row in res["clips"].values() if "lofi" in row]
    if lofi:
        res["lofi_min_psnr_yuv"] = min(s["psnr_yuv"] for s in lofi)
        res["lofi_min_pcc"] = min(s["pcc"] for s in lofi)
        res["lofi_identical_clips"] = sum(s["identical"] for s in lofi)
        lines.append(
            f"lofi: min PSNR {res['lofi_min_psnr_yuv']:.2f} dB, min PCC {res['lofi_min_pcc']:.6f}, "
            f"{res['lofi_identical_clips']} of {len(lofi)} clips byte-identical to hifi2 (must be 0 for a valid A/B)"
        )
    x = [row["hifi2x"] for row in res["clips"].values() if "hifi2x" in row]
    if x:
        res["hifi2x_identical_clips"] = sum(s["identical"] for s in x)
        lines.append(f"hifi2x: {res['hifi2x_identical_clips']} of {len(x)} clips byte-identical to hifi2")
    lines += [f"ERROR {e}" for e in res["errors"]]
    (CMP / "table.txt").write_text("\n".join(lines) + "\n")
    (CMP / "cmp.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))
    return 1 if res["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
