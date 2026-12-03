#!/usr/bin/env python3
"""stop1239.py [numbers] [look] [pairs]: the measures RULE-TVM.txt names, frames before the cut only (task #1239; host CPU).

The clips: tt-metal main (job 163), the earlier seven-off (job 142), the tip's seven-off (job 331), and every arm
this task rendered (clips/index.jsonl of the output folder). Reads clips only; renders nothing.

numbers  measure/tvm.json and TABLE-TVM.txt. Per clip, on its crf 17 export: the cut (task #1140's detector), first.py's
         two still windows over frames 24 to cut-1 (its lines with the slice ended at the cut) and by thirds of that
         span, first.py itself run on a lossless copy of frames 0 to cut-1 (the cross-check), PSNR on luma over frames
         0 to cut-1 against main, d142 and d331, dark.py's own lines, the lowest sharpness of frames 0-24 as a share
         of the start picture's. Then the band B1 to B4 against main, each 'holds' or 'MISS', and for an arm what
         the rule's cause lines say.
look     look/: per window a sheet (a row a clip: the window at 9 frames before the cut, the x8 change to the next
         frame under each), a map of where in the window the change is (mean over frames 24 to cut-1), the
         frame-by-frame series, the opening frames beside the start picture, and windows/<window>.mp4 (the window of
         every clip at 2x side by side, its x8 frame-difference video under it, frames before the cut).
pairs    pairs/main-vs-<clip>.mp4: main left, the clip right, each one's x8 frame-difference video under it.

Run with `python -I` from another folder than the clips, through fasth3-cpu."""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t1140"))  # -I leaves the script's folder out
import method1140 as M  # noqa: E402

O = Path("/home/smarton/fasth3/private/sulphur3/tip-vs-main")
OLD = Path("/home/smarton/fasth3/private/sulphur3")
PICTURE = "/home/smarton/fasth3/data/t1187/frames/ex4-first.png"
FIRST, DARK = "/home/smarton/chat-run/first.py", "/home/smarton/chat-run/dark.py"
FIXED = {"main": (OLD / "clips/s3h-ex4s-10-f49-e-s44.mp4", "tt-metal main (job 163)"),
         "d142": (OLD / "clips/s3-ex4s-10-f49-d-s44.mp4", "seven off, tree b6a097564b9a (job 142)"),
         "d331": (OLD / "full-default/clips/s3-ex4s-10-f49-d-s44.mp4", "seven off, tip b6a77fd244e6 (job 331)")}
LINE, ABOVE, CUT_FRAMES, PSNR_BELOW, REPRO_DB = 0.20, 0.05, 3, 1.0, 38.0  # RULE-TVM.txt


def clips():
    out = dict(FIXED)
    index = O / "clips" / "index.jsonl"
    for line in index.read_text().splitlines() if index.exists() else []:
        row = json.loads(line)
        if Path(row["clip"]).exists():
            out[row["arm"]] = (Path(row["clip"]), f"{row['label']} (job {row.get('job')})")
    return out


def gray(clip):
    return M.read(str(clip), *M.size(clip), "gray")


def cut_of(g):
    whole = np.abs(np.diff(g, axis=0)).mean((1, 2))
    limit = max(8.0, 6 * float(np.median(whole)))
    late = [int(t) + 1 for t in np.nonzero(whole > limit)[0] if int(t) + 1 > 30]
    return late[0] if late else None


def series(g, name, a, b):
    """first.py's lines, per frame: frames a..b-1 of the window, the mean brightness step removed."""
    x0, y0, side = M.WINDOWS[name]
    d = np.diff(g[a:b, y0 : y0 + side, x0 : x0 + side], axis=0)
    return np.abs(d - d.mean((1, 2), keepdims=True)).mean((1, 2))


def psnr(g, r, end):
    mse = ((g[:end] - r[:end]) ** 2).mean((1, 2))
    return round(float((10 * np.log10(255.0**2 / np.maximum(mse, 1e-6))).mean()), 2)


def own_first(clip, end, tmp):
    """first.py itself on a lossless copy of frames 0..end-1; its 'static text X leaves Y' and whole line."""
    cut = f"{tmp}/{Path(clip).stem}-to{end}.mkv"
    subprocess.run([M.FFMPEG, "-y", "-v", "error", "-i", str(clip), "-frames:v", str(end), "-an", "-c:v", "libx264", "-qp", "0",
                    "-preset", "veryfast", "-pix_fmt", "yuv420p", cut], check=True)
    r = subprocess.run([sys.executable, "-I", FIRST, cut], capture_output=True, text=True, check=True, cwd=tmp)
    m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", r.stdout)
    return {"text": float(m.group(1)), "leaves": float(m.group(2)), "line": r.stdout.strip()}


def numbers():
    C = clips()
    G = {k: gray(p) for k, (p, _) in C.items()}
    cuts = {k: cut_of(g) for k, g in G.items()}
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for k, (clip, label) in C.items():
            g, end = G[k], cuts[k] or len(G[k])
            assert g.shape[1:] == (768, 1344), (clip, g.shape)
            n = {"clip": str(clip), "label": label, "frames": len(g), "cut": cuts[k]}
            for name in ("text", "leaves"):
                s = series(g, name, 24, end)
                third = np.array_split(s, 3)
                n[f"window_{name}"] = round(float(s.mean()), 3)
                n[f"thirds_{name}"] = [round(float(t.mean()), 3) for t in third]
                n[f"series_{name}"] = [round(float(v), 4) for v in s]
            n["first_py"] = own_first(clip, end, tmp)
            for r in ("main", "d142", "d331"):
                if r != k and len(G[r]) == len(g):
                    n[f"psnr_{r}"] = psnr(g, G[r], min(end, cuts[r] or len(g)))
            d = subprocess.run([sys.executable, "-I", DARK, PICTURE, str(clip)], capture_output=True, text=True, cwd=tmp)
            n["dark_py"] = d.stdout.strip().splitlines()
            m = M.method(str(clip), PICTURE)
            n["sharp_low"] = min(m["sharpness_f0_24_share_of_picture"])
            n["luma"] = {str(i): m["mean_luma"][i] for i in (0, 8, 24, 120)}
            fit = m["luma_fit_against_picture"]["f8"]
            n["fit8"] = [fit["gain"], fit["offset"]]
            out[k] = n
            print(f"NUM {k}: cut {n['cut']} text {n['window_text']} leaves {n['window_leaves']} thirds {n['thirds_leaves']} "
                  f"first.py {n['first_py']['text']}/{n['first_py']['leaves']} psnr main {n.get('psnr_main')} d142 {n.get('psnr_d142')} "
                  f"d331 {n.get('psnr_d331')}", flush=True)
    R = out["main"]
    yard = out["d142"]["psnr_main"]
    verdicts = {}
    for k, n in out.items():
        if k == "main":
            continue
        b = {"B1": n["cut"] is not None and R["cut"] is not None and abs(n["cut"] - R["cut"]) <= CUT_FRAMES,
             "B2": n["window_leaves"] <= LINE or n["window_leaves"] <= R["window_leaves"] + ABOVE,
             "B3": n["window_text"] <= LINE or n["window_text"] <= R["window_text"] + ABOVE,
             "B4": n["psnr_main"] >= yard - PSNR_BELOW}
        v = {"band": b, "inside": all(b.values()), "agree_first_py": all(
            abs(round(n[f"window_{w}"], 2) - n["first_py"][w]) < 0.011 for w in ("text", "leaves"))}
        if k not in FIXED:
            near = n["window_leaves"] <= R["window_leaves"] + ABOVE
            v["cause"] = ("cause, reproduced" if v["inside"] and n.get("psnr_d142", 0) >= REPRO_DB else
                          "cause by the band" if v["inside"] and near else
                          "names nothing (inside only through the 0.20 line)" if v["inside"] else "names nothing (outside the band)")
        verdicts[k] = v
    (O / "measure").mkdir(exist_ok=True)
    tmpf = O / "measure" / ".tvm.json"
    tmpf.write_text(json.dumps({"clips": out, "verdicts": verdicts, "yardstick_psnr_d142_main": yard}, indent=1))
    os.replace(tmpf, O / "measure" / "tvm.json")
    table(out, verdicts, yard)


def table(out, verdicts, yard):
    L = ["TABLE-TVM.txt: Sulphur 3, 50 steps, hedgehog start picture, seed 44: frames before the cut only (task 1239)",
         "Rule: RULE-TVM.txt (written and hashed before any clip was opened). Numbers by tt-project/t1239/stop1239.py on the",
         "crf 17 exports. Windows: grey levels a frame, frames 24 to cut-1. PSNR: luma, mean over frames 0 to cut-1.", "",
         f"{'clip':6} {'cut':>4} {'text':>6} {'leaves':>7} {'leaves by thirds':>20} {'first.py t/l':>13} {'PSNR main':>10} {'d142':>6} {'d331':>6} "
         f"{'sharp':>6} {'luma f0/8/24':>18} {'fit f8':>14}"]
    for k, n in out.items():
        lum = "/".join(f"{n['luma'][i]:.1f}" for i in ("0", "8", "24"))
        L.append(f"{k:6} {str(n['cut']):>4} {n['window_text']:>6} {n['window_leaves']:>7} {'/'.join(map(str, n['thirds_leaves'])):>20} "
                 f"{n['first_py']['text']:.2f}/{n['first_py']['leaves']:.2f}".ljust(63) +
                 f" {str(n.get('psnr_main', '-')):>10} {str(n.get('psnr_d142', '-')):>6} {str(n.get('psnr_d331', '-')):>6} "
                 f"{n['sharp_low']:>6} {lum:>18} {n['fit8'][0]:.3f} x {n['fit8'][1]:+.1f}")
    L += ["", f"Band against main (B4's yardstick: d142 against main {yard} dB; the line is {round(yard - PSNR_BELOW, 2)} dB)"]
    for k, v in verdicts.items():
        b = v["band"]
        L.append(f"  {k:6} " + "  ".join(f"{x} {'holds' if b[x] else 'MISS'}" for x in ("B1", "B2", "B3", "B4")) +
                 f"  -> {'inside' if v['inside'] else 'OUTSIDE'} the band" + ("" if v["agree_first_py"] else "  (first.py cross-check DIFFERS)") +
                 (f"  | {v['cause']}" if "cause" in v else ""))
    L += ["", "Labels"] + [f"  {k:6} {n['label']}  {n['clip']}" for k, n in out.items()]
    L += ["", "dark.py's own lines (frame 120 lies after the cut: printed, not judged)"]
    for k, n in out.items():
        L += [f"  {k}: {line}" for line in n["dark_py"]]
    extra = O / "TABLE-TVM.notes.txt"
    if extra.exists():
        L += ["", extra.read_text().rstrip()]
    tmpf = O / ".TABLE-TVM.txt"
    tmpf.write_text("\n".join(L) + "\n")
    os.replace(tmpf, O / "TABLE-TVM.txt")
    print("\n".join(L))


def rgb(clip, crop=None, frames=None, scale=None):
    """uint8 RGB frames of a clip, cropped (x, y, side) in ffmpeg to keep memory small."""
    w, h = M.size(clip)
    vf = []
    if crop:
        x, y, s = crop
        vf.append(f"crop={s}:{s}:{x}:{y}")
        w = h = s
    if scale:
        vf.append(f"scale={scale[0]}:{scale[1]}:flags=area")
        w, h = scale
    cmd = [M.FFMPEG, "-v", "error", "-i", str(clip)] + (["-vf", ",".join(vf)] if vf else []) + \
        (["-frames:v", str(frames)] if frames else []) + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def diff8(f):
    d = np.abs(np.diff(f.astype(np.int16), axis=0)) * 8
    return np.concatenate([np.zeros_like(d[:1]), d]).clip(0, 255).astype(np.uint8)


def labelled(img, text):
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 8 + 7 * len(text), 15], fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return img


def encode(frames, path):
    h, w = frames.shape[1:3]
    subprocess.run([M.FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", "24",
                    "-i", "pipe:0", *M.X264, str(path)], input=frames.tobytes(), check=True)


def look():
    C = clips()
    T = json.loads((O / "measure" / "tvm.json").read_text())["clips"]
    end = min(T[k]["cut"] or T[k]["frames"] for k in C)
    (O / "look").mkdir(exist_ok=True)
    (O / "windows").mkdir(exist_ok=True)
    at = [24, 36, 48, 60, 72, 84, 96, 108, end - 2]
    for name, (x0, y0, side) in M.WINDOWS.items():
        W = {k: rgb(p, (x0, y0, side), end) for k, (p, _) in C.items()}
        D = {k: diff8(w) for k, w in W.items()}
        # the sheet: a row a clip, the window at 9 frames; the x8 change to the next frame under it
        sheet = Image.new("RGB", (side * len(at), 2 * side * len(C)))
        for r, k in enumerate(C):
            for c, t in enumerate(at):
                sheet.paste(labelled(Image.fromarray(W[k][t]), f"{k} f{t}"), (c * side, 2 * r * side))
                sheet.paste(Image.fromarray(D[k][t + 1]), (c * side, (2 * r + 1) * side))
        sheet.save(O / "look" / f"{name}-sheet.jpg", quality=92)
        # the map: where in the window the change is, mean over frames 24..end-1 of |change - its mean step| on luma, x200
        maps = Image.new("RGB", (2 * side * len(C), 2 * side))
        for r, k in enumerate(C):
            y = (0.299 * W[k][24:, :, :, 0] + 0.587 * W[k][24:, :, :, 1] + 0.114 * W[k][24:, :, :, 2]).astype(np.float32)
            d = np.diff(y, axis=0)
            m = np.abs(d - d.mean((1, 2), keepdims=True)).mean(0)
            im = Image.fromarray((m * 200).clip(0, 255).astype(np.uint8)).resize((2 * side, 2 * side), Image.NEAREST).convert("RGB")
            maps.paste(labelled(im, f"{k} mean {m.mean():.3f} max {m.max():.2f}"), (2 * r * side, 0))
        maps.save(O / "look" / f"{name}-map.png")
        # the series: grey levels a frame, frames 24..end-1, a colour a clip, the scale 0 to 1.0
        colours = [(255, 255, 255), (80, 160, 255), (255, 90, 90), (90, 255, 120), (255, 220, 60), (255, 120, 255)]
        plot = Image.new("RGB", (60 + 8 * (end - 24), 340), (0, 0, 0))
        dr = ImageDraw.Draw(plot)
        for v in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            yy = 320 - int(300 * v)
            dr.line([(50, yy), (plot.width, yy)], fill=(60, 60, 60))
            dr.text((4, yy - 6), f"{v:.1f}", fill=(200, 200, 200))
        for i, k in enumerate(C):
            s = T[k][f"series_{name}"][: end - 25]
            dr.line([(50 + 8 * j, 320 - int(300 * min(v, 1.05))) for j, v in enumerate(s)], fill=colours[i % 6], width=2)
            dr.text((60 + 150 * i, 4), f"{k} {T[k][f'window_{name}']}", fill=colours[i % 6])
        plot.save(O / "look" / f"{name}-series.png")
        # the playable window video: every clip's window at 2x, its x8 difference video under it
        rows = []
        for src in (W, D):
            row = [np.repeat(np.repeat(src[k], 2, axis=1), 2, axis=2) for k in C]
            if src is W:
                for k, f in zip(C, row):
                    tag = np.asarray(labelled(Image.new("RGB", (2 * side, 16)), k))
                    f = f.copy()
                    f[:, :16] = tag
                    row[list(C).index(k)] = f
            rows.append(np.concatenate(row, axis=2))
        encode(np.concatenate(rows, axis=1), O / "windows" / f"{name}.mp4")
        print(f"LOOK {name}: sheet, map, series, windows/{name}.mp4 ({end} frames)", flush=True)
    # the opening frames beside the start picture, half size
    pic = np.asarray(M.cover(Image.open(PICTURE).convert("RGB"), 1344, 768).resize((672, 384), Image.LANCZOS))
    opening = Image.new("RGB", (672 * 4, 384 * len(C)))
    for r, (k, (p, _)) in enumerate(C.items()):
        f = rgb(p, None, 25, (672, 384))
        opening.paste(labelled(Image.fromarray(pic), "start picture"), (0, r * 384))
        for c, t in enumerate((0, 8, 24)):
            opening.paste(labelled(Image.fromarray(f[t]), f"{k} f{t}"), ((c + 1) * 672, r * 384))
    opening.save(O / "look" / "opening.jpg", quality=92)
    # whole frames before the cut, a row a clip
    whole = Image.new("RGB", (448 * 6, 256 * len(C)))
    for r, (k, (p, _)) in enumerate(C.items()):
        f = rgb(p, None, end, (448, 256))
        for c, t in enumerate((0, 24, 48, 72, 96, end - 1)):
            whole.paste(labelled(Image.fromarray(f[t]), f"{k} f{t}"), (c * 448, r * 256))
    whole.save(O / "look" / "content.jpg", quality=92)
    print("LOOK opening.jpg content.jpg", flush=True)


def pairs():
    C = clips()
    (O / "pairs").mkdir(exist_ok=True)
    main = rgb(C["main"][0], None, None, (672, 384))
    top_main = np.concatenate([main, diff8(main)], axis=1)
    for k, (p, _) in C.items():
        dst = O / "pairs" / f"main-vs-{k}.mp4"
        if k == "main" or dst.exists():
            continue
        f = rgb(p, None, None, (672, 384))
        n = min(len(f), len(main))
        both = np.concatenate([top_main[:n], np.concatenate([f, diff8(f)], axis=1)[:n]], axis=2).copy()
        both[:, :16, :120] = np.asarray(labelled(Image.new("RGB", (120, 16)), "main (job 163)"))
        both[:, :16, 672:792] = np.asarray(labelled(Image.new("RGB", (120, 16)), k))
        encode(both, dst)
        print(f"PAIR {dst}", flush=True)


if __name__ == "__main__":
    for what in sys.argv[1:] or ["numbers"]:
        {"numbers": numbers, "look": look, "pairs": pairs}[what]()
