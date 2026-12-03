#!/usr/bin/env python3
"""Task 1278 step 3b: task 1254's saved single decodes of job 366's latents, joined by a tree's own 8-bit
chunk join, read beside the authors' float join and the old 8-bit join. No decode runs here.

  fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B join1278.py <tree>

Reads only: task 1254's decodes and clips and job 366's device clip; read1254.py, vae17.py and read17.py are
imported for their measure and conversions, and none of their writers is called.
Writes only: DATA (the joined clip, exports), LOOK (strips) and rows-3b.txt / rows-3b.json beside this file.
"""
import importlib.util
import json
import os
import subprocess
import sys
import types

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "/home/smarton/fasth3/data/t1278"
LOOK = "/home/smarton/fasth3/private/flicker-17/t1278"
SEAMS = (17, 34, 51)  # the first of each seam's five fade frames, within frames 0-68


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


r = _load("read1254", os.path.join(HERE, "..", "t1254", "read1254.py"))
r17, v17 = r.r17, r.v17
W, H = r.BIG
L1254 = os.path.join(v17.OUT, "L")


def tree_join(tree):
    """The tree's temporal_minimax_h3 module alone: its package would pull in ttnn."""
    base = os.path.join(tree, "models", "tt_dit")
    for name in ("t1278tree", "t1278tree.utils", "t1278tree.models", "t1278tree.models.vae",
                 "t1278tree.models.vae.minimax_h3"):
        pkg = types.ModuleType(name)
        pkg.__path__ = []
        sys.modules[name] = pkg
    _load("t1278tree.utils.host_buffers", os.path.join(base, "utils", "host_buffers.py"))
    return _load("t1278tree.models.vae.minimax_h3.temporal_minimax_h3",
                 os.path.join(base, "models", "vae", "minimax_h3", "temporal_minimax_h3.py"))


def planar(clip):
    """A decode [1, 3, T, H, W] as the device hands it to the host: uint8 (T, H * 3 // 2, W), Y then U then V."""
    y, u, v = v17.bt601(v17.to_unit(clip))
    t = y.shape[0]
    return np.concatenate([y.reshape(t, -1), u.reshape(t, -1), v.reshape(t, -1)], axis=1).reshape(t, H * 3 // 2, W)


def join_tree(mod):
    parts, overlap = [], None
    for clip in r.decodes("L"):
        frames = planar(clip)
        part, tail = mod.split_clip(frames, 20, 3, 3)
        assert np.array_equal(part, frames[3:20]) and np.array_equal(tail, frames[23:28])
        parts.append((part, overlap))
        overlap = tail
    parts.append((overlap, None))
    return mod.assemble_clip_parts(parts, 5)


def export(clip, name):
    """The served stream's recipe from the lossless frames (read1254.export's, into this task's folder)."""
    folder = os.path.join(DATA, "export")
    os.makedirs(folder, exist_ok=True)
    mp4, back = os.path.join(folder, name + ".mp4"), os.path.join(folder, name + ".back.yuv")
    subprocess.run([r.FFMPEG, "-loglevel", "error", "-y", "-f", "rawvideo", "-framerate", "24", "-s", f"{W}x{H}",
                    "-pix_fmt", "yuv420p", "-i", clip.yuv, "-frames:v", str(clip.n), "-c:v", "libx264", "-preset",
                    "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "4", mp4],
                   check=True, stdin=subprocess.DEVNULL)
    subprocess.run([r.FFMPEG, "-loglevel", "error", "-y", "-i", mp4, "-f", "rawvideo", "-pix_fmt", "yuv420p", back],
                   check=True, stdin=subprocess.DEVNULL)
    out = r17.Clip(back, r.BIG)
    assert out.n == clip.n, (out.n, clip.n)
    return out


def lines(tag, new, ref, ref_name):
    """The phase-3 and R17 differences of `new` against `ref`, per window; True when leaves and grid hold."""
    out, ok = [], True
    for w in ("leaves", "grid", "text"):
        d3 = new[w]["prof17"][3] - ref[w]["prof17"][3]
        d17 = new[w]["R17"] - ref[w]["R17"]
        hold = abs(d3) <= 0.05 and abs(d17) <= 0.05
        if w != "text":
            ok = ok and hold
        out.append(f"  {w:<7} phase 3 {new[w]['prof17'][3]:.3f} against {ref[w]['prof17'][3]:.3f} ({d3:+.3f})   "
                   f"R17 {new[w]['R17']:.3f} against {ref[w]['R17']:.3f} ({d17:+.3f})   "
                   f"{'within 0.05' if hold else 'OVER 0.05'}")
    return [f"{tag} against {ref_name}:"] + out, ok


def luma8(path, n=69):
    return np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, W * H * 3 // 2)[:n, : W * H].reshape(n, H, W)


def grain(name, a, cpu, box, thresholds):
    """How `a` differs from the float join on the fade frames of one window, and whether at the same pixels."""
    x, y, z = box
    d = [a[s:s + 5, y:y + z, x:x + z].astype(np.int16) - cpu[s:s + 5, y:y + z, x:x + z] for s in SEAMS]
    share = np.mean([[float((seam[k] != 0).mean()) for k in range(5)] for seam in d], axis=0)
    hit = [(seam != 0).any(axis=0) for seam in d]
    lift = float((hit[0] & hit[1]).mean() / max(hit[0].mean() * hit[1].mean(), 1e-9))
    mean = np.mean([seam[1:].astype(np.float32) for seam in d], axis=(0, 1))  # 12 fade frames with a fraction
    one = float(np.mean([seam[1:].astype(np.float32).std() for seam in d]))
    thr = thresholds[y:y + z, x:x + z]
    return {"name": name, "largest": int(max(np.abs(seam).max() for seam in d)),
            "share_by_fade_frame": [round(float(v), 4) for v in share], "lift_same_pixels": round(lift, 3),
            "spread_one_frame": round(one, 4), "spread_mean_of_12": round(float(mean.std()), 4),
            "if_independent": round(one / 12 ** 0.5, 4),
            "corr_with_thresholds": round(float(np.corrcoef(mean.ravel(), thr.ravel())[0, 1]), 4)}, mean


def tile(a, px):
    return Image.fromarray(a).convert("RGB").resize((px, px), Image.NEAREST)


def strip(name, new, cpu, old, clips, box):
    """One window at its own size: the float join, the new join, and each 8-bit join's |difference| x 64."""
    x, y, z = box
    frames = (17, 18, 19, 20, 34, 35, 36, 37)
    sheet = Image.new("RGB", (z * len(frames), z * 4 + 16))
    dr = ImageDraw.Draw(sheet)
    for i, t in enumerate(frames):
        dn = np.abs(new[t, y:y + z, x:x + z].astype(np.int16) - cpu[t, y:y + z, x:x + z])
        do = np.abs(old[t, y:y + z, x:x + z].astype(np.int16) - cpu[t, y:y + z, x:x + z])
        sheet.paste(tile(clips["L.cpu"].rgb(t)[y:y + z, x:x + z], z), (i * z, 16))
        sheet.paste(tile(clips["L.new"].rgb(t)[y:y + z, x:x + z], z), (i * z, 16 + z))
        sheet.paste(tile(np.clip(dn * 64, 0, 255).astype(np.uint8), z), (i * z, 16 + 2 * z))
        sheet.paste(tile(np.clip(do * 64, 0, 255).astype(np.uint8), z), (i * z, 16 + 3 * z))
        dr.text((i * z + 2, 2), f"frame {t}  new {float(dn.mean()):.3f}  old {float(do.mean()):.3f}", fill=(255, 255, 0))
    dr.text((2, 20), "rows: float join, new 8-bit join, |new - float| x 64, |old - float| x 64", fill=(255, 255, 0))
    path = os.path.join(LOOK, f"diff-{name}.png")
    sheet.save(path)
    return path


def zoom(name, new, cpu, old, means, box):
    """The window's middle 64 px at 4x: |difference| x 64 at six fade frames, then each join's mean signed
    difference over the 12 fade frames (grey = 0, x 128): a grain that is fixed stays in the mean."""
    x, y, z = box
    x, y, c, px = x + z // 2 - 32, y + z // 2 - 32, 64, 256
    frames = (18, 19, 20, 35, 36, 37)
    sheet = Image.new("RGB", (px * len(frames), px * 3 + 16))
    dr = ImageDraw.Draw(sheet)
    for i, t in enumerate(frames):
        for row, a in enumerate((new, old)):
            d = np.abs(a[t, y:y + c, x:x + c].astype(np.int16) - cpu[t, y:y + c, x:x + c])
            sheet.paste(tile(np.clip(d * 64, 0, 255).astype(np.uint8), px), (i * px, 16 + row * px))
        dr.text((i * px + 2, 2), f"frame {t}", fill=(255, 255, 0))
    o = z // 2 - 32
    for i, (label, m) in enumerate(means):
        g = np.clip(128 + m[o:o + c, o:o + c] * 128, 0, 255).astype(np.uint8)
        sheet.paste(tile(g, px), (i * px, 16 + 2 * px))
        dr.text((i * px + 2, 18 + 2 * px), f"mean signed, {label}", fill=(255, 255, 0))
    dr.text((2, 20), "rows: |new - float| x 64, |old - float| x 64, mean signed difference of 12 fade frames x 128",
            fill=(255, 255, 0))
    path = os.path.join(LOOK, f"zoom-{name}.png")
    sheet.save(path)
    return path


def main():
    mod = tree_join(sys.argv[1])
    os.makedirs(os.path.join(DATA, "L"), exist_ok=True)
    os.makedirs(LOOK, exist_ok=True)
    text = [f"== step 3b: job 366's latents, task 1254's saved decodes, joined by {sys.argv[1]} ==",
            "1344x768, frames 0-68, t0 9 (7 samples at 17k and 17k+1, 3 at 17k+3: thin)\n"]
    joined = join_tree(mod)
    path = os.path.join(DATA, "L", "join-new.yuv")
    joined.reshape(joined.shape[0], -1).tofile(path + ".tmp")
    os.replace(path + ".tmp", path)

    old_all = np.memmap(os.path.join(L1254, "join.yuv"), dtype=np.uint8, mode="r").reshape(joined.shape)
    delta = np.abs(joined.astype(np.int16) - old_all).reshape(joined.shape[0], -1).max(axis=1)
    fade = sorted(t for t in range(joined.shape[0]) if t >= 17 and t % 17 < 5 and t < 17 * 4 + 5)
    off = [t for t in range(joined.shape[0]) if delta[t] and t not in fade]
    text.append(f"new join against task 1254's old 8-bit join, all planes, {joined.shape[0]} frames: frames that "
                f"differ {[t for t in range(joined.shape[0]) if delta[t]]}, largest |difference| {int(delta.max())}; "
                f"frames that differ outside the fade frames: {off if off else 'none'}\n")
    del old_all

    clips = {"L.cpu": r.yuv_clip(os.path.join(L1254, "cpu.yuv")), "L.join": r.yuv_clip(os.path.join(L1254, "join.yuv")),
             "L.new": r.yuv_clip(path), "L.dev": r.yuv_clip(v17.DEV_YUV)}
    store, ms, es = {}, {}, {}
    for name, clip in clips.items():
        ms[name] = r.measure(clip, r.BIG, 9)
        es[name] = r.measure(export(clip, name), r.BIG, 9)
        text.append(r.block(f"{name}  lossless", ms[name]))
        text.append(r.block(f"{name}  export", es[name]) + "\n")
        store[name] = {"lossless": {k: ms[name][k] for k in ("text", "leaves", "grid")},
                       "export": {k: es[name][k] for k in ("text", "leaves", "grid")}}

    out, ok = lines("PASS LINES, lossless: L.new", ms["L.new"], ms["L.cpu"], "L.cpu")
    text += out + [f"  step 3b: {'PASS' if ok else 'MISS'} (leaves and grid; the text window is given, not judged)\n"]
    store["pass_3b"] = ok
    for tag, new, ref, ref_name in (("before, lossless: L.join (old 8-bit join)", ms["L.join"], ms["L.cpu"], "L.cpu"),
                                    ("before, lossless: L.dev (job 366's frames)", ms["L.dev"], ms["L.cpu"], "L.cpu"),
                                    ("export (given, not a pass line): L.new", es["L.new"], es["L.cpu"], "L.cpu"),
                                    ("export, before: L.join", es["L.join"], es["L.cpu"], "L.cpu")):
        text += lines(tag, new, ref, ref_name)[0] + [""]
    text.append("s by frame around the seams (leaves window; frames 16-22, 33-39, 50-56):")
    for name in ("L.cpu", "L.join", "L.new"):
        s = ms[name]["s"][1]
        text.append(f"  {name:<7}" + " | ".join(" ".join(f"{s[t]:.3f}" for t in range(a, a + 7)) for a in (16, 33, 50)))
    text.append("")

    new, cpu, old = luma8(path), luma8(os.path.join(L1254, "cpu.yuv")), luma8(os.path.join(L1254, "join.yuv"))
    thresholds = mod._fade_thresholds((H * 3 // 2, W))[:H]
    grid = r17.grid_boxes(r.BIG)
    still = ms["L.cpu"]["grid"]["still"]
    calm = min(still, key=lambda i: ms["L.cpu"]["boxes"][i]["rest"])
    windows = {"text": r17.NAMED[r.BIG]["text"], "leaves": r17.NAMED[r.BIG]["leaves"], "still-box": grid[calm - 2]}
    text.append(f"Grain check: 8-bit join minus float join (L.cpu), luma, on the fade frames of seams {SEAMS}. "
                f"still-box = grid box {calm - 2} at {grid[calm - 2]}, the lowest rest of L.cpu's still boxes.")
    store["grain"], store["strips"] = {}, []
    for w, box in windows.items():
        gn, mean_new = grain("new", new, cpu, box, thresholds)
        go, mean_old = grain("old", old, cpu, box, thresholds)
        store["grain"][w] = {"new": gn, "old": go}
        for g in (gn, go):
            text.append(f"  {w:<9} {g['name']}: largest {g['largest']}; share of pixels that differ at fade frames "
                        f"0-4 {g['share_by_fade_frame']}; same pixels at seams 1 and 2, over chance: x"
                        f"{g['lift_same_pixels']}; spread of the difference: one frame {g['spread_one_frame']}, "
                        f"mean of 12 fade frames {g['spread_mean_of_12']} (if independent {g['if_independent']}); "
                        f"correlation of that mean with the thresholds {g['corr_with_thresholds']}")
        store["strips"] += [strip(w, new, cpu, old, clips, box),
                            zoom(w, new, cpu, old, (("new", mean_new), ("old", mean_old)), box)]
    text.append("\nstrips: " + ", ".join(store["strips"]))
    with open(os.path.join(HERE, "rows-3b.txt"), "w") as f:
        f.write("\n".join(text) + "\n")
    with open(os.path.join(HERE, "rows-3b.json"), "w") as f:
        json.dump(store, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("\n".join(text[-28:]))


if __name__ == "__main__":
    main()
