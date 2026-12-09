#!/usr/bin/env python
"""t1572: replay ErosMax's chroma ramp trim of ltx-rt 5c9369c8e26e (old, the Bayer dither) and of this task's commit
(new, the dither that reads even at stride 2), and the server's export hold (ltx-server ltx_server/h3.py ToneHold
and pin_first_frame at SERVER_REV), on saved decoded frames. From tt-project/t1565/recompute1565.py.
CPU only; reads the two trees and the server's file through `git show`.

  recompute1572.py NAME W H PICTURE.png OFF.yuv OUTDIR

Writes OUTDIR/rows/NAME.json, OUTDIR/fourway-NAME.png and OUTDIR/crops-NAME-<window>-f<frame>.png.
Colour = mean |Cb,Cr| of a frame (chroma_ramp._magnitude: 8 px chroma border left out) over the picture's.
Arms: off (as decoded), old, new (trim alone), and each of the three through the export:
+exp = ToneHold with the band hold, then frame 0 pinned to the picture (what a start-picture job outside a stream gets).
"""
import ast
import json
import math
import os
import subprocess
import sys
import types

import numpy as np
from PIL import Image

TREE = "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1572"
OLD, NEW = "5c9369c8e26e", "828ec9e4c52e"
RAMP = "models/tt_dit/pipelines/minimax_h3/chroma_ramp.py"
POLICY = "models/tt_dit/pipelines/minimax_h3/policy.py"
SERVER = "/home/smarton/sulphur/ltx-server"
SERVER_REV = "2940cbbdd"
SERVER_NAMES = {
    "_chroma_mag",
    "_match_planes",
    "_yuv420p_frame",
    "pin_first_frame",
    "_unsharp_undo",
    "_to_numpy",
    "ToneHold",
}
TRACE = 20
SERVER_CONSTANTS = ("TONE_HOLD_", "TONE_MATCH_", "CHROMA_", "PIN_HANDOFF_FRAMES", "LEVEL_MAX")


def git_show(repo, rev, path):
    return subprocess.check_output(["git", "-C", repo, "show", f"{rev}:{path}"], text=True)


def assigned_names(node):
    return [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign) else []


def tree_trim(rev):
    """chroma_ramp.py of ltx-rt `rev` as a module, with that tree's own CHROMA_* values from policy.py."""
    package = types.ModuleType(f"tree_{rev}")
    package.__path__ = []
    sys.modules[package.__name__] = package
    policy = types.ModuleType(f"{package.__name__}.policy")
    for node in ast.parse(git_show(TREE, rev, POLICY)).body:
        for name in assigned_names(node):
            if name.startswith("CHROMA_"):
                try:
                    setattr(policy, name, ast.literal_eval(node.value))
                except ValueError:
                    pass
    sys.modules[policy.__name__] = policy
    module = types.ModuleType(f"{package.__name__}.chroma_ramp")
    module.__package__ = package.__name__
    sys.modules[module.__name__] = module
    exec(compile(git_show(TREE, rev, RAMP), f"{rev}:{RAMP}", "exec"), module.__dict__)
    module.policy = policy
    return module


def server_export():
    """The server's ToneHold and pin_first_frame with what they call, cut out of h3.py by name."""
    package = types.ModuleType("ltxs")
    package.__path__ = []
    sys.modules["ltxs"] = package
    colour = types.ModuleType("ltxs.ref_fl_colour")
    colour.np = np
    keep = [
        n
        for n in ast.parse(git_show(SERVER, SERVER_REV, "ltx_server/ref_fl_colour.py")).body
        if set(assigned_names(n)) & {"_M", "_O"} or isinstance(n, ast.FunctionDef) and n.name == "rgb_to_yuv601"
    ]
    exec(compile(ast.Module(keep, type_ignores=[]), "ref_fl_colour", "exec"), colour.__dict__)
    sys.modules[colour.__name__] = colour
    module = types.ModuleType("ltxs.h3")
    module.__package__ = "ltxs"
    module.math = math
    keep = [
        n
        for n in ast.parse(git_show(SERVER, SERVER_REV, "ltx_server/h3.py")).body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        and n.name in SERVER_NAMES
        or any(name.startswith(SERVER_CONSTANTS) for name in assigned_names(n))
    ]
    for node in keep:
        try:
            exec(compile(ast.Module([node], type_ignores=[]), "h3", "exec"), module.__dict__)
        except NameError:  # a constant built from the mode sets (TONE_HOLD_MODES): not used here
            assert isinstance(node, ast.Assign), ast.dump(node)[:200]
    missing = SERVER_NAMES - set(module.__dict__)
    assert not missing, missing
    sys.modules[module.__name__] = module
    return module


def rgb(frame, height):
    """A yuv420p limited-range BT.601 frame as RGB uint8 (chroma repeated), for looking at."""
    y = frame[:height].astype(np.float32) - 16
    cb, cr = (frame[height:].reshape(2, height // 2, -1).astype(np.float32) - 128).repeat(2, 1).repeat(2, 2)
    out = np.stack((1.164 * y + 1.596 * cr, 1.164 * y - 0.392 * cb - 0.813 * cr, 1.164 * y + 2.017 * cb), -1)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def sheet(path, picture, arms, at, height, curves, base):
    """Per arm (columns) and frame (row pairs): the frame, and under it where its |Cb,Cr| is above (red) or below
    (blue) the start picture's, 12x, grey = equal. Only where the picture is still in view does the map mean colour."""
    from PIL import ImageDraw

    server = sys.modules["ltxs.h3"]
    ref = server._yuv420p_frame(picture)
    ref_mag = np.hypot(*(ref[height:].reshape(2, height // 2, -1).astype(np.float32) - 128))
    w, h = picture.shape[1] // 3, height // 3
    page = Image.new("RGB", (w * len(arms), (h * 2 + 14) * len(at)), "black")
    draw = ImageDraw.Draw(page)
    for row, t in enumerate(at):
        for col, (arm, frames) in enumerate(arms.items()):
            frame = np.asarray(frames[t])
            mag = np.hypot(*(frame[height:].reshape(2, height // 2, -1).astype(np.float32) - 128))
            delta = np.clip((mag - ref_mag) * 12, -127, 127)
            heat = np.stack((128 + delta, 128 - np.abs(delta) / 2, 128 - delta), -1).astype(np.uint8)
            top = row * (h * 2 + 14)
            page.paste(Image.fromarray(rgb(frame, height)).resize((w, h)), (col * w, top + 14))
            page.paste(Image.fromarray(heat).resize((w, h)), (col * w, top + 14 + h))
            draw.text((col * w + 4, top + 1), f"{arm}  frame {t}  colour/picture {curves[arm][t]:.3f}", fill="white")
    page.save(path)


WINDOWS = {
    1344: {"sign": (1150, 300, 192, 192), "leaves": (0, 270, 192, 192)},
    768: {"centre": (288, 288, 192, 192), "corner": (64, 64, 192, 192)},
}


def blur(a, k=5):
    p = k // 2
    c = np.cumsum(np.cumsum(np.pad(a, ((p + 1, p), (p + 1, p)), mode="edge"), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def still_mask(luma):
    """tt-project/t1424/flick1424.py's still pixels: within 3 grey levels (5x5 blur) of frame 8 at frames 24, 48,
    72, 96 and the last."""
    b8 = blur(luma[8])
    still = np.ones(luma[0].shape, bool)
    for t in sorted({24, 48, 72, 96, len(luma) - 1}):
        if t < len(luma):
            still &= np.abs(blur(luma[t]) - b8) < 3
    return still


def on(F, mask):
    """flick1424.py's two numbers on the masked pixels, frames 8 on: mean |d - mean d| of the frame differences,
    and mean |f(t+1) - 2 f(t) + f(t-1)| / 2."""
    d = np.diff(F[8:], axis=0)
    dm = np.abs(d - d.mean((1, 2), keepdims=True))
    s2 = np.abs(F[10:] - 2 * F[9:-1] + F[8:-2]) / 2
    return [round(float(dm[:, mask].mean()), 4), round(float(s2[:, mask].mean()), 4)]


def flicker(frames, height, win):
    """Still-pixel flicker of one window: on the luma, on each chroma plane (the still pixels' 2x2 blocks) and on
    the R, G and B of the picture as shown (their mean)."""
    x, y, w, h = win
    luma = np.array(frames[:, y : y + h, x : x + w], dtype=np.float32)
    still = still_mask(luma)
    out = {"still_pct": round(float(still.mean()) * 100, 1), "y": on(luma, still)}
    half = still.reshape(h // 2, 2, w // 2, 2).all(axis=(1, 3))
    chroma = np.array(
        frames[:, height:].reshape(len(frames), 2, height // 2, -1)[:, :, y // 2 : (y + h) // 2, x // 2 : (x + w) // 2],
        dtype=np.float32,
    )
    out["cb"], out["cr"] = on(chroma[:, 0], half), on(chroma[:, 1], half)
    yy = luma - 16
    cb, cr = (chroma - 128).repeat(2, 2).repeat(2, 3).transpose(1, 0, 2, 3)
    shown = [
        np.clip(np.rint(c), 0, 255)
        for c in (1.164 * yy + 1.596 * cr, 1.164 * yy - 0.392 * cb - 0.813 * cr, 1.164 * yy + 2.017 * cb)
    ]
    out["rgb"] = np.round(np.mean([on(c, still) for c in shown], axis=0), 4).tolist()
    return out


def crops(path, arms, t, height, win):
    """One window at frame t, six columns: old, new, new - old, old+exp, new+exp, new+exp - old+exp. Top row: the
    picture as shown, 2x nearest; its difference column is |difference| of R, G, B x 32. Bottom row: the Cb plane,
    4x nearest, x 8 about the old arm's mean; its difference column is 128 + 100 x (new - old) code values."""
    from PIL import ImageDraw

    x, y, w, h = win
    shown, cbs = {}, {}
    for arm, frames in arms.items():
        frame = np.asarray(frames[t])
        shown[arm] = rgb(frame, height)[y : y + h, x : x + w].astype(np.int16)
        cbs[arm] = (
            frame[height : height + height // 4]
            .reshape(height // 2, -1)[y // 2 : (y + h) // 2, x // 2 : (x + w) // 2]
            .astype(np.float32)
        )
    page = Image.new("RGB", (6 * 2 * w, 2 * 2 * h + 14), "black")
    draw = ImageDraw.Draw(page)

    def put(col, row, a, scale):
        page.paste(
            Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((2 * w, 2 * h), Image.NEAREST),
            (col * 2 * w, 14 + row * 2 * h),
        )

    for at, (a, b) in enumerate((("old", "new"), ("old+exp", "new+exp"))):
        centre = cbs[a].mean()
        for k, arm in enumerate((a, b)):
            put(3 * at + k, 0, shown[arm], 2)
            put(3 * at + k, 1, 128 + 8 * (cbs[arm] - centre), 4)
            draw.text(((3 * at + k) * 2 * w + 4, 1), f"{arm}  frame {t}", fill="white")
        put(3 * at + 2, 0, np.abs(shown[b] - shown[a]) * 32, 2)
        put(3 * at + 2, 1, 128 + 100 * (cbs[b] - cbs[a]), 4)
        draw.text(((3 * at + 2) * 2 * w + 4, 1), f"{b} - {a}: |RGB| x32, Cb x100", fill="white")
    page.save(path)


def main(name, width, height, picture_path, off_path, out_dir):
    width, height = int(width), int(height)
    rows = height * 3 // 2
    off = np.memmap(off_path, np.uint8, "r")
    count = off.size // (rows * width)
    assert count * rows * width == off.size, (off.size, rows, width)
    off = off.reshape(count, rows, width)
    image = Image.open(picture_path).convert("RGB")
    assert image.size == (width, height), image.size
    picture = np.asarray(image)
    old, new, server = tree_trim(OLD), tree_trim(NEW), server_export()
    base = new._picture_magnitude(picture)
    assert abs(base - old._picture_magnitude(picture)) < 1e-9

    def curve(frames):
        return [round(new._magnitude(frame, height) / base, 5) for frame in frames]

    def exported(frames):
        frames = frames.copy()
        hold = server.ToneHold(image, server.TONE_HOLD_FRAMES, match=True)
        bands = {}
        for i in range(TRACE):  # a frame at a time, as 1565's replay
            hold(frames[i : i + 1])
            if i in (8, 19):
                bands[i] = np.round(hold._band, 3).tolist()
        hold(frames[TRACE:])
        frames = server.pin_first_frame(frames, image)
        return frames, {"cgain": round(hold._cgain, 5), "mgain": round(hold._mgain, 5), "band": bands}

    record = {
        "name": name,
        "width": width,
        "height": height,
        "frames": count,
        "picture": picture_path,
        "off": off_path,
        "old": OLD,
        "new": NEW,
        "server": SERVER_REV,
        "curves": {},
        "logs": {},
        "export": {},
    }
    record["curves"]["off"] = curve(off)
    kept = {"off": off}
    for label, module in (("old", old), ("new", new)):
        frames, logs = np.array(off), []
        module.ChromaRampTrim(height, None, logs.append, picture)(frames)
        record["logs"][label] = logs
        record["curves"][label] = curve(frames)
        kept[label] = frames
    for label in ("off", "old", "new"):
        kept[f"{label}+exp"], record["export"][f"{label}+exp"] = exported(np.asarray(kept[label]))
        record["curves"][f"{label}+exp"] = curve(kept[f"{label}+exp"])
    luma = {arm: frames[:, :height] for arm, frames in kept.items()}
    record["y_equal"] = {
        "old==off": bool(np.array_equal(luma["old"], luma["off"])),
        "new==old": bool(np.array_equal(luma["new"], luma["old"])),
        "new+exp==old+exp": bool(np.array_equal(luma["new+exp"], luma["old+exp"])),
    }
    for a, b in (("old", "new"), ("old+exp", "new+exp")):
        delta = kept[b][:, height:].astype(np.int16) - kept[a][:, height:]
        record[f"chroma_{b}_minus_{a}"] = {
            "max_abs": int(np.abs(delta).max()),
            "mean_abs": round(float(np.abs(delta).mean()), 4),
            "mean": round(float(delta.mean()), 4),
        }
    # The export's own luma hold counts a pixel only where its Y, Cb and Cr are all near the picture's, so the chroma
    # can move the export's luma: how far the two exports' luma planes are apart.
    delta = luma["new+exp"].astype(np.int16) - luma["old+exp"]
    differ = np.flatnonzero((delta != 0).reshape(count, -1).any(axis=1))
    record["luma_new+exp_minus_old+exp"] = {
        "max_abs": int(np.abs(delta).max()),
        "mean_abs": round(float(np.abs(delta).mean(dtype=np.float64)), 5),
        "frames": int(differ.size),
        "first_last": [int(differ[0]), int(differ[-1])] if differ.size else [],
        "worst_frame_mean": round(float(np.abs(delta.reshape(count, -1).mean(axis=1, dtype=np.float64)).max()), 4),
    }
    record["luma_mean"] = {
        arm: [round(float(luma[arm][t].mean()), 3) for t in (0, 8, 24, 120, count - 1)] for arm in luma
    }
    del delta
    record["trim_alone_max_delta"] = round(
        max(abs(a - b) for a, b in zip(record["curves"]["old"], record["curves"]["new"])), 5
    )
    # What a stride-2 reader sees of a trimmed frame: each plane's mean at every second pixel from (0, 0), and from the
    # worst of the four starts, minus the mean over all pixels (code values).
    record["stride2"] = {}
    for arm in ("old", "new"):
        for t in (8, 24):
            planes = kept[arm][t, height:].reshape(2, height // 2, -1).astype(np.float32)
            gaps = [[float(p[i::2, j::2].mean() - p.mean()) for i in (0, 1) for j in (0, 1)] for p in planes]
            record["stride2"][f"{arm} f{t}"] = {
                "from_0_0": [round(g[0], 4) for g in gaps],
                "worst": [round(max(g, key=abs), 4) for g in gaps],
            }
    at = [0, 8, 24, 120, count - 1]
    record["at"] = at
    record["rows"] = {arm: [values[i] for i in at] for arm, values in record["curves"].items()}
    windows = WINDOWS[width]
    record["flicker"] = {
        f"{win} {arm}": flicker(kept[arm], height, box)
        for win, box in windows.items()
        for arm in ("old", "new", "old+exp", "new+exp")
    }
    sheet(
        f"{out_dir}/fourway-{name}.png",
        picture,
        {arm: kept[arm] for arm in ("off", "off+exp", "old+exp", "new+exp")},
        [8, 24, 120, count - 1],
        height,
        record["curves"],
        base,
    )
    for win, box in windows.items():
        for t in (8, 24):
            crops(f"{out_dir}/crops-{name}-{win}-f{t}.png", kept, t, height, box)
    os.makedirs(f"{out_dir}/rows", exist_ok=True)
    out_path = f"{out_dir}/rows/{name}.json"
    with open(out_path + ".tmp", "w") as f:
        json.dump(record, f)
    os.replace(out_path + ".tmp", out_path)
    print(
        name,
        "y",
        record["y_equal"],
        "trim delta",
        record["trim_alone_max_delta"],
        " ".join(f"{arm} {' '.join(f'{v:.3f}' for v in values)} |" for arm, values in record["rows"].items()),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
