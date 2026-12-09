#!/usr/bin/env python
"""t1552 measures of one clip pair: ON = colour trims on, OFF = its trims-off twin from the same noise.

  rows1552.py rows  NAME W H PICTURE.png ON.yuv OFF.yuv OUT.json   the numbers and verdicts, plus one printed line
  rows1552.py sheet NAME W H PICTURE.png ON.yuv OFF.yuv OUT.png    a contact sheet of frames 0, 8, 24 and the last

Clips are raw yuv420p, limited range (Y plane H x W, then U and V each H/2 x W/2); PICTURE is the start picture
at the clip's size. numpy + PIL only; a clip is read one frame at a time through np.memmap.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BAND = (0.98, 1.02)  # a chroma ratio inside it is at the picture's colour
BLOCK = 16  # luma px a side of a still-set block; its chroma block is half that


def tree_functions():
    """`_magnitude` and `_picture_magnitude` of this worktree's chroma_ramp.py, loaded by path. That file imports
    `.policy` at its top (two gain ranges these two functions never read), and policy imports packing, which
    imports torch: a stub module stands in for policy, so nothing of the package is imported."""
    sys.dont_write_bytecode = True  # no __pycache__ beside the tree's file
    path = Path(__file__).resolve().parents[2] / "models/tt_dit/pipelines/minimax_h3/chroma_ramp.py"
    package, policy = types.ModuleType("_tree1552"), types.ModuleType("_tree1552.policy")
    package.__path__ = []
    policy.CHROMA_PICTURE_REF_GAINS = policy.CHROMA_RAMP_TRIM_GAINS = None
    sys.modules.update({package.__name__: package, policy.__name__: policy})
    spec = importlib.util.spec_from_file_location("_tree1552.chroma_ramp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._magnitude, module._picture_magnitude


def open_clip(path, w, h):
    assert w % 2 == 0 and h % 4 == 0, f"{w}x{h}: the tree's chroma view needs an even width and a height in fours"
    frames, rest = divmod(Path(path).stat().st_size, w * h * 3 // 2)
    assert frames and not rest, f"{path}: not a whole number of {w}x{h} yuv420p frames"
    return np.memmap(path, np.uint8, "r", shape=(frames, h * 3 // 2, w))


def open_pair(w, h, on_path, off_path):
    on, off = open_clip(on_path, w, h), open_clip(off_path, w, h)
    assert len(on) == len(off), f"ON has {len(on)} frames, OFF {len(off)}"
    assert len(off) > 25, f"{len(off)} frames: frames 0, 8, 24 and the last need more than 25"
    return on, off


def open_picture(path, w, h):
    picture = Image.open(path).convert("RGB")
    assert picture.size == (w, h), f"{path} is {picture.size}, the clip {(w, h)}"
    return np.asarray(picture)


def planes(frame, h):
    """Y, U and V of one planar yuv420 frame, as views."""
    quarter = h // 4
    return frame[:h], frame[h : h + quarter].reshape(h // 2, -1), frame[h + quarter :].reshape(h // 2, -1)


def picture_luma(picture):
    """The BT.601 limited-range Y of an RGB picture, rounded as `_picture_magnitude` rounds its chroma."""
    return 16 + np.rint(picture.astype(np.float32) @ np.float32((65.481, 128.553, 24.966)) / 255)


def sharpness(y):
    """Variance of the 4-neighbour Laplacian, over the pixels that have all four neighbours."""
    y = y.astype(np.float32)
    laplacian = y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:] - 4 * y[1:-1, 1:-1]
    return float(laplacian.var(dtype=np.float64))


def block_sums(plane, size):
    return plane.reshape(plane.shape[0] // size, size, plane.shape[1] // size, size).sum(axis=(1, 3), dtype=np.float64)


def still_scan(clip, h, magnitude):
    """One pass over a clip, a frame at a time. Per frame: the chroma magnitude, the mean Y and each block's mean
    Y. Per block: the sum over the clip of |frame t - frame t-1|, of Y and of U plus V."""
    rows, columns = h // BLOCK, clip.shape[2] // BLOCK
    magnitudes, luma = np.empty(len(clip)), np.empty(len(clip))
    means, moved = np.empty((len(clip), rows, columns)), np.zeros((2, rows, columns))
    previous = None
    for t, frame in enumerate(clip):
        magnitudes[t] = magnitude(frame, h)
        y, u, v = planes(frame, h)
        luma[t] = y.mean()
        current = [
            plane[: rows * size, : columns * size].astype(np.int16)
            for plane, size in ((y, BLOCK), (u, BLOCK // 2), (v, BLOCK // 2))
        ]
        means[t] = block_sums(current[0], BLOCK) / BLOCK**2
        if previous is not None:
            dy, du, dv = (np.abs(now - before) for now, before in zip(current, previous))
            moved[0] += block_sums(dy, BLOCK)
            moved[1] += block_sums(du, BLOCK // 2) + block_sums(dv, BLOCK // 2)
        previous = current
    return magnitudes, luma, means, moved


def over(a, b):
    return a / b if b else None


def plain(value):
    """`value` as json writes it: lists, 6 decimals, null for a ratio with no denominator or a mean of no pixels."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6) if np.isfinite(value) else None
    return value


def pair_rows(name, w, h, picture_path, on_path, off_path, out):
    magnitude, picture_magnitude = tree_functions()
    picture = open_picture(picture_path, w, h)
    clips = dict(zip(("on", "off"), open_pair(w, h, on_path, off_path)))
    n = len(clips["off"])
    at = [0, 8, 24, 120, n - 1] if n > 121 else [0, 8, 24, n - 1]
    reference = picture_magnitude(picture)
    assert reference > 0, "a start picture without colour has no chroma ratio"
    picture_y = picture_luma(picture)
    picture_sharpness = sharpness(picture_y)
    scans = {arm: still_scan(clip, h, magnitude) for arm, clip in clips.items()}

    # The still set: the quarter of the blocks whose mean Y moves least over the OFF clip, for both arms.
    deviation = scans["off"][2].std(axis=0)
    count = max(1, deviation.size // 4)
    still = np.zeros(deviation.size, bool)
    still[np.argsort(deviation, axis=None, kind="stable")[:count]] = True
    still = still.reshape(deviation.shape)

    arms = {}
    for arm, (magnitudes, luma, _, moved) in scans.items():
        ratio = magnitudes / reference
        frame0 = clips[arm][0, :h].astype(np.float32)
        apart = frame0 - picture_y
        arms[arm] = {
            "ratio": ratio[at],
            "ramp": ratio[:9],
            "ratio_min": ratio.min(),
            "ratio_max": ratio.max(),
            "luma": luma[at],
            "flicker_y": moved[0][still].sum() / (count * BLOCK**2 * (n - 1)),
            "flicker_chroma": moved[1][still].sum() / (count * BLOCK**2 // 2 * (n - 1)),
            "sharpness0": sharpness(frame0),
            "sharpness0_over_picture": over(sharpness(frame0), picture_sharpness),
            "luma0_minus_picture": apart.mean(),
            "luma0_minus_picture_highlights": apart[picture_y > 180].mean() if (picture_y > 180).any() else None,
            "luma0_minus_picture_shadows": apart[picture_y < 60].mean() if (picture_y < 60).any() else None,
        }
    on, off = arms["on"], arms["off"]
    luma_diff = on["luma"] - off["luma"]
    low, high = BAND
    verdicts = {
        "needs_trims": bool((off["ratio"] > high).any()),
        "line1": bool(((on["ratio"] >= low) & (on["ratio"] <= high)).all()),
        "line2": bool((np.abs(luma_diff) <= 0.5).all()),
        "line3": bool(
            on["flicker_y"] <= 1.03 * off["flicker_y"] and on["flicker_chroma"] <= 1.03 * off["flicker_chroma"]
        ),
        "line4": bool(on["sharpness0"] >= 0.99 * off["sharpness0"]),
        "off_in_band": bool(((off["ratio"] >= low) & (off["ratio"] <= high)).all()),
    }
    result = {
        "name": name,
        "width": w,
        "height": h,
        "frames": n,
        "at": at,
        "picture_magnitude": reference,
        "picture_sharpness": picture_sharpness,
        "still_blocks": count,
        "blocks": deviation.size,
        "off": off,
        "on": on,
        "luma_on_minus_off": luma_diff,
        "flicker_y_on_over_off": over(on["flicker_y"], off["flicker_y"]),
        "flicker_chroma_on_over_off": over(on["flicker_chroma"], off["flicker_chroma"]),
        "sharpness0_on_over_off": over(on["sharpness0"], off["sharpness0"]),
        "verdicts": verdicts,
    }
    result = plain(result)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")

    def four(value):
        return "none" if value is None else f"{value:.4f}"

    print(
        f"{name[:160]} n={n} F={'/'.join(map(str, at))}"
        f" off={'/'.join(map(four, result['off']['ratio']))} on={'/'.join(map(four, result['on']['ratio']))}"
        f" max|dluma|={np.abs(luma_diff).max():.3f}"
        f" flickY={four(result['flicker_y_on_over_off'])} flickC={four(result['flicker_chroma_on_over_off'])}"
        f" sharp={four(result['sharpness0_on_over_off'])} "
        + " ".join(f"{key}={int(value)}" for key, value in verdicts.items())
    )


def to_rgb(y, u, v):
    """BT.601 limited-range yuv420 planes to RGB uint8, the chroma brought to luma size bilinearly."""
    size = (y.shape[1], y.shape[0])
    u, v = (
        np.asarray(Image.fromarray(np.ascontiguousarray(plane)).resize(size, Image.BILINEAR), np.float32) - 128
        for plane in (u, v)
    )
    y = (y.astype(np.float32) - 16) * (255 / 219)
    rgb = np.stack([y + 1.596027 * v, y - 0.391762 * u - 0.812968 * v, y + 2.017232 * u], axis=-1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def sheet(name, w, h, picture_path, on_path, off_path, out):
    picture = open_picture(picture_path, w, h)
    on, off = open_pair(w, h, on_path, off_path)
    n = len(off)
    cell = (336, round(336 * h / w))
    left, top = 40, 30  # margins for the row and column labels
    canvas = Image.new("RGB", (left + 4 * cell[0], top + 4 * cell[1]))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 2), f"{name}   {w}x{h}, {n} frames", fill="white")
    for column, label in enumerate(("start picture", "OFF", "ON", "chroma ON - OFF, x16 about grey")):
        draw.text((left + column * cell[0] + 4, 16), label, fill="white")
    grey = np.full((h, w), 126, np.uint8)  # limited-range mid grey
    for row, t in enumerate((0, 8, 24, n - 1)):
        draw.text((4, top + row * cell[1] + 4), f"f{t}", fill="white")
        (y0, u0, v0), (y1, u1, v1) = planes(off[t], h), planes(on[t], h)
        du, dv = (
            np.clip(128 + 16 * (trimmed.astype(np.int16) - plain_), 0, 255).astype(np.uint8)
            for trimmed, plain_ in ((u1, u0), (v1, v0))
        )
        for column, rgb in enumerate((picture, to_rgb(y0, u0, v0), to_rgb(y1, u1, v1), to_rgb(grey, du, dv))):
            scaled = Image.fromarray(rgb).resize(cell, Image.LANCZOS)
            canvas.paste(scaled, (left + column * cell[0], top + row * cell[1]))
    canvas.save(out)


if __name__ == "__main__":
    if len(sys.argv) != 9 or sys.argv[1] not in ("rows", "sheet"):
        sys.exit(__doc__)
    mode, name, width, height, *paths = sys.argv[1:]
    {"rows": pair_rows, "sheet": sheet}[mode](name, int(width), int(height), *paths)
