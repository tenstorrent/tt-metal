#!/usr/bin/env python
"""t1565: replay ErosMax's chroma ramp trim of ltx-rt 7a06b31c9dfe (old) and 5c9369c8e26e (new), and the server's
export hold (ltx-server ltx_server/h3.py ToneHold and pin_first_frame at SERVER_REV), on saved decoded frames.
CPU only; reads the two trees and the server's file through `git show`, writes one JSON per pair.

  recompute1565.py NAME W H PICTURE.png OFF.yuv ON.yuv|- OUT.json

Colour = mean |Cb,Cr| of a frame (chroma_ramp._magnitude: 8 px chroma border left out) over the picture's.
Arms: off (as decoded), old, new (the model trims), and each of the three through the export in two forms:
+hold = ToneHold's gain alone (what a stream clip gets: no pin, no band hold);
+exp = ToneHold with the band hold, then frame 0 pinned to the picture (what a start-picture job outside a stream gets).
"""
import ast
import json
import math
import subprocess
import sys
import types

import numpy as np
from PIL import Image

TREE = "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1565"
OLD, NEW = "7a06b31c9dfe", "5c9369c8e26e"
RAMP = "models/tt_dit/pipelines/minimax_h3/chroma_ramp.py"
POLICY = "models/tt_dit/pipelines/minimax_h3/policy.py"
SERVER = "/home/smarton/sulphur/ltx-server"
SERVER_REV = "2940cbbdd"
SERVER_NAMES = {"_chroma_mag", "_match_planes", "_yuv420p_frame", "pin_first_frame", "_unsharp_undo", "_to_numpy", "ToneHold"}
TRACE = 20
SERVER_CONSTANTS = ("TONE_HOLD_", "TONE_MATCH_", "CHROMA_", "PIN_HANDOFF_FRAMES", "LEVEL_MAX")


def git_show(repo, rev, path):
    return subprocess.check_output(["git", "-C", repo, "show", f"{rev}:{path}"], text=True)


def _names(node):
    return [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign) else []


def tree_trim(rev):
    """chroma_ramp.py of ltx-rt `rev` as a module, with that tree's own CHROMA_* values from policy.py."""
    package = types.ModuleType(f"tree_{rev}")
    package.__path__ = []
    sys.modules[package.__name__] = package
    policy = types.ModuleType(f"{package.__name__}.policy")
    for node in ast.parse(git_show(TREE, rev, POLICY)).body:
        for name in _names(node):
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
    keep = [n for n in ast.parse(git_show(SERVER, SERVER_REV, "ltx_server/ref_fl_colour.py")).body
            if set(_names(n)) & {"_M", "_O"} or isinstance(n, ast.FunctionDef) and n.name == "rgb_to_yuv601"]
    exec(compile(ast.Module(keep, type_ignores=[]), "ref_fl_colour", "exec"), colour.__dict__)
    sys.modules[colour.__name__] = colour
    module = types.ModuleType("ltxs.h3")
    module.__package__ = "ltxs"
    module.math = math
    keep = [n for n in ast.parse(git_show(SERVER, SERVER_REV, "ltx_server/h3.py")).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in SERVER_NAMES
            or any(name.startswith(SERVER_CONSTANTS) for name in _names(n))]
    for node in keep:
        try:
            exec(compile(ast.Module([node], type_ignores=[]), "h3", "exec"), module.__dict__)
        except NameError:       # a constant built from the mode sets (TONE_HOLD_MODES): not used here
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


def main(name, width, height, picture_path, off_path, on_path, out_path, sheet_path=""):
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

    def exported(frames, pinned):
        frames = frames.copy()
        hold = server.ToneHold(image, server.TONE_HOLD_FRAMES, match=pinned)
        trace = []      # the hold's state after each of the first frames: chroma gain, band gain, band offsets
        for i in range(TRACE):
            hold(frames[i:i + 1])
            trace.append([round(hold._cgain, 4), round(hold._mgain, 4), np.round(hold._band, 2).tolist() if pinned else None])
        hold(frames[TRACE:])
        if pinned:
            frames = server.pin_first_frame(frames, image)
        return frames, {"cgain": round(hold._cgain, 5), "mgain": round(hold._mgain, 5), "trace": trace}

    record = {"name": name, "width": width, "height": height, "frames": count, "picture": picture_path,
              "off": off_path, "on": on_path, "old": OLD, "new": NEW, "server": SERVER_REV,
              "policy_old": {k: v for k, v in vars(old.policy).items() if k.startswith("CHROMA_") and k.endswith("GAINS")},
              "policy_new": {k: v for k, v in vars(new.policy).items() if k.startswith("CHROMA_") and k.endswith("GAINS")},
              "curves": {}, "logs": {}, "export": {}}
    record["curves"]["off"] = curve(off)
    kept = {}
    for label, module in (("old", old), ("new", new)):
        frames, logs = np.array(off), []
        module.ChromaRampTrim(height, None, logs.append, picture)(frames)
        record["logs"][label] = logs
        record["curves"][label] = curve(frames)
        kept[label] = frames
    record["new_equals_old"] = bool(np.array_equal(kept["old"], kept["new"]))
    differ = np.flatnonzero((kept["old"] != kept["new"]).reshape(count, -1).any(axis=1))
    record["frames_new_differs"] = [int(differ[0]), int(differ[-1]), int(differ.size)] if differ.size else []
    if on_path != "-":
        on = np.memmap(on_path, np.uint8, "r").reshape(count, rows, width)
        record["stored_on_equals_old_replay"] = bool(np.array_equal(on, kept["old"]))
        record["curves"]["stored_on"] = curve(on)
    for label, frames in (("off", off), ("old", kept["old"]), ("new", kept["new"])):
        for form, pinned in (("hold", False), ("exp", True)):
            out, state = exported(np.asarray(frames), pinned)
            record["curves"][f"{label}+{form}"] = curve(out)
            record["export"][f"{label}+{form}"] = state
            if sheet_path and form == "exp":
                kept[f"{label}+exp"] = out
            del out
    if sheet_path:
        sheet(sheet_path, picture, {"off": off, "off+exp": kept["off+exp"], "old+exp": kept["old+exp"],
                                    "new+exp": kept["new+exp"]},
              [8, 24, 120, count - 1] if count > 121 else [8, 24, count - 1], height, record["curves"], base)
    at = [0, 8, 24, 120, count - 1] if count > 121 else [0, 8, 24, count - 1]
    record["at"] = at
    record["rows"] = {arm: [values[i] for i in at] for arm, values in record["curves"].items()}
    with open(out_path + ".tmp", "w") as f:
        json.dump(record, f)
    import os
    os.replace(out_path + ".tmp", out_path)
    print(name, "new==old", record["new_equals_old"], "stored==old", record.get("stored_on_equals_old_replay"),
          " ".join(f"{arm} {' '.join(f'{v:.3f}' for v in values)} |" for arm, values in record["rows"].items()), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
