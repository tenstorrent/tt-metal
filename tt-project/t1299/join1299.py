#!/usr/bin/env python3
"""Task 1299: the reads of RULE-JOIN.txt (/home/smarton/fasth3/private/flicker-17/join-fix/RULE-JOIN.txt).

  fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B join1299.py saved <tree>
      task 1254's saved chunk decodes joined by the tree's own 8-bit join, read against the authors' float join
      (lines A1 and A2), and the grid patch of the look fixed from job 366's clip.
  fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B join1299.py device <clip.yuv>
      the device clip of this task read against the float join (lines B1 and B2), beside job 366's.

Task 1278's join1278.py is imported for its join, its export and its conversions; its folders are pointed at this
task's. Writes only: DATA, and rows-saved.* / rows-device.* beside this file.
"""
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "/home/smarton/fasth3/data/t1299"
P3_LINE, R17_LINE = 0.07, 0.05


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


j = _load("join1278", os.path.join(HERE, "..", "t1278", "join1278.py"))
j.DATA = DATA
r, r17, v17 = j.r, j.r17, j.v17
W, H = r.BIG
L1254 = j.L1254


def row(m, w):
    return {"phase3": m[w]["prof17"][3], "R17": m[w]["R17"], "rest": m[w]["rest"]}


def against(tag, new, ref, two_sided_r17):
    """Phase 3 and R17 of `new` against the float join per window; True when leaves and grid hold the lines."""
    out, ok = [f"{tag} against the float join (L.cpu):"], True
    for w in ("leaves", "grid", "text"):
        d3 = new[w]["prof17"][3] - ref[w]["prof17"][3]
        d17 = new[w]["R17"] - ref[w]["R17"]
        hold3 = abs(d3) <= P3_LINE
        hold17 = abs(d17) <= R17_LINE if two_sided_r17 else d17 <= R17_LINE
        if w != "text":
            ok = ok and hold3 and hold17
        out.append(f"  {w:<7} phase 3 {new[w]['prof17'][3]:.3f} against {ref[w]['prof17'][3]:.3f} ({d3:+.3f}) "
                   f"{'holds 0.07' if hold3 else 'OVER 0.07'}   R17 {new[w]['R17']:.3f} against {ref[w]['R17']:.3f} "
                   f"({d17:+.3f}) {'holds 0.05' if hold17 else 'OVER 0.05'}" + ("   (given, not judged)" if w == "text" else ""))
    return out, ok


def patch(dev, cpu):
    """The look's grid patch: the still box where job 366's frames read the largest phase 3 over the float join's."""
    both = [i for i in dev["grid"]["still"] if i in cpu["grid"]["still"]]
    add = {i: dev["boxes"][i]["prof17"][3] - cpu["boxes"][i]["prof17"][3] for i in both}
    best = max(add, key=add.get)
    return {"box": best - 2, "at": list(r17.grid_boxes(r.BIG)[best - 2]), "addition": round(add[best], 3),
            "dev": dev["boxes"][best]["prof17"][3], "cpu": cpu["boxes"][best]["prof17"][3]}


def measures(clips, exports=()):
    ms, es = {}, {}
    for name, clip in clips.items():
        ms[name] = r.measure(clip, r.BIG, 9)
        if name in exports:
            es[name] = r.measure(j.export(clip, name), r.BIG, 9)
    return ms, es


def save(name, text, store):
    with open(os.path.join(HERE, name + ".txt"), "w") as f:
        f.write("\n".join(text) + "\n")
    with open(os.path.join(HERE, name + ".json"), "w") as f:
        json.dump(store, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("\n".join(text))


def saved(tree):
    mod = j.tree_join(tree)
    video = mod_join = j.join_tree(mod)
    # 4 chunks of 17 frames and the last chunk's 5-frame tail; the reads take frames 0-68
    assert video.dtype == np.uint8 and video.shape == (73, H * 3 // 2, W), (video.dtype, video.shape)
    os.makedirs(os.path.join(DATA, "L"), exist_ok=True)
    path = os.path.join(DATA, "L", "join-new.yuv")
    np.ascontiguousarray(mod_join).tofile(path)
    was = np.memmap("/home/smarton/fasth3/data/t1278/L/join-new.yuv", dtype=np.uint8, mode="r")
    same = was.size == video.size and bool(np.array_equal(was, video.reshape(-1)))
    clips = {"L.cpu": r.yuv_clip(os.path.join(L1254, "cpu.yuv")), "L.join": r.yuv_clip(os.path.join(L1254, "join.yuv")),
             "L.new": r.yuv_clip(path), "L.dev": r.yuv_clip(v17.DEV_YUV)}
    ms, es = measures(clips, exports=("L.cpu", "L.new"))
    text = [f"Saved decodes joined by {tree}", f"  joined bytes equal task 1278's join-new.yuv: {same}"]
    out, ok = against("A. lossless: L.new (the final code's join of the saved decodes)", ms["L.new"], ms["L.cpu"], True)
    text += out + [f"  lines A1 and A2: {'PASS' if ok else 'MISS'}", ""]
    for tag, name in (("before: L.join (old 8-bit join, CPU redo)", "L.join"), ("before: L.dev (job 366's frames)", "L.dev")):
        text += against(tag, ms[name], ms["L.cpu"], True)[0] + [""]
    text += against("export (given, not a pass line): L.new", es["L.new"], es["L.cpu"], True)[0] + [""]
    p = patch(ms["L.dev"], ms["L.cpu"])
    text.append(f"grid patch of the look: box {p['box']} at {p['at']}: job 366 phase 3 {p['dev']:.3f} against "
                f"{p['cpu']:.3f} ({p['addition']:+.3f})")
    store = {"tree": tree, "same_bytes_as_1278": same, "pass_A": ok, "patch": p,
             "lossless": {n: {w: row(m, w) for w in ("leaves", "grid", "text")} for n, m in ms.items()},
             "export": {n: {w: row(m, w) for w in ("leaves", "grid", "text")} for n, m in es.items()}}
    save("rows-saved", text, store)


def device(clip_yuv):
    clips = {"L.cpu": r.yuv_clip(os.path.join(L1254, "cpu.yuv")), "D.new": r.yuv_clip(clip_yuv),
             "L.dev": r.yuv_clip(v17.DEV_YUV)}
    ms, es = measures(clips, exports=("L.cpu", "D.new", "L.dev"))
    text = [f"Device clip {clip_yuv}, frames 0-68"]
    out, ok = against("B. lossless: D.new (this task's device clip)", ms["D.new"], ms["L.cpu"], False)
    text += out + [f"  lines B1 and B2: {'PASS' if ok else 'MISS'}", ""]
    text += against("before: L.dev (job 366's frames)", ms["L.dev"], ms["L.cpu"], False)[0] + [""]
    text += against("export (given, not a pass line): D.new", es["D.new"], es["L.cpu"], False)[0] + [""]
    text += against("export, before: L.dev", es["L.dev"], es["L.cpu"], False)[0] + [""]
    text.append("s by frame around the joins (leaves window; frames 16-22, 33-39, 50-56):")
    for name in ("L.cpu", "L.dev", "D.new"):
        s = ms[name]["s"][1]
        text.append(f"  {name:<6}" + " | ".join(" ".join(f"{s[t]:.3f}" for t in range(a, a + 7)) for a in (16, 33, 50)))
    store = {"clip": clip_yuv, "pass_B": ok,
             "lossless": {n: {w: row(m, w) for w in ("leaves", "grid", "text")} for n, m in ms.items()},
             "export": {n: {w: row(m, w) for w in ("leaves", "grid", "text")} for n, m in es.items()}}
    save("rows-device", text, store)


if __name__ == "__main__":
    {"saved": saved, "device": device}[sys.argv[1]](sys.argv[2])
