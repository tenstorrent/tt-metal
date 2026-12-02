#!/usr/bin/env python3
"""look1123a.py <stack>: the RULE.txt look of task #1123's adapter rows of one stack (s3m025, v1n or v1nm025), on the
host CPU (through fasth3-cpu, python -I, from a scratch folder).

For each case (the alley, text, seed 6; the hedgehog start frame, seed 44) it sets beside each other, at the same
pixel coordinates (regions-adapters.json: picked by crop1123.py from the clean end's clip before any arm clip
existed), the clean end (base H3 + LightX2V, 4 forwards, front door), the shimmer end (the ErosMax low-step file, 8
forwards, front door), the same stack at full steps (the reference of the row) and the arms that exist
(<stack>lx: LightX2V, 4 forwards; <stack>hf: HyperFlow, 8 forwards). It writes into the result folder
  crops/<name>.<A|B>.png                      the rule's crops (crop1123.py: frames 120-127 at 4x)
  crops/adapters/<stack>-<case>-<A|B>.png     a row an arm: frames 120 and 121 at 2x, two frame differences x8
  crops/adapters/<stack>-<case>-own.png       text case only: the script's pick on each arm's own clip (own:<name>)
  crops/adapters/<stack>-<case>-frames.png    the strip (0/25/50/75/100%) of every row
  pairs/<arm clip>-vs-full.mp4                the full-steps reference left, the arm right
  diff/<arm clip>-diff.mp4                    the arm's difference video (task #1140's method)
  numbers-adapters-<stack>.json               crop numbers, scene detector, the model-accuracy method's lines
Numbers are aids, never a verdict. A sheet is made as soon as the reference exists, with the arms there are.
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crop1123 as C  # noqa: E402
import look1123m as L  # noqa: E402

M, OUT = L.M, L.OUT
REGIONS = OUT / "regions-adapters.json"
SHEETS = OUT / "crops" / "adapters"
TASK1143 = Path("/home/smarton/fasth3/private/full-steps/clips")
FULL = {"s3m025": OUT / "clips", "v1n": TASK1143, "v1nm025": TASK1143}
CASES = {  # case: (regions cell, clip tail, clean end, shimmer end)
    "alley": ("alley-t-s6", "alley-10-f{n}-d-s6", f"{L.CHAT}/hf/alley/lightx2v-alley-s6.mp4",
              f"{L.CHAT}/hf/alley/erosmax8-alley-s6.mp4"),
    "ex4s": ("ex4-i-s44", "ex4s-10-f{n}-d-s44", f"{L.CHAT}/hf/live/lx-ex4-i2v-10s-s44.mp4",
             f"{L.CHAT}/hf/row44/erosmax8-ex4-i2v-s44.mp4"),
}
ARMS = (("lx", 4, "LightX2V, 4 forwards"), ("hf", 8, "HyperFlow, 8 forwards"))
STRIP = (0, 60, 121, 181, 242)


def quiet(fn, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*args)
    return buf.getvalue()


def crops(clip, name, cell):
    return json.loads(quiet(C.cut, str(clip), name, cell, str(REGIONS), str(OUT)).split("CROP1123 ", 1)[1])["regions"]


def tiles(mid, xy):
    x, y = xy
    t = mid[:, y : y + C.SIDE, x : x + C.SIDE]
    ys = C.luma(t)
    d = lambda a, b: L.tile(np.clip(np.abs(ys[b] - ys[a]) * 8, 0, 255).astype(np.uint8)[..., None].repeat(3, -1), 2)  # noqa: E731
    return [L.tile(t[0], 2), L.tile(t[1], 2), d(0, 1), d(4, 5)]


def main(stack):
    regions = lambda: json.loads(REGIONS.read_text())  # noqa: E731
    numbers = {}
    for case, (cell, tail, clean, shimmer) in CASES.items():
        ref = FULL[stack] / f"{stack}-{tail.format(n=49)}.mp4"
        rows = [("clean end: base H3 + LightX2V, 4 forwards (front door)", Path(clean), None),
                ("shimmer end: the ErosMax low-step file, 8 forwards (front door)", Path(shimmer), None),
                (f"reference: {stack} at full steps, 49 forwards", ref, None)]
        for arm, n, what in ARMS:
            clip = OUT / "clips" / f"{stack}{arm}-{tail.format(n=n)}.mp4"
            if clip.exists():
                rows.append((f"ARM: {stack} + {what}", clip, arm))
        if not ref.exists():
            print(f"LOOKA {stack} {case}: no reference {ref}", flush=True)
            continue
        info, sheet = {}, {r: [] for r in ("A", "B", "own")}
        heads = {r: [] for r in sheet}
        strips = []
        for what, clip, arm in rows:
            name = clip.stem
            rec = crops(clip, name, cell)
            mid = C.frames(str(clip), range(C.FIRST, C.FIRST + C.COUNT))
            n = {"what": what, "clip": str(clip), "crops": rec}
            for r in ("A", "B"):
                sheet[r].append(tiles(mid, rec[r]["xy"]))
                heads[r].append(f"{what}  [{name}]  region {r} at {rec[r]['xy']}  change {np.mean(rec[r]['change']):.2f}"
                                f"  detail {np.mean(rec[r]['detail']):.0f}")
            if arm and "-t-" in cell:  # a text cell: the same coordinates need not show the same object
                quiet(C.pick, str(clip), f"own:{name}", str(REGIONS))
                own = crops(clip, name, f"own:{name}")
                n["own_pick"], n["own_crops"] = regions()[f"own:{name}"], own
                for r in ("ownA", "ownB"):
                    sheet["own"].append(tiles(mid, own[r]["xy"]))
                    heads["own"].append(f"{what}  [{name}]  own pick {r[-1]} at {own[r]['xy']}  change "
                                        f"{np.mean(own[r]['change']):.2f}  detail {np.mean(own[r]['detail']):.0f}")
            if arm or clip == ref:
                n["scene_detector"], n["cut_frame"] = L.cut(clip, OUT / "stills")
                n["method"] = M.lines(M.method(str(clip), L.PICTURE if case == "ex4s" else None, still_camera=case == "ex4s"))
            if arm:
                dv, pv = OUT / "diff" / f"{name}-diff.mp4", OUT / "pairs" / f"{name}-vs-full.mp4"
                if not dv.exists():
                    M.difference_video(L.rgb(clip), str(dv))
                if not pv.exists():
                    L.pair(ref, clip, f"{stack} at full steps, 49 forwards, speed defaults off", f"{what[5:]}, same start noise", pv)
                n["difference_video"], n["pair"] = str(dv), str(pv)
            strips.append([np.asarray(Image.fromarray(f).resize((448, 256), Image.LANCZOS)) for f in C.frames(str(clip), STRIP)])
            info[name] = n
        cols = ["f120 x2", "f121 x2", "|f121-f120| x8", "|f125-f124| x8"]
        made = {r: L.sheet(sheet[r], cols, heads[r], SHEETS / f"{stack}-{case}-{r}.png") for r in sheet if sheet[r]}
        made["frames"] = L.sheet(strips, [f"f{t}" for t in STRIP], [f"{w}  [{c.stem}]" for w, c, _ in rows],
                                 SHEETS / f"{stack}-{case}-frames.png")
        numbers[case] = {"cell": cell, "regions": regions()[cell], "rows": info, "sheets": made}
        short = {k: {"A": [round(float(np.mean(v["crops"]["A"][q])), 2) for q in ("change", "detail")],
                     "B": [round(float(np.mean(v["crops"]["B"][q])), 2) for q in ("change", "detail")],
                     "cut": v.get("scene_detector")} for k, v in info.items()}
        print(f"LOOKA {stack} {case} " + json.dumps({"rows [change, detail]": short, "sheets": made}), flush=True)
    (OUT / f"numbers-adapters-{stack}.json").write_text(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
