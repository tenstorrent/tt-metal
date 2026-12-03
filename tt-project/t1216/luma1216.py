#!/usr/bin/env python3
"""luma1216.py <out folder> <result folder>: brightness and colour of task #1216's chain at each clip's end (CPU only).

The columns the 03:08 PST 12-03 update asks for, with task #1211's formulas (hf_stills.py, copied, not run: it writes
into task #1211's folder): luma mean and spread (PIL "L"), HSV saturation mean, share of pixels under 24 and over 232,
on the start picture and each clip's last frame as the client gets it (<name>.last.png, decoded from the served export).
Check: the same code on the chat agent's LightX2V chain frames (read only) must give task #1211's chain8-look.json.
Also where the luma moves: per clip the start picture the model got, lossless frames 0, 1, 8, 24, 120, 242 (Y of the
yuv420p frames brought to full range), and the fed-back frame, so a shift in the feed-back path would show.
-> luma-rows.txt, luma-rows.json. Run through harness/bin/fasth3-cpu with python -I.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

W, H, N = 1344, 768, 243
FB = W * H * 3 // 2
FIRST = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg"
LX = "/home/smarton/chat-run/fl/chain8-lx"
LXJSON = "/home/smarton/fasth3/private/lightx2v-stream-chain/detail/chain8-look.json"
TRACE = (0, 1, 8, 24, 120, 242)


def cover(img, w=W, h=H):  # hf_stills.py cover
    if img.size == (w, h):
        return img
    s = max(w / img.size[0], h / img.size[1]); rs = (round(img.size[0] * s), round(img.size[1] * s))
    l, t = (rs[0] - w) // 2, (rs[1] - h) // 2
    return img.resize(rs, Image.LANCZOS).crop((l, t, l + w, t + h))


def look(im):  # hf_stills.py's row
    y = np.asarray(im.convert("L"), np.float32); s = np.asarray(im.convert("HSV"), np.float32)[..., 1]
    return {"luma_mean": round(float(y.mean()), 1), "luma_spread": round(float(y.std()), 1), "saturation": round(float(s.mean()), 1),
            "dark_share": round(float((y < 24).mean()), 4), "bright_share": round(float((y > 232).mean()), 4)}


def line(name, r):
    return (f"{name:<14}{r['luma_mean']:7.1f}{r['luma_spread']:8.1f}{r['saturation']:8.1f}{100 * r['dark_share']:8.1f}%"
            f"{100 * r['bright_share']:8.1f}%")


def main():
    root, res = Path(sys.argv[1]), Path(sys.argv[2])
    stems = sorted((str(j)[:-5] for j in root.glob("*-k[1-8].json")), key=lambda s: int(s[-1]))
    first = cover(Image.open(FIRST).convert("RGB"))
    out = {"hyperflow": {"first": look(first)}, "lightx2v_chat_chain": {"first": look(first)}, "trace": {}}
    for s in stems:
        out["hyperflow"][f"last{s[-1]}"] = look(Image.open(s + ".last.png").convert("RGB"))
    for k in range(1, 9):
        out["lightx2v_chat_chain"][f"last{k}"] = look(Image.open(f"{LX}/last{k}.png").convert("RGB"))
    want = json.load(open(LXJSON))
    out["check_against_task_1211"] = "same" if want == out["lightx2v_chat_chain"] else "DIFFERS"
    for s in stems:
        v = np.memmap(s + ".yuv", dtype=np.uint8, mode="r")
        assert v.size == N * FB, f"{s}.yuv: {v.size} bytes"
        v = v.reshape(N, H * 3 // 2, W)
        full = lambda n: round((float(v[n, :H].mean(dtype=np.float64)) - 16) * 255 / 219, 1)   # noqa: E731
        out["trace"][f"clip{s[-1]}"] = {"start_png": look(Image.open(s + ".start.png").convert("RGB"))["luma_mean"],
                                        **{f"f{n}": full(n) for n in TRACE},
                                        "fed_back_png": out["hyperflow"][f"last{s[-1]}"]["luma_mean"]}
    head = f"{'frame':<14}{'luma':>7}{'spread':>8}{'satur.':>8}{'under 24':>9}{'over 232':>9}"
    t = ["Brightness and colour at each clip's end (the frame fed to the next clip: last frame of the served export).",
         "luma = mean grey level (0-255), spread = its standard deviation, satur. = HSV saturation mean (0-255),",
         "under 24 / over 232 = share of pixels near black / near white. Formulas: task #1211's hf_stills.py.", "",
         "HyperFlow 8 on base H3, this task's blx04 chain", head, line("start picture", out["hyperflow"]["first"])]
    t += [line(f"clip {s[-1]} end", out["hyperflow"][f"last{s[-1]}"]) for s in stems]
    t += ["", f"LightX2V as served, the chat agent's chain (check against task #1211's rows: {out['check_against_task_1211']})", head,
          line("start picture", out["lightx2v_chat_chain"]["first"])]
    t += [line(f"clip {k} end", out["lightx2v_chat_chain"][f"last{k}"]) for k in range(1, 9)]
    t += ["", "Where HyperFlow's luma moves (mean grey level, full range): the start picture the model got, the lossless",
          "frames as rendered (no pin), and the frame fed to the next clip.",
          f"{'clip':<6}{'start':>7}" + "".join(f"{'f' + str(n):>7}" for n in TRACE) + f"{'fed back':>10}"]
    for c, r in out["trace"].items():
        t.append(f"{c[4:]:<6}{r['start_png']:7.1f}" + "".join(f"{r['f' + str(n)]:7.1f}" for n in TRACE) + f"{r['fed_back_png']:10.1f}")
    json.dump(out, open(res / "luma-rows.json", "w"), indent=1)
    open(res / "luma-rows.txt", "w").write("\n".join(t) + "\n")
    print("\n".join(t))


if __name__ == "__main__":
    main()
