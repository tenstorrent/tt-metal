#!/usr/bin/env python3
"""k1271.py rows|look: task #1271, RULE-DIP.txt (4): the candidate test of one job, 4 small + 2 full as it is (LCM
step, arm 2p) against 4 small + 2 full with the Euler step in both passes (arm 2e), same noise, a chain of two clips.
rows: the head pulse and shift, the sign-text and leaves flicker, the head hair share at frames 2, 4, 8, frame 0 luma
against the start picture, the last frame against the last picture, detail at frames 0, 8, 24, 120, PSNR and PCC of
the candidate against 4+2, and the verdict by the rule's letter. look: the pair, difference and head videos and the
crops. No seconds are read here (the optimization pause holds). Run with python -I through fasth3-cpu."""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "t1260"))
import measure1260 as m  # noqa: E402
import measure1271 as h  # noqa: E402

# the K1271_* overrides are for a dry run of this script on task 1260's saved chain clips, never for a result
K = Path(os.environ.get("K1271_K") or "/home/smarton/fasth3/private/stream-split/dip/k")
CL = Path(os.environ.get("K1271_CL") or K / "clips")
L = os.environ.get("K1271_L") or "v1td"
ARMS = [("4+2", "f4r2-2p"), ("4+2 euler", os.environ.get("K1271_B") or "f4r2-2e")]
FR = (0, 8, 24, 120)
LAST = m.PIC / "ex4-last.png"
W601 = np.array([0.299, 0.587, 0.114], np.float32)


def clip(tok, k):
    return CL / f"{L}-ex4fl-10-{tok}-s44-c{k}.mp4"


def start(tok, k):
    return m.PIC / "ex4-first.png" if k == 1 else CL / f"{L}-ex4fl-10-{tok}-s44-c{k}.start.png"


def do_rows():
    last_y, _ = m.picture(LAST)
    rows, ys = {}, {}
    for arm, tok in ARMS:
        for k in (1, 2):
            c, s = clip(tok, k), start(tok, k)
            if not c.exists():
                rows[f"{arm} c{k}"] = {"missing": str(c)}
                continue
            d = h.one(c, s)
            d["sink"] = max(0, max(dy for _, dy in d["shift"][1:7]))
            y8 = m.decode(c, "yuv420p")
            sy, _ = m.picture(s)
            sh, se = m.bands(sy)
            d["frames"] = len(y8)
            d["detail"] = {}
            for t in FR:
                f = m.luma(y8[t])
                hh, e = m.bands(f)
                d["detail"][t] = {"hair": float(hh.mean() / sh.mean()), "edge": float(e.mean() / se.mean()),
                                  "hair_head": float(m.win(hh, m.HEAD).mean() / m.win(sh, m.HEAD).mean()),
                                  "edge_head": float(m.win(e, m.HEAD).mean() / m.win(se, m.HEAD).mean()),
                                  "hair_fur": float(m.win(hh, m.FUR).mean() / m.win(sh, m.FUR).mean()),
                                  "edge_fur": float(m.win(e, m.FUR).mean() / m.win(se, m.FUR).mean()),
                                  "luma": float(f.mean() - sy.mean())}
            dl = m.luma(y8[-1]) - last_y
            d["last"] = {"psnr": float(10 * np.log10(255.0 ** 2 / float((dl ** 2).mean()))), "offset": float(dl.mean())}
            g = m.decode(c, "gray")
            d["flicker"] = {"text": m.flicker(g, m.TEXT), "leaves": m.flicker(g, m.LEAVES)}
            del g
            d.update(clip=str(c), start=str(s))
            rows[f"{arm} c{k}"] = d
            ys[(arm, k)] = y8
    a, b = ARMS[0][0], ARMS[1][0]
    pair = {}
    for k in (1, 2):
        if (a, k) not in ys or (b, k) not in ys:
            continue
        ps, pc = [], []
        for fa, fb in zip(ys[(a, k)], ys[(b, k)]):
            x, y = m.luma(fa), m.luma(fb)
            ps.append(10 * np.log10(255.0 ** 2 / max(float(((x - y) ** 2).mean()), 1e-9)))
            pc.append(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]))
        pair[f"c{k}"] = {"psnr_mean": float(np.mean(ps)), "psnr_min": float(np.min(ps)), "psnr_f0": float(ps[0]),
                         "pcc_mean": float(np.mean(pc)), "pcc_min": float(np.min(pc))}
    # the verdict by RULE-DIP (4), each condition with its numbers
    v = {"complete": all("missing" not in rows.get(f"{x} c{k}", {"missing": 1}) for x in (a, b) for k in (1, 2))}
    if v["complete"]:
        r = lambda arm, k: rows[f"{arm} c{k}"]  # noqa: E731
        v["void"] = r(a, 2)["pulse"] < 3
        v["pulse"] = {f"c{k}": [r(a, k)["pulse"], r(b, k)["pulse"]] for k in (1, 2)}
        v["sink"] = {f"c{k}": [r(a, k)["sink"], r(b, k)["sink"]] for k in (1, 2)}
        v["pulse_ok"] = all(r(b, k)["pulse"] < 3 for k in (1, 2))
        v["flicker_ratio"] = {f"c{k}": {w: r(b, k)["flicker"][w] / r(a, k)["flicker"][w] for w in ("text", "leaves")} for k in (1, 2)}
        v["flicker_ok"] = all(x < 1.15 for c in v["flicker_ratio"].values() for x in c.values())
        v["hair"] = {f"c{k}": {t: [r(a, k)["hair"][t], r(b, k)["hair"][t]] for t in (2, 4, 8)} for k in (1, 2)}
        v["hair_ok"] = all(y >= 0.90 * x for c in v["hair"].values() for x, y in c.values())
        v["luma0"] = {f"c{k}": [r(a, k)["Lw"][0], r(b, k)["Lw"][0]] for k in (1, 2)}
        v["luma0_ok"] = all(abs(y) - abs(x) <= 2.0 for x, y in v["luma0"].values())
        v["last_psnr"] = {f"c{k}": [r(a, k)["last"]["psnr"], r(b, k)["last"]["psnr"]] for k in (1, 2)}
        v["last_ok"] = all(y >= x - 1.0 for x, y in v["last_psnr"].values())
        nums = v["pulse_ok"] and v["flicker_ok"] and v["hair_ok"] and v["luma0_ok"] and v["last_ok"]
        v["by_numbers"] = "void" if v["void"] else ("gone, if the look shows no new fault" if nums else "miss")
    (K / "rows").mkdir(parents=True, exist_ok=True)
    json.dump({"rows": rows, "pair": pair, "verdict": v}, open(K / "rows" / "rows-k.json", "w"), indent=1)
    print("== RULE-DIP (4), blx04 job of chain1271: 4+2 as it is (LCM) | 4+2 with the Euler step ==")
    for nm, d in rows.items():
        if "missing" in d:
            print(f"{nm:12s} MISSING {d['missing']}")
            continue
        print(f"{nm:12s} pulse {d['pulse']:+5.1f}  sink {d['sink']:2d}  dy " + " ".join(f"{dy:+3d}" for _, dy in d["shift"])
              + f"  | flicker text {d['flicker']['text']:.3f} leaves {d['flicker']['leaves']:.3f}"
              + f" | frame 0 luma {d['Lw'][0]:+.2f} | last {d['last']['psnr']:.2f} dB {d['last']['offset']:+.2f}")
    for nm, d in rows.items():
        if "missing" in d:
            continue
        print(f"{nm:12s} head hair 0..12 " + " ".join(f"{x:.2f}" for x in d["hair"]) + "  | head luma " + " ".join(f"{x:+.1f}" for x in d["Lh"]))
    print("== detail against the clip's start picture: frame: hair, edge whole | head | fur; luma ==")
    for nm, d in rows.items():
        if "missing" in d:
            continue
        print(f"{nm:12s} " + "  ".join(f"f{t}: {x['hair']:.2f} {x['edge']:.2f} | {x['hair_head']:.2f} {x['edge_head']:.2f} | "
                                       f"{x['hair_fur']:.2f} {x['edge_fur']:.2f}; {x['luma']:+.1f}" for t, x in d["detail"].items()))
    for k, p in pair.items():
        print(f"pair {k}: candidate against 4+2, luma: PSNR mean {p['psnr_mean']:.2f} dB, min {p['psnr_min']:.2f}, frame 0 "
              f"{p['psnr_f0']:.2f}; PCC mean {p['pcc_mean']:.4f}, min {p['pcc_min']:.4f}")
    print("verdict", json.dumps(v))


def do_look():
    for d in ("pairs", "crops"):
        (K / d).mkdir(parents=True, exist_ok=True)
    acc = f"scale=flags={m.ACC}"
    x0, y0, w, hh = m.HEAD
    bx, by, bw, bh = x0 - 48, y0 - 48, w + 96, hh + 96  # the head with a margin, native size
    for k in (1, 2):
        col = {}
        for arm, tok in ARMS:
            if clip(tok, k).exists():
                col[arm] = m.decode(clip(tok, k), "rgb24", vf=acc)
        if len(col) < 2:
            print(f"c{k}: a clip is missing, no pair")
            continue
        (a, _), (b, _) = ARMS
        n = min(len(col[a]), len(col[b]))
        lab = m.band(1344, 22, [(0, f"c{k}: 4 small + 2 full as it is (LCM)"), (672, f"c{k}: 4 small + 2 full, Euler step (candidate)")])
        m.encode((np.concatenate([lab, np.concatenate([m.half(col[a][t]), m.half(col[b][t])], 1)], 0) for t in range(n)),
                 1344, 406, K / "pairs" / f"pair-c{k}.mp4")
        lab = m.band(672, 22, [(0, f"c{k}: |LCM - Euler| x 4, luma")])
        m.encode((np.concatenate([lab, m.half(m.grey3(np.abs(col[a][t].astype(np.float32) @ W601
                                                               - col[b][t].astype(np.float32) @ W601) * 4))], 0)
                  for t in range(n)), 672, 406, K / "pairs" / f"diff-c{k}.mp4")
        lab = m.band(4 * bw, 22, [(0, f"c{k} head, first 36 frames at 6 fps: LCM"), (2 * bw, "Euler step")])
        m.encode((np.concatenate([lab, np.concatenate([m.big(col[a][t, by:by + bh, bx:bx + bw], 2), m.big(col[b][t, by:by + bh, bx:bx + bw], 2)], 1)], 0)
                  for t in range(36)), 4 * bw, 2 * bh + 22, K / "pairs" / f"head-c{k}.mp4", fps=6)
        # the head strip: start picture, then frames 0, 2, 4, 6, 8, 12; one row per arm
        fr = (0, 2, 4, 6, 8, 12)
        rowsimg = [m.band(bw * (len(fr) + 1), 22, [(0, "start picture")] + [(bw * (i + 1), f"frame {t}") for i, t in enumerate(fr)])]
        for arm, tok in ARMS:
            _, srgb = m.picture(start(tok, k))
            rowsimg.append(m.band(bw * (len(fr) + 1), 22, [(0, f"c{k} {arm}" + (" (LCM)" if arm == a else " (candidate)"))]))
            rowsimg.append(np.concatenate([srgb[by:by + bh, bx:bx + bw]] + [col[arm][t, by:by + bh, bx:bx + bw] for t in fr], 1))
        m.save(np.concatenate(rowsimg, 0), K / "crops" / f"head-strip-c{k}.png")
        # detail crops at native size x2: the fur window at frames 0, 8, 24, 120: start | LCM | Euler
        fx, fy, fw, fh = m.FUR
        for t in FR:
            if t >= n:
                continue
            _, srgb = m.picture(start(ARMS[0][1], k))
            _, srgb2 = m.picture(start(ARMS[1][1], k))
            tiles = [m.big(srgb[fy:fy + fh, fx:fx + fw], 2), m.big(col[a][t, fy:fy + fh, fx:fx + fw], 2),
                     m.big(srgb2[fy:fy + fh, fx:fx + fw], 2), m.big(col[b][t, fy:fy + fh, fx:fx + fw], 2)]
            lab = m.band(8 * fw, 22, [(0, "start (LCM arm)"), (2 * fw, f"LCM c{k} frame {t}"), (4 * fw, "start (Euler arm)"), (6 * fw, f"Euler c{k} frame {t}")])
            m.save(np.concatenate([lab, np.concatenate(tiles, 1)], 0), K / "crops" / f"fur-c{k}-f{t}.png")
        # frame 0 and the last frame, half size, both arms
        lab = m.band(1344, 22, [(0, f"c{k} frame 0: LCM"), (672, "Euler")])
        m.save(np.concatenate([lab, np.concatenate([m.half(col[a][0]), m.half(col[b][0])], 1)], 0), K / "crops" / f"frame0-c{k}.png")
        lab = m.band(1344, 22, [(0, f"c{k} last frame: LCM"), (672, "Euler")])
        m.save(np.concatenate([lab, np.concatenate([m.half(col[a][n - 1]), m.half(col[b][n - 1])], 1)], 0), K / "crops" / f"last-c{k}.png")
        print(f"c{k}: pairs and crops written ({n} frames)")
        del col


if __name__ == "__main__":
    {"rows": do_rows, "look": do_look}[sys.argv[1]]()
