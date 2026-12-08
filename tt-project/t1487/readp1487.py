#!/usr/bin/env python3
"""readp1487.py D X: the read of the second commit's device job (form p0c, label v1tp; RULE.txt addendum of
2026-12-08, lines P-1 to P-5 of a clip whose colour should hold). CPU only, inputs read only, outputs under X.

Arms of label v1tp (head 1e107b01c3ec): 2p = picture gain on, po = MINIMAX_H3_CHROMA_PICTURE_REF=0 (job 055 used the name 2q: the bicubic arm, not read here).
As served = label v1tl arm 2o (both keys off), the first commit alone = label v1tl arm 2p.
The pinned rows are an emulation of serving's pin (frame 0 is the start picture, the difference fades with a cosine
over frames 1-3), applied here on the device frames before the export: no serving code runs."""

import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
T = Path(__file__).resolve().parent
sys.path[:0] = [str(T), str(T.parents[1] / "scratch")]
import p0c1494 as t  # noqa: E402
from confirm1487 import pair_sheets, pair_video, picture_frame, rgb_frames  # noqa: E402
from ramp1487 import mag  # noqa: E402

D, X = Path(sys.argv[1]), Path(sys.argv[2])
H, W, S = 768, 1344, "ex4s-10-f8-{}-s44"
PIC = str(D / "frames" / "ex4-first.png")
FR = t.FR


def path(label, case, ext="yuv"):
    return D / "out" / label / f"{label}-{case}.{ext}"


def same(a, b):
    if not (a.exists() and b.exists()):
        return "MISSING " + " ".join(p.name for p in (a, b) if not p.exists())
    x, y = np.fromfile(a, np.uint8), np.fromfile(b, np.uint8)
    if x.size == y.size and np.array_equal(x, y):
        return f"equal ({x.size} bytes)"
    return f"DIFFER (sizes {x.size} {y.size}" + (f", {int((x != y).sum())} bytes differ)" if x.size == y.size else ")")


def pin_frames(vid, pic):
    out, d = vid.copy(), pic.astype(np.float32) - vid[0].astype(np.float32)
    for k in range(4):
        wk = 0.5 * (1 + np.cos(np.pi * k / 4))
        out[k] = np.clip(np.rint(vid[k].astype(np.float32) + wk * d), 0, 255)
    return out


def f3(v):
    return " ".join(f"{x:.3f}" for x in v)


on, off = path("v1tp", S.format("2p")), path("v1tp", S.format("po"))
served, first = path("v1tl", S.format("2o")), path("v1tl", S.format("2p"))
print("B1 picture key off against the first commit's head, key on:", same(off, first))
print("B1 picture key off, second render:", same(path("v1tp", S.format("po") + "-w2"), first))
print("B1 picture key off, cold render:", same(path("v1tp", S.format("po") + "-w"), first))
print("B1 sound, picture key on against the first commit's head:",
      same(path("v1tp", S.format("2p"), "aud.npy"), path("v1tl", S.format("2p"), "aud.npy")))  # fmt: skip
print("B2 same request twice, picture key on:", same(on, path("v1tp", S.format("2p") + "-w2")),
      "| cold against warm:", same(on, path("v1tp", S.format("2p") + "-w")))  # fmt: skip
rows = [json.loads(x) for x in (D / "out" / "v1tp" / "renders.jsonl").read_text().splitlines() if x.strip()]
for r in rows:
    s = r.get("sections_s") or {}
    print(f"T {r['token']}: render {r.get('render_s')} s; to_denoise {r.get('to_denoise_s')}; sections "
          + " ".join(f"{k} {v}" for k, v in s.items()) + f"; chroma_log {r.get('chroma_log')}; load1 "
          + str((r.get("host") or {}).get("load1")))  # fmt: skip
if not (on.exists() and served.exists()):
    print("READP1487 stops: a clip is missing")
    sys.exit(3)

(X / "clips").mkdir(parents=True, exist_ok=True)
(X / "crops").mkdir(parents=True, exist_ok=True)
a, p, pic = t.load(str(served)), t.load(str(on)), picture_frame(PIC, H, W)
pm = mag(pic, H, W)
print(
    "B3 luma planes, picture key on against as served:", "identical" if np.array_equal(a[:, :H], p[:, :H]) else "DIFFER"
)
print(f"gain against the picture at frame 0 by the rule's measure, as served: {pm / mag(a[0], H, W):.4f}")
for who, v in (("as served", a), ("first commit", t.load(str(first))), ("picture gain on", p)):
    print(f"device frames, {who}: colour / picture at {FR}: " + f3(mag(v[k], H, W) / pm for k in FR))
print(f"after the pin (emulated), frames {t.PINK}: as served " + f3(t.pinned(a, pic)) + " | picture gain on "
      + f3(t.pinned(p, pic)))  # fmt: skip
a_mp4, p_mp4, q_mp4 = (X / "clips" / f"v1tp-{n}.mp4" for n in ("as-served", "p0c", "p0c-pinned"))
t.encode(a, a_mp4)
t.encode(p, p_mp4)
t.encode(pin_frames(p, pic), q_mp4)
t.encode(pin_frames(a, pic), X / "clips" / "v1tp-as-served-pinned.mp4")
del a, p
A, P, Q = (t.read(t.load(str(m)), pic, t.STILL) for m in (a_mp4, p_mp4, q_mp4))
QA = t.read(t.load(str(X / "clips" / "v1tp-as-served-pinned.mp4")), pic, t.STILL)
ea, ep = t.load(str(a_mp4)), t.load(str(p_mp4))
ya, yp = ea[:, :H].astype(np.float32), ep[:, :H].astype(np.float32)
psnr = 10 * np.log10(255.0**2 / max(float(np.mean((ya - yp) ** 2)), 1e-9))
pcc = float(np.corrcoef(ea[::4, H:].astype(np.float32).ravel(), ep[::4, H:].astype(np.float32).ravel())[0, 1])
del ea, ep, ya, yp
fa, fp = t.fur(a_mp4, PIC), t.fur(p_mp4, PIC)
out = {"as served": A, "p0c": P, "p0c pinned": Q, "as served pinned": QA, "psnr_luma": psnr, "pcc_chroma": pcc,
       "fur": {"as served": fa, "p0c": fp}}  # fmt: skip
(X / "rows.json").write_text(json.dumps(out, indent=1, default=float))
print("raw export, colour / picture at frames " + " ".join(map(str, FR)))
for who, d in (("as served", A), ("p0c", P), ("p0c pinned", Q), ("as served pinned", QA)):
    print(f"  {who:17s}" + f3(d["colour"].values()))
for who, d, base in (("raw export", P, A), ("pinned export", Q, QA)):
    c = d["colour"]
    dl = max(abs(d["luma"][k] - base["luma"][k]) for k in base["luma"])
    lines = {
        "P-1": all(0.99 <= c[k] <= 1.01 for k in ("0", "2", "4", "8")),
        "P-2": all(0.98 <= c[k] <= 1.02 for k in ("24", "48", "120")),
        "P-3": all(d["flicker"][k] <= 1.03 * base["flicker"][k] for k in base["flicker"]),
        "P-4": dl <= 0.05,
        "P-5": not set(d["copies"]) - set(base["copies"]),
    }
    print(f"{who}: " + ", ".join(f"{k} {'ok' if v else 'MISS'}" for k, v in lines.items())
          + f"; luma max diff {dl:.3f}; flicker as served | p0c: "
          + ", ".join(f"{k} {base['flicker'][k]:.3f} | {d['flicker'][k]:.3f}" for k in base["flicker"])
          + f"; near-copy frames {base['copies']} | {d['copies']}")  # fmt: skip
print(f"frame 0 after p0c, U {P['uv0'][0]:.3f} V {P['uv0'][1]:.3f} (apart {abs(P['uv0'][0] - P['uv0'][1]):.3f}); as served U "
      f"{A['uv0'][0]:.3f} V {A['uv0'][1]:.3f}")  # fmt: skip
print("colour against own frame 0 at 24 48 120: as served " + f3(A["own"].values()) + " | p0c " + f3(P["own"].values()))
print(f"first pass, p0c against as served: PSNR luma {psnr:.2f} dB, PCC chroma {pcc:.4f}")
print("fur window detail at 8 24 120: as served " + " ".join(f"{fa.get(k, float('nan')):.3f}" for k in ("8", "24", "120"))
      + " | p0c " + " ".join(f"{fp.get(k, float('nan')):.3f}" for k in ("8", "24", "120")))  # fmt: skip
t.crops(a_mp4, p_mp4, t.STILL, X / "crops" / "v1tp-crops.png")
ra, rp = rgb_frames(a_mp4, W, H), rgb_frames(p_mp4, W, H)
pre = str(X / "clips" / "v1tp-p0c-played-pair")
pair_video(ra, rp, pre + ".mp4")
print("pair:", pre + ".mp4", *pair_sheets(ra, rp, pre))
print("crops:", X / "crops" / "v1tp-crops.png")
print("READP1487 rows done")
