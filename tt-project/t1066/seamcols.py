"""t1066: where along x (and y) the overlap-32 decode steps against the default decode, over all rows and clips.

Q[x] = mean over 64-row pieces and clips of |time-mean step of (arm - control) across the edge x|x+1| (luma levels).
Content edges raise every column alike (the floor); a blend seam stands out at a tile border of the arm
(bands 208-256, 416-464, 640-672, 864-896, 1088-1120) or of the control (176-256, 352-432, 528-608, 704-784,
896-960, 1088-1152). Rows: both decodes share one layout (bands 160-256, 336-416, 512-592).
  python -I seamcols.py <stem>      e.g. fl4-v32-10s
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score1066 as S  # noqa: E402
from seamlook import K, steps  # noqa: E402

stem = sys.argv[1]
recs = S.records()
acc = {"column": [], "row": []}
for name, r in sorted(recs.items()):
    if r["stem"] != stem:
        continue
    c = S.ctl_of(r, recs)
    a, b = S.luma(c), S.luma(r)
    idx = list(range(0, min(len(a), len(b)), 4))
    d = b[idx].astype(np.float32) - a[idx].astype(np.float32)
    for axis, dd in (("column", d), ("row", d.transpose(0, 2, 1))):
        acc[axis].append(np.abs(steps(dd).mean(0)).mean(0))
for axis, qs in acc.items():
    q = np.mean(qs, 0)
    top = np.argsort(q)[::-1][:14]
    print(json.dumps({"stem": stem, "axis": axis, "clips": len(qs), "floor_median": round(float(np.median(q)), 3),
                      "p95": round(float(np.percentile(q, 95)), 3),
                      "top_edges": [[int(e + K), round(float(q[e]), 3)] for e in top]}))


def view():
    """One sheet per stem: the 3 places at the arm's own column borders where the step is largest against the picture's
    own contrast there (flat places), middle frame, control and arm at contrast x8 -> cuts/sheets/arm_<stem>_border.png"""
    from PIL import Image, ImageDraw

    arm_edges = [e for s, w in ((208, 48), (416, 48), (640, 32), (864, 32), (1088, 32)) for e in range(s - 2, s + w + 3)]
    cands = []
    for name, r in sorted(recs.items()):
        if r["stem"] != stem:
            continue
        c = S.ctl_of(r, recs)
        a, b = S.luma(c), S.luma(r)
        idx = list(range(0, min(len(a), len(b)), 4))
        fa = a[idx].astype(np.float32)
        m = np.abs(steps(b[idx].astype(np.float32) - fa).mean(0))  # pieces x edges
        own = np.abs(steps(fa).mean(0))  # the control picture's own step there
        for e in arm_edges:
            for p in range(m.shape[0]):
                cands.append((float(m[p, e - K] / (1 + own[p, e - K])), float(m[p, e - K]), name, e, p * 64, idx[len(idx) // 2]))
    cands.sort(reverse=True)
    picks = []
    for cnd in cands:
        if all(not (cnd[2] == q[2] and abs(cnd[3] - q[3]) < 64 and abs(cnd[4] - q[4]) < 128) for q in picks):
            picks.append(cnd)
        if len(picks) == 3:
            break
    sheet = Image.new("RGB", (6 * 384, 384 + 14))
    dr = ImageDraw.Draw(sheet)
    for k, (_, st, name, e, p, fr) in enumerate(picks):
        r = recs[name]
        c = S.ctl_of(r, recs)
        x0, y0 = int(np.clip(e - 64, 0, S.W - 128)), int(np.clip(p - 32, 0, S.H - 128))
        base = S.rgb(c, [fr])[0][y0 : y0 + 128, x0 : x0 + 128].astype(np.float32)
        for j, (who, rr) in enumerate((("control x8", c), ("arm x8", r))):
            crop = (S.rgb(rr, [fr])[0][y0 : y0 + 128, x0 : x0 + 128].astype(np.float32) - base.mean((0, 1))) * 8 + 128
            sheet.paste(Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8)).resize((384, 384), Image.NEAREST), ((2 * k + j) * 384, 14))
            dr.text(((2 * k + j) * 384 + 3, 1), f"{who} {name} f{fr} x{x0} y{y0} edge {e} step {st:.2f}", fill=(255, 255, 255))
        print(json.dumps({"stem": stem, "pick": k, "name": name, "edge": e, "rows_from": p, "frame": fr, "static_step": round(st, 3)}))
    sheet.save(S.DEST / "sheets" / f"arm_{stem}_border.png")


if len(sys.argv) > 2 and sys.argv[2] == "view":
    view()
