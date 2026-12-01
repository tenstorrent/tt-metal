"""t1066: does the VAE overlap-32 decode add visible tile seams? (rule part 9: a visible tile seam is a miss)

The difference maps show WHERE the two decodes differ (the overlap bands). A seam is a step along a straight edge that
the arm has and the control has not. For every candidate edge (each column x in 64-row pieces, each row y in 64-column
pieces) and every 4th frame: step = mean of (arm - control) over the 4 px after the edge minus the 4 px before it, in
luma levels of 255. Reported per clip: the largest time-mean |step| and its place, the 99.9th percentile over all pieces
and frames, and crops of the worst place (control, arm, and both with contrast x8) for the eye.

  python -I seamlook.py            all v32 clips -> cuts/seamlook.jsonl, cuts/sheets/<name>_seam.png
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score1066 as S  # noqa: E402

SEG, K = 64, 4


def steps(d):
    """d: frames x H x W (arm - control). Step across each vertical edge x|x+1, per frame, in SEG-row pieces."""
    c = np.cumsum(d, axis=2, dtype=np.float32)
    after = (c[:, :, 2 * K :] - c[:, :, K:-K]) / K  # mean of x+1..x+K
    before = (c[:, :, K:-K] - c[:, :, : -2 * K]) / K  # mean of x-K+1..x
    st = after - before  # edge index e -> between columns e+K and e+K+1
    f, h, w = st.shape
    return st[:, : h // SEG * SEG].reshape(f, h // SEG, SEG, w).mean(2)  # frames x pieces x edges


def main():
    from PIL import Image, ImageDraw

    recs = S.records()
    out = S.DEST / "seamlook.jsonl"
    done = {x["name"] for x in S.rows(out)}
    for name, r in sorted(recs.items()):
        c = S.ctl_of(r, recs)
        if "v32" not in name or c is None or name in done:
            continue
        S.hold()
        a, b = S.luma(c), S.luma(r)
        idx = list(range(0, min(len(a), len(b)), 4))
        d = b[idx].astype(np.float32) - a[idx].astype(np.float32)
        rec = {"name": name, "against": c["name"], "frames": len(idx)}
        worst = None
        for axis, dd in (("column", d), ("row", d.transpose(0, 2, 1))):
            st = steps(dd)
            m = np.abs(st.mean(0))  # a seam that stays in place: the time-mean step
            p, e = np.unravel_index(m.argmax(), m.shape)
            rec[axis] = {"static_step_max": round(float(m.max()), 3), "at_edge": int(e + K), "piece_from": int(p * SEG),
                         "static_step_p999": round(float(np.percentile(m, 99.9)), 3),
                         "any_frame_step_p999": round(float(np.percentile(np.abs(st), 99.9)), 3),
                         "any_frame_step_max": round(float(np.abs(st).max()), 3)}  # fmt: skip
            if worst is None or m.max() > worst[0]:
                fr = int(np.abs(st[:, p, e]).argmax())
                worst = (float(m.max()), axis, int(e + K), int(p * SEG), idx[fr])
        _, axis, e, p, fr = worst
        x0, y0 = (e - 64, p - 32) if axis == "column" else (p - 32, e - 64)
        x0, y0 = int(np.clip(x0, 0, S.W - 128)), int(np.clip(y0, 0, S.H - 128))
        fa, fb = S.rgb(c, [fr])[0], S.rgb(r, [fr])[0]
        sheet = Image.new("RGB", (4 * 512, 512 + 14))
        dr = ImageDraw.Draw(sheet)
        for k, (who, im, gain) in enumerate((("control", fa, 1), ("arm", fb, 1), ("control x8", fa, 8), ("arm x8", fb, 8))):
            crop = im[y0 : y0 + 128, x0 : x0 + 128].astype(np.float32)
            if gain > 1:
                crop = (crop - fa[y0 : y0 + 128, x0 : x0 + 128].mean((0, 1))) * gain + 128
            sheet.paste(Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8)).resize((512, 512), Image.NEAREST), (k * 512, 14))
            dr.text((k * 512 + 3, 1), f"{who} {name} frame {fr} x{x0} y{y0} ({axis} edge {e})", fill=(255, 255, 255))
        sheet.save(S.DEST / "sheets" / f"{name}_seam.png")
        rec["crop"] = {"axis": axis, "edge": e, "piece_from": p, "frame": fr, "x": x0, "y": y0}
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
